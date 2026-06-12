import os
import json
import tensorflow as tf
from utils.model import build_transformer
from utils.preprocessing import prepare_data

SAVE_DIR = "saved_model"
os.makedirs(SAVE_DIR, exist_ok=True)

VOCAB_SIZE = 4000
SEQUENCE_LENGTH = 30
NUM_LAYERS = 3

print("Preparing data (word-level tokenization)...")
data = prepare_data(vocab_size=VOCAB_SIZE, sequence_length=SEQUENCE_LENGTH)

print(f"Source vocab size: {len(data['source_vectorization'].get_vocabulary())}")
print(f"Target vocab size: {len(data['target_vectorization'].get_vocabulary())}")
print(f"Training samples: {data['encoder_inputs'].shape[0]}")

print("\nBuilding Transformer model with Dropout + L2 regularization...")
transformer = build_transformer(
    vocab_size=data["vocab_size"],
    sequence_length=data["sequence_length"],
    num_layers=NUM_LAYERS,
)
transformer.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="loss", patience=30, restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="loss", factor=0.5, patience=10, min_lr=1e-5, verbose=1
    ),
]

print("\nTraining...")
history = transformer.fit(
    [data["encoder_inputs"], data["decoder_inputs"]],
    data["decoder_targets"],
    batch_size=32,
    epochs=100,
    verbose=1,
    callbacks=callbacks,
)

final_acc = history.history["accuracy"][-1]
final_loss = history.history["loss"][-1]
print(f"\nFinal accuracy: {final_acc:.2%}")
print(f"Final loss: {final_loss:.4f}")

transformer.save_weights(os.path.join(SAVE_DIR, "transformer_weights.weights.h5"))

EMBED_DIM = 96
DENSE_DIM = 192
NUM_HEADS = 4

config = {
    "vocab_size": data["vocab_size"],
    "sequence_length": data["sequence_length"],
    "embed_dim": EMBED_DIM,
    "dense_dim": DENSE_DIM,
    "num_heads": NUM_HEADS,
    "num_layers": NUM_LAYERS,
    "accuracy": round(float(final_acc), 4),
    "loss": round(float(final_loss), 4),
}
with open(os.path.join(SAVE_DIR, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

source_vocab = data["source_vectorization"].get_vocabulary()
with open(os.path.join(SAVE_DIR, "source_vocab.txt"), "w", encoding="utf-8") as f:
    for token in source_vocab[2:]:
        f.write(token + "\n")

target_vocab = data["target_vectorization"].get_vocabulary()
with open(os.path.join(SAVE_DIR, "target_vocab.txt"), "w", encoding="utf-8") as f:
    for token in target_vocab[2:]:
        f.write(token + "\n")

index_lookup = {str(k): v for k, v in data["index_lookup"].items()}
with open(os.path.join(SAVE_DIR, "index_lookup.json"), "w", encoding="utf-8") as f:
    json.dump(index_lookup, f, ensure_ascii=False, indent=2)

print(f"\nAll files saved to {SAVE_DIR}/")
print("Done! Run: streamlit run app.py")

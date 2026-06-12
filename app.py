import os
import json
import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import TextVectorization

SAVE_DIR = "saved_model"

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

st.set_page_config(
    page_title="English → Telugu Translator",
    page_icon="🌐",
    layout="centered",
)

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_data():
    from utils.model import build_transformer

    with open(os.path.join(SAVE_DIR, "config.json")) as f:
        config = json.load(f)

    transformer = build_transformer(
        vocab_size=config["vocab_size"],
        sequence_length=config["sequence_length"],
        embed_dim=config.get("embed_dim", 64),
        dense_dim=config.get("dense_dim", 128),
        num_heads=config.get("num_heads", 2),
        num_layers=config.get("num_layers", 3),
    )
    transformer.load_weights(os.path.join(SAVE_DIR, "transformer_weights.weights.h5"))

    with open(os.path.join(SAVE_DIR, "source_vocab.txt"), encoding="utf-8") as f:
        source_vocab = [line.strip() for line in f if line.strip()]

    with open(os.path.join(SAVE_DIR, "target_vocab.txt"), encoding="utf-8") as f:
        target_vocab = [line.strip() for line in f if line.strip()]

    with open(os.path.join(SAVE_DIR, "index_lookup.json"), encoding="utf-8") as f:
        index_lookup_raw = json.load(f)
    index_lookup = {int(k): v for k, v in index_lookup_raw.items()}

    source_vectorization = TextVectorization(
        max_tokens=config["vocab_size"],
        output_mode="int",
        output_sequence_length=config["sequence_length"],
    )
    source_vectorization.set_vocabulary(source_vocab)

    target_vectorization = TextVectorization(
        max_tokens=config["vocab_size"],
        standardize=None,
        output_mode="int",
        output_sequence_length=config["sequence_length"],
    )
    target_vectorization.set_vocabulary(target_vocab)

    return transformer, source_vectorization, target_vectorization, index_lookup, config


if not os.path.exists(SAVE_DIR):
    st.error(
        "No trained model found. Run `python train.py` first to train and save the model."
    )
    st.stop()

transformer, source_vectorization, target_vectorization, index_lookup, config = (
    load_model_and_data()
)
sequence_length = config["sequence_length"]


def translate(sentence):
    encoder_input_test = source_vectorization([sentence])
    decoded_sentence = "start"

    for i in range(sequence_length - 1):
        tokenized_target = target_vectorization([decoded_sentence])[:, :-1]
        predictions = transformer.predict(
            [encoder_input_test, tokenized_target], verbose=0
        )
        sampled_token_index = np.argmax(predictions[0, i, :])
        sampled_token = index_lookup.get(sampled_token_index, "")
        if sampled_token == "end":
            break
        decoded_sentence += " " + sampled_token

    return decoded_sentence.replace("start ", "")


st.markdown("""
    <div style="text-align: center; padding: 0.5rem 0 1rem 0;">
        <div style="display:inline-flex;align-items:center;gap:0.5rem;
            background:#f0f0ff;border:1px solid #d6d6ff;border-radius:8px;
            padding:0.4rem 1rem;font-size:0.8rem;color:#5b52e0;">
            <span style="width:7px;height:7px;background:#6c63ff;border-radius:50%;display:inline-block;"></span>
            Word-level Transformer · 100 sentence pairs
        </div>
        <h1 style="font-size: 2.5rem; font-weight: 800; letter-spacing: -1px;
            background: linear-gradient(135deg, #1a1a2e 0%, #6c63ff 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin: 0.75rem 0 0.25rem 0;">
            English → Telugu
        </h1>
        <p style="color: #6b7280; font-size: 0.95rem; font-weight: 400;">
            Word-level Transformer with Dropout + L2 Regularization
        </p>
        <div style="height:1px;background:#e8ecf1;margin:1rem 0 2rem 0;"></div>
    </div>
""", unsafe_allow_html=True)

input_text = st.text_input(
    "",
    placeholder="Type an English sentence (e.g., 'i like coffee')",
    label_visibility="collapsed",
)

if input_text:
    with st.spinner("Translating..."):
        result = translate(input_text)

    st.markdown(f"""
        <div style="background:#ffffff;border:1px solid #e8ecf1;border-radius:14px;
            padding:1.75rem;margin-top:1rem;box-shadow:0 2px 8px rgba(0,0,0,0.04);">
            <div style="font-size:0.75rem;color:#6b7280;text-transform:uppercase;
                letter-spacing:1.2px;margin-bottom:0.5rem;">Telugu Translation</div>
            <div style="font-family:'Noto Sans Telugu','Inter',sans-serif;
                font-size:1.6rem;font-weight:700;color:#1a1a2e;line-height:1.5;">{result}</div>
            <div style="font-size:0.95rem;color:#6b7280;margin-top:0.75rem;font-style:italic;">
                "{input_text}"</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

samples = [
    "i like coffee",
    "good night",
    "how is your day",
    "thank you very much",
    "i am a teacher",
]
st.markdown("""
    <h3 style="font-size:0.95rem;font-weight:500;color:#6b7280;margin-bottom:0.75rem;">
        Try a sample
    </h3>
""", unsafe_allow_html=True)
cols = st.columns(len(samples))
for i, sample in enumerate(samples):
    with cols[i]:
        if st.button(f'"{sample}"', key=f"sample_{i}", use_container_width=True):
            result = translate(sample)
            st.markdown(f"""
                <div style="background:#ffffff;border:1px solid #e8ecf1;border-radius:14px;
                    padding:1rem;margin-top:0.5rem;box-shadow:0 2px 8px rgba(0,0,0,0.04);">
                    <div style="font-size:0.7rem;color:#6b7280;text-transform:uppercase;
                        letter-spacing:1px;margin-bottom:0.3rem;">Telugu</div>
                    <div style="font-family:'Noto Sans Telugu','Inter',sans-serif;
                        font-size:1.3rem;font-weight:700;color:#1a1a2e;line-height:1.4;">{result}</div>
                </div>
            """, unsafe_allow_html=True)

st.markdown("""
    <div style="text-align:center;padding:1.5rem 0 0 0;">
        <div style="height:1px;background:#e8ecf1;margin-bottom:1rem;"></div>
        <span style="font-size:0.8rem;color:#6b7280;">
            Model accuracy: {} · Loss: {}
        </span>
    </div>
""".format(
    f"{config['accuracy']:.2%}" if "accuracy" in config else "N/A",
    f"{config['loss']:.4f}" if "loss" in config else "N/A",
), unsafe_allow_html=True)

import tensorflow as tf
from tensorflow.keras.layers import (
    TextVectorization,
    Embedding,
    Dense,
    LayerNormalization,
    MultiHeadAttention,
    Dropout,
)
from tensorflow.keras import Model
from tensorflow.keras.regularizers import l2


class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, sequence_length, vocab_size, embed_dim):
        super().__init__()
        self.token_embedding = Embedding(vocab_size, embed_dim)
        self.position_embedding = Embedding(sequence_length, embed_dim)
        self.sequence_length = sequence_length

    def call(self, inputs):
        length = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_tokens = self.token_embedding(inputs)
        embedded_positions = self.position_embedding(positions)
        return embedded_tokens + embedded_positions


class TransformerEncoder(tf.keras.layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, dropout_rate=0.3):
        super().__init__()
        self.attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.dropout1 = Dropout(dropout_rate)
        self.dense_proj = tf.keras.Sequential([
            Dense(dense_dim, activation="relu", kernel_regularizer=l2(5e-4)),
            Dense(embed_dim, kernel_regularizer=l2(5e-4)),
        ])
        self.dropout2 = Dropout(dropout_rate)
        self.layernorm1 = LayerNormalization()
        self.layernorm2 = LayerNormalization()

    def call(self, inputs, training=False):
        attention_output = self.attention(inputs, inputs)
        attention_output = self.dropout1(attention_output, training=training)
        proj_input = self.layernorm1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)
        proj_output = self.dropout2(proj_output, training=training)
        return self.layernorm2(proj_input + proj_output)


class TransformerDecoder(tf.keras.layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, dropout_rate=0.3):
        super().__init__()
        self.self_attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.dropout1 = Dropout(dropout_rate)
        self.cross_attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.dropout2 = Dropout(dropout_rate)
        self.ffn = tf.keras.Sequential([
            Dense(dense_dim, activation="relu", kernel_regularizer=l2(5e-4)),
            Dense(embed_dim, kernel_regularizer=l2(5e-4)),
        ])
        self.dropout3 = Dropout(dropout_rate)
        self.layernorm1 = LayerNormalization()
        self.layernorm2 = LayerNormalization()
        self.layernorm3 = LayerNormalization()

    def call(self, inputs, encoder_outputs, training=False):
        attention_output = self.self_attention(
            query=inputs, value=inputs, key=inputs, use_causal_mask=True
        )
        attention_output = self.dropout1(attention_output, training=training)
        out1 = self.layernorm1(inputs + attention_output)
        attention_output2 = self.cross_attention(
            query=out1, value=encoder_outputs, key=encoder_outputs
        )
        attention_output2 = self.dropout2(attention_output2, training=training)
        out2 = self.layernorm2(out1 + attention_output2)
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        return self.layernorm3(out2 + ffn_output)


def build_transformer(vocab_size, sequence_length, embed_dim=96, dense_dim=192, num_heads=4, num_layers=3):
    encoder_input = tf.keras.Input(shape=(None,), dtype="int64")
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(encoder_input)
    for _ in range(num_layers):
        x = TransformerEncoder(embed_dim, dense_dim, num_heads)(x)
    encoder_output = x

    decoder_input = tf.keras.Input(shape=(None,), dtype="int64")
    x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(decoder_input)
    for _ in range(num_layers):
        x = TransformerDecoder(embed_dim, dense_dim, num_heads)(x, encoder_output)
    decoder_output = Dense(vocab_size, activation="softmax")(x)

    transformer = Model([encoder_input, decoder_input], decoder_output)
    transformer.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return transformer

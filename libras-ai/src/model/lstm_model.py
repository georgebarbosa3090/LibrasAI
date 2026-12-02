"""
lstm_model.py
Arquitetura LSTM + Attention para reconhecimento de sinais isolados em Libras.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Layer, LSTM, Dense, Dropout, Input, BatchNormalization,
)
from tensorflow.keras.regularizers import l2

from src.features import FEATURE_SIZE, SEQUENCE_LENGTH


@tf.keras.utils.register_keras_serializable(package="LibrasAI")
class Attention(Layer):
    """
    Atenção temporal simples: pondera os frames da sequência e devolve a soma
    ponderada. Entrada (batch, steps, features) -> saída (batch, features).
    """

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer="normal",
            trainable=True,
            name="attention_weight",
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.tensordot(x, self.W, axes=1)      # (batch, steps, 1)
        a = tf.nn.softmax(e, axis=1)             # pesos ao longo do tempo
        return tf.reduce_sum(x * a, axis=1)      # (batch, features)


def build_lstm_model(num_classes: int,
                     sequence_length: int = SEQUENCE_LENGTH,
                     feature_size: int = FEATURE_SIZE,
                     dropout_rate: float = 0.3) -> Model:
    """
    Input(30, 134)
      -> LSTM(128, seq) + Dropout
      -> LSTM(64, seq) + BatchNorm
      -> Attention
      -> Dense(64, relu) + Dropout
      -> Dense(num_classes, softmax)
    """
    inputs = Input(shape=(sequence_length, feature_size), name="input_frames")

    x = LSTM(128, return_sequences=True,
             kernel_regularizer=l2(1e-4),
             recurrent_regularizer=l2(1e-4))(inputs)
    x = Dropout(dropout_rate)(x)

    x = LSTM(64, return_sequences=True,
             kernel_regularizer=l2(1e-4),
             recurrent_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)

    x = Attention(name="temporal_attention")(x)

    x = Dense(64, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(dropout_rate)(x)
    outputs = Dense(num_classes, activation="softmax", name="output_classes")(x)

    model = Model(inputs, outputs, name="LibrasAI_LSTM_Attention")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_lstm_model(num_classes=10).summary()

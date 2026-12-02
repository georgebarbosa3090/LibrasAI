"""
predictor.py
Inferência do modelo LibrasAI. Usado pelo servidor (sequências prontas vindas
do navegador) e pelo Streamlit (buffer circular de frames da webcam).
"""

import json
import os
from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.features import (
    RAW_FORMAT, RAW_FRAME_SIZE, SEQUENCE_LENGTH, get_feature_set, normalize_sequence,
    validate_raw_sequence,
)
from src.model.artifacts import DEFAULT_THRESHOLD, metadata_path, model_path, MODELS_DIR

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class Predictor:
    """
    Recebe frames brutos (274,) e devolve o sinal mais provável.

    Crie com ``Predictor()`` para carregar o modelo de ``models/``, ou com
    ``Predictor.from_model(model, metadata)`` para injetar um modelo (testes).
    """

    def __init__(self,
                 models_dir: Path = MODELS_DIR,
                 threshold: Optional[float] = None):
        mpath, meta_path = model_path(models_dir), metadata_path(models_dir)
        if not mpath.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {Path(models_dir).resolve()} "
                f"(esperado {mpath.name} e {meta_path.name}).\n"
                "Treine primeiro: python -m src.model.trainer"
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        import tensorflow as tf
        from src.model.lstm_model import Attention  # registra a camada customizada

        model = tf.keras.models.load_model(mpath, custom_objects={"Attention": Attention})
        self._setup(model, metadata, threshold)

    @classmethod
    def from_model(cls, model, metadata: dict, threshold: Optional[float] = None) -> "Predictor":
        obj = cls.__new__(cls)
        obj._setup(model, metadata, threshold)
        return obj

    def _setup(self, model, metadata: dict, threshold: Optional[float]):
        retrain = "Treine novamente: python -m src.model.trainer"
        if metadata.get("raw_format") != RAW_FORMAT:
            raise ValueError(
                f"Modelo treinado com dados brutos '{metadata.get('raw_format')}', mas o "
                f"código usa '{RAW_FORMAT}'. Recolete/reimporte os dados. {retrain}"
            )
        feature_set = get_feature_set(metadata.get("feature_set", ""))
        version = metadata.get("feature_version")
        if version != feature_set.version:
            raise ValueError(
                f"Modelo treinado com features '{version}', mas o código usa "
                f"'{feature_set.version}'. {retrain}"
            )
        if metadata.get("feature_size", feature_set.size) != feature_set.size:
            raise ValueError(f"feature_size do modelo difere do código atual. {retrain}")
        self.feature_set = feature_set.name

        self.model = model
        self.metadata = metadata
        self.class_names: List[str] = list(metadata["class_names"])
        self.sequence_length: int = int(metadata.get("sequence_length", SEQUENCE_LENGTH))
        self.threshold: float = float(
            threshold if threshold is not None
            else metadata.get("confidence_threshold", DEFAULT_THRESHOLD)
        )
        self.buffer = deque(maxlen=self.sequence_length)

    # ── Inferência sobre uma sequência completa ─────────────────────────────
    def predict_proba(self, raw_sequence) -> np.ndarray:
        """Probabilidades por classe para uma sequência bruta (30, 274)."""
        raw = validate_raw_sequence(raw_sequence, self.sequence_length)
        x = normalize_sequence(raw, self.feature_set)[None, ...]
        return np.asarray(self.model.predict(x, verbose=0)[0], dtype=np.float32)

    def top_k(self, probabilities: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        order = np.argsort(probabilities)[::-1][:k]
        return [(self.class_names[i], float(probabilities[i])) for i in order]

    def classify(self, probabilities: np.ndarray) -> Optional[Tuple[str, float]]:
        """(sinal, confiança) se confiança >= threshold, senão None."""
        idx = int(np.argmax(probabilities))
        confidence = float(probabilities[idx])
        if confidence >= self.threshold:
            return self.class_names[idx], confidence
        return None

    # ── Buffer circular (uso frame a frame, ex.: Streamlit) ─────────────────
    def add_frame(self, raw_frame: np.ndarray):
        frame = np.asarray(raw_frame, dtype=np.float32)
        if frame.shape != (RAW_FRAME_SIZE,):
            raise ValueError(f"Frame com formato {frame.shape}; esperado ({RAW_FRAME_SIZE},).")
        self.buffer.append(frame)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.sequence_length

    def predict(self) -> Optional[Tuple[str, float]]:
        if not self.is_ready():
            return None
        return self.classify(self.predict_proba(np.stack(self.buffer)))

    def get_top_predictions(self, n: int = 3) -> List[Tuple[str, float]]:
        if not self.is_ready():
            return []
        return self.top_k(self.predict_proba(np.stack(self.buffer)), n)

    def reset_buffer(self):
        self.buffer.clear()

    @property
    def buffer_progress(self) -> float:
        return len(self.buffer) / self.sequence_length

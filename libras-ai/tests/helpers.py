"""Utilitários compartilhados pelos testes (dados sintéticos e modelo falso)."""

import numpy as np

from src.features import FEATURE_SIZE, FEATURE_VERSION, NUM_LANDMARKS, RAW_FRAME_SIZE, SEQUENCE_LENGTH

CLASS_NAMES = ["NAO", "OBRIGADO", "OI", "SIM"]


def make_hand(offset=(0.5, 0.5), size=0.1, seed=0):
    """21 pontos (x, y, z) plausíveis de uma mão."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, size=(NUM_LANDMARKS, 3)).astype(np.float32) * size
    pts[0] = 0.0                       # pulso na origem
    pts[9] = (0.0, -size, 0.0)         # base do dedo médio a "size" do pulso
    pts[:, 0] += offset[0]
    pts[:, 1] += offset[1]
    return pts


def make_raw_sequence(seed=0, length=SEQUENCE_LENGTH):
    rng = np.random.default_rng(seed)
    seq = np.zeros((length, RAW_FRAME_SIZE), dtype=np.float32)
    for t in range(length):
        hand = make_hand(offset=(0.4 + 0.01 * t, 0.5), seed=int(rng.integers(1e6)))
        seq[t, 63:] = hand.reshape(-1)  # mão direita
    return seq


def make_metadata(class_names=CLASS_NAMES, threshold=0.7):
    return {
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_size": FEATURE_SIZE,
        "feature_version": FEATURE_VERSION,
        "confidence_threshold": threshold,
    }


class FakeModel:
    """Imita model.predict do Keras devolvendo probabilidades fixas."""

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float32)
        self.calls = []

    def predict(self, x, verbose=0):
        self.calls.append(np.asarray(x))
        return self.probs[None, :]


def probs_for(index, confidence, n=len(CLASS_NAMES)):
    p = np.full(n, (1 - confidence) / (n - 1), dtype=np.float32)
    p[index] = confidence
    return p

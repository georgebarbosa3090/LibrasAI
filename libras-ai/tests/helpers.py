"""Utilitários compartilhados pelos testes (dados sintéticos e modelo falso)."""

import numpy as np

from src.features import (
    DEFAULT_FEATURE_SET, FEATURE_SETS, NUM_HAND_LANDMARKS, RAW_FORMAT, SEQUENCE_LENGTH,
    build_raw_frame,
)

CLASS_NAMES = ["NAO", "OBRIGADO", "OI", "SIM"]


def make_hand(offset=(0.5, 0.5), size=0.1, seed=0):
    """21 pontos (x, y, z) plausíveis de uma mão."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, size=(NUM_HAND_LANDMARKS, 3)).astype(np.float32) * size
    pts[0] = 0.0                       # pulso na origem
    pts[9] = (0.0, -size, 0.0)         # base do dedo médio a "size" do pulso
    pts[:, 0] += offset[0]
    pts[:, 1] += offset[1]
    return pts


def make_pose(center=(0.5, 0.6), shoulder_width=0.3, seed=0):
    """33 pontos de pose com ombros (11, 12) separados por ``shoulder_width``."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.5, 0.5, size=(33, 3)).astype(np.float32) * shoulder_width
    pts[11] = (shoulder_width / 2, 0.0, 0.0)
    pts[12] = (-shoulder_width / 2, 0.0, 0.0)
    pts[:, 0] += center[0]
    pts[:, 1] += center[1]
    return pts


def make_face(center=(0.5, 0.3), eye_distance=0.08, seed=0):
    """468 pontos de malha facial com nariz (1) no centro e olhos (33, 263)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, size=(468, 3)).astype(np.float32) * eye_distance
    pts[1] = 0.0
    pts[33] = (-eye_distance / 2, -0.02, 0.0)
    pts[263] = (eye_distance / 2, -0.02, 0.0)
    pts[:, 0] += center[0]
    pts[:, 1] += center[1]
    return pts


def make_raw_sequence(seed=0, length=SEQUENCE_LENGTH, aspect=4 / 3):
    """Mão direita se movendo, com pose e rosto presentes."""
    rng = np.random.default_rng(seed)
    pose, face = make_pose(seed=seed), make_face(seed=seed)
    frames = []
    for t in range(length):
        hand = make_hand(offset=(0.4 + 0.01 * t, 0.5), seed=int(rng.integers(1e6)))
        frames.append(build_raw_frame(right_hand=hand, pose=pose, face=face, aspect=aspect))
    return np.stack(frames)


def make_metadata(class_names=CLASS_NAMES, threshold=0.7, feature_set=DEFAULT_FEATURE_SET):
    fs = FEATURE_SETS[feature_set]
    return {
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "sequence_length": SEQUENCE_LENGTH,
        "raw_format": RAW_FORMAT,
        "feature_set": fs.name,
        "feature_size": fs.size,
        "feature_version": fs.version,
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

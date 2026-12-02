"""
test_detector.py
Testes do HandDetector e da conversão de resultados do MediaPipe.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.detection.hand_detector import HandDetector, results_to_raw_frame
from tests.helpers import make_hand


def fake_results(hands):
    """Imita o objeto de resultados do MediaPipe: [(label, pontos 21x3)]."""
    if not hands:
        return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
    landmarks, handedness = [], []
    for label, pts in hands:
        landmarks.append(SimpleNamespace(
            landmark=[SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in pts]))
        handedness.append(SimpleNamespace(classification=[SimpleNamespace(label=label)]))
    return SimpleNamespace(multi_hand_landmarks=landmarks, multi_handedness=handedness)


class TestResultsToRawFrame:
    def test_no_hands(self):
        frame = results_to_raw_frame(fake_results([]))
        assert frame.shape == (HandDetector.FEATURE_SIZE,) and not frame.any()

    def test_uses_handedness_for_slot(self):
        right, left = make_hand(seed=1), make_hand(seed=2)
        frame = results_to_raw_frame(fake_results([("Right", right), ("Left", left)]))
        np.testing.assert_allclose(frame[:63], left.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(frame[63:], right.reshape(-1), atol=1e-6)

    def test_dtype(self):
        frame = results_to_raw_frame(fake_results([("Left", make_hand())]))
        assert frame.dtype == np.float32


def test_constants():
    assert HandDetector.FEATURE_SIZE == 126
    assert (HandDetector.NUM_HANDS, HandDetector.NUM_LANDMARKS, HandDetector.NUM_COORDS) == (2, 21, 3)


@pytest.fixture(scope="module")
def detector():
    pytest.importorskip("mediapipe")
    d = HandDetector()
    yield d
    d.close()


def blank_frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestWithMediaPipe:
    def test_blank_frame_has_no_hands(self, detector):
        results = detector.detect(blank_frame())
        assert detector.has_hands(results) is False

    def test_extract_landmarks_zeros(self, detector):
        lm = detector.extract_landmarks(blank_frame())
        assert lm.shape == (126,) and lm.dtype == np.float32 and not lm.any()

    def test_draw_returns_frame(self, detector):
        frame = blank_frame()
        out = detector.draw_landmarks(frame.copy(), detector.detect(frame))
        assert out.shape == frame.shape

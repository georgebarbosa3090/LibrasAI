"""
test_detector.py
Testes do LandmarkDetector (MediaPipe Holistic) e da conversão de resultados.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.detection.landmark_detector import LandmarkDetector, results_to_raw_frame
from src.features import ASPECT, FACE, FACE_INDICES, LEFT_HAND, POSE, POSE_INDICES, RAW_FRAME_SIZE, RIGHT_HAND
from tests.helpers import make_face, make_hand, make_pose


def landmark_list(points, visibility=None):
    lms = []
    for i, (x, y, z) in enumerate(points):
        lm = SimpleNamespace(x=float(x), y=float(y), z=float(z))
        if visibility is not None:
            lm.visibility = float(visibility[i])
        lms.append(lm)
    return SimpleNamespace(landmark=lms)


def fake_results(left=None, right=None, pose=None, visibility=None, face=None):
    """Imita o objeto de resultados do MediaPipe Holistic."""
    return SimpleNamespace(
        left_hand_landmarks=landmark_list(left) if left is not None else None,
        right_hand_landmarks=landmark_list(right) if right is not None else None,
        pose_landmarks=landmark_list(pose, visibility) if pose is not None else None,
        face_landmarks=landmark_list(face) if face is not None else None,
    )


class TestResultsToRawFrame:
    def test_nothing_detected(self):
        frame = results_to_raw_frame(fake_results(), aspect=4 / 3)
        assert frame.shape == (RAW_FRAME_SIZE,) and frame.dtype == np.float32
        assert not frame[:ASPECT].any() and frame[ASPECT] == pytest.approx(4 / 3)

    def test_all_parts(self):
        left, right, pose, face = make_hand(seed=1), make_hand(seed=2), make_pose(), make_face()
        frame = results_to_raw_frame(fake_results(left, right, pose, np.ones(33), face))
        np.testing.assert_allclose(frame[LEFT_HAND], left.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(frame[RIGHT_HAND], right.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(frame[POSE], pose[list(POSE_INDICES)].reshape(-1), atol=1e-6)
        np.testing.assert_allclose(frame[FACE], face[list(FACE_INDICES)].reshape(-1), atol=1e-6)

    def test_pose_visibility_used(self):
        vis = np.ones(33)
        vis[16] = 0.0
        frame = results_to_raw_frame(fake_results(pose=make_pose(), visibility=vis))
        assert not frame[POSE].reshape(-1, 3)[POSE_INDICES.index(16)].any()


@pytest.fixture(scope="module")
def detector():
    pytest.importorskip("mediapipe")
    d = LandmarkDetector()
    yield d
    d.close()


def blank_frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestWithMediaPipe:
    def test_blank_frame_has_nothing(self, detector):
        results = detector.detect(blank_frame())
        assert detector.has_hands(results) is False

    def test_extract_landmarks_records_aspect(self, detector):
        lm = detector.extract_landmarks(blank_frame(h=360, w=640))
        assert lm.shape == (RAW_FRAME_SIZE,) and lm.dtype == np.float32
        assert not lm[:ASPECT].any()
        assert lm[ASPECT] == pytest.approx(640 / 360)

    def test_draw_returns_frame(self, detector):
        frame = blank_frame()
        out = detector.draw_landmarks(frame.copy(), detector.detect(frame))
        assert out.shape == frame.shape

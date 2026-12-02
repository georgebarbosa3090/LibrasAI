"""
landmark_detector.py
Wrapper do MediaPipe Holistic (API legada ``mp.solutions``) que produz frames
no formato bruto definido em ``src/features.py``: mãos, pose e rosto.

IMPORTANTE: passe para ``detect`` o frame JÁ ESPELHADO (``cv2.flip(frame, 1)``).
Essa é a regra do formato canônico, para webcam e para vídeos de bases.
"""

from typing import Optional

import cv2
import numpy as np

from src.features import RAW_FRAME_SIZE, build_raw_frame

try:
    import mediapipe as mp
    _mp_holistic = mp.solutions.holistic
    _mp_drawing = mp.solutions.drawing_utils
    _MEDIAPIPE_AVAILABLE = True
except (AttributeError, ImportError):
    _MEDIAPIPE_AVAILABLE = False


def _xyz(landmark_list):
    if landmark_list is None:
        return None
    return [(lm.x, lm.y, lm.z) for lm in landmark_list.landmark]


def results_to_raw_frame(results, aspect: float = 1.0) -> np.ndarray:
    """Converte o resultado do Holistic em um frame bruto (274,)."""
    pose = getattr(results, "pose_landmarks", None)
    visibility = None
    if pose is not None:
        visibility = [getattr(lm, "visibility", 1.0) for lm in pose.landmark]
    return build_raw_frame(
        left_hand=_xyz(getattr(results, "left_hand_landmarks", None)),
        right_hand=_xyz(getattr(results, "right_hand_landmarks", None)),
        pose=_xyz(pose),
        pose_visibility=visibility,
        face=_xyz(getattr(results, "face_landmarks", None)),
        aspect=aspect,
    )


class LandmarkDetector:
    """Detecta mãos, pose e rosto e extrai o frame bruto de 274 valores."""

    RAW_FRAME_SIZE = RAW_FRAME_SIZE

    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_complexity: int = 1):
        if not _MEDIAPIPE_AVAILABLE:
            raise RuntimeError(
                "MediaPipe (mp.solutions) não disponível. "
                "Instale as dependências: pip install -r requirements.txt"
            )
        self.holistic = _mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.last_aspect = 1.0

    def detect(self, frame: np.ndarray):
        """Executa a detecção em um frame BGR (já espelhado)."""
        h, w = frame.shape[:2]
        self.last_aspect = w / h if h else 1.0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        return self.holistic.process(rgb)

    def landmarks_from_results(self, results, aspect: Optional[float] = None) -> np.ndarray:
        """Frame bruto (274,) a partir de um resultado já calculado."""
        return results_to_raw_frame(results, self.last_aspect if aspect is None else aspect)

    def extract_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """Detecta e devolve o frame bruto (274,)."""
        return self.landmarks_from_results(self.detect(frame))

    def draw_landmarks(self, frame: np.ndarray, results) -> np.ndarray:
        """Desenha pose, contornos do rosto e mãos sobre o frame."""
        thin = _mp_drawing.DrawingSpec(color=(200, 200, 200), thickness=1, circle_radius=1)
        if results.face_landmarks:
            _mp_drawing.draw_landmarks(
                frame, results.face_landmarks, _mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None, connection_drawing_spec=thin)
        if results.pose_landmarks:
            _mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, _mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=None, connection_drawing_spec=thin)
        hand_line = _mp_drawing.DrawingSpec(color=(238, 211, 34), thickness=2)
        hand_dot = _mp_drawing.DrawingSpec(color=(250, 139, 167), thickness=1, circle_radius=2)
        for hand in (results.left_hand_landmarks, results.right_hand_landmarks):
            if hand:
                _mp_drawing.draw_landmarks(
                    frame, hand, _mp_holistic.HAND_CONNECTIONS, hand_dot, hand_line)
        return frame

    @staticmethod
    def has_hands(results) -> bool:
        return bool(results.left_hand_landmarks or results.right_hand_landmarks)

    def close(self):
        self.holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

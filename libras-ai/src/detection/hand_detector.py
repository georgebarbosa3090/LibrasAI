"""
hand_detector.py
Wrapper do MediaPipe Hands (API legada ``mp.solutions``) que produz frames
no formato bruto definido em ``src/features.py``.

IMPORTANTE: passe para ``detect`` o frame JÁ ESPELHADO (``cv2.flip(frame, 1)``).
É assim que o formato canônico foi definido, e o MediaPipe só acerta a
lateralidade (esquerda/direita) com a imagem espelhada.
"""

import cv2
import numpy as np

from src.features import (
    NUM_HANDS, NUM_LANDMARKS, NUM_COORDS, RAW_FRAME_SIZE, hands_to_raw_frame,
)

try:
    import mediapipe as mp
    _mp_hands = mp.solutions.hands
    _mp_drawing = mp.solutions.drawing_utils
    _mp_drawing_styles = getattr(mp.solutions, "drawing_styles", None)
    _MEDIAPIPE_AVAILABLE = True
except (AttributeError, ImportError):
    _MEDIAPIPE_AVAILABLE = False


def results_to_raw_frame(results) -> np.ndarray:
    """Converte o resultado do MediaPipe em um frame bruto (126,)."""
    if not getattr(results, "multi_hand_landmarks", None):
        return np.zeros(RAW_FRAME_SIZE, dtype=np.float32)

    handedness = getattr(results, "multi_handedness", None) or []
    hands = []
    for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
        label = None
        if i < len(handedness):
            label = handedness[i].classification[0].label
        points = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
        hands.append((label, points))
    return hands_to_raw_frame(hands)


class HandDetector:
    """Detecta até duas mãos e extrai o frame bruto de 126 valores."""

    NUM_HANDS = NUM_HANDS
    NUM_LANDMARKS = NUM_LANDMARKS
    NUM_COORDS = NUM_COORDS
    FEATURE_SIZE = RAW_FRAME_SIZE  # 126

    def __init__(self, min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        if not _MEDIAPIPE_AVAILABLE:
            raise RuntimeError(
                "MediaPipe (mp.solutions) não disponível. "
                "Instale as dependências: pip install -r requirements.txt"
            )

        self.hands = _mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.NUM_HANDS,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame: np.ndarray):
        """Executa a detecção em um frame BGR (já espelhado)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        return self.hands.process(rgb)

    @staticmethod
    def landmarks_from_results(results) -> np.ndarray:
        """Frame bruto (126,) a partir de um resultado já calculado."""
        return results_to_raw_frame(results)

    def extract_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """Detecta e devolve o frame bruto (126,). Zeros se não houver mão."""
        return results_to_raw_frame(self.detect(frame))

    def draw_landmarks(self, frame: np.ndarray, results) -> np.ndarray:
        """Desenha pontos e conexões das mãos sobre o frame."""
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                if _mp_drawing_styles is not None:
                    _mp_drawing.draw_landmarks(
                        frame, hand_landmarks, _mp_hands.HAND_CONNECTIONS,
                        _mp_drawing_styles.get_default_hand_landmarks_style(),
                        _mp_drawing_styles.get_default_hand_connections_style(),
                    )
                else:
                    _mp_drawing.draw_landmarks(
                        frame, hand_landmarks, _mp_hands.HAND_CONNECTIONS)
        return frame

    def has_hands(self, results) -> bool:
        return results.multi_hand_landmarks is not None

    def close(self):
        self.hands.close()

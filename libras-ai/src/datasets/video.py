"""
video.py
Extração de landmarks de um arquivo de vídeo com o MediaPipe Holistic,
seguindo a regra do formato canônico (imagem espelhada antes da detecção).
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.features import RAW_FRAME_SIZE

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".m4v", ".mpg", ".mpeg"}
MAX_WIDTH = 960   # vídeos maiores são reduzidos (o MediaPipe redimensiona de qualquer forma)


def extract_video_landmarks(path: Path,
                            max_frames: Optional[int] = None,
                            model_complexity: int = 1) -> np.ndarray:
    """
    Lê um vídeo e devolve (N, 274), um frame bruto por frame do vídeo.

    Um detector novo é criado por vídeo, para o rastreamento de um vídeo
    não vazar para o seguinte.
    """
    from src.detection.landmark_detector import LandmarkDetector

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {path}")

    frames = []
    try:
        with LandmarkDetector(model_complexity=model_complexity) as detector:
            while max_frames is None or len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if w > MAX_WIDTH:
                    frame = cv2.resize(frame, (MAX_WIDTH, round(h * MAX_WIDTH / w)),
                                       interpolation=cv2.INTER_AREA)
                frame = cv2.flip(frame, 1)
                frames.append(detector.extract_landmarks(frame))
    finally:
        cap.release()

    if not frames:
        return np.zeros((0, RAW_FRAME_SIZE), dtype=np.float32)
    return np.stack(frames).astype(np.float32)

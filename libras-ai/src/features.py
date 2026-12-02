"""
features.py
Formato único de features do LibrasAI. Toda a cadeia (coleta, treino, servidor,
Streamlit e navegador) usa as definições deste arquivo.

Formato BRUTO (o que é gravado em disco e enviado pelo navegador)
------------------------------------------------------------------
Um frame = vetor de 126 valores = 2 mãos × 21 pontos × (x, y, z),
nas coordenadas normalizadas do MediaPipe (0..1), na ordem:

    [ mão esquerda (63) | mão direita (63) ]

* As coordenadas são as de uma imagem ESPELHADA (visão "selfie"), igual ao
  coletor Python, que faz ``cv2.flip(frame, 1)`` antes da detecção.
  O navegador recebe o vídeo sem espelhar e converte (x -> 1 - x, troca
  esquerda/direita) antes de enviar. Veja ``frontend/app.js``.
* "Esquerda"/"direita" é o rótulo de lateralidade do MediaPipe.
* Mão ausente = 63 zeros.

Formato NORMALIZADO (entrada do modelo)
---------------------------------------
Por mão (67 valores):
    63  pontos relativos ao pulso, divididos pelo tamanho da mão
        (distância pulso -> base do dedo médio), invariantes a posição e escala
     3  posição do pulso no quadro, centrada em (0.5, 0.5)
        (aproximação do ponto de articulação até termos pose do corpo)
     1  flag de presença da mão
Total: 2 × 67 = 134 valores por frame.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

FEATURE_VERSION = "hands-v1"

SEQUENCE_LENGTH = 30
NUM_HANDS = 2
NUM_LANDMARKS = 21
NUM_COORDS = 3
HAND_RAW_SIZE = NUM_LANDMARKS * NUM_COORDS            # 63
RAW_FRAME_SIZE = NUM_HANDS * HAND_RAW_SIZE            # 126

HAND_FEATURE_SIZE = HAND_RAW_SIZE + NUM_COORDS + 1    # 67
FEATURE_SIZE = NUM_HANDS * HAND_FEATURE_SIZE          # 134

HAND_SLOTS = ("Left", "Right")
WRIST = 0
MIDDLE_MCP = 9

Landmark = Tuple[float, float, float]


def hands_to_raw_frame(hands: Iterable[Tuple[Optional[str], Sequence[Landmark]]]) -> np.ndarray:
    """
    Monta um frame bruto (126,) a partir das mãos detectadas.

    Args:
        hands: pares (rótulo de lateralidade, 21 pontos (x, y, z)).
               O rótulo pode ser "Left", "Right" ou None. Se dois pontos
               disputarem o mesmo lugar, o segundo vai para o lugar livre.
    """
    frame = np.zeros(RAW_FRAME_SIZE, dtype=np.float32)
    used = [False] * NUM_HANDS

    for label, landmarks in hands:
        pts = np.asarray(landmarks, dtype=np.float32)
        if pts.shape != (NUM_LANDMARKS, NUM_COORDS):
            raise ValueError(f"Esperado (21, 3) pontos por mão, recebido {pts.shape}")

        slot = HAND_SLOTS.index(label) if label in HAND_SLOTS else None
        if slot is None or used[slot]:
            free = [i for i in range(NUM_HANDS) if not used[i]]
            if not free:
                break
            slot = free[0]

        used[slot] = True
        frame[slot * HAND_RAW_SIZE:(slot + 1) * HAND_RAW_SIZE] = pts.reshape(-1)

    return frame


def validate_raw_sequence(sequence, sequence_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Converte para float32 e valida o formato (sequence_length, 126)."""
    arr = np.asarray(sequence, dtype=np.float32)
    expected = (sequence_length, RAW_FRAME_SIZE)
    if arr.shape != expected:
        raise ValueError(f"Sequência com formato {arr.shape}; esperado {expected}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sequência contém valores não finitos (NaN/inf).")
    return arr


def normalize_sequence(raw: np.ndarray) -> np.ndarray:
    """
    Converte uma sequência bruta (T, 126) na entrada do modelo (T, 134).
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != RAW_FRAME_SIZE:
        raise ValueError(f"Esperado (T, {RAW_FRAME_SIZE}), recebido {raw.shape}")

    t = raw.shape[0]
    hands = raw.reshape(t, NUM_HANDS, NUM_LANDMARKS, NUM_COORDS)
    present = np.any(hands != 0, axis=(2, 3))                       # (T, 2)

    wrist = hands[:, :, WRIST, :]                                    # (T, 2, 3)
    rel = hands - wrist[:, :, None, :]                               # (T, 2, 21, 3)
    scale = np.linalg.norm(rel[:, :, MIDDLE_MCP, :2], axis=-1)      # (T, 2)
    scale = np.where(scale > 1e-6, scale, 1.0)
    rel = rel / scale[:, :, None, None]

    position = wrist - np.array([0.5, 0.5, 0.0], dtype=np.float32)

    feats = np.concatenate(
        [rel.reshape(t, NUM_HANDS, HAND_RAW_SIZE),
         position,
         present[:, :, None].astype(np.float32)],
        axis=-1,
    )                                                                # (T, 2, 67)
    feats[~present] = 0.0
    return feats.reshape(t, FEATURE_SIZE).astype(np.float32)


def normalize_batch(raw_batch: np.ndarray) -> np.ndarray:
    """Aplica ``normalize_sequence`` em um lote (N, T, 126) -> (N, T, 134)."""
    raw_batch = np.asarray(raw_batch, dtype=np.float32)
    if raw_batch.ndim != 3:
        raise ValueError(f"Esperado (N, T, {RAW_FRAME_SIZE}), recebido {raw_batch.shape}")
    if len(raw_batch) == 0:
        return np.zeros((0, raw_batch.shape[1], FEATURE_SIZE), dtype=np.float32)
    return np.stack([normalize_sequence(seq) for seq in raw_batch])

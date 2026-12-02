"""
features.py
Formato único de dados do LibrasAI. Toda a cadeia (coleta pela webcam,
importação de bases em vídeo, treino, servidor, Streamlit e navegador) usa
as definições deste arquivo.

Formato BRUTO "holistic-raw-v1" (gravado em disco e enviado pelo navegador)
--------------------------------------------------------------------------
Um frame = 274 valores, saída do MediaPipe Holistic em coordenadas
normalizadas (0..1), na ordem:

    [ mão esquerda 63 | mão direita 63 | pose 27 | rosto 120 | aspecto 1 ]

* mão: 21 pontos × (x, y, z), na ordem de ``left_hand_landmarks`` e
  ``right_hand_landmarks`` do Holistic. Mão ausente = zeros.
* pose: os 9 pontos de ``POSE_INDICES`` (nariz, orelhas, ombros, cotovelos,
  pulsos) × (x, y, z). Ponto com visibilidade < ``POSE_VISIBILITY_THRESHOLD``
  = zeros.
* rosto: os 40 pontos de ``FACE_INDICES`` da malha facial (sobrancelhas,
  olhos, nariz, boca, contorno), para as expressões não manuais.
* aspecto: largura / altura da imagem. Necessário porque x e y são
  normalizados por dimensões diferentes. Assim, um vídeo 16:9 de uma base
  universitária e uma webcam 4:3 produzem a mesma geometria.

REGRA DE OURO: o MediaPipe sempre recebe a imagem ESPELHADA
(``cv2.flip(frame, 1)``), seja webcam, vídeo de base de dados ou navegador.
Com isso, os rótulos esquerda/direita e a malha facial são sempre
consistentes entre as fontes.

Formato NORMALIZADO (entrada do modelo)
---------------------------------------
Dois conjuntos de features podem ser gerados do mesmo dado bruto
(``--features`` no treino):

``hands`` (134 por frame), por mão (67):
    63  pontos relativos ao pulso, divididos pelo tamanho da mão
     3  posição do pulso no quadro, centrada no meio da imagem
     1  presença da mão

``holistic`` (289 por frame) = ``hands`` (134) +
    28  pose: 9 pontos relativos ao centro dos ombros, divididos pela
        largura dos ombros (27) + presença (1)
     6  pulso de cada mão no referencial do corpo (ponto de articulação)
   121  rosto: 40 pontos relativos à ponta do nariz, divididos pela
        distância entre os cantos externos dos olhos (120) + presença (1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

RAW_FORMAT = "holistic-raw-v1"
SEQUENCE_LENGTH = 30
NUM_COORDS = 3

# ─── Layout bruto ───────────────────────────────────────────────────────────
NUM_HANDS = 2
NUM_HAND_LANDMARKS = 21
HAND_RAW_SIZE = NUM_HAND_LANDMARKS * NUM_COORDS               # 63

# Pose do MediaPipe: 0 nariz, 7/8 orelhas, 11/12 ombros, 13/14 cotovelos,
# 15/16 pulsos.
POSE_INDICES = (0, 7, 8, 11, 12, 13, 14, 15, 16)
POSE_VISIBILITY_THRESHOLD = 0.5

# Malha facial do MediaPipe (468 pontos): subconjunto para expressões.
FACE_INDICES = (
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,   # sobrancelhas
    33, 133, 159, 145, 263, 362, 386, 374,           # olhos
    1, 168,                                          # ponta do nariz, entre os olhos
    61, 291, 0, 17, 37, 267, 84, 314,                # boca, contorno externo
    78, 308, 13, 14, 82, 312, 87, 317,               # boca, contorno interno
    10, 152, 234, 454,                               # testa, queixo, laterais
)

POSE_RAW_SIZE = len(POSE_INDICES) * NUM_COORDS                # 27
FACE_RAW_SIZE = len(FACE_INDICES) * NUM_COORDS                # 120

LEFT_HAND = slice(0, HAND_RAW_SIZE)
RIGHT_HAND = slice(HAND_RAW_SIZE, 2 * HAND_RAW_SIZE)
HANDS = slice(0, 2 * HAND_RAW_SIZE)
POSE = slice(HANDS.stop, HANDS.stop + POSE_RAW_SIZE)
FACE = slice(POSE.stop, POSE.stop + FACE_RAW_SIZE)
ASPECT = FACE.stop                                            # 273
RAW_FRAME_SIZE = ASPECT + 1                                   # 274

# Pontos de referência dentro dos subconjuntos
WRIST = 0
MIDDLE_MCP = 9
_POSE_L_SHOULDER = POSE_INDICES.index(11)
_POSE_R_SHOULDER = POSE_INDICES.index(12)
_FACE_NOSE = FACE_INDICES.index(1)
_FACE_EYE_A = FACE_INDICES.index(33)
_FACE_EYE_B = FACE_INDICES.index(263)


# ─── Conjuntos de features ──────────────────────────────────────────────────
HAND_FEATURE_SIZE = HAND_RAW_SIZE + NUM_COORDS + 1            # 67
HANDS_FEATURE_SIZE = NUM_HANDS * HAND_FEATURE_SIZE            # 134
POSE_FEATURE_SIZE = POSE_RAW_SIZE + 1                         # 28
HANDS_BODY_FEATURE_SIZE = NUM_HANDS * NUM_COORDS              # 6
FACE_FEATURE_SIZE = FACE_RAW_SIZE + 1                         # 121


@dataclass(frozen=True)
class FeatureSet:
    name: str
    version: str
    size: int


FEATURE_SETS: Dict[str, FeatureSet] = {
    "hands": FeatureSet("hands", "hands-v2", HANDS_FEATURE_SIZE),
    "holistic": FeatureSet(
        "holistic", "holistic-v1",
        HANDS_FEATURE_SIZE + POSE_FEATURE_SIZE + HANDS_BODY_FEATURE_SIZE + FACE_FEATURE_SIZE,
    ),
}
DEFAULT_FEATURE_SET = "holistic"
FEATURE_SIZE = FEATURE_SETS[DEFAULT_FEATURE_SET].size        # 289
FEATURE_VERSION = FEATURE_SETS[DEFAULT_FEATURE_SET].version


def get_feature_set(name: str) -> FeatureSet:
    try:
        return FEATURE_SETS[name]
    except KeyError:
        raise ValueError(
            f"Conjunto de features desconhecido: {name!r}. Opções: {sorted(FEATURE_SETS)}"
        ) from None


def raw_layout() -> dict:
    """Descrição do formato bruto, enviada ao navegador pelo servidor."""
    return {
        "raw_format": RAW_FORMAT,
        "raw_frame_size": RAW_FRAME_SIZE,
        "order": ["left_hand", "right_hand", "pose", "face", "aspect"],
        "pose_indices": list(POSE_INDICES),
        "face_indices": list(FACE_INDICES),
        "pose_visibility_threshold": POSE_VISIBILITY_THRESHOLD,
    }


# ─── Montagem do frame bruto ────────────────────────────────────────────────
def _points(values, n: int, name: str) -> np.ndarray:
    pts = np.asarray(values, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != NUM_COORDS or pts.shape[0] < n:
        raise ValueError(f"{name}: esperado ({n}+, 3) pontos, recebido {pts.shape}")
    return pts


def build_raw_frame(left_hand: Optional[Sequence] = None,
                    right_hand: Optional[Sequence] = None,
                    pose: Optional[Sequence] = None,
                    pose_visibility: Optional[Sequence[float]] = None,
                    face: Optional[Sequence] = None,
                    aspect: float = 1.0) -> np.ndarray:
    """
    Monta um frame bruto (274,) a partir da saída do Holistic.

    Args:
        left_hand, right_hand: 21 pontos (x, y, z) ou None.
        pose: os 33 pontos completos da pose (x, y, z) ou None.
        pose_visibility: visibilidade dos 33 pontos (opcional).
        face: a malha facial completa (468 ou 478 pontos) ou None.
        aspect: largura / altura da imagem.
    """
    frame = np.zeros(RAW_FRAME_SIZE, dtype=np.float32)

    for part, values in ((LEFT_HAND, left_hand), (RIGHT_HAND, right_hand)):
        if values is not None:
            pts = _points(values, NUM_HAND_LANDMARKS, "mão")
            frame[part] = pts[:NUM_HAND_LANDMARKS].reshape(-1)

    if pose is not None:
        pts = _points(pose, max(POSE_INDICES) + 1, "pose")[list(POSE_INDICES)]
        if pose_visibility is not None:
            vis = np.asarray(pose_visibility, dtype=np.float32)[list(POSE_INDICES)]
            pts[vis < POSE_VISIBILITY_THRESHOLD] = 0.0
        frame[POSE] = pts.reshape(-1)

    if face is not None:
        pts = _points(face, max(FACE_INDICES) + 1, "rosto")[list(FACE_INDICES)]
        frame[FACE] = pts.reshape(-1)

    frame[ASPECT] = float(aspect) if aspect and aspect > 0 else 1.0
    return frame


# ─── Validação e utilidades de sequência ────────────────────────────────────
def validate_raw_sequence(sequence, sequence_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Converte para float32 e valida o formato (sequence_length, 274)."""
    arr = np.asarray(sequence, dtype=np.float32)
    expected = (sequence_length, RAW_FRAME_SIZE)
    if arr.shape != expected:
        raise ValueError(f"Sequência com formato {arr.shape}; esperado {expected}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sequência contém valores não finitos (NaN/inf).")
    return arr


def hands_present(raw: np.ndarray) -> np.ndarray:
    """(T,) True nos frames com pelo menos uma mão."""
    raw = np.asarray(raw, dtype=np.float32)
    return np.any(raw[:, HANDS] != 0, axis=1)


def trim_to_hands(raw: np.ndarray, pad: int = 2) -> np.ndarray:
    """
    Corta o início e o fim sem mãos (sinalizador parado antes/depois do
    sinal), mantendo ``pad`` frames de margem. Devolve (0, 274) se nenhum
    frame tiver mãos.
    """
    raw = np.asarray(raw, dtype=np.float32)
    idx = np.flatnonzero(hands_present(raw))
    if len(idx) == 0:
        return raw[:0]
    start = max(int(idx[0]) - pad, 0)
    stop = min(int(idx[-1]) + pad + 1, len(raw))
    return raw[start:stop]


def resample_sequence(raw: np.ndarray, length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """
    Reamostra uma sequência de T frames para ``length`` frames, escolhendo o
    frame mais próximo (sem interpolar, para não misturar frames com e sem mão).
    """
    raw = np.asarray(raw, dtype=np.float32)
    if len(raw) == 0:
        raise ValueError("Sequência vazia.")
    idx = np.rint(np.linspace(0, len(raw) - 1, length)).astype(int)
    return raw[idx]


# ─── Normalização ───────────────────────────────────────────────────────────
def _aspect(raw: np.ndarray) -> np.ndarray:
    a = raw[:, ASPECT]
    return np.where(a > 0, a, 1.0).astype(np.float32)


def _square_units(pts: np.ndarray, aspect: np.ndarray) -> np.ndarray:
    """(T, N, 3) em unidades de altura da imagem: x e z multiplicados pelo aspecto."""
    out = pts.copy()
    out[..., 0] *= aspect[:, None]
    out[..., 2] *= aspect[:, None]
    return out


def _safe_scale(scale: np.ndarray) -> np.ndarray:
    return np.where(scale > 1e-6, scale, 1.0)


def _hand_features(raw: np.ndarray, aspect: np.ndarray):
    t = raw.shape[0]
    hands = raw[:, HANDS].reshape(t, NUM_HANDS, NUM_HAND_LANDMARKS, NUM_COORDS)
    present = np.any(hands != 0, axis=(2, 3))                         # (T, 2)
    hands = _square_units(hands.reshape(t, -1, NUM_COORDS), aspect).reshape(hands.shape)

    wrist = hands[:, :, WRIST, :]                                      # (T, 2, 3)
    rel = hands - wrist[:, :, None, :]
    scale = _safe_scale(np.linalg.norm(rel[:, :, MIDDLE_MCP, :2], axis=-1))
    rel = rel / scale[:, :, None, None]

    center = np.stack([aspect / 2, np.full_like(aspect, 0.5), np.zeros_like(aspect)], axis=-1)
    position = wrist - center[:, None, :]

    feats = np.concatenate(
        [rel.reshape(t, NUM_HANDS, HAND_RAW_SIZE), position,
         present[:, :, None].astype(np.float32)],
        axis=-1,
    )
    feats[~present] = 0.0
    return feats.reshape(t, HANDS_FEATURE_SIZE), wrist, present


def _pose_features(raw: np.ndarray, aspect: np.ndarray, wrist: np.ndarray, hands_ok: np.ndarray):
    t = raw.shape[0]
    pose = raw[:, POSE].reshape(t, len(POSE_INDICES), NUM_COORDS)
    point_ok = np.any(pose != 0, axis=-1)                              # (T, 9)
    pose = _square_units(pose, aspect)

    ls, rs = pose[:, _POSE_L_SHOULDER], pose[:, _POSE_R_SHOULDER]
    body_ok = point_ok[:, _POSE_L_SHOULDER] & point_ok[:, _POSE_R_SHOULDER]
    origin = (ls + rs) / 2
    scale = _safe_scale(np.linalg.norm((ls - rs)[:, :2], axis=-1))

    rel = (pose - origin[:, None]) / scale[:, None, None]
    rel[~point_ok] = 0.0
    rel[~body_ok] = 0.0
    pose_feats = np.concatenate([rel.reshape(t, POSE_RAW_SIZE), body_ok[:, None]], axis=-1)

    hands_body = (wrist - origin[:, None]) / scale[:, None, None]      # (T, 2, 3)
    hands_body[~hands_ok] = 0.0
    hands_body[~body_ok] = 0.0
    return pose_feats.astype(np.float32), hands_body.reshape(t, HANDS_BODY_FEATURE_SIZE)


def _face_features(raw: np.ndarray, aspect: np.ndarray):
    t = raw.shape[0]
    face = raw[:, FACE].reshape(t, len(FACE_INDICES), NUM_COORDS)
    present = np.any(face != 0, axis=(1, 2))                           # (T,)
    face = _square_units(face, aspect)

    origin = face[:, _FACE_NOSE]
    scale = _safe_scale(np.linalg.norm((face[:, _FACE_EYE_A] - face[:, _FACE_EYE_B])[:, :2], axis=-1))
    rel = (face - origin[:, None]) / scale[:, None, None]
    rel[~present] = 0.0
    return np.concatenate([rel.reshape(t, FACE_RAW_SIZE), present[:, None]], axis=-1).astype(np.float32)


def normalize_sequence(raw: np.ndarray, feature_set: str = DEFAULT_FEATURE_SET) -> np.ndarray:
    """Converte uma sequência bruta (T, 274) na entrada do modelo (T, F)."""
    fs = get_feature_set(feature_set)
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != RAW_FRAME_SIZE:
        raise ValueError(f"Esperado (T, {RAW_FRAME_SIZE}), recebido {raw.shape}")

    aspect = _aspect(raw)
    hand_feats, wrist, hands_ok = _hand_features(raw, aspect)
    if fs.name == "hands":
        out = hand_feats
    else:
        pose_feats, hands_body = _pose_features(raw, aspect, wrist, hands_ok)
        out = np.concatenate([hand_feats, pose_feats, hands_body, _face_features(raw, aspect)], axis=-1)

    assert out.shape[1] == fs.size, (out.shape, fs.size)
    return out.astype(np.float32)


def normalize_batch(raw_batch: np.ndarray, feature_set: str = DEFAULT_FEATURE_SET) -> np.ndarray:
    """Aplica ``normalize_sequence`` em um lote (N, T, 274) -> (N, T, F)."""
    fs = get_feature_set(feature_set)
    raw_batch = np.asarray(raw_batch, dtype=np.float32)
    if raw_batch.ndim != 3:
        raise ValueError(f"Esperado (N, T, {RAW_FRAME_SIZE}), recebido {raw_batch.shape}")
    if len(raw_batch) == 0:
        return np.zeros((0, raw_batch.shape[1], fs.size), dtype=np.float32)
    return np.stack([normalize_sequence(seq, feature_set) for seq in raw_batch])

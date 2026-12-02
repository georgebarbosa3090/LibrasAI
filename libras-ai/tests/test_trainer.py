"""Teste de ponta a ponta: dados sintéticos -> treino -> Predictor -> servidor."""

import json

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from src.features import FEATURE_VERSION, RAW_FRAME_SIZE, SEQUENCE_LENGTH
from src.model.artifacts import metadata_path, model_path
from src.model.predictor import Predictor
from src.model.trainer import load_raw_dataset, train
from tests.helpers import make_hand


def write_dataset(root, samples_per_class=8):
    """Dois 'sinais' separáveis: mão direita subindo vs. mão esquerda parada."""
    rng = np.random.default_rng(0)
    for name in ("SOBE", "PARADA"):
        (root / name).mkdir(parents=True)
        for i in range(samples_per_class):
            seq = np.zeros((SEQUENCE_LENGTH, RAW_FRAME_SIZE), dtype=np.float32)
            for t in range(SEQUENCE_LENGTH):
                if name == "SOBE":
                    hand = make_hand(offset=(0.6, 0.8 - 0.015 * t), seed=int(rng.integers(1e6)))
                    seq[t, 63:] = hand.reshape(-1)
                else:
                    hand = make_hand(offset=(0.3, 0.5), seed=int(rng.integers(1e6)))
                    seq[t, :63] = hand.reshape(-1)
            np.save(root / name / f"{i}.npy", seq)


def test_load_skips_invalid_files(tmp_path, capsys):
    write_dataset(tmp_path, samples_per_class=3)
    np.save(tmp_path / "SOBE" / "antigo.npy", np.zeros((30, 42)))
    X, y, classes = load_raw_dataset(tmp_path)
    assert X.shape == (6, SEQUENCE_LENGTH, RAW_FRAME_SIZE)
    assert classes == ["PARADA", "SOBE"]
    assert "ignorado" in capsys.readouterr().out


def test_load_requires_two_classes(tmp_path):
    (tmp_path / "SO_UM").mkdir()
    np.save(tmp_path / "SO_UM" / "0.npy", np.zeros((SEQUENCE_LENGTH, RAW_FRAME_SIZE)))
    with pytest.raises(ValueError, match="pelo menos 2"):
        load_raw_dataset(tmp_path)


def test_train_then_predict(tmp_path):
    data, models = tmp_path / "raw", tmp_path / "models"
    write_dataset(data)

    meta = train(data, models, epochs=3, batch_size=8, make_plots=False, verbose=0)

    assert model_path(models).exists() and metadata_path(models).exists()
    saved = json.loads(metadata_path(models).read_text(encoding="utf-8"))
    assert saved["feature_version"] == FEATURE_VERSION
    assert saved["class_names"] == ["PARADA", "SOBE"] == meta["class_names"]

    predictor = Predictor(models_dir=models)
    sample = np.load(data / "SOBE" / "0.npy")
    probs = predictor.predict_proba(sample)
    assert probs.shape == (2,)
    assert probs.sum() == pytest.approx(1.0, abs=1e-4)

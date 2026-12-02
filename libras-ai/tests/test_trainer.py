"""Teste de ponta a ponta: dados sintéticos -> treino -> Predictor -> servidor."""

import json

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from src.datasets.manifest import append_rows
from src.features import FEATURE_SETS, RAW_FORMAT, RAW_FRAME_SIZE, SEQUENCE_LENGTH, build_raw_frame
from src.model.artifacts import metadata_path, model_path
from src.model.predictor import Predictor
from src.model.trainer import load_raw_dataset, train
from tests.helpers import make_face, make_hand, make_pose


def write_dataset(root, samples_per_class=8):
    """Dois 'sinais' separáveis: mão direita subindo vs. mão esquerda parada."""
    rng = np.random.default_rng(0)
    pose, face = make_pose(), make_face()
    rows = []
    for name in ("SOBE", "PARADA"):
        (root / name).mkdir(parents=True)
        for i in range(samples_per_class):
            frames = []
            for t in range(SEQUENCE_LENGTH):
                seed = int(rng.integers(1e6))
                if name == "SOBE":
                    hand = make_hand(offset=(0.6, 0.8 - 0.015 * t), seed=seed)
                    frames.append(build_raw_frame(right_hand=hand, pose=pose, face=face))
                else:
                    hand = make_hand(offset=(0.3, 0.5), seed=seed)
                    frames.append(build_raw_frame(left_hand=hand, pose=pose, face=face))
            np.save(root / name / f"{i}.npy", np.stack(frames))
            rows.append({"file": f"{name}/{i}.npy", "sign": name, "signer": f"{i % 2:02d}",
                         "source": "teste"})
    append_rows(root, rows)


def test_load_skips_invalid_files(tmp_path, capsys):
    write_dataset(tmp_path, samples_per_class=3)
    np.save(tmp_path / "SOBE" / "antigo.npy", np.zeros((30, 126)))      # formato da Fase 0
    X, y, classes = load_raw_dataset(tmp_path)
    assert X.shape == (6, SEQUENCE_LENGTH, RAW_FRAME_SIZE)
    assert classes == ["PARADA", "SOBE"]
    assert "ignorado" in capsys.readouterr().out


def test_load_requires_two_classes(tmp_path):
    (tmp_path / "SO_UM").mkdir()
    np.save(tmp_path / "SO_UM" / "0.npy", np.zeros((SEQUENCE_LENGTH, RAW_FRAME_SIZE)))
    with pytest.raises(ValueError, match="pelo menos 2"):
        load_raw_dataset(tmp_path)


@pytest.mark.parametrize("feature_set", ["holistic", "hands"])
def test_train_then_predict(tmp_path, feature_set):
    data, models = tmp_path / "raw", tmp_path / "models"
    write_dataset(data)

    meta = train(data, models, epochs=3, batch_size=8, feature_set=feature_set,
                 make_plots=False, verbose=0)

    assert model_path(models).exists() and metadata_path(models).exists()
    saved = json.loads(metadata_path(models).read_text(encoding="utf-8"))
    fs = FEATURE_SETS[feature_set]
    assert (saved["raw_format"], saved["feature_set"], saved["feature_version"], saved["feature_size"]) ==         (RAW_FORMAT, fs.name, fs.version, fs.size)
    assert saved["class_names"] == ["PARADA", "SOBE"] == meta["class_names"]
    assert saved["sources"] == {"teste": 16} and saved["num_signers"] == 2

    predictor = Predictor(models_dir=models)
    assert predictor.feature_set == feature_set
    sample = np.load(data / "SOBE" / "0.npy")
    probs = predictor.predict_proba(sample)
    assert probs.shape == (2,)
    assert probs.sum() == pytest.approx(1.0, abs=1e-4)

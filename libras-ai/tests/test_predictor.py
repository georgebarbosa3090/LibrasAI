import numpy as np
import pytest

from src.features import FEATURE_SIZE, RAW_FRAME_SIZE, SEQUENCE_LENGTH
from src.model.predictor import Predictor
from tests.helpers import CLASS_NAMES, FakeModel, make_metadata, make_raw_sequence, probs_for


def make_predictor(index=2, confidence=0.9, threshold=None):
    model = FakeModel(probs_for(index, confidence))
    return Predictor.from_model(model, make_metadata(), threshold=threshold), model


class TestSetup:
    def test_threshold_from_metadata(self):
        p, _ = make_predictor()
        assert p.threshold == pytest.approx(0.7)

    def test_threshold_override(self):
        p, _ = make_predictor(threshold=0.5)
        assert p.threshold == 0.5

    def test_rejects_other_feature_version(self):
        meta = make_metadata()
        meta["feature_version"] = "antigo"
        with pytest.raises(ValueError, match="Treine novamente"):
            Predictor.from_model(FakeModel(probs_for(0, 0.9)), meta)

    def test_rejects_other_raw_format(self):
        meta = make_metadata()
        meta["raw_format"] = "hands-raw"
        with pytest.raises(ValueError, match="dados brutos"):
            Predictor.from_model(FakeModel(probs_for(0, 0.9)), meta)

    def test_rejects_unknown_feature_set(self):
        meta = make_metadata()
        meta["feature_set"] = "pés"
        with pytest.raises(ValueError, match="desconhecido"):
            Predictor.from_model(FakeModel(probs_for(0, 0.9)), meta)

    def test_missing_model_files(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="trainer"):
            Predictor(models_dir=tmp_path)


class TestPredictProba:
    def test_model_receives_normalized_input(self):
        p, model = make_predictor()
        p.predict_proba(make_raw_sequence())
        assert model.calls[0].shape == (1, SEQUENCE_LENGTH, FEATURE_SIZE)

    def test_uses_feature_set_from_metadata(self):
        model = FakeModel(probs_for(0, 0.9))
        p = Predictor.from_model(model, make_metadata(feature_set="hands"))
        p.predict_proba(make_raw_sequence())
        assert p.feature_set == "hands"
        assert model.calls[0].shape == (1, SEQUENCE_LENGTH, 134)

    def test_rejects_wrong_shape(self):
        p, _ = make_predictor()
        with pytest.raises(ValueError):
            p.predict_proba(np.zeros((SEQUENCE_LENGTH, 42)))

    def test_classify_above_threshold(self):
        p, _ = make_predictor(index=2, confidence=0.9)
        sign, conf = p.classify(p.predict_proba(make_raw_sequence()))
        assert sign == CLASS_NAMES[2]
        assert conf == pytest.approx(0.9)

    def test_classify_below_threshold(self):
        p, _ = make_predictor(index=2, confidence=0.5)
        assert p.classify(p.predict_proba(make_raw_sequence())) is None

    def test_top_k_sorted(self):
        p, _ = make_predictor(index=1, confidence=0.6)
        top = p.top_k(p.predict_proba(make_raw_sequence()), 3)
        assert len(top) == 3
        assert top[0][0] == CLASS_NAMES[1]
        assert [c for _, c in top] == sorted([c for _, c in top], reverse=True)


class TestBuffer:
    def test_fills_and_predicts(self):
        p, _ = make_predictor()
        assert p.predict() is None and p.get_top_predictions() == []
        for frame in make_raw_sequence():
            p.add_frame(frame)
        assert p.is_ready() and p.buffer_progress == 1.0
        assert p.predict()[0] == CLASS_NAMES[2]

    def test_buffer_is_circular(self):
        p, _ = make_predictor()
        for _ in range(SEQUENCE_LENGTH + 10):
            p.add_frame(np.zeros(RAW_FRAME_SIZE))
        assert len(p.buffer) == SEQUENCE_LENGTH

    def test_rejects_frame_in_old_format(self):
        p, _ = make_predictor()
        with pytest.raises(ValueError):
            p.add_frame(np.zeros(126))

    def test_reset(self):
        p, _ = make_predictor()
        p.add_frame(np.zeros(RAW_FRAME_SIZE))
        p.reset_buffer()
        assert p.buffer_progress == 0.0

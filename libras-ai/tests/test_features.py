import numpy as np
import pytest

from src.features import (
    FEATURE_SIZE, HAND_FEATURE_SIZE, RAW_FRAME_SIZE, SEQUENCE_LENGTH,
    hands_to_raw_frame, normalize_batch, normalize_sequence, validate_raw_sequence,
)
from tests.helpers import make_hand, make_raw_sequence


class TestHandsToRawFrame:
    def test_empty(self):
        frame = hands_to_raw_frame([])
        assert frame.shape == (RAW_FRAME_SIZE,)
        assert not frame.any()

    def test_slots_follow_handedness_not_order(self):
        left, right = make_hand(seed=1), make_hand(seed=2)
        frame = hands_to_raw_frame([("Right", right), ("Left", left)])
        np.testing.assert_allclose(frame[:63], left.reshape(-1))
        np.testing.assert_allclose(frame[63:], right.reshape(-1))

    def test_duplicate_label_goes_to_free_slot(self):
        a, b = make_hand(seed=1), make_hand(seed=2)
        frame = hands_to_raw_frame([("Right", a), ("Right", b)])
        np.testing.assert_allclose(frame[63:], a.reshape(-1))
        np.testing.assert_allclose(frame[:63], b.reshape(-1))

    def test_unknown_label(self):
        a = make_hand(seed=1)
        frame = hands_to_raw_frame([(None, a)])
        np.testing.assert_allclose(frame[:63], a.reshape(-1))

    def test_wrong_point_count(self):
        with pytest.raises(ValueError):
            hands_to_raw_frame([("Left", np.zeros((20, 3)))])


class TestNormalize:
    def test_shape_and_dtype(self):
        out = normalize_sequence(make_raw_sequence())
        assert out.shape == (SEQUENCE_LENGTH, FEATURE_SIZE)
        assert out.dtype == np.float32

    def test_absent_hand_is_zero(self):
        out = normalize_sequence(make_raw_sequence())
        assert not out[:, :HAND_FEATURE_SIZE].any()      # mão esquerda ausente
        assert np.all(out[:, -1] == 1.0)                  # presença da direita

    def test_shape_invariant_to_translation_and_scale(self):
        hand = make_hand(offset=(0.3, 0.4), size=0.1, seed=5)
        moved = (hand - hand[0]) * 2.0 + np.array([0.7, 0.6, 0.0], dtype=np.float32)
        a = normalize_sequence(hands_to_raw_frame([("Right", hand)])[None])
        b = normalize_sequence(hands_to_raw_frame([("Right", moved)])[None])
        shape_cols = slice(HAND_FEATURE_SIZE, HAND_FEATURE_SIZE + 63)
        np.testing.assert_allclose(a[:, shape_cols], b[:, shape_cols], atol=1e-5)
        # ...mas a posição do pulso muda
        assert not np.allclose(a[:, HAND_FEATURE_SIZE + 63:HAND_FEATURE_SIZE + 66],
                               b[:, HAND_FEATURE_SIZE + 63:HAND_FEATURE_SIZE + 66])

    def test_all_zero_sequence(self):
        out = normalize_sequence(np.zeros((SEQUENCE_LENGTH, RAW_FRAME_SIZE)))
        assert not out.any()

    def test_wrong_width(self):
        with pytest.raises(ValueError):
            normalize_sequence(np.zeros((30, 42)))

    def test_batch(self):
        batch = np.stack([make_raw_sequence(i) for i in range(3)])
        assert normalize_batch(batch).shape == (3, SEQUENCE_LENGTH, FEATURE_SIZE)


class TestValidate:
    def test_accepts_lists(self):
        seq = make_raw_sequence().tolist()
        assert validate_raw_sequence(seq).shape == (SEQUENCE_LENGTH, RAW_FRAME_SIZE)

    @pytest.mark.parametrize("bad", [
        np.zeros((29, RAW_FRAME_SIZE)),
        np.zeros((30, 42)),
        [[1, 2], [3]],
        None,
    ])
    def test_rejects_bad_shapes(self, bad):
        with pytest.raises((ValueError, TypeError)):
            validate_raw_sequence(bad)

    def test_rejects_nan(self):
        seq = make_raw_sequence()
        seq[0, 0] = np.nan
        with pytest.raises(ValueError):
            validate_raw_sequence(seq)

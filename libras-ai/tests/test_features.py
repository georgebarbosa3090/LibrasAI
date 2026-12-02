import numpy as np
import pytest

from src.features import (
    ASPECT, FACE, FACE_INDICES, FEATURE_SETS, HAND_FEATURE_SIZE, HANDS_FEATURE_SIZE,
    LEFT_HAND, POSE, POSE_FEATURE_SIZE, POSE_INDICES, RAW_FRAME_SIZE, RIGHT_HAND,
    SEQUENCE_LENGTH, build_raw_frame, get_feature_set, hands_present, normalize_batch,
    normalize_sequence, raw_layout, resample_sequence, trim_to_hands, validate_raw_sequence,
)
from tests.helpers import make_face, make_hand, make_pose, make_raw_sequence

POSE_START = HANDS_FEATURE_SIZE
BODY_START = POSE_START + POSE_FEATURE_SIZE
FACE_START = BODY_START + 6


class TestLayout:
    def test_sizes(self):
        assert RAW_FRAME_SIZE == 274
        assert FEATURE_SETS["hands"].size == 134
        assert FEATURE_SETS["holistic"].size == 289
        assert len(set(FACE_INDICES)) == len(FACE_INDICES) == 40

    def test_raw_layout_matches_slices(self):
        layout = raw_layout()
        size = 2 * 63 + 3 * len(layout["pose_indices"]) + 3 * len(layout["face_indices"]) + 1
        assert size == layout["raw_frame_size"] == RAW_FRAME_SIZE

    def test_unknown_feature_set(self):
        with pytest.raises(ValueError, match="desconhecido"):
            get_feature_set("pés")


class TestBuildRawFrame:
    def test_empty_frame_keeps_aspect(self):
        frame = build_raw_frame(aspect=16 / 9)
        assert frame.shape == (RAW_FRAME_SIZE,) and frame.dtype == np.float32
        assert not frame[:ASPECT].any()
        assert frame[ASPECT] == pytest.approx(16 / 9)

    def test_invalid_aspect_defaults_to_one(self):
        assert build_raw_frame(aspect=0)[ASPECT] == 1.0

    def test_parts_in_place(self):
        left, right = make_hand(seed=1), make_hand(seed=2)
        pose, face = make_pose(), make_face()
        frame = build_raw_frame(left, right, pose, None, face)
        np.testing.assert_allclose(frame[LEFT_HAND], left.reshape(-1))
        np.testing.assert_allclose(frame[RIGHT_HAND], right.reshape(-1))
        np.testing.assert_allclose(frame[POSE], pose[list(POSE_INDICES)].reshape(-1))
        np.testing.assert_allclose(frame[FACE], face[list(FACE_INDICES)].reshape(-1))

    def test_low_visibility_pose_points_are_zeroed(self):
        visibility = np.ones(33)
        visibility[13] = 0.1                                    # cotovelo fora do quadro
        frame = build_raw_frame(pose=make_pose(), pose_visibility=visibility)
        pose = frame[POSE].reshape(-1, 3)
        assert not pose[POSE_INDICES.index(13)].any()
        assert pose[POSE_INDICES.index(11)].any()

    def test_accepts_refined_face_mesh(self):
        face = np.vstack([make_face(), np.zeros((10, 3))])     # 478 pontos
        assert build_raw_frame(face=face)[FACE].any()

    def test_rejects_wrong_hand_shape(self):
        with pytest.raises(ValueError):
            build_raw_frame(left_hand=np.zeros((20, 3)))


class TestNormalize:
    def test_shapes(self):
        raw = make_raw_sequence()
        assert normalize_sequence(raw).shape == (SEQUENCE_LENGTH, 289)
        assert normalize_sequence(raw, "hands").shape == (SEQUENCE_LENGTH, 134)

    def test_hands_set_is_prefix_of_holistic(self):
        raw = make_raw_sequence()
        np.testing.assert_allclose(normalize_sequence(raw)[:, :HANDS_FEATURE_SIZE],
                                   normalize_sequence(raw, "hands"))

    def test_missing_parts_are_zero(self):
        out = normalize_sequence(make_raw_sequence())
        assert not out[:, :HAND_FEATURE_SIZE].any()            # mão esquerda ausente
        assert np.all(out[:, HAND_FEATURE_SIZE * 2 - 1] == 1)  # mão direita presente
        assert not out[:, BODY_START:BODY_START + 3].any()     # pulso esquerdo no corpo

    def test_all_zero_input(self):
        raw = np.zeros((SEQUENCE_LENGTH, RAW_FRAME_SIZE))
        assert not normalize_sequence(raw).any()

    def test_hand_shape_invariant_to_position_and_scale(self):
        hand = make_hand(seed=3)
        moved = (hand - hand[0]) * 2.0 + hand[0] + np.array([0.2, -0.1, 0.0])
        a = normalize_sequence(build_raw_frame(right_hand=hand)[None])
        b = normalize_sequence(build_raw_frame(right_hand=moved)[None])
        shape = slice(HAND_FEATURE_SIZE, HAND_FEATURE_SIZE + 63)
        np.testing.assert_allclose(a[:, shape], b[:, shape], atol=1e-5)

    def test_aspect_ratio_is_compensated(self):
        """A mesma mão física vista numa imagem 16:9 e numa 4:3 dá a mesma forma."""
        hand = make_hand(seed=4)
        # x normalizado pela largura: numa imagem mais larga, x encolhe
        squeezed = hand.copy()
        squeezed[:, 0] = 0.5 + (hand[:, 0] - 0.5) * (4 / 3) / (16 / 9)
        squeezed[:, 2] = hand[:, 2] * (4 / 3) / (16 / 9)
        a = normalize_sequence(build_raw_frame(right_hand=hand, aspect=4 / 3)[None], "hands")
        b = normalize_sequence(build_raw_frame(right_hand=squeezed, aspect=16 / 9)[None], "hands")
        shape = slice(HAND_FEATURE_SIZE, HAND_FEATURE_SIZE + 63)
        np.testing.assert_allclose(a[:, shape], b[:, shape], atol=1e-5)

    def test_body_features_invariant_to_signer_position_and_size(self):
        hand, pose, face = make_hand(offset=(0.6, 0.5)), make_pose(), make_face()

        def shifted(pts, center):
            return (pts - center) * 0.7 + center + np.array([0.1, 0.05, 0.0])

        c = np.array([0.5, 0.5, 0.0])
        a = normalize_sequence(build_raw_frame(right_hand=hand, pose=pose, face=face)[None])
        b = normalize_sequence(build_raw_frame(
            right_hand=shifted(hand, c), pose=shifted(pose, c), face=shifted(face, c))[None])
        body = slice(POSE_START, BODY_START + 6)
        np.testing.assert_allclose(a[:, body], b[:, body], atol=1e-5)
        np.testing.assert_allclose(a[:, FACE_START:], b[:, FACE_START:], atol=1e-5)

    def test_batch(self):
        batch = np.stack([make_raw_sequence(seed=i) for i in range(3)])
        assert normalize_batch(batch).shape == (3, SEQUENCE_LENGTH, 289)
        assert normalize_batch(batch[:0], "hands").shape == (0, SEQUENCE_LENGTH, 134)


class TestValidate:
    def test_ok(self):
        assert validate_raw_sequence(make_raw_sequence().tolist()).shape == (SEQUENCE_LENGTH, RAW_FRAME_SIZE)

    @pytest.mark.parametrize("bad", [
        np.zeros((29, RAW_FRAME_SIZE)),
        np.zeros((SEQUENCE_LENGTH, 126)),
        np.full((SEQUENCE_LENGTH, RAW_FRAME_SIZE), np.nan),
    ])
    def test_rejects(self, bad):
        with pytest.raises(ValueError):
            validate_raw_sequence(bad)


class TestSequenceUtils:
    def make_video(self, before=10, active=20, after=15):
        hand = build_raw_frame(right_hand=make_hand())
        empty = build_raw_frame(pose=make_pose())
        return np.stack([empty] * before + [hand] * active + [empty] * after)

    def test_trim_keeps_padding(self):
        raw = self.make_video()
        trimmed = trim_to_hands(raw, pad=2)
        assert len(trimmed) == 24
        assert hands_present(trimmed).sum() == 20

    def test_trim_without_hands(self):
        assert len(trim_to_hands(np.zeros((10, RAW_FRAME_SIZE)))) == 0

    @pytest.mark.parametrize("n", [7, 30, 95])
    def test_resample_length_and_endpoints(self, n):
        raw = np.arange(n, dtype=np.float32)[:, None] * np.ones((1, RAW_FRAME_SIZE))
        out = resample_sequence(raw, SEQUENCE_LENGTH)
        assert out.shape == (SEQUENCE_LENGTH, RAW_FRAME_SIZE)
        assert out[0, 0] == 0 and out[-1, 0] == n - 1
        assert np.all(np.diff(out[:, 0]) >= 0)

    def test_resample_empty(self):
        with pytest.raises(ValueError):
            resample_sequence(np.zeros((0, RAW_FRAME_SIZE)))

"""Testes do importador de bases em vídeo e do manifesto."""

import csv

import numpy as np
import pytest

from src.datasets import importer
from src.datasets.importer import compile_patterns, import_videos, parse_path, video_to_sequence
from src.datasets.manifest import (
    append_rows, manifest_path, normalize_sign_name, normalize_signer, read_manifest,
)
from src.features import RAW_FRAME_SIZE, SEQUENCE_LENGTH, build_raw_frame
from tests.helpers import make_hand, make_pose


class TestNames:
    @pytest.mark.parametrize("raw, expected", [
        ("Bom dia", "BOM_DIA"), ("Maçã", "MACA"), ("não", "NAO"), ("  oi-tudo bem ", "OI_TUDO_BEM"),
    ])
    def test_sign(self, raw, expected):
        assert normalize_sign_name(raw) == expected

    @pytest.mark.parametrize("raw, expected", [("1", "01"), ("07", "07"), ("Articulador 1", "articulador-1")])
    def test_signer(self, raw, expected):
        assert normalize_signer(raw) == expected


class TestPresets:
    @pytest.mark.parametrize("path, expected", [
        ("Sinalizador01/01AcontecerSinalizador01-1.mp4", ("ACONTECER", "01")),
        ("20VontadeSinalizador12-5.mp4", ("VONTADE", "12")),
        ("x/6-01Acontecer_2RGB.mp4", ("ACONTECER", "06")),
        ("2-07Banco_5RGB.mp4", ("BANCO", "02")),
        ("leiame.mp4", None),
    ])
    def test_minds(self, path, expected):
        assert parse_path(path, compile_patterns("minds", None)) == expected

    @pytest.mark.parametrize("path, expected", [
        ("OI/1.mp4", ("OI", "desconhecido")),
        ("Sinalizador 3/Bom dia/v.mp4", ("BOM_DIA", "sinalizador-3")),
        ("solto.mp4", None),
    ])
    def test_pastas(self, path, expected):
        assert parse_path(path, compile_patterns("pastas", None)) == expected

    @pytest.mark.parametrize("path, expected", [
        ("Articulador 1/Abacaxi.mp4", ("ABACAXI", "articulador-1")),
        ("Água_2.mp4", ("AGUA", "desconhecido")),
    ])
    def test_arquivo(self, path, expected):
        assert parse_path(path, compile_patterns("arquivo", None)) == expected

    def test_custom_pattern(self):
        pats = compile_patterns(None, r"s(?P<signer>\d+)_(?P<sign>[a-z]+)\.mp4$")
        assert parse_path("videos/s3_casa.mp4", pats) == ("CASA", "03")

    def test_custom_pattern_needs_sign_group(self):
        with pytest.raises(ValueError, match="sign"):
            compile_patterns(None, r"(?P<signer>\d+)\.mp4")


class TestVideoToSequence:
    def test_trims_and_resamples(self):
        hand = build_raw_frame(right_hand=make_hand(), pose=make_pose())
        empty = build_raw_frame(pose=make_pose())
        raw = np.stack([empty] * 12 + [hand] * 40 + [empty] * 12)
        seq, n_frames, reason = video_to_sequence("v.mp4", extractor=lambda p: raw)
        assert seq.shape == (SEQUENCE_LENGTH, RAW_FRAME_SIZE)
        assert n_frames == 64 and reason == ""

    def test_rejects_video_without_hands(self):
        raw = np.stack([build_raw_frame(pose=make_pose())] * 50)
        seq, _, reason = video_to_sequence("v.mp4", extractor=lambda p: raw)
        assert seq is None and "mãos" in reason


def fake_processor(job):
    path, out_path = job
    if "ruim" in path.name:
        return False, 10, "apenas 0 frame(s) com mãos"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, np.zeros((SEQUENCE_LENGTH, RAW_FRAME_SIZE), dtype=np.float32))
    return True, 42, ""


@pytest.fixture
def video_tree(tmp_path):
    root = tmp_path / "videos"
    for rel in ("Sinalizador 1/Oi/a.mp4", "Sinalizador 1/Casa/a.mp4",
                "Sinalizador 2/Oi/a.mp4", "Sinalizador 2/Oi/ruim.mp4", "notas.txt"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    return root


class TestImport:
    def test_ignores_macos_metadata(self, tmp_path):
        root = tmp_path / "MINDS"
        for rel in ("Sinalizador07/Canon/12EspelhoSinalizador07-5.mp4",
                    "__MACOSX/Sinalizador07/Canon/._12EspelhoSinalizador07-5.mp4",
                    "Sinalizador07/Canon/._12EspelhoSinalizador07-4.mp4"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(b"")
        summary = import_videos(root, tmp_path / "raw", preset="minds", dry_run=True,
                                log=lambda *_: None)
        assert (summary["found"], summary["unmatched"]) == (1, 0)
        assert summary["signs"] == {"ESPELHO": 1} and summary["signers"] == ["07"]

    def test_dry_run_writes_nothing(self, video_tree, tmp_path):
        out = tmp_path / "raw"
        summary = import_videos(video_tree, out, preset="pastas", dry_run=True,
                                processor=fake_processor, log=lambda *_: None)
        assert summary["found"] == 4
        assert summary["signs"] == {"OI": 3, "CASA": 1}
        assert summary["signers"] == ["sinalizador-1", "sinalizador-2"]
        assert not out.exists()

    def test_import_writes_files_and_manifest(self, video_tree, tmp_path):
        out = tmp_path / "raw"
        summary = import_videos(video_tree, out, preset="pastas", source="Teste",
                                processor=fake_processor, log=lambda *_: None)
        assert (summary["imported"], summary["rejected"]) == (3, 1)
        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.npy"))
        assert files == [
            "CASA/teste_sinalizador-1_Sinalizador-1-Casa-a.npy",
            "OI/teste_sinalizador-1_Sinalizador-1-Oi-a.npy",
            "OI/teste_sinalizador-2_Sinalizador-2-Oi-a.npy",
        ]
        rows = read_manifest(out)
        assert set(rows) == set(files)
        row = rows["OI/teste_sinalizador-2_Sinalizador-2-Oi-a.npy"]
        assert (row["sign"], row["signer"], row["source"], row["origin"], row["frames"]) == \
            ("OI", "sinalizador-2", "teste", "Sinalizador 2/Oi/a.mp4", "42")

    def test_second_run_skips_existing(self, video_tree, tmp_path):
        out = tmp_path / "raw"
        kwargs = dict(preset="pastas", processor=fake_processor, log=lambda *_: None)
        import_videos(video_tree, out, **kwargs)
        summary = import_videos(video_tree, out, **kwargs)
        assert (summary["imported"], summary["skipped_existing"]) == (0, 3)
        with open(manifest_path(out), encoding="utf-8") as f:
            assert len(list(csv.DictReader(f))) == 3

    def test_signs_filter_and_limit(self, video_tree, tmp_path):
        kwargs = dict(preset="pastas", processor=fake_processor, log=lambda *_: None, dry_run=True)
        assert import_videos(video_tree, tmp_path, signs=["casa"], **kwargs)["found"] == 1
        assert import_videos(video_tree, tmp_path, limit=2, **kwargs)["found"] == 2

    def test_missing_root(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            import_videos(tmp_path / "nada", tmp_path, log=lambda *_: None)

    def test_cli_dry_run(self, video_tree, capsys):
        assert importer.main([str(video_tree), "--preset", "pastas", "--dry-run"]) == 0
        assert "OI / sinalizador-2" in capsys.readouterr().out


def test_append_rows_creates_header(tmp_path):
    append_rows(tmp_path, [{"file": "A/x.npy", "sign": "A", "signer": "01", "source": "webcam"}])
    append_rows(tmp_path, [{"file": "A/y.npy", "sign": "A", "signer": "01", "source": "webcam"}])
    assert list(read_manifest(tmp_path)) == ["A/x.npy", "A/y.npy"]


def test_real_video_without_people_is_rejected(tmp_path):
    """Integração: vídeo real (preto) passa pelo Holistic e é descartado."""
    pytest.importorskip("mediapipe")
    import cv2
    path = tmp_path / "preto.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 240))
    for _ in range(10):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    from src.datasets.video import extract_video_landmarks
    raw = extract_video_landmarks(path)
    assert raw.shape == (10, RAW_FRAME_SIZE)
    assert np.allclose(raw[:, -1], 320 / 240)
    seq, n_frames, reason = video_to_sequence(path)
    assert seq is None and n_frames == 10

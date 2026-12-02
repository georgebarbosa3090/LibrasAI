"""Testes do download/importação do MINDS-Libras (sem rede)."""

import hashlib
import io
import zipfile

import pytest

from src.datasets import minds


class FakeResponse(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status


def fake_server(payload, calls):
    def _request(url, headers=None):
        calls.append(headers or {})
        rng = (headers or {}).get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResponse(payload[start:], status=206)
        return FakeResponse(payload)
    return _request


def file_entry(payload, key="Sinalizador01.zip", md5=True):
    return {"key": key, "size": len(payload), "url": "http://x/" + key,
            "md5": hashlib.md5(payload).hexdigest() if md5 else None}


def test_download_resumes_partial_file(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 100
    calls = []
    monkeypatch.setattr(minds, "_request", fake_server(payload, calls))
    (tmp_path / "Sinalizador01.zip.part").write_bytes(payload[:1000])

    path = minds.download(file_entry(payload), tmp_path, log=lambda *_: None)
    assert path.read_bytes() == payload
    assert calls == [{"Range": "bytes=1000-"}]
    assert not (tmp_path / "Sinalizador01.zip.part").exists()


def test_download_skips_complete_file(tmp_path, monkeypatch):
    payload = b"abc" * 10
    (tmp_path / "Sinalizador01.zip").write_bytes(payload)
    monkeypatch.setattr(minds, "_request", lambda *a, **k: pytest.fail("não deveria baixar"))
    assert minds.download(file_entry(payload), tmp_path).read_bytes() == payload


def test_download_rejects_bad_checksum(tmp_path, monkeypatch):
    payload = b"conteudo" * 50
    monkeypatch.setattr(minds, "_request", fake_server(payload, []))
    monkeypatch.setattr(minds.time, "sleep", lambda s: None)
    entry = file_entry(payload)
    entry["md5"] = "0" * 32
    with pytest.raises(IOError):
        minds.download(entry, tmp_path, log=lambda *_: None, retries=1)


def make_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Sinalizador07/Canon/12EspelhoSinalizador07-5.mp4", b"v")
        zf.writestr("Sinalizador07/Canon/07BancoSinalizador07-1.mp4", b"v")
        zf.writestr("__MACOSX/Sinalizador07/Canon/._12EspelhoSinalizador07-5.mp4", b"m")
        zf.writestr("Sinalizador07/leiame.txt", b"t")


def test_extract_only_videos(tmp_path):
    make_zip(tmp_path / "s.zip")
    assert minds.extract_videos(tmp_path / "s.zip", tmp_path / "out") == 2
    assert not (tmp_path / "out" / "__MACOSX").exists()
    assert not (tmp_path / "out" / "Sinalizador07" / "leiame.txt").exists()


def test_process_zip_cleans_up_and_marks_done(tmp_path):
    zip_path = tmp_path / "Sinalizador07.zip"
    make_zip(zip_path)
    seen = {}

    def fake_importer(root, out, **kwargs):
        seen["files"] = sorted(p.name for p in root.rglob("*.mp4"))
        seen["kwargs"] = kwargs
        return {"imported": 2, "rejected": 0}

    minds.process_zip(zip_path, tmp_path, tmp_path / "raw", workers=2,
                      log=lambda *_: None, importer=fake_importer)
    assert seen["files"] == ["07BancoSinalizador07-1.mp4", "12EspelhoSinalizador07-5.mp4"]
    assert seen["kwargs"]["preset"] == "minds" and seen["kwargs"]["source"] == "minds"
    assert not zip_path.exists()
    assert not any(p.name.startswith("_extraindo_") for p in tmp_path.iterdir())
    assert minds.read_done(tmp_path) == {"Sinalizador07.zip"}

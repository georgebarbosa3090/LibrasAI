"""
minds.py
Baixa e importa o MINDS-Libras (UFMG, Zenodo 2667329, CC BY 4.0) sem
precisar guardar os 65 GB de vídeos.

Para cada sinalizador (um zip por pessoa, de 2,5 a 8,4 GB):
  1. baixa o zip (retoma downloads interrompidos e confere o MD5);
  2. extrai só os vídeos (ignora __MACOSX) e apaga o zip;
  3. importa com ``src.datasets.importer`` (preset minds);
  4. apaga os vídeos extraídos e registra o zip em ``concluidos.txt``.

Downloads correm em paralelo (o Zenodo limita a velocidade por conexão) e só
começam se houver espaço livre suficiente. Pode ser interrompido e rodado de
novo: continua de onde parou.

Uso:
    python -m src.datasets.minds --dest C:/bases/MINDS
    python -m src.datasets.minds --dest C:/bases/MINDS --signers 1,2,3 --downloads 3 --workers 6

Cite a base em trabalhos que a usarem:
    Rezende, T. M.; Almeida, S. G. M.; Guimarães, F. G. (2021). Development and
    validation of a Brazilian sign language database for human gesture
    recognition. Neural Computing and Applications.
"""

import argparse
import hashlib
import json
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Optional

from src.datasets.video import VIDEO_EXTENSIONS
from src.model.artifacts import DATA_RAW_DIR

RECORD_URL = "https://zenodo.org/api/records/2667329"
USER_AGENT = "LibrasAI-dataset-importer"
DONE_FILENAME = "concluidos.txt"
CHUNK = 1 << 20
RESERVE_BYTES = 5 * 1024 ** 3          # folga mínima de disco


def _request(url: str, headers: Optional[dict] = None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=60)


def list_files(url: str = RECORD_URL) -> List[dict]:
    """Arquivos do registro no Zenodo, do menor para o maior."""
    with _request(url) as resp:
        record = json.load(resp)
    files = []
    for f in record["files"]:
        algo, _, digest = f.get("checksum", "").partition(":")
        files.append({
            "key": f["key"],
            "size": int(f["size"]),
            "md5": digest if algo == "md5" else None,
            "url": f["links"]["self"],
        })
    return sorted(files, key=lambda f: f["size"])


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def download(file: dict, dest: Path, log: Callable[[str], None] = print,
             retries: int = 20) -> Path:
    """Baixa ``file`` para ``dest`` retomando ``.part`` existente. Confere tamanho e MD5."""
    final = dest / file["key"]
    part = dest / (file["key"] + ".part")
    if final.exists() and final.stat().st_size == file["size"]:
        return final

    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have < file["size"]:
            try:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with _request(file["url"], headers) as resp, open(part, "ab" if have else "wb") as out:
                    if have and resp.status != 206:      # servidor ignorou o Range
                        out.truncate(0)
                    last_log = time.time()
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
                        if time.time() - last_log > 300:
                            done = out.tell()
                            log(f"   {file['key']}: {done / 1024 ** 3:.1f} de "
                                f"{file['size'] / 1024 ** 3:.1f} GB")
                            last_log = time.time()
            except OSError as exc:
                attempt += 1
                if attempt > retries:
                    raise
                log(f"   {file['key']}: falha no download ({exc}); nova tentativa em 30 s")
                time.sleep(30)
                continue

        size = part.stat().st_size
        if size == file["size"] and (file["md5"] is None or md5sum(part) == file["md5"]):
            part.replace(final)
            return final

        attempt += 1
        log(f"   {file['key']}: arquivo incompleto ou corrompido ({size} bytes); baixando de novo")
        part.unlink()
        if attempt > retries:
            raise IOError(f"Não foi possível baixar {file['key']} corretamente.")


def extract_videos(zip_path: Path, out_dir: Path) -> int:
    """Extrai só os vídeos, ignorando metadados do macOS. Devolve quantos extraiu."""
    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = Path(info.filename)
            if info.is_dir() or name.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            if any(p == "__MACOSX" or p.startswith("._") for p in name.parts):
                continue
            zf.extract(info, out_dir)        # extract() descarta caminhos absolutos e ".."
            count += 1
    return count


def read_done(dest: Path) -> set:
    path = dest / DONE_FILENAME
    return set(path.read_text(encoding="utf-8").split()) if path.exists() else set()


def mark_done(dest: Path, key: str):
    with open(dest / DONE_FILENAME, "a", encoding="utf-8") as fh:
        fh.write(key + "\n")


def process_zip(zip_path: Path, dest: Path, data_dir: Path, workers: int,
                log: Callable[[str], None] = print, importer: Optional[Callable] = None) -> dict:
    """Extrai, importa e apaga um zip já baixado."""
    if importer is None:
        from src.datasets.importer import import_videos as importer
    work = dest / ("_extraindo_" + zip_path.stem)
    if work.exists():
        shutil.rmtree(work)
    n = extract_videos(zip_path, work)
    zip_path.unlink()
    log(f"[INFO] {zip_path.name}: {n} vídeos extraídos; importando…")
    summary = importer(work, data_dir, preset="minds", source="minds", workers=workers, log=log)
    shutil.rmtree(work)
    mark_done(dest, zip_path.name)
    return summary


def run(dest: Path, data_dir: Path = DATA_RAW_DIR, signers: Optional[List[int]] = None,
        downloads: int = 3, workers: int = 6, log: Callable[[str], None] = print) -> dict:
    dest, data_dir = Path(dest), Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)

    files = list_files()
    if signers:
        wanted = {f"Sinalizador{s:02d}.zip" for s in signers}
        files = [f for f in files if f["key"] in wanted]
    done = read_done(dest)
    pending = [f for f in files if f["key"] not in done]
    log(f"[INFO] {len(files)} zip(s) selecionado(s), {len(files) - len(pending)} já concluído(s), "
        f"{sum(f['size'] for f in pending) / 1024 ** 3:.1f} GB a baixar.")
    if not pending:
        return {"processed": 0, "imported": 0}

    largest = max(f["size"] for f in pending)
    lock = threading.Lock()
    active = {}                               # key -> bytes ainda por baixar

    def downloaded_bytes(key):
        p = dest / (key + ".part")
        return p.stat().st_size if p.exists() else 0

    def wait_for_space(f):
        while True:
            with lock:
                remaining = sum(size - downloaded_bytes(k) for k, size in active.items())
                free = shutil.disk_usage(dest).free
                # espaço para este zip + o que falta dos outros + extração do maior zip
                if free - remaining - largest - RESERVE_BYTES >= f["size"] - downloaded_bytes(f["key"]):
                    active[f["key"]] = f["size"]
                    return
            time.sleep(30)

    def fetch(f):
        wait_for_space(f)
        try:
            log(f"[INFO] Baixando {f['key']} ({f['size'] / 1024 ** 3:.1f} GB)…")
            return download(f, dest, log)
        finally:
            with lock:
                active.pop(f["key"], None)

    totals = {"processed": 0, "imported": 0, "rejected": 0}
    with ThreadPoolExecutor(max_workers=max(1, downloads)) as pool:
        futures = {pool.submit(fetch, f): f for f in pending}
        for fut in as_completed(futures):
            f = futures[fut]
            try:
                zip_path = fut.result()
            except Exception as exc:
                log(f"[ERRO] {f['key']}: {exc}. Rode de novo para retomar.")
                continue
            summary = process_zip(zip_path, dest, data_dir, workers, log)
            totals["processed"] += 1
            totals["imported"] += summary.get("imported", 0)
            totals["rejected"] += summary.get("rejected", 0)
            log(f"[OK] {f['key']} concluído ({totals['processed']}/{len(pending)}).")

    log(f"[FIM] {totals['processed']} sinalizador(es), {totals['imported']} amostras importadas, "
        f"{totals['rejected']} vídeos descartados.")
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description="Baixa e importa o MINDS-Libras (Zenodo).")
    parser.add_argument("--dest", type=Path, required=True,
                        help="pasta temporária para os zips (fora do repositório)")
    parser.add_argument("--out", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--signers", help="números dos sinalizadores, ex.: 1,2,3 (padrão: todos)")
    parser.add_argument("--downloads", type=int, default=3, help="downloads simultâneos")
    parser.add_argument("--workers", type=int, default=6, help="processos de extração de pontos")
    args = parser.parse_args(argv)

    signers = [int(s) for s in args.signers.split(",")] if args.signers else None
    run(args.dest, args.out, signers, args.downloads, args.workers,
        log=lambda msg: print(msg, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

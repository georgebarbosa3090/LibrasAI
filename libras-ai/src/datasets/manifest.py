"""
manifest.py
Registro das amostras em ``data/raw/manifest.csv``: de onde veio cada
sequência e quem sinalizou. O sinalizador é necessário para a avaliação
com sinalizadores separados entre treino e validação (Fase 2).

Colunas: file, sign, signer, source, origin, frames
    file     caminho do .npy relativo a data/raw (com "/")
    sign     classe (nome da pasta)
    signer   identificador do sinalizador (ex.: "01", "local")
    source   origem (ex.: "webcam", "minds", "vlibrasil")
    origin   arquivo original (vídeo) relativo à pasta importada, se houver
    frames   número de frames do original antes da reamostragem
"""

import csv
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List

MANIFEST_FILENAME = "manifest.csv"
COLUMNS = ("file", "sign", "signer", "source", "origin", "frames")


def manifest_path(data_dir: Path) -> Path:
    return Path(data_dir) / MANIFEST_FILENAME


def normalize_sign_name(name: str) -> str:
    """'Bom dia' -> 'BOM_DIA', 'Maçã' -> 'MACA'. Unifica classes entre bases."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text.upper()


def normalize_signer(signer: str) -> str:
    """'1' e '01' viram '01'; outros textos ficam só com caracteres seguros."""
    signer = str(signer).strip()
    if signer.isdigit():
        return f"{int(signer):02d}"
    return re.sub(r"[^A-Za-z0-9-]+", "-", signer).strip("-").lower() or "desconhecido"


def read_manifest(data_dir: Path) -> Dict[str, dict]:
    """Linhas do manifesto indexadas por ``file`` (a última ocorrência vale)."""
    path = manifest_path(data_dir)
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def append_rows(data_dir: Path, rows: Iterable[dict]) -> int:
    rows: List[dict] = list(rows)
    if not rows:
        return 0
    path = manifest_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in COLUMNS})
    return len(rows)

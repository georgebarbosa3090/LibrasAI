"""
importer.py
Importa bases de Libras em vídeo para o formato de treino do LibrasAI.

Cada vídeo passa pelo MediaPipe Holistic (imagem espelhada), tem o início e o
fim sem mãos cortados e é reamostrado para 30 frames. O resultado vai para
``data/raw/<SINAL>/<fonte>_<sinalizador>_<video>.npy`` e uma linha é
acrescentada ao ``data/raw/manifest.csv``.

Os vídeos NÃO são copiados nem versionados: baixe a base no site oficial,
respeitando a licença (V-LIBRASIL e MINDS-Libras são para pesquisa).

Uso (sempre confira primeiro com --dry-run):
    python -m src.datasets.importer CAMINHO --preset minds --dry-run
    python -m src.datasets.importer CAMINHO --preset minds --workers 4
    python -m src.datasets.importer CAMINHO --preset pastas --source vlibrasil
    python -m src.datasets.importer CAMINHO --pattern "(?P<signer>\\d+)/(?P<sign>[^/]+)\\.mp4$"

Presets (sinal e sinalizador lidos do caminho relativo do vídeo):
    minds   MINDS-Libras (UFMG). Aceita os dois padrões de nome publicados:
            "01AcontecerSinalizador01-1.mp4" e "6-01Acontecer_2RGB.mp4".
    pastas  <SINAL>/<video> ou <SINALIZADOR>/<SINAL>/<video>.
    arquivo <SINAL>.mp4, <SINAL>_<n>.mp4 ou <SINAL>-<n>.mp4, com o sinalizador
            na pasta acima, se houver (ex.: "Articulador 1/Abacaxi.mp4").

Com --pattern, use uma expressão regular com o grupo ``sign`` e, opcionalmente,
``signer``, aplicada ao caminho relativo com "/".
"""

import argparse
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from src.datasets.manifest import (
    append_rows, normalize_sign_name, normalize_signer, read_manifest,
)
from src.datasets.video import VIDEO_EXTENSIONS
from src.features import SEQUENCE_LENGTH, hands_present, resample_sequence, trim_to_hands
from src.model.artifacts import DATA_RAW_DIR

MIN_HAND_FRAMES = 5   # vídeos com menos frames com mão são descartados

PRESETS = {
    "minds": [
        r"(?:^|/)\d{1,2}(?P<sign>[^\W\d_]+)Sinalizador(?P<signer>\d{1,2})-\d+\.\w+$",
        r"(?:^|/)(?P<signer>\d{1,2})-\d{1,2}(?P<sign>[^\W\d_]+)_\d+RGB\.\w+$",
    ],
    "pastas": [
        r"(?:^|/)(?:(?P<signer>[^/]+)/)?(?P<sign>[^/]+)/[^/]+$",
    ],
    "arquivo": [
        r"(?:^|/)(?:(?P<signer>[^/]+)/)?(?P<sign>[^/]+?)(?:[_-]\d+)?\.\w+$",
    ],
}


@dataclass
class VideoItem:
    path: Path
    relative: str
    sign: str
    signer: str


def compile_patterns(preset: Optional[str], pattern: Optional[str]) -> List[re.Pattern]:
    if pattern:
        compiled = re.compile(pattern)
        if "sign" not in compiled.groupindex:
            raise ValueError("--pattern precisa do grupo nomeado (?P<sign>...)")
        return [compiled]
    if preset not in PRESETS:
        raise ValueError(f"Preset desconhecido: {preset!r}. Opções: {sorted(PRESETS)}")
    return [re.compile(p) for p in PRESETS[preset]]


def parse_path(relative: str, patterns: Sequence[re.Pattern]) -> Optional[Tuple[str, str]]:
    """(SINAL, sinalizador) a partir do caminho relativo, ou None."""
    for pat in patterns:
        m = pat.search(relative)
        if not m:
            continue
        sign = normalize_sign_name(m.group("sign"))
        if not sign:
            continue
        signer = m.groupdict().get("signer") or "desconhecido"
        return sign, normalize_signer(signer)
    return None


def _is_metadata(relative: Path) -> bool:
    """Arquivos de sistema que acompanham zips criados no macOS (__MACOSX, ._arquivo)."""
    return any(part == "__MACOSX" or part.startswith("._") for part in relative.parts)


def find_videos(root: Path) -> Iterator[Path]:
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if (path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
                and not _is_metadata(path.relative_to(root))):
            yield path


def scan(root: Path, patterns, signs: Optional[set] = None):
    """Separa os vídeos reconhecidos dos não reconhecidos pelo padrão."""
    items, unmatched = [], []
    for path in find_videos(root):
        relative = path.relative_to(root).as_posix()
        parsed = parse_path(relative, patterns)
        if parsed is None:
            unmatched.append(relative)
            continue
        sign, signer = parsed
        if signs and sign not in signs:
            continue
        items.append(VideoItem(path, relative, sign, signer))
    return items, unmatched


def output_name(source: str, item: VideoItem) -> str:
    stem = re.sub(r"[^A-Za-z0-9-]+", "-", Path(item.relative).with_suffix("").as_posix()).strip("-")
    return f"{source}_{item.signer}_{stem}.npy"


def video_to_sequence(path: Path, length: int = SEQUENCE_LENGTH,
                      extractor: Optional[Callable] = None) -> Tuple[Optional[np.ndarray], int, str]:
    """
    Vídeo -> sequência bruta (length, 274).
    Retorna (sequência ou None, frames do vídeo, motivo do descarte).
    """
    if extractor is None:
        from src.datasets.video import extract_video_landmarks
        extractor = extract_video_landmarks
    raw = extractor(path)
    trimmed = trim_to_hands(raw)
    hand_frames = int(hands_present(trimmed).sum()) if len(trimmed) else 0
    if hand_frames < MIN_HAND_FRAMES:
        return None, len(raw), f"apenas {hand_frames} frame(s) com mãos"
    return resample_sequence(trimmed, length), len(raw), ""


def _process(job):
    path, out_path = job
    try:
        seq, n_frames, reason = video_to_sequence(path)
    except Exception as exc:  # vídeo corrompido, codec ausente etc.
        return None, 0, f"erro: {exc}"
    if seq is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, seq)
    return (seq is not None), n_frames, reason


def import_videos(root: Path,
                  out_dir: Path = DATA_RAW_DIR,
                  preset: Optional[str] = "pastas",
                  pattern: Optional[str] = None,
                  source: Optional[str] = None,
                  signs: Optional[Sequence[str]] = None,
                  limit: Optional[int] = None,
                  overwrite: bool = False,
                  workers: int = 1,
                  dry_run: bool = False,
                  processor: Callable = _process,
                  log: Callable[[str], None] = print) -> dict:
    """Importa os vídeos de ``root``. Devolve um resumo com contagens."""
    root, out_dir = Path(root), Path(out_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Pasta não encontrada: {root}")

    patterns = compile_patterns(preset, pattern)
    source = re.sub(r"[^a-z0-9-]+", "-", (source or preset or "videos").lower()).strip("-")
    wanted = {normalize_sign_name(s) for s in signs} if signs else None

    items, unmatched = scan(root, patterns, wanted)
    if limit:
        items = items[:limit]

    sign_counts = Counter(i.sign for i in items)
    signers = sorted({i.signer for i in items})
    log(f"[INFO] {len(items)} vídeo(s) reconhecido(s): {len(sign_counts)} sinal(is), "
        f"{len(signers)} sinalizador(es): {', '.join(signers[:12])}{' …' if len(signers) > 12 else ''}")
    if unmatched:
        log(f"[AVISO] {len(unmatched)} vídeo(s) fora do padrão, ignorados. Exemplos:")
        for rel in unmatched[:5]:
            log(f"   {rel}")

    summary = {"found": len(items), "unmatched": len(unmatched), "imported": 0,
               "skipped_existing": 0, "rejected": 0, "signs": dict(sign_counts),
               "signers": signers}

    if dry_run:
        log("\nAmostra do que seria importado (caminho -> SINAL / sinalizador):")
        for item in items[:15]:
            log(f"   {item.relative} -> {item.sign} / {item.signer}")
        log("\nSinais: " + ", ".join(f"{s} ({n})" for s, n in sorted(sign_counts.items())))
        return summary

    known = read_manifest(out_dir)
    jobs, job_items = [], []
    for item in items:
        out_path = out_dir / item.sign / output_name(source, item)
        if out_path.exists() and not overwrite:
            summary["skipped_existing"] += 1
            continue
        jobs.append((item.path, out_path))
        job_items.append((item, out_path))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = pool.map(processor, jobs)
            rows = _collect(results, job_items, out_dir, source, known, summary, log)
    else:
        rows = _collect(map(processor, jobs), job_items, out_dir, source, known, summary, log)

    append_rows(out_dir, rows)
    log(f"\n[OK] {summary['imported']} importado(s), {summary['rejected']} descartado(s), "
        f"{summary['skipped_existing']} já existiam. Dados em {out_dir}")
    return summary


def _collect(results, job_items, out_dir, source, known, summary, log):
    rows = []
    total = len(job_items)
    for n, ((ok, n_frames, reason), (item, out_path)) in enumerate(zip(results, job_items), 1):
        if ok:
            summary["imported"] += 1
            rel = out_path.relative_to(out_dir).as_posix()
            if rel not in known:
                rows.append({"file": rel, "sign": item.sign, "signer": item.signer,
                             "source": source, "origin": item.relative, "frames": n_frames})
        else:
            summary["rejected"] += 1
            log(f"   [descartado] {item.relative}: {reason}")
        if n % 25 == 0 or n == total:
            log(f"   {n}/{total} vídeos processados")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Importa uma base de Libras em vídeo para data/raw.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("root", type=Path, help="pasta com os vídeos (já extraídos)")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="pastas")
    parser.add_argument("--pattern", help="regex com (?P<sign>...) e opcionalmente (?P<signer>...)")
    parser.add_argument("--source", help="nome da fonte no manifesto (padrão: o preset)")
    parser.add_argument("--out", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--signs", help="importa só estes sinais, separados por vírgula")
    parser.add_argument("--limit", type=int, help="importa no máximo N vídeos")
    parser.add_argument("--workers", type=int, default=1, help="processos em paralelo")
    parser.add_argument("--overwrite", action="store_true", help="refaz amostras já importadas")
    parser.add_argument("--dry-run", action="store_true", help="só lista o que seria importado")
    args = parser.parse_args(argv)

    signs = [s for s in args.signs.split(",") if s.strip()] if args.signs else None
    try:
        summary = import_videos(
            args.root, args.out, preset=args.preset, pattern=args.pattern,
            source=args.source, signs=signs, limit=args.limit, overwrite=args.overwrite,
            workers=args.workers, dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError, re.error) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    return 0 if summary["found"] else 1


if __name__ == "__main__":
    sys.exit(main())

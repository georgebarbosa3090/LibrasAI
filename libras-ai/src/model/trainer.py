"""
trainer.py
Treinamento do modelo LSTM + Attention.

Uso:
    python -m src.model.trainer                  # usa data/raw e models/
    python -m src.model.trainer --epochs 50
    python -m src.model.trainer --data outra/pasta --out outra/saida
    python -m src.model.trainer --features hands   # só mãos (comparação)

Entrada: data/raw/<SINAL>/*.npy, cada arquivo com formato (30, 274)
(formato bruto definido em src/features.py, gravado pelo coletor ou pelo
importador de bases: python -m src.datasets.importer).

Saída em models/:
    libras_model.keras      modelo treinado
    model_metadata.json     classes, formato das features, threshold, métricas
    training_history.png    curvas de acurácia/loss
    confusion_matrix.png    matriz de confusão da validação
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from src.datasets.manifest import read_manifest
from src.features import (
    DEFAULT_FEATURE_SET, FEATURE_SETS, RAW_FORMAT, RAW_FRAME_SIZE, SEQUENCE_LENGTH,
    get_feature_set, normalize_batch,
)
from src.model.artifacts import (
    DATA_RAW_DIR, DEFAULT_THRESHOLD, MODELS_DIR, metadata_path, model_path,
)

EPOCHS = 150
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
MIN_TARGET_ACCURACY = 0.80


def load_raw_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Lê todas as sequências brutas de ``data_dir``.

    Returns:
        X_raw (N, 30, 274), y (N,) com índices de classe, lista de classes.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Pasta de dados não encontrada: {data_dir}\n"
            "Colete amostras primeiro: python -m src.capture.collector"
        )

    class_names = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    X, y, skipped = [], [], []

    for idx, sign in enumerate(class_names):
        for path in sorted((data_dir / sign).glob("*.npy")):
            seq = np.load(path, allow_pickle=False)
            if seq.shape != (SEQUENCE_LENGTH, RAW_FRAME_SIZE) or not np.all(np.isfinite(seq)):
                skipped.append((path, seq.shape))
                continue
            X.append(seq.astype(np.float32))
            y.append(idx)

    if skipped:
        print(f"[AVISO] {len(skipped)} arquivo(s) ignorado(s) por formato inválido "
              f"(esperado ({SEQUENCE_LENGTH}, {RAW_FRAME_SIZE})). Exemplos:")
        for path, shape in skipped[:5]:
            print(f"   {path} -> {shape}")

    # Remove classes que ficaram sem nenhuma amostra válida
    counts = np.bincount(np.asarray(y, dtype=int), minlength=len(class_names))
    kept = [i for i, c in enumerate(counts) if c > 0]
    remap = {old: new for new, old in enumerate(kept)}
    class_names = [class_names[i] for i in kept]
    y = [remap[v] for v in y]

    if len(class_names) < 2:
        raise ValueError(
            f"São necessários pelo menos 2 sinais com amostras válidas em {data_dir}; "
            f"encontrados: {class_names}"
        )

    return np.stack(X), np.asarray(y, dtype=np.int64), class_names


def plot_training_history(history, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Histórico de Treinamento - LSTM+Attention", fontsize=14, fontweight="bold")
    for ax, key, title in ((axes[0], "accuracy", "Acurácia"), (axes[1], "loss", "Loss")):
        ax.plot(history.history[key], label="Treino")
        ax.plot(history.history[f"val_{key}"], label="Validação")
        ax.set_title(title)
        ax.legend()
    fig.savefig(output_dir / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=list(range(len(class_names))),
        display_labels=class_names, cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title("Matriz de Confusão", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def describe_sources(data_dir: Path) -> dict:
    """Resumo do manifesto: amostras por fonte e número de sinalizadores."""
    rows = read_manifest(data_dir).values()
    sources = {}
    for row in rows:
        sources[row["source"]] = sources.get(row["source"], 0) + 1
    signers = {(row["source"], row["signer"]) for row in rows}
    return {"sources": sources, "num_signers": len(signers)}


def train(data_dir: Path = DATA_RAW_DIR,
          models_dir: Path = MODELS_DIR,
          epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE,
          feature_set: str = DEFAULT_FEATURE_SET,
          make_plots: bool = True,
          verbose: int = 1) -> dict:
    """Treina, salva modelo + metadados e devolve os metadados."""
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    from src.model.lstm_model import build_lstm_model

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    fs = get_feature_set(feature_set)
    X_raw, y, class_names = load_raw_dataset(data_dir)
    X = normalize_batch(X_raw, fs.name)
    num_classes = len(class_names)
    sources = describe_sources(data_dir)
    print(f"[INFO] {len(X)} sequências, {num_classes} sinais, features '{fs.name}' "
          f"({fs.size} por frame)")
    if sources["sources"]:
        print(f"[INFO] Fontes no manifesto: {sources['sources']}, "
              f"{sources['num_signers']} sinalizador(es)")

    # TODO (Fase 2): separar treino/validação por sinalizador (manifest.csv).
    min_count = int(np.bincount(y).min())
    stratify = y if min_count >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=VALIDATION_SPLIT, random_state=42, stratify=stratify,
    )

    model = build_lstm_model(num_classes, sequence_length=SEQUENCE_LENGTH, feature_size=fs.size)
    if verbose:
        model.summary()

    out_model = model_path(models_dir)
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True),
        ModelCheckpoint(str(out_model), monitor="val_accuracy", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6),
    ]

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=verbose,
    )
    # Garante que o arquivo final tem os melhores pesos (restore_best_weights)
    model.save(out_model)

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)

    print(f"\nAcurácia de validação: {val_acc:.4f} "
          f"(meta {MIN_TARGET_ACCURACY:.0%}: {'atingida' if val_acc >= MIN_TARGET_ACCURACY else 'NÃO atingida'})")
    print(classification_report(
        y_val, y_pred, labels=list(range(num_classes)),
        target_names=class_names, zero_division=0,
    ))

    metadata = {
        "class_names": class_names,
        "num_classes": num_classes,
        "sequence_length": SEQUENCE_LENGTH,
        "raw_format": RAW_FORMAT,
        "raw_frame_size": RAW_FRAME_SIZE,
        "feature_set": fs.name,
        "feature_size": fs.size,
        "feature_version": fs.version,
        "sources": sources["sources"],
        "num_signers": sources["num_signers"],
        "confidence_threshold": DEFAULT_THRESHOLD,
        "best_val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "num_samples": int(len(X)),
        "epochs_run": len(history.history["loss"]),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    with open(metadata_path(models_dir), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    if make_plots:
        plot_training_history(history, models_dir)
        plot_confusion_matrix(y_val, y_pred, class_names, models_dir)

    print(f"[OK] Modelo salvo em {out_model}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Treina o modelo LibrasAI.")
    parser.add_argument("--data", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--features", choices=sorted(FEATURE_SETS), default=DEFAULT_FEATURE_SET,
                        help="conjunto de features (padrão: holistic = mãos + pose + rosto)")
    args = parser.parse_args()
    train(args.data, args.out, args.epochs, args.batch_size, args.features)


if __name__ == "__main__":
    main()

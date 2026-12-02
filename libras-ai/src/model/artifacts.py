"""
artifacts.py
Caminhos e nomes dos artefatos de modelo, compartilhados por treino,
Predictor, servidor e Streamlit.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_DIR / "data" / "raw"
MODELS_DIR = PROJECT_DIR / "models"

MODEL_FILENAME = "libras_model.keras"
METADATA_FILENAME = "model_metadata.json"

DEFAULT_THRESHOLD = 0.70


def model_path(models_dir: Path = MODELS_DIR) -> Path:
    return Path(models_dir) / MODEL_FILENAME


def metadata_path(models_dir: Path = MODELS_DIR) -> Path:
    return Path(models_dir) / METADATA_FILENAME


def model_available(models_dir: Path = MODELS_DIR) -> bool:
    return model_path(models_dir).exists() and metadata_path(models_dir).exists()

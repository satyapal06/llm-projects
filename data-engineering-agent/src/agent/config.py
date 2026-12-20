"""Application configuration, with no import-time environment mutation."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def configure() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


def resolve_model(model_name: str | None = None) -> str:
    configure()
    model = model_name or os.getenv("GEMINI_MODEL")
    if not model or not model.strip():
        raise ValueError("GEMINI_MODEL must be configured")
    return model.strip()


def get_data_path() -> Path:
    configure()
    path = Path(os.getenv("DATA_FILE_PATH", "data/customers.csv")).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

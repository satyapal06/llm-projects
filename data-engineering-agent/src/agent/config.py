"""Application configuration, with no import-time environment mutation."""

import getpass
import os
import sys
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


def ensure_google_api_key() -> None:
    configure()

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        if not sys.stdin.isatty():
            raise RuntimeError(
                "Gemini API key is required. Set GOOGLE_API_KEY or "
                "GEMINI_API_KEY in the environment to run non-interactively."
            )

        api_key = getpass.getpass("Gemini API key (input hidden): ").strip()
        if not api_key:
            raise RuntimeError("Gemini API key was not provided.")

    os.environ["GOOGLE_API_KEY"] = api_key

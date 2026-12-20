import getpass
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ensure_google_api_key() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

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

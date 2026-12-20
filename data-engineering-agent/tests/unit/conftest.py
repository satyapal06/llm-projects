from pathlib import Path

import pytest

from agent import config


@pytest.fixture(autouse=True)
def dataset(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[2] / "data" / "customers.csv"
    path = tmp_path / "customers.csv"
    path.write_bytes(source.read_bytes())
    monkeypatch.setenv("DATA_FILE_PATH", str(path))
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    return path


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):

    monkeypatch.setattr(
        config,
        "load_dotenv",
        lambda *args, **kwargs: False
    )

    monkeypatch.delenv(
        "GOOGLE_API_KEY",
        raising=False
    )

    monkeypatch.delenv(
        "GEMINI_API_KEY",
        raising=False
    )

    monkeypatch.setenv(
        "LANGSMITH_TRACING",
        "false"
    )

    monkeypatch.setenv(
        "LANGCHAIN_TRACING_V2",
        "false"
    )

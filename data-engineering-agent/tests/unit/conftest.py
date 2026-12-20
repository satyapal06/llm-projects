from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def dataset(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[2] / "data" / "customers.csv"
    path = tmp_path / "customers.csv"
    path.write_bytes(source.read_bytes())
    monkeypatch.setenv("DATA_FILE_PATH", str(path))
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    return path

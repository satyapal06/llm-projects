import pytest

from agent.config import resolve_model


def test_model_setting(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "example-test-model")
    assert resolve_model() == "example-test-model"
    assert resolve_model("override") == "override"


def test_missing_model(monkeypatch):
    monkeypatch.setattr("agent.config.configure", lambda: None)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        resolve_model()

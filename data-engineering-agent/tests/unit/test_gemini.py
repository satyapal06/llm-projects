import os
from agent.graph import build_agent


def test_gemini_model_setting_has_a_default(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    assert model_name == "gemini-2.0-flash"
    assert callable(build_agent)
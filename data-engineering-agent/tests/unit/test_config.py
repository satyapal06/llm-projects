import pytest

from agent import config


class InteractiveInput:
    def isatty(self) -> bool:
        return True


def test_uses_configured_api_key_without_prompting(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "configured-key")
    prompt = lambda _: pytest.fail("Should not prompt when a key is configured")
    monkeypatch.setattr(config.getpass, "getpass", prompt)

    config.ensure_google_api_key()

    assert config.os.environ["GOOGLE_API_KEY"] == "configured-key"


def test_prompts_for_api_key_when_not_configured(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config.sys, "stdin", InteractiveInput())
    monkeypatch.setattr(config.getpass, "getpass", lambda _: "entered-key")

    config.ensure_google_api_key()

    assert config.os.environ["GOOGLE_API_KEY"] == "entered-key"


def test_requires_environment_key_for_noninteractive_run(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        config.sys, "stdin", type("Input", (), {"isatty": lambda self: False})()
    )

    with pytest.raises(RuntimeError, match="non-interactively"):
        config.ensure_google_api_key()

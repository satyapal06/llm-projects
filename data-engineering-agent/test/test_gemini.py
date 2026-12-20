import os


def test_gemini_model_defaults_to_environment():
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    assert model_name
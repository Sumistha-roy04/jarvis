import pytest

from jarvis.config import Settings


def test_defaults_point_at_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JARVIS_MODEL", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert str(settings.ollama_url) == "http://localhost:11434/"
    assert settings.model == "qwen2.5:7b"


def test_environment_variable_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_MODEL", "llama3.2:3b")
    assert Settings(_env_file=None).model == "llama3.2:3b"  # type: ignore[call-arg]

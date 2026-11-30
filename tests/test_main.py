import pytest

from jarvis.core.llm import HealthReport
from jarvis.main import doctor


class FakeClient:
    def __init__(self, report: HealthReport) -> None:
        self._report = report

    def health(self) -> HealthReport:
        return self._report


def test_doctor_passes_when_ready(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeClient(HealthReport(True, True, ["qwen2.5:7b"]))
    assert doctor(client, "qwen2.5:7b") == 0  # type: ignore[arg-type]
    assert "Jarvis is ready" in capsys.readouterr().out


def test_doctor_tells_you_to_pull_missing_model(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeClient(HealthReport(True, False, []))
    assert doctor(client, "qwen2.5:7b") == 1  # type: ignore[arg-type]
    assert "ollama pull qwen2.5:7b" in capsys.readouterr().out


def test_doctor_detects_ollama_not_running(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeClient(HealthReport(False, False, []))
    assert doctor(client, "qwen2.5:7b") == 1  # type: ignore[arg-type]
    assert "not running" in capsys.readouterr().out


class ScriptedChatClient:
    """Fake model that answers every message with a fixed reply."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(list(messages))
        return "Hello, I am Jarvis."


def test_chat_loop_keeps_history_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jarvis.main import chat

    inputs = iter(["Hi", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    client = ScriptedChatClient()

    assert chat(client) == 0  # type: ignore[arg-type]
    assert len(client.calls) == 1  # the empty line was skipped
    assert client.calls[0][0]["role"] == "system"
    assert client.calls[0][-1] == {"role": "user", "content": "Hi"}
    assert "jarvis > Hello, I am Jarvis." in capsys.readouterr().out

from pathlib import Path

import pytest

from jarvis.core.agent import Agent
from jarvis.core.llm import ChatResponse, HealthReport, Message, OllamaError, TextCallback
from jarvis.main import chat, doctor, handle_command, main
from jarvis.memory.store import MemoryStore


class FakeHealthClient:
    def __init__(self, report: HealthReport) -> None:
        self._report = report

    def health(self) -> HealthReport:
        return self._report


def test_doctor_passes_when_ready(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeHealthClient(HealthReport(True, True, ["qwen2.5:7b"]))
    assert doctor(client, "qwen2.5:7b") == 0  # type: ignore[arg-type]
    assert "Jarvis is ready" in capsys.readouterr().out


def test_doctor_tells_you_to_pull_missing_model(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeHealthClient(HealthReport(True, False, []))
    assert doctor(client, "qwen2.5:7b") == 1  # type: ignore[arg-type]
    assert "ollama pull qwen2.5:7b" in capsys.readouterr().out


def test_doctor_detects_ollama_not_running(capsys: pytest.CaptureFixture[str]) -> None:
    client = FakeHealthClient(HealthReport(False, False, []))
    assert doctor(client, "qwen2.5:7b") == 1  # type: ignore[arg-type]
    assert "not running" in capsys.readouterr().out


def test_remember_facts_and_forget_commands() -> None:
    memory = MemoryStore(":memory:")
    assert handle_command("/facts", memory) == "I don't have any saved facts yet."
    assert handle_command("/remember my exam is on Friday", memory) == "Got it, I'll remember that."
    assert handle_command("/remember my exam is on Friday", memory) == "I already know that."
    assert handle_command("/facts", memory) == "1. my exam is on Friday"
    assert handle_command("/forget 1", memory) == "Forgotten."
    assert handle_command("/forget 1", memory) == "No fact number 1."
    assert handle_command("/forget abc", memory).startswith("Usage")
    assert handle_command("/remember", memory).startswith("Usage")


def test_clear_help_and_unknown_commands() -> None:
    memory = MemoryStore(":memory:")
    memory.add_message("user", "hi")
    assert handle_command("/clear", memory) == "Conversation history cleared."
    assert memory.recent_messages(5) == []
    assert "/remember" in handle_command("/help", memory)
    assert "Unknown command" in handle_command("/dance", memory)
    assert handle_command("/tools", memory, ["calculate"]) == "Tools: calculate"
    assert handle_command("/tools", memory) == "Tools: none"


class ScriptedModel:
    def __init__(self, replies: list[str | Exception]) -> None:
        self._replies = iter(replies)

    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        on_text: TextCallback | None = None,
    ) -> ChatResponse:
        reply = next(self._replies)
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(content=reply)


def test_chat_loop(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    memory = MemoryStore(":memory:")
    agent = Agent(ScriptedModel([OllamaError("down"), "Hello, I am Jarvis."]), memory)
    inputs = iter(["Hi", "", "/remember I like cricket", "Hi again", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    assert chat(agent, memory) == 0
    out = capsys.readouterr().out
    assert "[error]" in out
    assert "jarvis > Hello, I am Jarvis." in out
    assert "s)" in out  # reply time is shown
    assert [f.content for f in memory.list_facts()] == ["I like cricket"]


def test_contact_command_adds_lists_and_removes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jarvis.config import get_settings

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert main(["contact", "add", "Mom", "+919876543210"]) == 0
        assert main(["contact", "list"]) == 0
        assert main(["contact", "add", "Bad", "hello"]) == 1
        assert main(["contact", "remove", "Mom"]) == 0
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert "Saved Mom" in out and "+919876543210" in out
    assert "Not saved" in out and "Removed Mom" in out

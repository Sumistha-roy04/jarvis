"""Voice tests: pure logic and fakes only, so they run without a microphone."""

import numpy as np
import pytest

from jarvis.core.agent import Agent
from jarvis.core.llm import ChatResponse, Message, OllamaError
from jarvis.memory.store import MemoryStore
from jarvis.voice.loop import voice_chat
from jarvis.voice.recorder import Audio, SilenceDetector, rms
from jarvis.voice.tts import clean_for_speech

# ----- loudness and silence detection -----


def test_rms_of_silence_and_sound() -> None:
    assert rms(np.zeros(1600, dtype=np.float32)) == 0.0
    assert rms(np.full(1600, 0.5, dtype=np.float32)) == pytest.approx(0.5)
    assert rms(np.array([], dtype=np.float32)) == 0.0


def feed_all(detector: SilenceDetector, levels: list[float]) -> int:
    """Return how many chunks were fed before the detector said stop."""
    for count, level in enumerate(levels, start=1):
        if detector.feed(level):
            return count
    return -1


def test_stops_after_speech_then_silence() -> None:
    detector = SilenceDetector(threshold=0.1, silence_seconds=0.3, chunk_seconds=0.1)
    levels = [0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
    assert feed_all(detector, levels) == 6  # 2 loud chunks, then 3 quiet ones
    assert detector.heard_speech


def test_short_pause_does_not_stop_recording() -> None:
    detector = SilenceDetector(threshold=0.1, silence_seconds=0.3, chunk_seconds=0.1)
    levels = [0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]
    assert feed_all(detector, levels) == 7


def test_gives_up_when_nobody_speaks() -> None:
    detector = SilenceDetector(threshold=0.1, wait_seconds=0.5, chunk_seconds=0.1)
    assert feed_all(detector, [0.0] * 10) == 5
    assert not detector.heard_speech


def test_never_records_longer_than_max() -> None:
    detector = SilenceDetector(threshold=0.1, max_seconds=1.0, chunk_seconds=0.1)
    assert feed_all(detector, [0.9] * 50) == 10


# ----- speech cleanup -----


def test_clean_for_speech_removes_markdown_and_links() -> None:
    text = "**Hello!** Here is `code`.\n\n# Source: https://en.wikipedia.org/wiki/X"
    assert clean_for_speech(text) == "Hello! Here is code. Source: the link on screen"


# ----- the voice loop with fakes -----


class FakeModel:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def chat(self, messages: list[Message], tools: list[Message] | None = None) -> ChatResponse:
        if self.fail:
            raise OllamaError("down")
        return ChatResponse(content=f"You said: {messages[-1]['content']}")


def run_loop(
    turns: list[str], heard: list[str | None], fail: bool = False
) -> tuple[list[str], int]:
    agent = Agent(FakeModel(fail=fail), MemoryStore(":memory:"))
    turns_iter = iter(turns)
    heard_iter = iter(heard)
    spoken: list[str] = []
    audio: Audio = np.zeros(10, dtype=np.float32)

    def listen() -> Audio | None:
        return audio if next(heard_iter) is not None else None

    texts = iter(t for t in heard if t is not None)
    code = voice_chat(
        agent,
        listen=listen,
        transcribe=lambda _audio: next(texts),
        speak=spoken.append,
        wait_for_turn=lambda: next(turns_iter),
    )
    return spoken, code


def test_voice_turn_is_answered_out_loud() -> None:
    spoken, code = run_loop(turns=["", "q"], heard=["What time is it?"])
    assert code == 0
    assert spoken == ["Jarvis online.", "You said: What time is it?"]


def test_silence_and_empty_transcripts_are_skipped() -> None:
    spoken, _ = run_loop(turns=["", "", "q"], heard=[None, ""])
    assert spoken == ["Jarvis online."]


def test_saying_goodbye_ends_the_loop() -> None:
    spoken, code = run_loop(turns=["", ""], heard=["Goodbye."])
    assert code == 0
    assert spoken[-1] == "Goodbye."


def test_model_errors_are_spoken_not_crashing() -> None:
    spoken, _ = run_loop(turns=["", "q"], heard=["Hello"], fail=True)
    assert spoken[-1] == "Sorry, I can't reach my brain right now."


def test_quiet_model_downloads_silences_hugging_face(monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    from jarvis.voice.stt import quiet_model_downloads

    monkeypatch.delenv("HF_HUB_DISABLE_SYMLINKS_WARNING", raising=False)
    monkeypatch.delenv("HF_HUB_VERBOSITY", raising=False)
    quiet_model_downloads()
    import os

    assert os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] == "1"
    assert os.environ["HF_HUB_VERBOSITY"] == "error"
    assert logging.getLogger("huggingface_hub").level == logging.ERROR


# ----- Windows speech -----


def test_windows_rate_maps_words_per_minute() -> None:
    from jarvis.voice.tts import windows_rate

    assert windows_rate(180) == 0
    assert windows_rate(220) == 2
    assert windows_rate(10) == -8
    assert windows_rate(1000) == 10


def test_windows_speaker_sends_text_on_stdin_not_in_command() -> None:
    from typing import Any

    from jarvis.voice.tts import WindowsSpeaker

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(command: list[str], **kwargs: Any) -> None:
        calls.append((command, kwargs))

    speak = WindowsSpeaker(rate=180, run=fake_run)
    speak('**Hello** "Sumi"; Remove-Item C:\\ -Recurse')
    speak("   ")  # nothing to say -> no process started

    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[0] == "powershell"
    assert "Sumi" not in " ".join(command)  # the reply never becomes code
    assert "$voice.Rate = 0" in command[-1]
    assert kwargs["input"] == 'Hello "Sumi"; Remove-Item C:\\ -Recurse'


def test_speaker_picks_engine_by_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from jarvis.voice import tts

    monkeypatch.setattr(sys, "platform", "win32")
    assert isinstance(tts.Speaker(), tts.WindowsSpeaker)
    monkeypatch.setattr(sys, "platform", "linux")
    assert isinstance(tts.Speaker(), tts.Pyttsx3Speaker)

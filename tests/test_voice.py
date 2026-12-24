"""Voice tests: pure logic and fakes only, so they run without a microphone."""

from pathlib import Path

import numpy as np
import pytest

from jarvis.core.agent import Agent
from jarvis.core.llm import ChatResponse, Message, OllamaError, TextCallback
from jarvis.memory.store import MemoryStore
from jarvis.voice.background import BackgroundSpeaker
from jarvis.voice.loop import voice_chat
from jarvis.voice.recorder import Audio, SilenceDetector, collect_utterance, rms
from jarvis.voice.sentences import SentenceSplitter
from jarvis.voice.tts import clean_for_speech
from jarvis.voice.wake import (
    Heard,
    RequestSource,
    find_wake_word,
    push_to_talk,
    sounds_like_jarvis,
    wake_word,
)

# ----- loudness and silence detection -----


def chunks_of(levels: list[float]) -> list[Audio]:
    """Fake microphone chunks: chunk i has loudness levels[i]."""
    return [np.full(10, level, dtype=np.float32) for level in levels]


def test_utterance_keeps_a_little_audio_from_before_speech() -> None:
    # quiet x4, speech x2, quiet x3 -> stop. Pre-roll keeps the last 2 quiet chunks.
    levels = [0.01, 0.02, 0.03, 0.04, 0.5, 0.6, 0.0, 0.0, 0.0]
    chunks = iter(chunks_of(levels))
    detector = SilenceDetector(threshold=0.1, silence_seconds=0.3, chunk_seconds=0.1)

    audio = collect_utterance(lambda: next(chunks), detector, preroll_chunks=2)

    assert audio is not None
    starts = [round(float(x), 2) for x in audio[::10]]
    assert starts == [0.03, 0.04, 0.5, 0.6, 0.0, 0.0, 0.0]


def test_utterance_is_none_when_nobody_speaks() -> None:
    chunks = iter(chunks_of([0.0] * 5))
    detector = SilenceDetector(threshold=0.1, wait_seconds=0.5, chunk_seconds=0.1)
    assert collect_utterance(lambda: next(chunks), detector) is None


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("Jarvis", True),
        ("jervis", True),
        ("Charvis", False),  # 0.77: too far since we tightened to 0.8
        ("Garvis", True),
        ("Jarvis's", True),
        ("Travis", False),
        ("Davis", False),
        ("service", False),
        ("jar", False),
    ],
)
def test_sounds_like_jarvis(word: str, expected: bool) -> None:
    assert sounds_like_jarvis(word) is expected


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

    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        on_text: TextCallback | None = None,
    ) -> ChatResponse:
        if self.fail:
            raise OllamaError("down")
        question = messages[-1]["content"].split("\n\n")[0]  # drop the time stamp
        content = f"You said: {question}"
        if on_text is not None:  # stream it in small pieces, like Ollama does
            for start in range(0, len(content), 3):
                on_text(content[start : start + 3])
        return ChatResponse(content=content)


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
    source = push_to_talk(
        listen, transcribe=lambda _audio: next(texts), wait_for_turn=lambda: next(turns_iter)
    )
    code = voice_chat(agent, source, speak=spoken.append)
    return spoken, code


def test_voice_turn_is_answered_out_loud() -> None:
    spoken, code = run_loop(turns=["", "q"], heard=["What time is it?"])
    assert code == 0
    assert spoken == ["Jarvis online.", "You said: What time is it?"]


def test_long_answers_are_spoken_sentence_by_sentence() -> None:
    spoken, _ = run_loop(
        turns=["", "q"], heard=["Tell me a story. It should be long enough to split."]
    )
    assert spoken == [
        "Jarvis online.",
        "You said: Tell me a story.",
        "It should be long enough to split.",
    ]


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
    assert command[0].endswith("powershell.exe")  # full path: no searching PATH
    assert "Sumi" not in " ".join(command)  # the reply never becomes code
    assert "$voice.Rate = 0" in command[-1]
    assert kwargs["input"] == 'Hello "Sumi"; Remove-Item C:\\ -Recurse'


def test_speaker_picks_engine_by_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from jarvis.voice import tts

    monkeypatch.setattr(sys, "platform", "win32")
    assert isinstance(tts.Speaker(), tts.FirstWorking)
    monkeypatch.setattr(sys, "platform", "linux")
    assert isinstance(tts.Speaker(), tts.Pyttsx3Speaker)


class FakeVoice:
    def __init__(self) -> None:
        self.Rate = 0
        self.said: list[str] = []

    def Speak(self, text: str) -> None:  # noqa: N802 - SAPI's own method name
        self.said.append(text)


def test_sapi_speaker_makes_one_voice_per_thread_and_cleans_text() -> None:
    import threading

    from jarvis.voice.tts import SapiSpeaker

    voices: list[FakeVoice] = []

    def create() -> FakeVoice:
        voices.append(FakeVoice())
        return voices[-1]

    speak = SapiSpeaker(rate=220, create_voice=create)
    speak("**Hello** there")
    speak("again")
    speak("  ")  # nothing to say
    worker = threading.Thread(target=speak, args=("from another thread",))
    worker.start()
    worker.join()

    assert len(voices) == 2  # COM objects can't be shared between threads
    assert voices[0].said == ["Hello there", "again"]
    assert voices[0].Rate == 2
    assert voices[1].said == ["from another thread"]


def test_first_working_switches_engine_after_a_failure() -> None:
    from jarvis.voice.tts import FirstWorking

    backup: list[str] = []

    def broken(_text: str) -> None:
        raise PermissionError("Access is denied")

    speak = FirstWorking(broken, backup.append)
    speak("one")
    speak("two")
    assert backup == ["one", "two"]  # the broken engine isn't tried again

    with pytest.raises(PermissionError):
        FirstWorking(broken)("only engine fails")


# ----- sentence splitting and background speech -----


def split(*pieces: str) -> list[str]:
    sentences: list[str] = []
    splitter = SentenceSplitter(sentences.append)
    for piece in pieces:
        splitter.feed(piece)
    splitter.flush()
    return sentences


def test_sentences_are_sent_as_soon_as_they_end() -> None:
    sentences: list[str] = []
    splitter = SentenceSplitter(sentences.append)
    splitter.feed("It is sunny in Bhubane")
    assert sentences == []  # sentence not finished yet
    splitter.feed("swar today. The temper")
    assert sentences == ["It is sunny in Bhubaneswar today."]
    splitter.feed("ature is 25 degrees.")
    splitter.flush()
    assert sentences[-1] == "The temperature is 25 degrees."


def test_initials_and_short_bits_are_not_split_off() -> None:
    assert split("B. R. Ambedkar wrote the Constitution. ", "Yes!") == [
        "B. R. Ambedkar wrote the Constitution.",
        "Yes!",
    ]


def test_line_breaks_end_sentences_and_decimals_do_not() -> None:
    assert split("Pi is about 3.14159 in value\n- and e is about 2.71828") == [
        "Pi is about 3.14159 in value",
        "- and e is about 2.71828",
    ]


def test_background_speaker_keeps_order_and_survives_errors() -> None:
    spoken: list[str] = []

    def speak(text: str) -> None:
        if text == "bad":
            raise RuntimeError("speaker unplugged")
        spoken.append(text)

    speaker = BackgroundSpeaker(speak)
    for text in ["one", "bad", "two", "three"]:
        speaker.say(text)
    speaker.wait()
    assert spoken == ["one", "two", "three"]


# ----- wake word -----


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("Hey Jarvis, play lo-fi music.", "play lo-fi music."),
        ("Jarvis", ""),
        ("OK jervis what's the weather?", "what's the weather?"),
        ("hey JARVIS!", ""),
        ("I watched a movie about travel", None),
        ("The Jarvisville bus is late", None),
        ("Hey Jarbis, open YouTube", "open YouTube"),
        ("Hi Javis.", ""),
        ("Hey Travis, how are you?", None),
    ],
)
def test_find_wake_word(said: str, expected: str | None) -> None:
    assert find_wake_word(said) == expected


def wake_source(
    quick: list[str | None], accurate: dict[int, str]
) -> tuple[RequestSource, list[int]]:
    """Fake wake-word source. Each quiet recording is numbered; None means silence."""
    recordings = iter(quick)
    used: list[int] = []
    counter = iter(range(100))
    quick_texts: dict[int, str] = {}

    def listen_quietly() -> Audio | None:
        said = next(recordings)
        if said is None:
            return None
        number = next(counter)
        quick_texts[number] = said
        return np.full(1, number, dtype=np.float32)

    def quick_transcribe(audio: Audio) -> str:
        return quick_texts[int(audio[0])]

    def transcribe(audio: Audio) -> str:
        used.append(int(audio[0]))
        return accurate[int(audio[0])]

    def listen() -> Audio | None:
        return np.full(1, 99, dtype=np.float32)

    return wake_word(listen_quietly, quick_transcribe, listen, transcribe), used


def test_wake_word_with_request_in_one_breath() -> None:
    source, used = wake_source(
        quick=[None, "so what's for dinner", "hey jarvis play music"],
        accurate={1: "Hey Jarvis, play Arijit Singh songs."},
    )
    said: list[str] = []
    heard = source(said.append)
    assert heard is not None
    assert heard == Heard("play Arijit Singh songs.", heard.stt_seconds)
    assert used == [1]  # only the wake-word recording was re-read by the accurate model
    assert said == []  # no "Yes?" needed


def test_wake_word_alone_answers_yes_and_listens() -> None:
    source, used = wake_source(quick=["Jarvis."], accurate={99: "What's the weather?"})
    said: list[str] = []
    heard = source(said.append)
    assert said == ["Yes?"]
    assert heard is not None and heard.text == "What's the weather?"
    assert used == [99]


def test_ctrl_c_while_waiting_quits() -> None:
    def interrupted() -> Audio | None:
        raise KeyboardInterrupt

    source = wake_word(interrupted, lambda _a: "", interrupted, lambda _a: "")
    assert source(lambda _text: None) is None


def test_voice_loop_reports_its_states_for_the_orb() -> None:
    agent = Agent(FakeModel(), MemoryStore(":memory:"))
    states: list[str] = []
    requests = iter([Heard("Hello there."), None])

    code = voice_chat(
        agent, lambda _say: next(requests), speak=lambda _text: None, on_state=states.append
    )

    assert code == 0
    assert states == ["thinking", "speaking", "idle"]


def test_wake_word_shows_listening_then_thinking() -> None:
    states: list[str] = []
    audio = np.zeros(1, dtype=np.float32)
    source = wake_word(
        listen_quietly=lambda: audio,
        quick_transcribe=lambda _a: "Jarvis",
        listen=lambda: audio,
        transcribe=lambda _a: "What's the time?",
        on_state=states.append,
    )
    source(lambda _text: None)
    assert states == ["listening", "thinking"]


def test_wake_word_ignores_old_audio_before_listening() -> None:
    """Jarvis's own voice is in the mic queue: it must be flushed before listening."""
    events: list[str] = []
    audio = np.zeros(1, dtype=np.float32)

    def listen() -> Audio | None:
        events.append("listen")
        return audio

    source = wake_word(
        listen_quietly=listen,
        quick_transcribe=lambda _a: "Jarvis",
        listen=listen,
        transcribe=lambda _a: "What's the time?",
        flush=lambda: events.append("flush"),
    )
    source(lambda text: events.append(f"say {text}"))
    assert events == ["flush", "listen", "say Yes?", "flush", "listen"]


def test_push_to_talk_flushes_before_listening() -> None:
    events: list[str] = []

    def listen() -> Audio | None:
        events.append("listen")
        return None

    source = push_to_talk(
        listen, lambda _a: "", wait_for_turn=lambda: "", flush=lambda: events.append("flush")
    )
    source(lambda _text: None)
    assert events == ["flush", "listen"]


# ----- tuning to the room and the user -----


def test_quiet_room_gets_a_low_threshold_noisy_room_a_higher_one() -> None:
    from jarvis.voice.recorder import MAX_THRESHOLD, MIN_THRESHOLD, threshold_for

    assert threshold_for([0.001] * 10) == MIN_THRESHOLD  # silent room: floor
    assert threshold_for([0.01] * 10) == pytest.approx(0.03)  # 3x the fan noise
    assert threshold_for([0.5] * 10) == MAX_THRESHOLD  # very loud: ceiling
    # One loud click among quiet chunks doesn't raise the threshold.
    assert threshold_for([0.004] * 19 + [0.5]) == pytest.approx(0.012)


def test_vocabulary_is_added_to_the_prompt() -> None:
    from jarvis.voice.stt import with_vocabulary

    assert with_vocabulary("Hey Jarvis.", " KIIT, Sumistha ,, ") == "Hey Jarvis. KIIT, Sumistha."
    assert with_vocabulary("Hey Jarvis.", "") == "Hey Jarvis."


def test_heard_log_saves_each_transcription(tmp_path: Path) -> None:
    from datetime import datetime

    from jarvis.voice.heard_log import logged

    log = tmp_path / "data" / "heard.log"
    texts = iter(["Hey Jarvis", ""])
    transcribe = logged(
        lambda _a: next(texts), "wake", log, now=lambda: datetime(2026, 12, 2, 22, 57)
    )
    audio = np.zeros(1, dtype=np.float32)
    assert transcribe(audio) == "Hey Jarvis"
    assert transcribe(audio) == ""  # nothing heard: nothing written
    assert log.read_text(encoding="utf-8") == "2026-12-02 22:57:00\twake\tHey Jarvis\n"


# ----- smart listening: neural voice detector and volume boost -----


def test_utterance_can_use_a_custom_speech_judge() -> None:
    # Very quiet chunks (0.003) still count when the judge says "that's a voice".
    levels = [0.0, 0.003, 0.003, 0.0, 0.0, 0.0]
    voice = iter([False, True, True, False, False, False])
    chunks = iter(chunks_of(levels))
    detector = SilenceDetector(threshold=0.1, silence_seconds=0.3, chunk_seconds=0.1)

    audio = collect_utterance(
        lambda: next(chunks), detector, preroll_chunks=1, is_speech=lambda _c: next(voice)
    )

    assert audio is not None
    assert len(audio) == 10 * 6  # 1 pre-roll + 2 speech + 3 quiet


def test_louder_boosts_soft_audio_but_not_loud_audio() -> None:
    from jarvis.voice.recorder import MAX_GAIN, louder

    soft = np.array([0.09, -0.045], dtype=np.float32)
    assert louder(soft) == pytest.approx([0.9, -0.45])
    whisper = np.array([0.001], dtype=np.float32)
    assert louder(whisper) == pytest.approx([0.001 * MAX_GAIN])  # capped
    loud = np.array([0.95], dtype=np.float32)
    assert louder(loud) == pytest.approx([0.95])  # never turned down
    silence = np.zeros(3, dtype=np.float32)
    assert louder(silence).tolist() == [0.0, 0.0, 0.0]


class FakeVadSession:
    """Stands in for the Silero network: returns the next probability, counts its state."""

    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities = iter(probabilities)
        self.inputs: list[tuple[int, ...]] = []

    def run(self, _outputs: None, feeds: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
        self.inputs.append(feeds["input"].shape)
        h = feeds["h"] + 1  # the "memory" changes every call
        return np.array([[next(self.probabilities)]]), h, feeds["c"]


def test_neural_detector_starts_at_half_and_keeps_going_above_a_third() -> None:
    from jarvis.voice.vad import NeuralVoiceDetector

    # One window per chunk: 0.4 (not yet), 0.6 (start), 0.4 (still talking), 0.2 (stop)
    session = FakeVadSession([0.4, 0.6, 0.4, 0.2])
    detect = NeuralVoiceDetector(session)
    chunk = np.zeros(512, dtype=np.float32)

    assert [detect(chunk) for _ in range(4)] == [False, True, True, False]
    assert session.inputs == [(1, 64 + 512)] * 4  # each window with 64 samples of context


def test_neural_detector_reads_every_window_and_carries_its_memory() -> None:
    from jarvis.voice.vad import NeuralVoiceDetector

    session = FakeVadSession([0.1, 0.9, 0.2])
    detect = NeuralVoiceDetector(session)
    assert detect.probability(np.zeros(1536, dtype=np.float32)) == pytest.approx(0.9)
    assert float(detect._h[0, 0, 0]) == 3.0  # memory passed along all 3 windows
    detect.reset()
    assert float(detect._h[0, 0, 0]) == 0.0


def test_real_neural_detector_ignores_background_hiss() -> None:
    from jarvis.voice.vad import load_voice_detector

    detect = load_voice_detector()
    assert detect is not None
    hiss = np.random.default_rng(0).normal(0, 0.02, 1536).astype(np.float32)
    assert not any(detect(hiss) for _ in range(10))


# ----- choosing the wake word -----


def test_any_configured_name_wakes_jarvis() -> None:
    names = ("jarvis", "alexa")
    assert find_wake_word("Hello Alexa, open YouTube", names) == "open YouTube"
    assert find_wake_word("hello jarvis", names) == ""
    assert find_wake_word("Hello Alexis", ("jarvis",)) is None  # not a configured name
    assert find_wake_word("hello there", names) is None


def test_wake_prompt_lists_every_name() -> None:
    from jarvis.voice.stt import wake_prompt

    assert wake_prompt(("jarvis",)) == "Hello Jarvis."
    assert wake_prompt(("jarvis", "alexa")) == "Hello Jarvis. Hey Alexa."


def test_wake_names_come_from_settings() -> None:
    from jarvis.config import Settings

    assert Settings(wake_words=" Jarvis, ALEXA ,").wake_names == ("jarvis", "alexa")
    assert Settings(wake_words="").wake_names == ("jarvis",)


def test_wake_word_source_uses_the_configured_names() -> None:
    audio = np.zeros(1, dtype=np.float32)
    source = wake_word(
        listen_quietly=lambda: audio,
        quick_transcribe=lambda _a: "Hello Alexa, play music",
        listen=lambda: audio,
        transcribe=lambda _a: "Hello Alexa, play music.",
        names=("alexa",),
    )
    heard = source(lambda _text: None)
    assert heard is not None and heard.text == "play music."


# ----- mic-test -----


def test_meter_line_shows_loudness_and_voice() -> None:
    from jarvis.voice.mic_test import BAR_WIDTH, meter_line

    line = meter_line(0.05, 0.92, speaking=True)
    assert "#" * (BAR_WIDTH // 2) + "-" * (BAR_WIDTH // 2) in line
    assert "0.050" in line and "voice 0.92 TALKING" in line
    assert "#" * BAR_WIDTH in meter_line(0.9, 0.1, speaking=False)  # bar never overflows


def test_metered_judge_keeps_the_answer_and_draws_the_meter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from jarvis.voice.mic_test import metered

    judge = metered(lambda _c: True, lambda: 0.75)
    assert judge(np.full(10, 0.02, dtype=np.float32)) is True
    assert "voice 0.75 TALKING" in capsys.readouterr().out


def test_meter_line_fits_a_narrow_window() -> None:
    from jarvis.voice.mic_test import meter_line

    assert len(meter_line(0.5, 0.99, speaking=True)) < 60


def test_a_wave_wakes_jarvis_without_the_name() -> None:
    said: list[str] = []
    waves = iter([False, True])
    source = wake_word(
        listen_quietly=lambda: None,  # nobody is talking
        quick_transcribe=lambda _a: "",
        listen=lambda: np.zeros(1, dtype=np.float32),
        transcribe=lambda _a: "What's the weather?",
        woken=lambda: next(waves),
    )
    heard = source(said.append)
    assert said == ["Yes?"]
    assert heard is not None and heard.text == "What's the weather?"


class Segment:
    def __init__(self, text: str, no_speech_prob: float, avg_logprob: float) -> None:
        self.text, self.no_speech_prob, self.avg_logprob = text, no_speech_prob, avg_logprob


def test_confident_text_drops_guesses_made_in_noise() -> None:
    from jarvis.voice.stt import confident_text

    segments = [
        Segment(" Hello Jarvis.", no_speech_prob=0.9, avg_logprob=-0.2),  # probably no speech
        Segment(" Hello Jarvis.", no_speech_prob=0.1, avg_logprob=-1.5),  # mostly guessing
        Segment(" Hello Jarvis, play music.", no_speech_prob=0.1, avg_logprob=-0.3),
    ]
    assert confident_text(segments) == "Hello Jarvis, play music."
    assert confident_text(segments[:2]) == ""


# ----- recording your voice for fine-tuning -----


def test_sentences_are_unique_and_cover_the_wake_word() -> None:
    from jarvis.voice.training import SENTENCES

    assert len(SENTENCES) == len(set(SENTENCES)) >= 100
    assert sum("Jarvis" in sentence for sentence in SENTENCES) >= 15


def test_wav_round_trip_keeps_the_sound(tmp_path: Path) -> None:
    from jarvis.voice.training import read_wav, write_wav

    audio = np.sin(np.linspace(0, 100, 16_000)).astype(np.float32) * 0.5
    write_wav(tmp_path / "a.wav", np.append(audio, [2.0, -2.0]).astype(np.float32))
    back = read_wav(tmp_path / "a.wav")
    assert back.size == audio.size + 2
    assert np.allclose(back[:-2], audio, atol=1e-4)
    assert back[-2] == pytest.approx(1.0) and back[-1] == pytest.approx(-1.0)  # clipped


def test_metadata_round_trip_and_pending(tmp_path: Path) -> None:
    from jarvis.voice.training import Clip, load_clips, next_file_name, pending, save_clips

    assert load_clips(tmp_path) == []
    assert next_file_name([]) == "clips/0001.wav"
    clips = [Clip("clips/0001.wav", "Hello, Jarvis.", 'hello "service"')]
    save_clips(tmp_path, clips)
    assert load_clips(tmp_path) == clips
    assert pending(("Hello, Jarvis.", "Open YouTube."), clips) == ["Open YouTube."]
    assert next_file_name(clips) == "clips/0002.wav"


class FakeRecorderIO:
    def __init__(self, keys: list[str], recordings: list[Audio | None]) -> None:
        self.keys = keys
        self.recordings = recordings
        self.output: list[str] = []

    def ask(self, _prompt: str) -> str:
        return self.keys.pop(0)

    def record(self) -> Audio | None:
        return self.recordings.pop(0)


def test_record_session_saves_redoes_skips_and_resumes(tmp_path: Path) -> None:
    import zipfile

    from jarvis.voice.record_voice import Recorder, record_session
    from jarvis.voice.training import load_clips, read_wav

    second = np.full(16_000, 0.1, dtype=np.float32)
    sentences = ("Hello Jarvis.", "Open YouTube.", "Volume up.")
    fake = FakeRecorderIO(
        # 1st: record, nothing heard -> try again, record, redo, record, keep.
        # 2nd: skip. 3rd: quit.
        keys=["", "", "r", "", "s", "q"],
        recordings=[None, second, second * 2],
    )
    io = Recorder(
        ask=fake.ask,
        record=fake.record,
        transcribe=lambda _a: "hello service",
        say=fake.output.append,
    )
    folder = tmp_path / "voice"
    assert record_session(folder, io, sentences) == 1
    clips = load_clips(folder)
    assert [(c.file_name, c.text, c.heard) for c in clips] == [
        ("clips/0001.wav", "Hello Jarvis.", "hello service")
    ]
    assert np.allclose(
        read_wav(folder / "clips/0001.wav"),
        0.2,
        atol=1e-3,
    )  # the redo was kept, not the first take
    with zipfile.ZipFile(tmp_path / "voice-dataset.zip") as archive:
        assert sorted(archive.namelist()) == ["clips/0001.wav", "metadata.csv"]
    assert "2 sentences left" in fake.output[-1]

    # Running again starts at the first sentence that is still missing.
    fake2 = FakeRecorderIO(keys=["", ""], recordings=[second])
    io2 = Recorder(ask=fake2.ask, record=fake2.record, say=fake2.output.append)
    assert record_session(folder, io2, sentences[:2]) == 1
    assert any('"Open YouTube."' in line for line in fake2.output)
    assert [c.file_name for c in load_clips(folder)] == ["clips/0001.wav", "clips/0002.wav"]
    assert "All done" in fake2.output[-1]


def test_voice_chat_can_share_its_speaker() -> None:
    """Reminders speak through the same queue as answers, so voices never overlap."""
    from jarvis.voice.background import BackgroundSpeaker

    spoken: list[str] = []
    shared = BackgroundSpeaker(spoken.append)
    shared.say("Reminder: stretch.")  # e.g. from the reminder thread
    agent = Agent(FakeModel(), MemoryStore(":memory:"))
    source = push_to_talk(lambda: None, transcribe=lambda _a: "", wait_for_turn=lambda: "q")
    assert voice_chat(agent, source, speak=lambda _t: None, speaker=shared) == 0
    assert spoken == ["Reminder: stretch.", "Jarvis online."]

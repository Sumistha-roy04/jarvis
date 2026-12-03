"""Where Jarvis's requests come from: push-to-talk or the "Hey Jarvis" wake word.

Both are "request sources": functions the voice loop calls to get the next
thing you said. The loop doesn't care how it was heard. That keeps each part
small and lets us test the wake word without a microphone.

How the wake word works
-----------------------
Dedicated wake-word engines (like the ones in smart speakers) run a tiny
neural network on every 80 ms of audio. The free one we tried, openWakeWord,
can't be installed on Python 3.12 Linux (our CI), so we use a simpler, fully
free approach that is easy to understand:

1. The microphone stays on; whenever someone speaks, that sentence is cut out
   (the same silence detector as push-to-talk).
2. Transcribe it with a small, fast Whisper model, told in advance that
   "Hey Jarvis" is a likely phrase.
3. If a word in the text is close to "Jarvis", wake up. Anything said after the name is the
   request, so "Hey Jarvis, play lo-fi music" works in one breath. Then the
   same audio is transcribed again with the bigger, more accurate model.
4. If you only said "Jarvis", it answers "Yes?" and listens for the request.

The trade-off: it uses more CPU while people are talking nearby, because every
sentence it hears gets transcribed. Nothing is ever sent off the laptop.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from jarvis.voice.recorder import Audio

QUIT_WORDS = {"q", "quit", "exit"}

# A "word" for wake-word matching: letters and apostrophes.
_WORD = re.compile(r"[A-Za-z']+")
# How close a word must be to "jarvis" (1.0 = identical). Speech-to-text often
# writes the name slightly wrong: "jervis" (0.83) and "javis" (0.91) pass. Words
# that only sound a bit alike stay out: "charvis" (0.77), "davis" (0.73),
# "travis" (0.67), "service" (0.62). Higher = fewer accidental wake-ups.
SIMILAR_ENOUGH = 0.8


# The names Jarvis answers to. Change them in .env: JARVIS_WAKE_WORDS=jarvis,alexa
DEFAULT_NAMES = ("jarvis",)


def sounds_like(word: str, name: str) -> bool:
    """True if one written word is probably the given name."""
    word = word.lower().removesuffix("'s").strip("'")
    return SequenceMatcher(None, word, name.lower()).ratio() >= SIMILAR_ENOUGH


def sounds_like_jarvis(word: str) -> bool:
    """True if one written word is probably the name "Jarvis"."""
    return sounds_like(word, "jarvis")


@dataclass(frozen=True)
class Heard:
    """One thing the user said, and how long speech-to-text took."""

    text: str
    stt_seconds: float = 0.0


# A request source gets a `say` function (to answer "Yes?") and returns what was
# heard, Heard("") if nothing usable was heard, or None to quit.
Say = Callable[[str], None]
RequestSource = Callable[[Say], Heard | None]
Listen = Callable[[], Audio | None]
Transcribe = Callable[[Audio], str]
# Tells the on-screen orb what Jarvis is doing: "listening", "thinking", "speaking", "idle".
OnState = Callable[[str], None]


def _ignore(_state: str) -> None:
    pass


def find_wake_word(text: str, names: tuple[str, ...] = DEFAULT_NAMES) -> str | None:
    """Return what was said after the name ('' if nothing), or None if no wake word.

    Each word is compared with each name by similarity (difflib), so small
    spelling mistakes by speech-to-text still wake Jarvis up. A greeting in
    front ("hey", "hello") is optional: only the name matters.
    """
    for match in _WORD.finditer(text):
        if any(sounds_like(match.group(), name) for name in names):
            return text[match.end() :].lstrip(" ,.!?;:-").strip()
    return None


def _nothing() -> None:
    pass


def _timed(transcribe: Transcribe, audio: Audio) -> Heard:
    started = time.perf_counter()
    text = transcribe(audio)
    if not text:
        print("(I couldn't make that out)")
    return Heard(text, time.perf_counter() - started)


def push_to_talk(
    listen: Listen,
    transcribe: Transcribe,
    wait_for_turn: Callable[[], str] = lambda: input("\n[Enter] to talk, q to quit > "),
    on_state: OnState = _ignore,
    flush: Callable[[], None] = _nothing,
) -> RequestSource:
    """Press Enter, then speak."""

    def next_request(say: Say) -> Heard | None:
        try:
            if wait_for_turn().strip().lower() in QUIT_WORDS:
                return None
        except (EOFError, KeyboardInterrupt):
            return None
        print("listening...")
        on_state("listening")
        flush()  # only what you say after pressing Enter
        audio = listen()
        if audio is None:
            print("(I didn't hear anything)")
            on_state("idle")
            return Heard("")
        on_state("thinking")
        return _timed(transcribe, audio)

    return next_request


def wake_word(
    listen_quietly: Listen,
    quick_transcribe: Transcribe,
    listen: Listen,
    transcribe: Transcribe,
    on_state: OnState = _ignore,
    flush: Callable[[], None] = _nothing,
    names: tuple[str, ...] = DEFAULT_NAMES,
    woken: Callable[[], bool] = lambda: False,
) -> RequestSource:
    """Wait for the name, then take the request (said together or after "Yes?").

    `flush` throws away audio the microphone heard meanwhile, so Jarvis never
    listens to its own voice (its last answer, or its "Yes?").
    `woken` is another way to wake up, e.g. a hand wave seen by the webcam;
    it's checked every time `listen_quietly` returns.
    """

    def take_request(say: Say) -> Heard:
        """The name was said (or a wave seen) on its own: answer "Yes?" and listen."""
        on_state("listening")
        say("Yes?")
        flush()
        print("listening...")
        request = listen()
        if request is None:
            print("(I didn't hear anything)")
            on_state("idle")
            return Heard("")
        on_state("thinking")
        return _timed(transcribe, request)

    def next_request(say: Say) -> Heard | None:
        called = " or ".join(f"'Hello {name.title()}'" for name in names)
        print(f"\n(waiting for {called}...  Ctrl+C to quit)")
        flush()
        try:
            while True:
                audio = listen_quietly()
                if woken():
                    print("(woken by a wave)")
                    return take_request(say)
                if audio is None:
                    continue  # silence: keep waiting
                said = quick_transcribe(audio)
                rest = find_wake_word(said, names)
                if rest is None:
                    # Someone spoke, but not to Jarvis. Show what was heard, so a
                    # misheard name ("Hey Travis") is easy to spot in the log.
                    if said:
                        print(f"(heard: {said!r} - no wake word)")
                    continue
                if rest:
                    # Request in the same breath: re-read it with the accurate model.
                    on_state("thinking")
                    heard = _timed(transcribe, audio)
                    return Heard(find_wake_word(heard.text, names) or heard.text, heard.stt_seconds)
                return take_request(say)
        except KeyboardInterrupt:
            return None

    return next_request

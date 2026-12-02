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

1. Record whenever someone speaks (the same silence detector as push-to-talk).
2. Transcribe it with the *tiny* Whisper model (fast: well under a second).
3. If the text contains "Jarvis", wake up. Anything said after the name is the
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

from jarvis.voice.recorder import Audio

QUIT_WORDS = {"q", "quit", "exit"}

# "Jarvis" plus a few ways speech-to-text commonly mishears it.
_WAKE = re.compile(
    r"\b(?:hey|hi|hello|ok|okay|yo)?[\s,]*(?:jarvis|jarvas|jarviz|jervis|javis|charvis)\b[\s,.!?]*",
    re.IGNORECASE,
)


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


def find_wake_word(text: str) -> str | None:
    """Return what was said after "Jarvis" ('' if nothing), or None if no wake word."""
    match = _WAKE.search(text)
    if match is None:
        return None
    return text[match.end() :].strip()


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
) -> RequestSource:
    """Wait for "Hey Jarvis", then take the request (said together or after "Yes?")."""

    def next_request(say: Say) -> Heard | None:
        print("\n(waiting for 'Hey Jarvis'...  Ctrl+C to quit)")
        try:
            while True:
                audio = listen_quietly()
                if audio is None:
                    continue  # silence: keep waiting
                said = quick_transcribe(audio)
                rest = find_wake_word(said)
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
                    return Heard(find_wake_word(heard.text) or heard.text, heard.stt_seconds)
                on_state("listening")
                say("Yes?")
                print("listening...")
                request = listen()
                if request is None:
                    print("(I didn't hear anything)")
                    on_state("idle")
                    return Heard("")
                on_state("thinking")
                return _timed(transcribe, request)
        except KeyboardInterrupt:
            return None

    return next_request

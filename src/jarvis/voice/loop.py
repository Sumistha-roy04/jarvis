"""The voice conversation loop.

Every piece (listen, transcribe, speak) is passed in as a function. The real
app passes the microphone, Whisper and the Windows voice; tests pass fakes.
This is called dependency injection, and it is why we can test voice code on
a server with no microphone or speakers.
"""

import time
from collections.abc import Callable

from jarvis.core.agent import Agent
from jarvis.core.llm import OllamaError, describe_stats
from jarvis.voice.recorder import Audio

STOP_WORDS = {"exit", "quit", "stop", "goodbye", "bye"}


def voice_chat(
    agent: Agent,
    listen: Callable[[], Audio | None],
    transcribe: Callable[[Audio], str],
    speak: Callable[[str], None],
    wait_for_turn: Callable[[], str] = lambda: input("\n[Enter] to talk, q to quit > "),
) -> int:
    """Push-to-talk: press Enter, speak, Jarvis answers out loud."""
    speak("Jarvis online.")
    while True:
        try:
            if wait_for_turn().strip().lower() in {"q", "quit", "exit"}:
                return 0
        except (EOFError, KeyboardInterrupt):
            return 0

        print("listening...")
        audio = listen()
        if audio is None:
            print("(I didn't hear anything)")
            continue
        started = time.perf_counter()
        text = transcribe(audio)
        heard_in = time.perf_counter() - started
        if not text:
            print("(I couldn't make that out)")
            continue
        print(f"you > {text}")
        if text.lower().strip(" .!?") in STOP_WORDS:
            speak("Goodbye.")
            return 0

        started = time.perf_counter()
        try:
            answer = agent.reply(text)
        except OllamaError as exc:
            print(f"[error] {exc}")
            speak("Sorry, I can't reach my brain right now.")
            continue
        for used in agent.last_tool_calls:
            print(f"         [tool] {used}")
        print(f"jarvis > {answer}")
        thought_in = time.perf_counter() - started
        print(f"         (speech-to-text {heard_in:.1f}s, thinking {thought_in:.1f}s)")
        if details := describe_stats(agent.last_stats):
            print(f"         ({details})")
        speak(answer)

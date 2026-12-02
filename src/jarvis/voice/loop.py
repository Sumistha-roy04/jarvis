"""The voice conversation loop.

Every piece (listen, transcribe, speak) is passed in as a function. The real
app passes the microphone, Whisper and the Windows voice; tests pass fakes.
This is called dependency injection, and it is why we can test voice code on
a server with no microphone or speakers.

Jarvis starts talking before it has finished thinking: the answer streams in
from the model, is cut into sentences, and each sentence is spoken on a
background thread while the model writes the next one.
"""

import time
from collections.abc import Callable

from jarvis.core.agent import Agent
from jarvis.core.llm import OllamaError, describe_stats
from jarvis.voice.background import BackgroundSpeaker
from jarvis.voice.recorder import Audio
from jarvis.voice.sentences import SentenceSplitter

STOP_WORDS = {"exit", "quit", "stop", "goodbye", "bye"}


def voice_chat(
    agent: Agent,
    listen: Callable[[], Audio | None],
    transcribe: Callable[[Audio], str],
    speak: Callable[[str], None],
    wait_for_turn: Callable[[], str] = lambda: input("\n[Enter] to talk, q to quit > "),
) -> int:
    """Push-to-talk: press Enter, speak, Jarvis answers out loud."""
    speaker = BackgroundSpeaker(speak)

    def say_now(text: str) -> None:
        speaker.say(text)
        speaker.wait()

    say_now("Jarvis online.")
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
            say_now("Goodbye.")
            return 0

        try:
            answer, first_words_after, total = answer_out_loud(agent, text, speaker)
        except OllamaError as exc:
            speaker.wait()
            print(f"[error] {exc}")
            say_now("Sorry, I can't reach my brain right now.")
            continue

        for used in agent.last_tool_calls:
            print(f"         [tool] {used}")
        print(f"jarvis > {answer}")
        print(
            f"         (speech-to-text {heard_in:.1f}s, "
            f"started speaking after {first_words_after:.1f}s, full answer {total:.1f}s)"
        )
        if details := describe_stats(agent.last_stats):
            print(f"         ({details})")
        # Don't listen again while Jarvis is still talking, or it would hear itself.
        speaker.wait()


def answer_out_loud(
    agent: Agent, text: str, speaker: BackgroundSpeaker
) -> tuple[str, float, float]:
    """Stream the answer into the speaker sentence by sentence.

    Returns the full answer, the seconds until the first sentence was handed to
    the speaker, and the seconds until the whole answer was written.
    """
    started = time.perf_counter()
    first_words_at: list[float] = []

    def on_sentence(sentence: str) -> None:
        if not first_words_at:
            first_words_at.append(time.perf_counter() - started)
        speaker.say(sentence)

    splitter = SentenceSplitter(on_sentence)
    answer = agent.reply(text, on_text=splitter.feed)
    splitter.flush()
    if not first_words_at:  # nothing was streamed, e.g. the "stuck" fallback answer
        on_sentence(answer)
    return answer, first_words_at[0], time.perf_counter() - started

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
from jarvis.voice.sentences import SentenceSplitter
from jarvis.voice.wake import OnState, RequestSource

STOP_WORDS = {"exit", "quit", "stop", "goodbye", "bye"}


def voice_chat(
    agent: Agent,
    next_request: RequestSource,
    speak: Callable[[str], None],
    on_state: OnState | None = None,
    speaker: BackgroundSpeaker | None = None,
) -> int:
    """Get a request (push-to-talk or wake word), answer it out loud, repeat.

    `on_state` hears what Jarvis is doing, for the on-screen orb. Pass your own
    `speaker` to share it with other threads (reminders speak through it too, so
    two voices never talk over each other: the queue puts them in line).
    """
    show = on_state or (lambda _state: None)
    speaker = speaker or BackgroundSpeaker(speak)

    def say_now(text: str) -> None:
        speaker.say(text)
        speaker.wait()

    say_now("Jarvis online.")
    while True:
        heard = next_request(say_now)
        if heard is None:
            return 0
        text = heard.text
        if not text:
            show("idle")
            continue  # the request source already said what went wrong
        print(f"you > {text}")
        if text.lower().strip(" .!?") in STOP_WORDS:
            show("speaking")
            say_now("Goodbye.")
            show("idle")
            return 0
        heard_in = heard.stt_seconds

        show("thinking")
        try:
            answer, first_words_after, total = answer_out_loud(
                agent, text, speaker, on_first_words=lambda: show("speaking")
            )
        except OllamaError as exc:
            speaker.wait()
            print(f"[error] {exc}")
            say_now("Sorry, I can't reach my brain right now.")
            show("idle")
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
        show("idle")


def answer_out_loud(
    agent: Agent,
    text: str,
    speaker: BackgroundSpeaker,
    on_first_words: Callable[[], None] = lambda: None,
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
            on_first_words()
        speaker.say(sentence)

    splitter = SentenceSplitter(on_sentence)
    answer = agent.reply(text, on_text=splitter.feed)
    splitter.flush()
    if not first_words_at:  # nothing was streamed, e.g. the "stuck" fallback answer
        on_sentence(answer)
    return answer, first_words_at[0], time.perf_counter() - started

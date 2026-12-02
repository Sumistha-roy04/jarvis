"""Write down everything speech-to-text heard, so mistakes can be found and fixed.

Each line of data/heard.log is: time, which model ("wake" or "request"), text.
Read it after a day of use: words that come out wrong again and again
belong in JARVIS_VOCABULARY in your .env. Nothing leaves your laptop.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from jarvis.voice.recorder import Audio

Transcribe = Callable[[Audio], str]


def logged(
    transcribe: Transcribe,
    kind: str,
    path: Path,
    now: Callable[[], datetime] = datetime.now,
) -> Transcribe:
    """Wrap a transcriber so every result is also appended to a log file.

    This is the "decorator" idea: the new function does the same job as the
    old one, plus one extra thing, and nobody using it has to change.
    """

    def wrapper(audio: Audio) -> str:
        text = transcribe(audio)
        if text:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as log:
                log.write(f"{now():%Y-%m-%d %H:%M:%S}\t{kind}\t{text}\n")
        return text

    return wrapper

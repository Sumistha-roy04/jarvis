"""Text-to-speech with pyttsx3, which uses the voices built into Windows (SAPI5).

Fully offline and needs no downloads. Before speaking we clean the text:
markdown symbols and long links sound terrible when read out loud.
"""

import re
from typing import Any

_LINK = re.compile(r"https?://\S+")
_MARKDOWN = re.compile(r"[*_`#>|]+")
_SPACES = re.compile(r"\s+")


def clean_for_speech(text: str) -> str:
    """'**Hi!** See https://x.com' -> 'Hi! See the link on screen'."""
    text = _LINK.sub("the link on screen", text)
    text = _MARKDOWN.sub("", text)
    return _SPACES.sub(" ", text).strip()


class Speaker:
    def __init__(self, rate: int = 180) -> None:
        import pyttsx3

        self._engine: Any = pyttsx3.init()
        self._engine.setProperty("rate", rate)

    def __call__(self, text: str) -> None:
        self._engine.say(clean_for_speech(text))
        self._engine.runAndWait()

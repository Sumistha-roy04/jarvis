"""Text-to-speech, fully offline.

On Windows we call the built-in System.Speech engine through PowerShell.
We used pyttsx3 at first, but on Windows it often goes silent after the first
sentence (its event loop doesn't restart), so replies printed but weren't
spoken. Starting a fresh PowerShell speech process for every reply avoids
that, and needs nothing extra installed.

On other systems we fall back to pyttsx3, creating a new engine each time
for the same reason.

Before speaking we clean the text: markdown symbols and long links sound
terrible when read out loud.
"""

import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

_LINK = re.compile(r"https?://\S+")
_MARKDOWN = re.compile(r"[*_`#>|]+")
_SPACES = re.compile(r"\s+")

# The text arrives on standard input, never inside the command itself, so
# quotes or symbols in a reply can't break (or inject into) the PowerShell code.
_POWERSHELL_SPEAK = (
    "$text = [Console]::In.ReadToEnd(); "
    "Add-Type -AssemblyName System.Speech; "
    "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$voice.Rate = {rate}; "
    "$voice.Speak($text)"
)

Runner = Callable[..., Any]


def clean_for_speech(text: str) -> str:
    """'**Hi!** See https://x.com' -> 'Hi! See the link on screen'."""
    text = _LINK.sub("the link on screen", text)
    text = _MARKDOWN.sub("", text)
    return _SPACES.sub(" ", text).strip()


def windows_rate(words_per_minute: int) -> int:
    """System.Speech uses a -10..10 scale where 0 is about 180 words per minute."""
    return max(-10, min(10, round((words_per_minute - 180) / 20)))


class WindowsSpeaker:
    def __init__(self, rate: int = 180, run: Runner = subprocess.run) -> None:
        self._command = [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            _POWERSHELL_SPEAK.format(rate=windows_rate(rate)),
        ]
        self._run = run

    def __call__(self, text: str) -> None:
        spoken = clean_for_speech(text)
        if spoken:
            self._run(self._command, input=spoken, text=True, encoding="utf-8", check=False)


class Pyttsx3Speaker:
    def __init__(self, rate: int = 180) -> None:
        self._rate = rate

    def __call__(self, text: str) -> None:
        import pyttsx3

        engine: Any = pyttsx3.init()
        engine.setProperty("rate", self._rate)
        engine.say(clean_for_speech(text))
        engine.runAndWait()
        engine.stop()


def Speaker(rate: int = 180) -> Callable[[str], None]:  # noqa: N802 - reads like a class
    """Pick the most reliable speech engine for this operating system."""
    if sys.platform == "win32":
        return WindowsSpeaker(rate)
    return Pyttsx3Speaker(rate)

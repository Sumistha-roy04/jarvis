"""Text-to-speech, fully offline.

On Windows we talk to the built-in speech engine (SAPI) directly, inside
Jarvis's own process, through COM (the way Windows programs call each other).
We used pyttsx3 at first, but its event loop often goes silent after the first
sentence. Then we started a PowerShell process per sentence, but when Jarvis
runs hidden (autostart), Windows can refuse to start new programs from it
("Access is denied"), so Jarvis heard you but stayed silent. Speaking in our
own process avoids both problems and is faster too. PowerShell stays as a
backup, started by its full path.

On other systems we fall back to pyttsx3, creating a new engine each time
for the same reason.

Before speaking we clean the text: markdown symbols and long links sound
terrible when read out loud.
"""

import logging
import os
import re
import subprocess
import sys
import threading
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
Speak = Callable[[str], None]

log = logging.getLogger(__name__)


def powershell_path() -> str:
    """Full path to Windows PowerShell, so Windows never has to search for it."""
    windows = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return os.path.join(windows, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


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
            powershell_path(),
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


class SapiSpeaker:
    """Speaks with Windows' SAPI voice directly, no extra process.

    COM objects belong to the thread that created them, and Jarvis speaks on a
    background thread, so each thread creates its own voice (thread-local).
    """

    def __init__(self, rate: int = 180, create_voice: Callable[[], Any] | None = None) -> None:
        self._rate = windows_rate(rate)
        self._create_voice = create_voice or _sapi_voice
        self._local = threading.local()

    def __call__(self, text: str) -> None:
        spoken = clean_for_speech(text)
        if not spoken:
            return
        voice = getattr(self._local, "voice", None)
        if voice is None:
            voice = self._create_voice()
            voice.Rate = self._rate
            self._local.voice = voice
        voice.Speak(spoken)


def _sapi_voice() -> Any:
    import comtypes  # installed with pyttsx3 on Windows
    import comtypes.client

    comtypes.CoInitialize()  # once per thread, before using COM
    return comtypes.client.CreateObject("SAPI.SpVoice")


class FirstWorking:
    """Try speech engines in order; if one fails, switch to the next for good."""

    def __init__(self, *engines: Speak) -> None:
        self._engines = list(engines)

    def __call__(self, text: str) -> None:
        while self._engines:
            try:
                self._engines[0](text)
                return
            except Exception as error:  # noqa: BLE001 - any engine failure: try the next
                if len(self._engines) == 1:
                    raise
                log.warning("speech engine failed (%s), switching to the next one", error)
                self._engines.pop(0)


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
        return FirstWorking(SapiSpeaker(rate), WindowsSpeaker(rate))
    return Pyttsx3Speaker(rate)

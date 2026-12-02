"""Speech-to-text with faster-whisper, a fast version of OpenAI's Whisper model.

The model (about 150 MB for base.en) downloads automatically the first time
and is cached, then everything runs offline on your CPU.
"""

import logging
import os
import warnings
from typing import Any

from jarvis.voice.recorder import Audio


def quiet_model_downloads() -> None:
    """Hide harmless Hugging Face download warnings (no token, no symlinks on Windows).

    Real errors still show; only these known, noisy warnings are silenced.
    """
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")


# Words Jarvis hears often. Whisper reads this "prompt" before your audio, like a
# hint: names in it (Jarvis, YouTube, WhatsApp) are much more likely to be
# written correctly instead of as similar-sounding words.
REQUEST_PROMPT = (
    "Hey Jarvis, open YouTube and play lo-fi music. Open WhatsApp, Spotify, Chrome, "
    "Notepad. What's the weather in Bhubaneswar? Volume up, take a screenshot."
)
WAKE_PROMPT = "Hey Jarvis."


def wake_prompt(names: tuple[str, ...]) -> str:
    """Tell Whisper which names to expect, e.g. "Hello Jarvis. Hey Alexa." """
    greetings = ("Hello", "Hey")
    return " ".join(f"{greetings[i % 2]} {name.title()}." for i, name in enumerate(names))


def with_vocabulary(prompt: str, vocabulary: str) -> str:
    """Add your own words (names, places, apps) to Whisper's hint.

    Whisper only looks at the last ~220 tokens of the prompt, so keep the list
    to the words it actually gets wrong.
    """
    words = ", ".join(word.strip() for word in vocabulary.split(",") if word.strip())
    return f"{prompt} {words}." if words else prompt


class Transcriber:
    """Turns audio into text.

    beam_size is how many guesses Whisper keeps while reading: 1 is fastest,
    5 is more accurate (it can go back on a wrong word). The wake word uses 1
    (speed matters, it runs on everything it hears), requests use 5.
    """

    def __init__(
        self,
        model_size: str = "base.en",
        prompt: str | None = None,
        beam_size: int = 1,
        vad_filter: bool = True,
    ) -> None:
        quiet_model_downloads()
        from faster_whisper import WhisperModel

        # int8 = smaller, faster numbers; accurate enough for speech on a laptop CPU.
        self._model: Any = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.prompt = prompt
        self.beam_size = beam_size
        self.vad_filter = vad_filter

    def __call__(self, audio: Audio) -> str:
        segments, _info = self._model.transcribe(
            audio,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            initial_prompt=self.prompt,
            # Don't let one misheard sentence steer the next one.
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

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


class Transcriber:
    def __init__(self, model_size: str = "base.en") -> None:
        quiet_model_downloads()
        from faster_whisper import WhisperModel

        # int8 = smaller, faster numbers; accurate enough for speech on a laptop CPU.
        self._model: Any = WhisperModel(model_size, device="cpu", compute_type="int8")

    def __call__(self, audio: Audio) -> str:
        segments, _info = self._model.transcribe(audio, beam_size=1, vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments).strip()

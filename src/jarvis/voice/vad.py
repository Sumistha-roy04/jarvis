"""A small neural network that hears the difference between a voice and noise.

Loudness alone is a poor judge: a soft voice is quieter than a fan, and a door
slam is louder than speech. Silero VAD (voice activity detection) is a tiny
network (about 2 MB) trained on thousands of hours of speech and noise. It
reads 32 ms of audio at a time and says how likely it is that someone is
talking (0.0 to 1.0). It ships with faster-whisper, so it costs nothing extra,
and it needs well under 1 ms per chunk on a laptop CPU.

Why a voice is "sticky" here (hysteresis): we start counting it as speech
above 0.5, but only stop below 0.35. Without that gap, a voice that hovers
around 0.5 would flicker on and off and cut your sentence in half.
"""

from typing import Any

import numpy as np

from jarvis.voice.recorder import Audio

WINDOW = 512  # samples the network reads at once (32 ms at 16 kHz)
CONTEXT = 64  # samples of the previous window it also looks at
START_SPEAKING = 0.5
KEEP_SPEAKING = 0.35


class NeuralVoiceDetector:
    """Says, chunk by chunk, whether someone is talking.

    The network has a memory (its "state": h and c) that we carry from one
    chunk to the next, so it understands a stream of audio instead of
    unrelated pieces.
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self.speaking = False
        self.last_probability = 0.0
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self.speaking = False

    def probability(self, chunk: Audio) -> float:
        """Highest "someone is talking" probability in this chunk."""
        usable = len(chunk) - len(chunk) % WINDOW
        best = 0.0
        for start in range(0, usable, WINDOW):
            window = chunk[start : start + WINDOW]
            batch = np.concatenate([self._context, window])[np.newaxis, :]
            output, self._h, self._c = self._session.run(
                None, {"input": batch, "h": self._h, "c": self._c}
            )
            self._context = window[-CONTEXT:]
            best = max(best, float(np.asarray(output).ravel()[0]))
        return best

    def __call__(self, chunk: Audio) -> bool:
        needed = KEEP_SPEAKING if self.speaking else START_SPEAKING
        self.last_probability = self.probability(chunk)
        self.speaking = self.last_probability >= needed
        return self.speaking


def load_voice_detector() -> NeuralVoiceDetector | None:
    """Load Silero VAD from faster-whisper. None if it can't (then loudness is used)."""
    try:
        from faster_whisper.vad import get_vad_model

        return NeuralVoiceDetector(get_vad_model().session)
    except Exception as error:  # an optional upgrade must never stop Jarvis
        print(f"(neural voice detector unavailable, using loudness: {error})")
        return None

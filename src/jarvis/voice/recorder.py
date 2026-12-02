"""Record from the microphone until the speaker goes quiet.

Audio is a stream of numbers (samples). 16,000 samples per second is what
Whisper expects. We read it in small chunks and measure each chunk's loudness
(RMS, the root mean square of the samples). Once you've started talking and
then stay quiet for a moment, recording stops. This simple idea is called
voice activity detection (VAD).
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 16_000
CHUNK_SECONDS = 0.1

Audio = npt.NDArray[np.float32]


def rms(chunk: Audio) -> float:
    """Loudness of a chunk: 0.0 is silence, around 0.02+ is normal speech."""
    return float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0


@dataclass
class SilenceDetector:
    """Decides when to stop recording, one chunk at a time. Pure logic, easy to test."""

    threshold: float = 0.015  # louder than this counts as speech
    silence_seconds: float = 1.2  # stop after this much quiet once speech started
    max_seconds: float = 15.0  # never record longer than this
    wait_seconds: float = 6.0  # give up if nobody speaks at all
    chunk_seconds: float = CHUNK_SECONDS

    def __post_init__(self) -> None:
        self.heard_speech = False
        # Count whole chunks rather than adding up 0.1 + 0.1 + ...: floating-point
        # sums drift (0.1 * 3 is 0.30000000000000004), integers don't.
        self._quiet_chunks = 0
        self._chunks = 0

    def _to_chunks(self, seconds: float) -> int:
        return round(seconds / self.chunk_seconds)

    def feed(self, loudness: float) -> bool:
        """Add one chunk's loudness. Returns True when recording should stop."""
        self._chunks += 1
        if loudness >= self.threshold:
            self.heard_speech = True
            self._quiet_chunks = 0
        elif self.heard_speech:
            self._quiet_chunks += 1

        if self._chunks >= self._to_chunks(self.max_seconds):
            return True
        if not self.heard_speech:
            return self._chunks >= self._to_chunks(self.wait_seconds)
        return self._quiet_chunks >= self._to_chunks(self.silence_seconds)


def record(detector: SilenceDetector | None = None) -> Audio | None:
    """Record one utterance. Returns None if nobody spoke."""
    import sounddevice as sd  # imported here so the rest of Jarvis works without a mic

    detector = detector or SilenceDetector()
    frames = int(SAMPLE_RATE * detector.chunk_seconds)
    chunks: list[Audio] = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while True:
            data, _overflowed = stream.read(frames)
            chunk: Audio = data[:, 0].copy()
            chunks.append(chunk)
            if detector.feed(rms(chunk)):
                break
    if not detector.heard_speech:
        return None
    return np.concatenate(chunks)

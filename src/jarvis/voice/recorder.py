"""Record from the microphone until the speaker goes quiet.

Audio is a stream of numbers (samples). 16,000 samples per second is what
Whisper expects. We read it in small chunks and measure each chunk's loudness
(RMS, the root mean square of the samples). Once you've started talking and
then stay quiet for a moment, recording stops. This simple idea is called
voice activity detection (VAD).
"""

import queue
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 16_000
# 96 ms = 1536 samples = exactly 3 windows of the neural voice detector (vad.py).
CHUNK_SECONDS = 0.096
PREROLL_CHUNKS = 5  # keep 0.5 s from just before you started talking

Audio = npt.NDArray[np.float32]
# Answers "is someone talking in this chunk?". Loudness by default, or a neural net.
IsSpeech = Callable[[Audio], bool]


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
        return self.feed_speech(loudness >= self.threshold)

    def feed_speech(self, speaking: bool) -> bool:
        """Add one chunk: was someone talking? Returns True when recording should stop."""
        self._chunks += 1
        if speaking:
            self.heard_speech = True
            self._quiet_chunks = 0
        elif self.heard_speech:
            self._quiet_chunks += 1

        if self._chunks >= self._to_chunks(self.max_seconds):
            return True
        if not self.heard_speech:
            return self._chunks >= self._to_chunks(self.wait_seconds)
        return self._quiet_chunks >= self._to_chunks(self.silence_seconds)


# Speech must be this many times louder than the room's background noise.
NOISE_MARGIN = 3.0
MIN_THRESHOLD = 0.008  # never so low that a fan or keyboard counts as talking
MAX_THRESHOLD = 0.08  # never so high that normal speech is missed


def threshold_for(noise_levels: list[float]) -> float:
    """Pick the "is someone talking?" loudness for this room.

    We listen to the room for a moment while nobody talks and take a high
    percentile (90%) of the noise, so one short click doesn't count. Speech must
    be NOISE_MARGIN times louder than that. A quiet room gets a low threshold
    (soft voices still count), a noisy room a higher one (the fan doesn't).
    """
    if not noise_levels:
        return SilenceDetector.threshold
    noise = float(np.percentile(noise_levels, 90))
    return min(MAX_THRESHOLD, max(MIN_THRESHOLD, noise * NOISE_MARGIN))


def collect_utterance(
    next_chunk: Callable[[], Audio],
    detector: SilenceDetector | None = None,
    preroll_chunks: int = PREROLL_CHUNKS,
    is_speech: IsSpeech | None = None,
) -> Audio | None:
    """Collect one utterance from a stream of chunks. Returns None if nobody spoke.

    Before you start talking, we keep only the last few quiet chunks (the
    "pre-roll"). When speech begins, they are kept too, so the first sound of
    your first word ("H" of "Hey") isn't cut off. Pure logic: tests feed it
    fake chunks instead of a microphone.
    """
    detector = detector or SilenceDetector()
    before: deque[Audio] = deque(maxlen=preroll_chunks)
    chunks: list[Audio] = []
    while True:
        chunk = next_chunk()
        stop = detector.feed_speech(
            is_speech(chunk) if is_speech else rms(chunk) >= detector.threshold
        )
        if detector.heard_speech:
            if not chunks:
                chunks.extend(before)
            chunks.append(chunk)
        else:
            before.append(chunk)
        if stop:
            break
    if not detector.heard_speech:
        return None
    return np.concatenate(chunks)


TARGET_PEAK = 0.9
MAX_GAIN = 30.0


def louder(audio: Audio) -> Audio:
    """Turn a soft recording up, so you never have to shout.

    Like a volume knob: multiply every sample so the loudest one reaches 0.9
    (1.0 is the maximum). The boost is capped at 30x, so a nearly silent
    recording doesn't turn into loud hiss, and loud audio is never turned down.
    30x is enough for someone talking from across a room.
    """
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak == 0.0:
        return audio
    gain = min(MAX_GAIN, TARGET_PEAK / peak)
    return audio * gain if gain > 1.0 else audio


class Microphone:
    """A microphone that stays on the whole time.

    Opening a microphone takes a moment, and while Whisper is busy reading one
    recording, nobody is listening. Anything you say in that gap is lost, which
    is why you had to repeat "Hey Jarvis". Here the sound card keeps writing
    chunks into a queue on its own thread (a callback), so nothing is missed:
    the next recording simply starts with what is already waiting.
    """

    def __init__(self) -> None:
        import sounddevice as sd  # imported here so the rest of Jarvis works without a mic

        self._chunks: queue.Queue[Audio] = queue.Queue()
        self.is_speech: IsSpeech | None = None  # None = judge by loudness
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=int(SAMPLE_RATE * CHUNK_SECONDS),
            callback=self._on_audio,
        )
        self._stream.start()

    def _on_audio(self, data: Any, _frames: int, _time: Any, _status: Any) -> None:
        # Runs on the sound card's thread: just copy the chunk and hand it over.
        self._chunks.put(data[:, 0].copy())

    def calibrate(self, seconds: float = 1.5) -> float:
        """Listen to the room (please stay quiet) and return a speech threshold."""
        self.flush()
        levels = [rms(self.next_chunk()) for _ in range(round(seconds / CHUNK_SECONDS))]
        return threshold_for(levels)

    def next_chunk(self) -> Audio:
        """Wait for the next 96 ms of sound.

        On Windows, Ctrl+C can't interrupt a queue that waits forever, so we
        wait in short steps: between steps Python notices Ctrl+C and stops.
        """
        while True:
            try:
                return self._chunks.get(timeout=0.2)
            except queue.Empty:
                continue

    def flush(self) -> None:
        """Throw away what was heard so far (for example Jarvis's own voice)."""
        while True:
            try:
                self._chunks.get_nowait()
            except queue.Empty:
                return

    def record(self, detector: SilenceDetector | None = None, flush: bool = False) -> Audio | None:
        """Record one utterance. Returns None if nobody spoke."""
        if flush:
            self.flush()
        audio = collect_utterance(self.next_chunk, detector, is_speech=self.is_speech)
        return None if audio is None else louder(audio)

"""`jarvis mic-test`: see what Jarvis hears, live, to find why it doesn't wake.

It shows two numbers for every 96 ms of sound:

- loudness: how strong the signal from the microphone is
- voice: the neural detector's "someone is talking" probability (0 to 1)

and after each sentence, the text the wake model heard and whether it
contains a wake word. That splits the problem in three:

1. loudness stays near 0 while you talk  -> the mic is muted, too quiet,
   or Windows uses another microphone.
2. loudness moves but voice stays low    -> the voice detector misses you.
3. voice goes high but the text is wrong -> speech-to-text mishears the name.
"""

from collections.abc import Callable

from jarvis.voice.recorder import Audio, IsSpeech, rms

BAR_WIDTH = 20  # short enough for one line in a narrow window


def meter_line(loudness: float, voice: float, speaking: bool) -> str:
    """One line of the live meter, e.g. '######---- 0.031 voice 0.92 TALKING'."""
    filled = min(BAR_WIDTH, round(loudness / 0.1 * BAR_WIDTH))  # 0.1 fills the bar
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)
    state = "TALKING" if speaking else "quiet  "
    return f"{bar} {loudness:.3f} voice {voice:.2f} {state}"


def metered(is_speech: IsSpeech, probability: Callable[[], float]) -> IsSpeech:
    """Wrap a speech judge so every chunk also redraws the live meter line."""

    def judge(chunk: Audio) -> bool:
        speaking = is_speech(chunk)
        print("\r" + meter_line(rms(chunk), probability(), speaking), end="", flush=True)
        return speaking

    return judge

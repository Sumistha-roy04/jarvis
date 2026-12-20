"""`jarvis record-voice`: read sentences aloud and save them for fine-tuning.

The loop only talks to the outside world through the functions it is given
(ask for a key, record, transcribe, play), so tests can drive it with fakes.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jarvis.voice.recorder import Audio
from jarvis.voice.training import (
    SENTENCES,
    Clip,
    load_clips,
    make_zip,
    next_file_name,
    pending,
    save_clips,
    seconds_of,
    write_wav,
)

MIN_SECONDS = 0.4  # shorter than this was a click or a cough, not a sentence

INTRO = """\
Let's teach Whisper your voice. You'll read {count} short sentences ({left} left).

Tips:
  * Sit where you normally use Jarvis, with the same microphone.
  * Speak the way you normally talk to Jarvis. No need to be extra clear:
    Whisper should learn how you *really* sound.
  * Read the sentence exactly as written. If you stumble, press r to redo it.
  * You can stop any time with q. Run the command again to carry on.
"""


@dataclass
class Recorder:
    """What the loop needs from the outside world."""

    ask: Callable[[str], str]  # show a prompt, return what was typed
    record: Callable[[], Audio | None]  # record one sentence (None = heard nothing)
    transcribe: Callable[[Audio], str] | None = None  # what today's Whisper hears
    play: Callable[[Audio], None] | None = None  # play a clip back
    say: Callable[[str], None] = print
    sample_rate: int = 16_000


def record_session(folder: Path, io: Recorder, sentences: tuple[str, ...] = SENTENCES) -> int:
    """Walk through every sentence not recorded yet. Returns how many were saved."""
    clips = load_clips(folder)
    todo = pending(sentences, clips)
    io.say(INTRO.format(count=len(sentences), left=len(todo)))
    saved = 0
    for number, sentence in enumerate(todo, start=len(sentences) - len(todo) + 1):
        io.say(f'\n[{number}/{len(sentences)}]   "{sentence}"')
        choice = io.ask("  Enter = record, s = skip, q = quit > ").strip().lower()
        if choice == "q":
            break
        if choice == "s":
            continue
        taken = take(io)
        if taken is None:  # quit while recording
            break
        audio, heard = taken
        name = next_file_name(clips)
        write_wav(folder / name, audio, io.sample_rate)
        clips.append(Clip(name, sentence, heard))
        save_clips(folder, clips)  # saved after every clip: nothing is lost on a crash
        saved += 1
    io.say(summary(folder, clips, len(sentences)))
    return saved


def take(io: Recorder) -> tuple[Audio, str] | None:
    """Record one sentence until you keep it: (audio, what Whisper heard).

    None if you chose to quit.
    """
    while True:
        io.say("  Recording... speak now (it stops by itself when you pause).")
        audio = io.record()
        if audio is None or audio.size < MIN_SECONDS * io.sample_rate:
            io.say("  I didn't hear anything. Let's try again.")
            if io.ask("  Enter = try again, q = quit > ").strip().lower() == "q":
                return None
            continue
        seconds = audio.size / io.sample_rate
        heard = io.transcribe(audio) if io.transcribe else ""
        # Seeing today's mistakes shows you exactly what fine-tuning should fix.
        io.say(f"  ({seconds:.1f} s) Whisper today heard: {heard!r}")
        while True:
            options = "Enter = keep, r = redo, " + ("p = play back, " if io.play else "")
            choice = io.ask(f"  {options}q = quit > ").strip().lower()
            if choice == "p" and io.play:
                io.play(audio)
                continue
            break
        if choice == "q":
            return None
        if choice == "r":
            continue
        return audio, heard


def summary(folder: Path, clips: list[Clip], total: int) -> str:
    minutes = seconds_of(folder, clips) / 60
    left = total - len({clip.text for clip in clips})
    lines = [f"\nRecorded {len(clips)} clips ({minutes:.1f} minutes of your voice)."]
    if clips:
        zipped = make_zip(folder, folder.parent / "voice-dataset.zip")
        lines.append(f"Packed for Colab: {zipped}")
    if left > 0:
        lines.append(f"{left} sentences left. Run 'uv run jarvis record-voice' to carry on.")
    else:
        lines.append("All done! Next: upload the zip to the Colab notebook (see the README).")
    return "\n".join(lines)

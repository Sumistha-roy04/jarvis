"""Record your own voice so Whisper can be fine-tuned to it.

Whisper learned English from thousands of hours of other people. It has never
heard *you*: your accent, your speed, how you say "Jarvis" or "Bhubaneswar".
Fine-tuning means showing it a small set of examples (your voice + the exact
words you said) and letting it adjust a little, the way a new friend gets used
to how you talk.

This file holds the pure logic (sentences, saving clips, packing a zip), so it
can be tested without a microphone. `jarvis record-voice` in main.py drives it.

The folder it builds is the standard "audio folder" layout that Hugging Face
datasets understand:

    data/voice/
        metadata.csv        file_name,text,heard   (one row per clip)
        clips/0001.wav      16 kHz, mono, 16-bit
        clips/0002.wav
"""

import csv
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jarvis.voice.recorder import SAMPLE_RATE, Audio

# What you will read aloud. A good set covers what Jarvis must hear right:
# the wake phrase (many times, said different ways), the fast-lane commands,
# app and place names, and some everyday questions so Whisper doesn't forget
# normal speech. Edit or add your own lines freely; already recorded lines are
# matched by their text, so changing a line just means it gets recorded again.
SENTENCES: tuple[str, ...] = (
    # --- the wake phrase, alone and with a request ---
    "Hello Jarvis.",
    "Hey Jarvis.",
    "Jarvis.",
    "Hello Jarvis, are you there?",
    "Hey Jarvis, wake up.",
    "Hello Jarvis, open YouTube.",
    "Hey Jarvis, what's the time?",
    "Jarvis, volume up.",
    "Hello Jarvis, play some music.",
    "Hey Jarvis, take a screenshot.",
    "Okay Jarvis, lock my laptop.",
    "Jarvis, can you hear me?",
    # --- opening apps and websites ---
    "Open YouTube.",
    "Open WhatsApp.",
    "Open Spotify.",
    "Open Chrome.",
    "Open Notepad.",
    "Open the calculator.",
    "Open Gmail.",
    "Open GitHub.",
    "Open Instagram.",
    "Open LinkedIn.",
    "Open ChatGPT.",
    "Open Netflix.",
    "Open Amazon.",
    "Open Wikipedia.",
    "Open Google.",
    "Open File Explorer.",
    "Open Microsoft Word.",
    "Open Visual Studio Code.",
    # --- media and laptop control ---
    "Volume up.",
    "Volume down.",
    "Turn the volume up.",
    "Lower the volume.",
    "Mute.",
    "Unmute the sound.",
    "Pause the video.",
    "Resume the music.",
    "Next song.",
    "Skip this video.",
    "Previous track.",
    "Skip the ad.",
    "Take a screenshot.",
    "Lock the screen.",
    # --- YouTube and music ---
    "Play lo-fi music on YouTube.",
    "Play Arijit Singh songs.",
    "Play the latest MrBeast video.",
    "Search YouTube for Python tutorials.",
    "Play relaxing rain sounds.",
    "Play some Bollywood music.",
    # --- calls and messages ---
    "Call Mom.",
    "Call Dad on WhatsApp.",
    "Call my brother.",
    "Add a new contact.",
    # --- weather, time and facts ---
    "What's the weather in Bhubaneswar?",
    "Will it rain tomorrow in Kolkata?",
    "What's the temperature in Delhi right now?",
    "What time is it?",
    "What's today's date?",
    "What day is it today?",
    "Who is the Prime Minister of India?",
    "Tell me about the Taj Mahal.",
    "Search Wikipedia for Rabindranath Tagore.",
    "Search the web for the best laptops under fifty thousand rupees.",
    "What is fifteen percent of two thousand four hundred?",
    "What is the square root of one hundred forty four?",
    "Convert one hundred dollars to rupees.",
    # --- memory ---
    "Remember that my exam is on Friday.",
    "What do you remember about me?",
    "Forget my last note.",
    "Remind me to drink water.",
    # --- everyday conversation ---
    "Good morning, Jarvis.",
    "Good night.",
    "Thank you, Jarvis.",
    "How are you today?",
    "Tell me a joke.",
    "Explain machine learning in simple words.",
    "What should I eat for dinner tonight?",
    "Give me a quick summary of the news.",
    "How do I make a cup of masala chai?",
    "What is the capital of Australia?",
    "Write a short poem about the monsoon.",
    "Help me plan my study schedule for this week.",
    "What's the difference between a list and a tuple in Python?",
    "Translate good morning into Hindi.",
    "How many kilometres is it from Bhubaneswar to Puri?",
    "Set a timer for ten minutes.",
    "Stop.",
    "Never mind.",
    "Yes, please.",
    "No, thank you.",
    # --- longer, natural sentences (Whisper learns your rhythm from these) ---
    "I want to listen to something calm while I study for my exams.",
    "Can you open Chrome and search for cheap flights to Bangalore?",
    "Please turn the volume down a little, it's too loud.",
    "I'm going out for a walk, so lock the laptop.",
    "Jarvis, what's the weather like in Bhubaneswar this evening?",
    "My name is Sumi and I'm building you on my HP laptop.",
    "I study at KIIT in Bhubaneswar.",
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore.",
    "Python, Ollama, Whisper and faster-whisper all run on my CPU.",
)


@dataclass(frozen=True)
class Clip:
    """One recorded sentence: the audio file and what was said in it."""

    file_name: str  # relative to the dataset folder, e.g. "clips/0001.wav"
    text: str  # what you were asked to say: the "right answer" Whisper learns
    heard: str = ""  # what today's Whisper heard, to compare before and after


def metadata_path(folder: Path) -> Path:
    return folder / "metadata.csv"


def load_clips(folder: Path) -> list[Clip]:
    """Read metadata.csv. An empty list if nothing was recorded yet."""
    path = metadata_path(folder)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [
            Clip(row["file_name"], row["text"], row.get("heard") or "")
            for row in csv.DictReader(file)
        ]


def save_clips(folder: Path, clips: list[Clip]) -> None:
    """Write metadata.csv.

    It is written to a temporary file first and then swapped in, so a crash
    halfway through never leaves a broken file behind.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = metadata_path(folder)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file_name", "text", "heard"])
        for clip in clips:
            writer.writerow([clip.file_name, clip.text, clip.heard])
    temporary.replace(path)


def pending(sentences: tuple[str, ...], clips: list[Clip]) -> list[str]:
    """Sentences not recorded yet, in order.

    This is what makes recording resumable: stop any time, run the command
    again, and it carries on where you left off.
    """
    done = {clip.text for clip in clips}
    return [sentence for sentence in sentences if sentence not in done]


def next_file_name(clips: list[Clip]) -> str:
    """clips/0001.wav, clips/0002.wav, ... never reusing a number."""
    stems = [Path(clip.file_name).stem for clip in clips]
    used = [int(stem) for stem in stems if stem.isdigit()]
    return f"clips/{max(used, default=0) + 1:04d}.wav"


def write_wav(path: Path, audio: Audio, sample_rate: int = SAMPLE_RATE) -> None:
    """Save audio as a normal WAV file (16-bit, mono) that any tool can open.

    Our samples are decimals from -1.0 to 1.0. WAV stores whole numbers from
    -32768 to 32767, so we scale up and round. Anything outside -1..1 is
    clipped first, so a loud peak can't wrap around into a loud crack.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)  # 2 bytes = 16 bits per sample
        file.setframerate(sample_rate)
        file.writeframes(samples.tobytes())


def read_wav(path: Path) -> Audio:
    """The opposite of write_wav: back to decimals from -1.0 to 1.0."""
    with wave.open(str(path), "rb") as file:
        raw = file.readframes(file.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32767)


def seconds_of(folder: Path, clips: list[Clip]) -> float:
    """Total recorded time, so you can see how much data you have."""
    total = 0.0
    for clip in clips:
        path = folder / clip.file_name
        if path.exists():
            with wave.open(str(path), "rb") as file:
                total += file.getnframes() / file.getframerate()
    return total


def make_zip(folder: Path, destination: Path) -> Path:
    """Pack metadata.csv and every clip into one zip, ready to upload to Colab."""
    clips = load_clips(folder)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(metadata_path(folder), "metadata.csv")
        for clip in clips:
            archive.write(folder / clip.file_name, clip.file_name)
    return destination

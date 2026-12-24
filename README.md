<div align="center">

<img src="docs/orb.png" alt="The Jarvis orb while listening, thinking and speaking" width="100%" />

# Jarvis

**A free, private voice assistant that lives on your own laptop. Say "Hey Jarvis" to ask questions, play music, open apps or remember things.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A7b-000000?logo=ollama&logoColor=white)
![Whisper](https://img.shields.io/badge/Speech--to--text-faster--whisper-412991)
![SQLite](https://img.shields.io/badge/SQLite-memory-003B57?logo=sqlite&logoColor=white)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)
[![CI](https://github.com/Sumistha-roy04/jarvis/actions/workflows/ci.yml/badge.svg)](https://github.com/Sumistha-roy04/jarvis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<sub>No paid APIs. The language model runs locally through <a href="https://ollama.com">Ollama</a>.</sub>

</div>

## 📑 Table of contents

- [Features](#-features)
- [Tech stack](#️-tech-stack)
- [Architecture](#️-architecture)
- [Getting started](#-getting-started)
- [Usage](#-usage)
- [Settings](#-settings)
- [Teach Jarvis your voice](#️-teach-jarvis-your-voice)
- [Testing](#-testing)
- [Project structure](#-project-structure)
- [Roadmap](#️-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

| Area | What you get |
|---|---|
| **Voice** | Push-to-talk or hands-free with the "Hey Jarvis" wake word. Answers are spoken sentence by sentence while the model is still writing |
| **Text chat** | The same assistant in your terminal, with `/` commands |
| **Memory** | Conversation history and saved facts in a local SQLite database |
| **Answers** | Time, calculator, weather (Open-Meteo), web search (DuckDuckGo) and Wikipedia |
| **Laptop control** | Play YouTube, open apps and websites, change the volume, control media, take screenshots, lock the screen |
| **Reminders and timers** | "Remind me to call Mom at 5 pm", "Set a timer for 10 minutes". Saved on disk, so they survive a restart |
| **Daily briefing** | "Good morning, Jarvis" tells you the time, date, weather and today's reminders |
| **Calls** | "Call Mom" opens WhatsApp or Windows Phone Link for a saved contact |
| **Hand gestures** | Optional webcam controls: wave to wake, thumb up or down for volume, fist to pause, peace sign for the next song |
| **On-screen orb** | Shows whether Jarvis is listening, thinking or speaking |
| **Start with Windows** | Runs hidden at login if you turn it on |
| **Your own voice model** | Record your voice and fine-tune Whisper on a free Colab GPU |

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| Language model | Ollama, `qwen2.5:7b` by default |
| Speech | faster-whisper, Silero voice detection, pyttsx3 |
| Gestures | MediaPipe and OpenCV (optional install) |
| Core | Python 3.12, pydantic-settings, httpx, SQLite |
| Testing and tooling | pytest, ruff, mypy (strict), pre-commit, uv, GitHub Actions |

## 🏗️ Architecture

```mermaid
flowchart LR
    V[Voice<br/>wake word + Whisper] --> A[Agent core<br/>prompt + tool loop]
    T[Text chat] --> A
    A <--> O[Ollama<br/>local model]
    A <--> M[(SQLite<br/>history + facts)]
    A --> F[Tools<br/>Python functions]
    A --> S[Speech + orb]
```

The core never depends on the interfaces, so a new front end plugs in without changing it.

## 🚀 Getting started

### Prerequisites

- Windows, for voices, laptop control and autostart
- About 5 GB of free disk space for the model
- A microphone for voice mode

### Install

```powershell
# 1. Install tools (once)
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Ollama.Ollama -e

# 2. Download the model (about 4.7 GB)
ollama pull qwen2.5:7b

# 3. Get the code and install dependencies
git clone https://github.com/Sumistha-roy04/jarvis.git
cd jarvis
uv sync

# 4. Check your setup
uv run jarvis doctor
```

## 💡 Usage

| Command | What it does |
|---|---|
| `uv run jarvis chat` | Type to Jarvis |
| `uv run jarvis voice` | Press Enter, speak, hear the answer |
| `uv run jarvis voice --wake --orb` | Hands-free, with the orb on screen |
| `uv run jarvis voice --wake --gestures` | Hands-free, plus hand gestures (run `uv sync --extra gestures` first) |
| `uv run jarvis gestures --show` | Only the hand controls, with a camera preview |
| `uv run jarvis contact add Mom +911234567890` | Save a contact to call |
| `uv run jarvis mic-test` | See what the microphone and wake word hear |
| `uv run jarvis autostart on` | Start hidden at every login (`off` to undo) |

**Things to try:** "What's the weather in Kolkata?", "What is 18% of 2450?", "Who was Rabindranath Tagore?", "Search the latest news about ISRO", "Play lo-fi music on YouTube", "Open Notepad", "Take a screenshot".

**Reminders and timers:** "Remind me to drink water in 20 minutes", "Remind me tomorrow at 9 am to submit the form", "Set a timer for 5 minutes", "What are my reminders?", "How much time is left?", "Cancel the timer", "Good morning, Jarvis" (your daily briefing). Jarvis says the reminder out loud when it is due. If Jarvis was off at that moment, it tells you about it as soon as it starts again.

**In text chat:** `/remember my exam is on Friday`, `/facts`, `/forget 1`, `/clear`, `/tools` and `/help`.

## 🔐 Settings

Everything is optional. Copy [`.env.example`](.env.example) to `.env` to change a value. The most useful ones:

| Variable | Default | Description |
|---|---|---|
| `JARVIS_MODEL` | `qwen2.5:7b` | Ollama model to use. Pull it first |
| `JARVIS_WHISPER_MODEL` | `base.en` | Speech-to-text model, or a folder with your fine-tuned one |
| `JARVIS_WAKE_WORDS` | `jarvis` | Names that wake Jarvis, comma-separated |
| `JARVIS_VOCABULARY` | empty | Your own words, so they are spelled right |
| `JARVIS_SILENCE_SECONDS` | `1.0` | How long a pause ends your turn |
| `JARVIS_SPEECH_RATE` | `180` | Speaking speed in words per minute |
| `JARVIS_CALL_APP` | `whatsapp` | `whatsapp` or `phone` |
| `JARVIS_HOME_CITY` | empty | Your city, for the weather in the daily briefing, e.g. `Kolkata` |
| `JARVIS_GESTURES` | `false` | Turn on hand gestures in voice mode |
| `JARVIS_DATA_DIR` | `data` | Where the memory database, contacts and reminders live |

## 🎙️ Teach Jarvis your voice

Normal Whisper has never heard you. In about 15 minutes you can record your voice and
train a copy of Whisper on it for free, so Jarvis mishears you less.

1. **Record** about 100 short sentences (resumable: press `q` to stop, run it again to go on):

   ```powershell
   uv run jarvis record-voice
   ```

   Clips are saved in `data\voice\` and packed into `data\voice-dataset.zip`.
2. **Train** on a free Colab GPU:
   [open the notebook in Colab](https://colab.research.google.com/github/Sumistha-roy04/jarvis/blob/main/notebooks/finetune_whisper.ipynb),
   choose *Runtime → Change runtime type → T4 GPU*, run the cells in order, upload the zip
   when asked. It shows the word error rate before and after, and downloads `my-whisper.zip`.
3. **Use it**: unzip into `data\models\my-whisper` and add to `.env`:

   ```
   JARVIS_WHISPER_MODEL=data/models/my-whisper
   ```

Remove that line to go back to normal Whisper. Your recordings stay on your laptop and in
your own Colab session; `data/` is never committed to git.

## 🧪 Testing

```powershell
uv run pytest               # tests with coverage
uv run ruff check .         # lint
uv run ruff format .        # format
uv run mypy                 # strict type check
uv run pre-commit install   # run the checks on every commit
```

GitHub Actions runs lint, format, type check and tests on every pull request and every push to `main`.

## 📁 Project structure

```
jarvis/
├── src/jarvis/
│   ├── main.py       # command-line entry point
│   ├── config.py     # typed settings
│   ├── startup.py    # start with Windows
│   ├── core/         # model client, agent loop, direct commands
│   ├── tools/        # one module per skill
│   ├── memory/       # SQLite storage
│   ├── voice/        # wake word, speech-to-text, text-to-speech, voice recording
│   ├── gestures/     # webcam hand controls
│   ├── ui/           # the orb
│   └── api/          # placeholder for the web chat
├── tests/            # pytest suite
├── notebooks/        # Colab notebook that fine-tunes Whisper
└── docs/
```

## 🗺️ Roadmap

**Done**
- ✅ Local model, text chat and long-term memory
- ✅ Tools for search, weather, maths and laptop control
- ✅ Wake word, streaming voice answers and the orb
- ✅ Hand gestures, contacts and start at login
- ✅ Whisper fine-tuning on your own voice
- ✅ Reminders, timers and a spoken daily briefing

**Planned**
- 🔲 Web chat interface (FastAPI)
- 🔲 Docker image

## 🤝 Contributing

1. Fork the repository
2. Create a branch: `git checkout -b feature/your-feature`
3. Run the checks in [Testing](#-testing)
4. Commit your changes, push the branch and open a pull request

Found a bug or have an idea? [Open an issue](https://github.com/Sumistha-roy04/jarvis/issues).

## 📄 License

[MIT](LICENSE)

---

<div align="center">

Built by <a href="https://github.com/Sumistha-roy04">Sumistha Roy</a>

⭐ Star this repo if you found it useful!

</div>

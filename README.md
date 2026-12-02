# Jarvis

[![CI](https://github.com/Sumistha-roy04/jarvis/actions/workflows/ci.yml/badge.svg)](https://github.com/Sumistha-roy04/jarvis/actions/workflows/ci.yml)

A free, private, voice-enabled AI assistant that runs entirely on your own laptop.
No paid APIs: the AI model runs locally through [Ollama](https://ollama.com).

> Status: **v0.5, voice.** Talk to Jarvis with your microphone; it remembers you, uses tools, and answers out loud.

## Features (roadmap)

- [x] Local AI model through Ollama (default: `qwen2.5:7b`)
- [x] `jarvis doctor` setup check and `jarvis chat` text chat
- [x] Long-term memory (SQLite): conversation history and `/remember` facts
- [x] Tool calling: time, calculator, weather (Open-Meteo), remember facts
- [x] Web search (DuckDuckGo), Wikipedia, open websites
- [x] Voice: push-to-talk, speech-to-text (faster-whisper), text-to-speech (Windows voices)
- [x] Fast voice: streaming answers, speaks sentence by sentence, model warm-up
- [x] Laptop control: play YouTube, open apps, volume and media keys, screenshots, lock
- [x] "Hey Jarvis" wake word (`jarvis voice --wake`)
- [x] Glowing on-screen orb that shows listening, thinking and speaking (`--orb`)
- [x] Starts hidden at Windows login (`jarvis autostart on`)

![The orb: listening, thinking, speaking](docs/orb.png)
- [ ] Web chat interface (FastAPI) and Docker image

## Architecture

```
 Voice interface        Text interface (CLI / web)
        \                    /
         +---- Agent core ---+        <- the brain: prompt, tool loop
         /        |          \
   Ollama model  Memory     Tools
   (local LLM)   (SQLite)   (Python functions)
```

The core never depends on the interfaces, so new front ends plug in without changing it.

## Quick start (Windows)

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

# 4. Check your setup, then chat
uv run jarvis doctor
uv run jarvis chat     # type to Jarvis
uv run jarvis voice    # talk to Jarvis: press Enter, speak, hear the answer
uv run jarvis voice --wake --orb   # hands-free: "Hey Jarvis, play lo-fi music"
uv run jarvis autostart on         # start hidden at every login (autostart off to undo)
```

Inside the chat, type `/help` for commands such as `/remember my exam is on Friday`, `/facts`, `/forget 1` and `/tools`. Try asking "What's the weather in Kolkata?", "What is 18% of 2450?", "Who was Rabindranath Tagore?", "Search the latest news about ISRO", "Play lo-fi music on YouTube", "Open Notepad" or "Take a screenshot".

Settings live in environment variables or a `.env` file. Copy `.env.example` to `.env` to change the model.

## Development

```powershell
uv run pytest          # tests
uv run ruff check .    # lint
uv run ruff format .   # auto-format
uv run mypy            # type check
uv run pre-commit install   # run the checks automatically on every commit
```

Every push runs the same checks on GitHub Actions (see `.github/workflows/ci.yml`).

## Project layout

```
src/jarvis/
  core/     the brain: model client, agent loop, prompts
  tools/    one module per skill
  memory/   SQLite storage
  voice/    wake word, speech-to-text, text-to-speech
  api/      FastAPI server and web page
  config.py typed settings
  main.py   command-line entry point
tests/      pytest tests
```

## License

MIT

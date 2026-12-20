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
- [x] Whisper fine-tuned on your own voice (`jarvis record-voice` + free Colab notebook)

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

## Teach Jarvis your voice (fine-tuning Whisper)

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
  voice/    wake word, speech-to-text, text-to-speech, voice recording for fine-tuning
  api/      FastAPI server and web page
  config.py typed settings
  main.py   command-line entry point
tests/      pytest tests
notebooks/  Colab notebook that fine-tunes Whisper on your voice
```

## License

MIT

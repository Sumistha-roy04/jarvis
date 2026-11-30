"""Command-line entry point.

uv run jarvis doctor   # check your setup
uv run jarvis chat     # simple text chat with the local model
"""

import argparse
import sys

from jarvis import __version__
from jarvis.config import get_settings
from jarvis.core.llm import OllamaClient, OllamaError

SYSTEM_PROMPT = (
    "You are Jarvis, a helpful, concise personal assistant running locally on the user's laptop."
)


def doctor(client: OllamaClient, model: str) -> int:
    """Print a setup checklist. Returns 0 if everything is ready, 1 otherwise."""
    report = client.health()
    if not report.reachable:
        print("[x] Ollama is not running. Open the Ollama app, then try again.")
        return 1
    print("[ok] Ollama is running")
    if not report.model_available:
        print(f"[x] Model '{model}' is not downloaded. Run: ollama pull {model}")
        return 1
    print(f"[ok] Model '{model}' is installed")
    print("Jarvis is ready.")
    return 0


def chat(client: OllamaClient) -> int:
    """A minimal chat loop. Step 3 replaces this with the full agent."""
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Jarvis is listening. Type 'exit' to quit.")
    while True:
        try:
            user_text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if user_text.lower() in {"exit", "quit"}:
            return 0
        if not user_text:
            continue
        history.append({"role": "user", "content": user_text})
        try:
            reply = client.chat(history)
        except OllamaError as exc:
            print(f"[error] {exc}")
            history.pop()
            continue
        history.append({"role": "assistant", "content": reply})
        print(f"jarvis > {reply}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="Your local AI assistant.")
    parser.add_argument("--version", action="version", version=f"jarvis {__version__}")
    parser.add_argument("command", choices=["doctor", "chat"], help="what to run")
    args = parser.parse_args(argv)

    settings = get_settings()
    client = OllamaClient(settings)
    if args.command == "doctor":
        return doctor(client, settings.model)
    return chat(client)


if __name__ == "__main__":
    sys.exit(main())

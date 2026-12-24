"""All of Jarvis's settings in one typed object.

Values come from (highest priority first):
1. Environment variables, e.g. JARVIS_MODEL=llama3.2:3b
2. A `.env` file in the project folder
3. The defaults written below

Keeping settings out of the code means you can switch models or servers
without editing Python, a rule real companies follow ("12-factor apps").
"""

from functools import lru_cache
from pathlib import Path

from pydantic import HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. Pydantic checks each value, so a typo fails loudly at startup."""

    model_config = SettingsConfigDict(env_prefix="JARVIS_", env_file=".env", extra="ignore")

    ollama_url: HttpUrl = HttpUrl("http://localhost:11434")
    model: str = "qwen2.5:7b"
    log_level: str = "WARNING"  # set to INFO to see every tool call
    request_timeout_s: float = 120.0
    keep_alive: str = "30m"  # how long Ollama keeps the model in memory between messages
    data_dir: Path = Path("data")  # where the memory database lives (git-ignored)
    history_limit: int = 20  # how many past messages are sent to the model each turn
    whisper_model: str = "base.en"  # speech-to-text size: tiny.en, base.en, small.en, ...
    speech_rate: int = 180  # text-to-speech words per minute
    silence_seconds: float = 1.0  # how long a pause ends your turn in voice mode
    wake_whisper_model: str = "base.en"  # small, fast model that only listens for "Jarvis"
    # Names that wake Jarvis, comma-separated, e.g. "jarvis,alexa" ("hey"/"hello" optional).
    wake_words: str = "jarvis"
    # Your own words, comma-separated, so speech-to-text spells them right.
    vocabulary: str = ""
    # Loudness that counts as speech. Empty = measure the room at start (recommended).
    mic_threshold: float | None = None

    gestures: bool = (
        False  # control Jarvis with hand gestures too (needs: uv sync --extra gestures)
    )
    call_app: str = "whatsapp"  # how "call Mom" calls: "whatsapp" or "phone" (Phone Link)
    # Your city, for the weather in the daily briefing ("Good morning, Jarvis"), e.g. Kolkata.
    home_city: str = ""

    @property
    def reminders_path(self) -> Path:
        return self.data_dir / "reminders.json"

    @property
    def contacts_path(self) -> Path:
        return self.data_dir / "contacts.json"

    @property
    def wake_names(self) -> tuple[str, ...]:
        names = tuple(n.strip().lower() for n in self.wake_words.split(",") if n.strip())
        return names or ("jarvis",)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them everywhere (cached)."""
    return Settings()

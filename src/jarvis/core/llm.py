"""A small client for the local Ollama server.

Ollama exposes a REST API on http://localhost:11434. We call it with httpx,
exactly like an app would call a cloud AI API, except it runs on your laptop.
API reference: https://github.com/ollama/ollama/blob/main/docs/api.md
"""

from dataclasses import dataclass

import httpx

from jarvis.config import Settings


class OllamaError(RuntimeError):
    """Raised when Ollama can't be reached or returns an error."""


@dataclass(frozen=True)
class HealthReport:
    """Result of checking that Ollama is running and the model is downloaded."""

    reachable: bool
    model_available: bool
    installed_models: list[str]


class OllamaClient:
    """Talks to Ollama. The httpx client is injectable so tests can fake the server."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        self._settings = settings
        self._http = http or httpx.Client(
            base_url=str(settings.ollama_url), timeout=settings.request_timeout_s
        )

    def health(self) -> HealthReport:
        """Check the server is up and list which models are installed."""
        try:
            response = self._http.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError:
            return HealthReport(reachable=False, model_available=False, installed_models=[])

        models = [m["name"] for m in response.json().get("models", [])]
        return HealthReport(
            reachable=True,
            model_available=self._settings.model in models,
            installed_models=models,
        )

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send a conversation and return the model's reply text.

        `messages` looks like [{"role": "user", "content": "Hello"}].
        Roles are "system" (instructions), "user" (you) and "assistant" (Jarvis).
        """
        payload = {"model": self._settings.model, "messages": messages, "stream": False}
        try:
            response = self._http.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Could not get a reply from Ollama: {exc}") from exc
        content: str = response.json()["message"]["content"]
        return content

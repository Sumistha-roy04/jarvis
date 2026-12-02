"""A small client for the local Ollama server.

Ollama exposes a REST API on http://localhost:11434. We call it with httpx,
exactly like an app would call a cloud AI API, except it runs on your laptop.
API reference: https://github.com/ollama/ollama/blob/main/docs/api.md
"""

from dataclasses import dataclass, field
from typing import Any

import httpx

from jarvis.config import Settings

# A chat message, e.g. {"role": "user", "content": "Hi"}. Tool messages carry extra keys,
# so the values are typed as Any.
Message = dict[str, Any]


class OllamaError(RuntimeError):
    """Raised when Ollama can't be reached or returns an error."""


@dataclass(frozen=True)
class HealthReport:
    """Result of checking that Ollama is running and the model is downloaded."""

    reachable: bool
    model_available: bool
    installed_models: list[str]


@dataclass(frozen=True)
class ToolCall:
    """The model asking us to run one of our Python functions."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResponse:
    """What the model sent back: either text, tool calls, or both."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: Message = field(default_factory=dict)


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

    def chat(self, messages: list[Message], tools: list[Message] | None = None) -> ChatResponse:
        """Send a conversation (and optionally the list of tools) and return the reply.

        `messages` looks like [{"role": "user", "content": "Hello"}].
        `tools` describes functions the model may ask us to call (see jarvis.tools).
        """
        payload: Message = {
            "model": self._settings.model,
            "messages": messages,
            "stream": False,
            # Keep the model loaded between messages. Loading 4.7 GB from disk takes
            # seconds, so unloading after Ollama's default 5 idle minutes makes the
            # next reply slow.
            "keep_alive": self._settings.keep_alive,
        }
        if tools:
            payload["tools"] = tools
        try:
            response = self._http.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Could not get a reply from Ollama: {exc}") from exc

        message: Message = response.json()["message"]
        calls = [
            ToolCall(name=c["function"]["name"], arguments=c["function"].get("arguments") or {})
            for c in message.get("tool_calls") or []
        ]
        return ChatResponse(
            content=message.get("content", ""), tool_calls=calls, raw_message=message
        )

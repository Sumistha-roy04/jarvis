"""A small client for the local Ollama server.

Ollama exposes a REST API on http://localhost:11434. We call it with httpx,
exactly like an app would call a cloud AI API, except it runs on your laptop.
API reference: https://github.com/ollama/ollama/blob/main/docs/api.md
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from jarvis.config import Settings

# A chat message, e.g. {"role": "user", "content": "Hi"}. Tool messages carry extra keys,
# so the values are typed as Any.
Message = dict[str, Any]

# Called with each new piece of text as the model writes it (streaming).
TextCallback = Callable[[str], None]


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


NS_PER_S = 1_000_000_000


@dataclass(frozen=True)
class ChatStats:
    """Where the time went in one model call, as reported by Ollama.

    A model works in two phases. First it *reads* the whole prompt (instructions,
    tool descriptions, history, your question). Then it *writes* the answer one
    token at a time. A token is a piece of a word, roughly 3/4 of an English word.
    """

    load_s: float = 0.0  # loading the model into memory (0 if it was already loaded)
    read_tokens: int = 0
    read_s: float = 0.0
    wrote_tokens: int = 0
    wrote_s: float = 0.0

    @classmethod
    def from_ollama(cls, data: Message) -> "ChatStats":
        """Ollama reports durations in nanoseconds; convert them to seconds."""
        return cls(
            load_s=data.get("load_duration", 0) / NS_PER_S,
            read_tokens=data.get("prompt_eval_count", 0),
            read_s=data.get("prompt_eval_duration", 0) / NS_PER_S,
            wrote_tokens=data.get("eval_count", 0),
            wrote_s=data.get("eval_duration", 0) / NS_PER_S,
        )


def describe_stats(calls: list[ChatStats]) -> str:
    """One line summary, e.g. 'model: 2 calls, read 1450 tokens (9.8s), wrote 40 (3.1s)'."""
    if not calls:
        return ""
    read = sum(c.read_tokens for c in calls)
    read_s = sum(c.read_s for c in calls)
    wrote = sum(c.wrote_tokens for c in calls)
    wrote_s = sum(c.wrote_s for c in calls)
    load_s = sum(c.load_s for c in calls)
    plural = "call" if len(calls) == 1 else "calls"
    line = (
        f"model: {len(calls)} {plural}, read {read} tokens ({read_s:.1f}s), "
        f"wrote {wrote} tokens ({wrote_s:.1f}s)"
    )
    if load_s >= 0.5:
        line += f", loading {load_s:.1f}s"
    return line


@dataclass(frozen=True)
class ChatResponse:
    """What the model sent back: either text, tool calls, or both."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: Message = field(default_factory=dict)
    stats: ChatStats = field(default_factory=ChatStats)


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

    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        on_text: TextCallback | None = None,
    ) -> ChatResponse:
        """Send a conversation (and optionally the list of tools) and return the reply.

        `messages` looks like [{"role": "user", "content": "Hello"}].
        `tools` describes functions the model may ask us to call (see jarvis.tools).
        `on_text`, if given, turns on streaming: it is called with each new piece of
        text as soon as the model writes it, so the voice can start talking early.
        """
        payload: Message = {
            "model": self._settings.model,
            "messages": messages,
            "stream": on_text is not None,
            # Keep the model loaded between messages. Loading it from disk takes
            # seconds, so unloading after Ollama's default 5 idle minutes makes the
            # next reply slow.
            "keep_alive": self._settings.keep_alive,
        }
        if tools:
            payload["tools"] = tools
        try:
            if on_text is None:
                response = self._http.post("/api/chat", json=payload)
                response.raise_for_status()
                data: Message = response.json()
            else:
                data = self._stream(payload, on_text)
        except httpx.HTTPError as exc:
            raise OllamaError(f"Could not get a reply from Ollama: {exc}") from exc

        message: Message = data["message"]
        calls = [
            ToolCall(name=c["function"]["name"], arguments=c["function"].get("arguments") or {})
            for c in message.get("tool_calls") or []
        ]
        return ChatResponse(
            content=message.get("content", ""),
            tool_calls=calls,
            raw_message=message,
            stats=ChatStats.from_ollama(data),
        )

    def _stream(self, payload: Message, on_text: TextCallback) -> Message:
        """Read a streamed reply: one JSON object per line, the last one has "done": true.

        We pass each text piece to `on_text` and rebuild the full message at the end,
        so the rest of Jarvis sees the same shape as a non-streamed reply.
        """
        parts: list[str] = []
        tool_calls: list[Message] = []
        final: Message = {}
        with self._http.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.strip():
                    continue
                chunk: Message = json.loads(line)
                if "error" in chunk:
                    raise OllamaError(f"Ollama reported an error: {chunk['error']}")
                piece = (chunk.get("message") or {}).get("content", "")
                if piece:
                    parts.append(piece)
                    on_text(piece)
                tool_calls.extend((chunk.get("message") or {}).get("tool_calls") or [])
                if chunk.get("done"):
                    final = chunk
        message: Message = {"role": "assistant", "content": "".join(parts)}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {**final, "message": message}

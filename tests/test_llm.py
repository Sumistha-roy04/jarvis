"""Tests for the Ollama client.

We never call a real Ollama server in tests. Instead httpx.MockTransport plays
the server: it receives the request and returns a canned response. Tests stay
fast, free and runnable on GitHub's CI machines, which have no model.
"""

import json

import httpx
import pytest

from jarvis.config import Settings
from jarvis.core.llm import OllamaClient, OllamaError, ToolCall


def make_client(handler: httpx.MockTransport) -> OllamaClient:
    settings = Settings(_env_file=None, model="qwen2.5:7b")  # type: ignore[call-arg]
    http = httpx.Client(base_url="http://ollama.test", transport=handler)
    return OllamaClient(settings, http=http)


def test_health_reports_installed_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})

    report = make_client(httpx.MockTransport(handler)).health()
    assert report.reachable
    assert report.model_available


def test_health_reports_missing_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})

    report = make_client(httpx.MockTransport(handler)).health()
    assert report.reachable
    assert not report.model_available


def test_health_when_server_is_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    report = make_client(httpx.MockTransport(handler)).health()
    assert not report.reachable


def test_chat_sends_conversation_and_returns_reply() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "qwen2.5:7b"
        assert body["stream"] is False
        assert body["keep_alive"] == "30m"
        assert body["messages"][-1] == {"role": "user", "content": "Hi"}
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello!"}})

    reply = make_client(httpx.MockTransport(handler)).chat([{"role": "user", "content": "Hi"}])
    assert reply.content == "Hello!"
    assert reply.tool_calls == []


def test_chat_sends_tools_and_parses_tool_calls() -> None:
    tool = {"type": "function", "function": {"name": "get_current_time"}}

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["tools"] == [tool]
        message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Pune"}}}],
        }
        return httpx.Response(200, json={"message": message})

    reply = make_client(httpx.MockTransport(handler)).chat(
        [{"role": "user", "content": "Weather?"}], tools=[tool]
    )
    assert reply.tool_calls == [ToolCall(name="get_weather", arguments={"city": "Pune"})]
    assert reply.raw_message["tool_calls"]


def test_chat_raises_clear_error_on_server_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    with pytest.raises(OllamaError):
        make_client(httpx.MockTransport(handler)).chat([{"role": "user", "content": "Hi"}])

"""Tests for the Ollama client.

We never call a real Ollama server in tests. Instead httpx.MockTransport plays
the server: it receives the request and returns a canned response. Tests stay
fast, free and runnable on GitHub's CI machines, which have no model.
"""

import json

import httpx
import pytest

from jarvis.config import Settings
from jarvis.core.llm import ChatStats, OllamaClient, OllamaError, ToolCall, describe_stats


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


def test_chat_reports_where_the_time_went() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Hi"},
                "load_duration": 2_000_000_000,
                "prompt_eval_count": 900,
                "prompt_eval_duration": 6_500_000_000,
                "eval_count": 30,
                "eval_duration": 1_500_000_000,
            },
        )

    stats = make_client(httpx.MockTransport(handler)).chat([]).stats

    assert stats == ChatStats(load_s=2.0, read_tokens=900, read_s=6.5, wrote_tokens=30, wrote_s=1.5)


def test_describe_stats_adds_up_all_model_calls() -> None:
    calls = [
        ChatStats(read_tokens=900, read_s=6.0, wrote_tokens=20, wrote_s=1.0),
        ChatStats(read_tokens=100, read_s=1.5, wrote_tokens=15, wrote_s=0.5),
    ]

    assert describe_stats(calls) == (
        "model: 2 calls, read 1000 tokens (7.5s), wrote 35 tokens (1.5s)"
    )
    assert describe_stats([]) == ""
    assert "loading 3.0s" in describe_stats([ChatStats(load_s=3.0)])


def test_streaming_passes_each_piece_and_rebuilds_the_reply() -> None:
    lines = [
        {"message": {"role": "assistant", "content": "Hel"}, "done": False},
        {"message": {"role": "assistant", "content": "lo!"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": 2},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        body = "\n".join(json.dumps(line) for line in lines) + "\n"
        return httpx.Response(200, content=body.encode())

    pieces: list[str] = []
    reply = make_client(httpx.MockTransport(handler)).chat([], on_text=pieces.append)

    assert pieces == ["Hel", "lo!"]
    assert reply.content == "Hello!"
    assert reply.stats.wrote_tokens == 2


def test_streaming_collects_tool_calls() -> None:
    call = {"function": {"name": "get_time", "arguments": {}}}
    lines = [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}, "done": True}]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=(json.dumps(lines[0]) + "\n").encode())

    reply = make_client(httpx.MockTransport(handler)).chat([], on_text=lambda _: None)

    assert reply.tool_calls == [ToolCall(name="get_time", arguments={})]
    assert reply.raw_message["tool_calls"] == [call]


def test_streaming_error_line_becomes_ollama_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"error": "model crashed"}\n')

    with pytest.raises(OllamaError, match="model crashed"):
        make_client(httpx.MockTransport(handler)).chat([], on_text=lambda _: None)

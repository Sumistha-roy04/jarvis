from datetime import datetime
from typing import Any

import pytest

from jarvis.core.agent import BASE_PROMPT, MAX_TOOL_ROUNDS, Agent, describe_tool_call
from jarvis.core.llm import ChatResponse, Message, OllamaError, TextCallback, ToolCall
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import Tool, ToolRegistry


class FakeModel:
    """Returns scripted responses in order and records what it was sent."""

    def __init__(self, *responses: ChatResponse | Exception) -> None:
        self._responses = list(responses) or [ChatResponse(content="ok")]
        self.received: list[list[Message]] = []
        self.tools_sent: list[Any] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        on_text: TextCallback | None = None,
    ) -> ChatResponse:
        self.received.append(list(messages))
        self.tools_sent.append(tools)
        response = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(response, Exception):
            raise response
        return response


def text(content: str) -> ChatResponse:
    return ChatResponse(content=content)


def asks_for(name: str, **arguments: Any) -> ChatResponse:
    call = ToolCall(name=name, arguments=arguments)
    raw = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name}}]}
    return ChatResponse(content="", tool_calls=[call], raw_message=raw)


def echo_tool() -> Tool:
    return Tool(
        name="echo",
        description="Echo text back.",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        run=lambda text: f"echo: {text}",
    )


def test_reply_saves_both_sides_of_the_turn() -> None:
    memory = MemoryStore(":memory:")
    agent = Agent(FakeModel(text("Hi Sumi!")), memory)
    assert agent.reply("Hello") == "Hi Sumi!"
    assert memory.recent_messages(10) == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi Sumi!"},
    ]


def test_previous_conversation_is_sent_to_the_model() -> None:
    memory = MemoryStore(":memory:")
    model = FakeModel()
    agent = Agent(model, memory)
    agent.reply("My name is Sumi")
    agent.reply("What is my name?")
    sent = model.received[-1]
    assert sent[0]["role"] == "system"
    assert {"role": "user", "content": "My name is Sumi"} in sent
    assert sent[-1]["role"] == "user"
    assert sent[-1]["content"].startswith("What is my name?")


def test_history_limit_caps_what_is_sent() -> None:
    memory = MemoryStore(":memory:")
    for i in range(10):
        memory.add_message("user", f"old {i}")
    model = FakeModel()
    Agent(model, memory, history_limit=3).reply("new")
    assert len(model.received[0]) == 1 + 3 + 1  # system + 3 history + new message


def test_facts_go_into_the_system_prompt() -> None:
    memory = MemoryStore(":memory:")
    agent = Agent(FakeModel(), memory)
    assert agent.system_prompt().startswith(BASE_PROMPT)
    assert "remember" not in agent.system_prompt()
    memory.add_fact("My exam is on Friday")
    assert "- My exam is on Friday" in agent.system_prompt()


def test_failed_reply_is_not_saved() -> None:
    memory = MemoryStore(":memory:")
    agent = Agent(FakeModel(OllamaError("down")), memory)
    with pytest.raises(OllamaError):
        agent.reply("Hello")
    assert memory.recent_messages(10) == []


def test_tool_call_is_run_and_result_sent_back() -> None:
    memory = MemoryStore(":memory:")
    model = FakeModel(asks_for("echo", text="hi"), text("The tool said hi."))
    agent = Agent(model, memory, tools=ToolRegistry([echo_tool()]))

    assert agent.reply("Use echo") == "The tool said hi."
    assert model.tools_sent[0][0]["function"]["name"] == "echo"
    second_request = model.received[1]
    assert second_request[-2]["tool_calls"]  # the model's own tool request
    assert second_request[-1] == {"role": "tool", "tool_name": "echo", "content": "echo: hi"}
    # Only the user's text and the final answer are stored, not the tool chatter.
    assert [m["role"] for m in memory.recent_messages(10)] == ["user", "assistant"]


def test_no_tools_means_none_sent() -> None:
    model = FakeModel()
    Agent(model, MemoryStore(":memory:")).reply("hi")
    assert model.tools_sent == [None]


def test_agent_gives_up_after_too_many_tool_rounds() -> None:
    model = FakeModel(asks_for("echo", text="again"))  # never stops asking
    agent = Agent(model, MemoryStore(":memory:"), tools=ToolRegistry([echo_tool()]))
    assert "stuck" in agent.reply("loop forever")
    assert len(model.received) == MAX_TOOL_ROUNDS


def test_last_stats_has_one_entry_per_model_call() -> None:
    model = FakeModel(asks_for("echo", text="hi"), text("done"))
    agent = Agent(model, MemoryStore(":memory:"), tools=ToolRegistry([echo_tool()]))

    agent.reply("first")
    assert len(agent.last_stats) == 2  # tool round + final answer

    agent.reply("second")  # the fake now always answers directly
    assert len(agent.last_stats) == 1  # reset on every reply


def test_current_time_is_stamped_on_the_newest_message() -> None:
    fixed = datetime(2026, 12, 2, 18, 51)
    model = FakeModel()
    Agent(model, MemoryStore(":memory:"), now=lambda: fixed).reply("What time is it?")
    assert model.received[0][-1]["content"] == (
        "What time is it?\n\n(Current date and time: Wednesday, 02 December 2026, 06:51 PM.)"
    )


def test_system_prompt_does_not_change_with_the_clock() -> None:
    # A stable start of the prompt lets Ollama reuse what the model already read.
    times = iter([datetime(2026, 12, 2, 18, 51), datetime(2026, 12, 2, 19, 30)])
    model = FakeModel()
    agent = Agent(model, MemoryStore(":memory:"), now=lambda: next(times))
    agent.reply("first")
    agent.reply("second")
    assert model.received[0][0] == model.received[1][0]


def test_warm_up_asks_the_model_but_saves_nothing() -> None:
    memory = MemoryStore(":memory:")
    model = FakeModel()
    agent = Agent(model, memory, tools=ToolRegistry([echo_tool()]))
    agent.warm_up(agent.build_messages("Hello"))
    assert len(model.received) == 1
    assert model.tools_sent[0] is not None  # tool descriptions are part of what gets cached
    assert memory.recent_messages(10) == []


def test_warm_up_failure_is_not_fatal() -> None:
    agent = Agent(FakeModel(OllamaError("down")), MemoryStore(":memory:"))
    agent.warm_up(agent.build_messages("Hello"))  # must not raise


def test_tool_calls_of_the_last_reply_are_recorded() -> None:
    model = FakeModel(asks_for("echo", text="hi"), text("done"))
    agent = Agent(model, MemoryStore(":memory:"), tools=ToolRegistry([echo_tool()]))

    agent.reply("first")
    assert agent.last_tool_calls == ["echo(text='hi') -> echo: hi"]

    agent.reply("second")
    assert agent.last_tool_calls == []


def test_describe_tool_call_keeps_results_short_and_on_one_line() -> None:
    line = describe_tool_call("wikipedia", {"topic": "Tagore"}, "Rabindranath\n" + "x" * 100)
    assert line.startswith("wikipedia(topic='Tagore') -> Rabindranath x")
    assert line.endswith("...")
    assert "\n" not in line


# ----- fast lane -----


def website_tool(opened: list[str], result: str = "Opened {url} in the browser.") -> Tool:
    def open_website(url: str) -> str:
        opened.append(url)
        return result.format(url=url)

    return Tool("open_website", "Open a website.", {"type": "object"}, open_website)


def test_everyday_command_skips_the_model() -> None:
    model = FakeModel()
    memory = MemoryStore(":memory:")
    opened: list[str] = []
    agent = Agent(model, memory, tools=ToolRegistry([website_tool(opened)]))
    spoken: list[str] = []

    answer = agent.reply("Open YouTube on my laptop.", on_text=spoken.append)

    assert answer == "Opened https://www.youtube.com in the browser."
    assert opened == ["https://www.youtube.com"]
    assert model.received == []  # the model was never asked
    assert spoken == [answer]  # still spoken out loud
    assert agent.last_stats == []
    assert agent.last_tool_calls[0].endswith("[fast lane]")
    assert [m["role"] for m in memory.recent_messages(10)] == ["user", "assistant"]


def test_fast_lane_falls_back_to_the_model_when_the_tool_fails() -> None:
    model = FakeModel(text("I couldn't open it."))
    opened: list[str] = []
    tool = website_tool(opened, result="Error: no browser")
    agent = Agent(model, MemoryStore(":memory:"), tools=ToolRegistry([tool]))

    assert agent.reply("open youtube") == "I couldn't open it."
    assert len(model.received) == 1


def test_fast_lane_needs_the_tool_to_exist() -> None:
    model = FakeModel(text("ok"))
    agent = Agent(model, MemoryStore(":memory:"))  # no tools at all
    agent.reply("open youtube")
    assert len(model.received) == 1

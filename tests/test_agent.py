import pytest

from jarvis.core.agent import BASE_PROMPT, Agent
from jarvis.core.llm import OllamaError
from jarvis.memory.store import MemoryStore


class FakeModel:
    def __init__(self, reply: str = "ok", fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.received: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.received.append(messages)
        if self.fail:
            raise OllamaError("down")
        return self.reply


def test_reply_saves_both_sides_of_the_turn() -> None:
    memory = MemoryStore(":memory:")
    agent = Agent(FakeModel("Hi Sumi!"), memory)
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
    assert sent[-1] == {"role": "user", "content": "What is my name?"}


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
    assert agent.system_prompt() == BASE_PROMPT
    memory.add_fact("My exam is on Friday")
    assert "- My exam is on Friday" in agent.system_prompt()


def test_failed_reply_is_not_saved() -> None:
    memory = MemoryStore(":memory:")
    agent = Agent(FakeModel(fail=True), memory)
    with pytest.raises(OllamaError):
        agent.reply("Hello")
    assert memory.recent_messages(10) == []

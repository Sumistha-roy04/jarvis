"""The agent: Jarvis's brain.

It sits between you and the model. For every message it:
1. builds the prompt: instructions + remembered facts + recent conversation
2. asks the model, sending the list of tools it may use
3. if the model asks for tools, runs them and asks again (the "agent loop")
4. saves your message and the final answer to memory

Front ends (terminal now, voice and web later) only call `agent.reply(text)`.
That is the "one brain, many interfaces" idea from the design doc.
"""

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from jarvis.core.llm import ChatResponse, ChatStats, Message, TextCallback
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolRegistry

log = logging.getLogger(__name__)

BASE_PROMPT = (
    "You are Jarvis, a helpful, concise personal assistant running locally on the "
    "user's laptop. Answer clearly and briefly. Use the available tools when they help, "
    "for example for the time, weather, arithmetic, facts or recent news, instead of "
    "guessing. When you use web results, mention where the information came from."
)

# How much of a tool's result to show in the activity line printed after each reply.
TOOL_PREVIEW_CHARS = 60

# Safety net: stop if the model keeps calling tools without ever answering.
MAX_TOOL_ROUNDS = 5


class ChatModel(Protocol):
    """Anything with this `chat` method works: the real Ollama client or a fake in tests."""

    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        on_text: TextCallback | None = None,
    ) -> ChatResponse: ...


class Agent:
    def __init__(
        self,
        model: ChatModel,
        memory: MemoryStore,
        tools: ToolRegistry | None = None,
        history_limit: int = 20,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ) -> None:
        self._model = model
        self._memory = memory
        self._tools = tools or ToolRegistry([])
        self._history_limit = history_limit
        self._now = now
        # Timing of each model call made by the last reply(), for the speed report.
        self.last_stats: list[ChatStats] = []
        # The tools the last reply() used, e.g. ["calculator(expression='4*6-2') -> 22"].
        self.last_tool_calls: list[str] = []

    def system_prompt(self) -> str:
        """Instructions for the model: the rules, the current time, and remembered facts.

        The current time is included because old answers in the history mention old
        times, and a small model may copy one instead of checking the clock. With the
        time right here, it also needs no extra tool round to answer "what time is it".
        """
        clock = self._now().strftime("%A, %d %B %Y, %I:%M %p")
        prompt = f"{BASE_PROMPT}\n\nCurrent date and time: {clock}."
        facts = self._memory.list_facts()
        if not facts:
            return prompt
        remembered = "\n".join(f"- {fact.content}" for fact in facts)
        return f"{prompt}\n\nThings the user asked you to remember:\n{remembered}"

    def build_messages(self, user_text: str) -> list[Message]:
        history: list[Message] = list(self._memory.recent_messages(self._history_limit))
        return [
            {"role": "system", "content": self.system_prompt()},
            *history,
            {"role": "user", "content": user_text},
        ]

    def reply(self, user_text: str, on_text: TextCallback | None = None) -> str:
        """Answer one message, running tools as needed. Memory is saved only on success.

        Pass `on_text` to receive the answer piece by piece while it is being written.
        """
        messages = self.build_messages(user_text)
        schemas = self._tools.schemas() or None
        self.last_stats = []
        self.last_tool_calls = []

        for _ in range(MAX_TOOL_ROUNDS):
            response = self._model.chat(messages, tools=schemas, on_text=on_text)
            self.last_stats.append(response.stats)
            if not response.tool_calls:
                answer = response.content.strip()
                break
            # Keep the model's tool request in the conversation, then add each result.
            messages.append(response.raw_message)
            for call in response.tool_calls:
                result = self._tools.call(call.name, call.arguments)
                log.info("tool %s(%s) -> %s", call.name, call.arguments, result)
                self.last_tool_calls.append(describe_tool_call(call.name, call.arguments, result))
                messages.append({"role": "tool", "tool_name": call.name, "content": result})
        else:
            answer = "Sorry, I got stuck using my tools. Could you rephrase that?"

        self._memory.add_message("user", user_text)
        self._memory.add_message("assistant", answer)
        return answer


def describe_tool_call(name: str, arguments: dict[str, object], result: str) -> str:
    """Short, readable record of one tool use, e.g. "wikipedia(topic='Tagore') -> Rab..."."""
    args = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
    preview = " ".join(result.split())  # one line, no newlines
    if len(preview) > TOOL_PREVIEW_CHARS:
        preview = preview[:TOOL_PREVIEW_CHARS] + "..."
    return f"{name}({args}) -> {preview}"

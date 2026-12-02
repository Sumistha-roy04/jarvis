"""The agent: Jarvis's brain.

It sits between you and the model. For every message it:
1. builds the prompt: instructions + remembered facts + recent conversation
2. asks the model for a reply
3. saves both sides of the turn to memory

Front ends (terminal now, voice and web later) only call `agent.reply(text)`.
That is the "one brain, many interfaces" idea from the design doc.
"""

from typing import Protocol

from jarvis.memory.store import MemoryStore

BASE_PROMPT = (
    "You are Jarvis, a helpful, concise personal assistant running locally on the "
    "user's laptop. Answer clearly and briefly."
)


class ChatModel(Protocol):
    """Anything with a `chat` method works: the real Ollama client or a fake in tests."""

    def chat(self, messages: list[dict[str, str]]) -> str: ...


class Agent:
    def __init__(self, model: ChatModel, memory: MemoryStore, history_limit: int = 20) -> None:
        self._model = model
        self._memory = memory
        self._history_limit = history_limit

    def system_prompt(self) -> str:
        """Instructions for the model, including everything Jarvis remembers about you."""
        facts = self._memory.list_facts()
        if not facts:
            return BASE_PROMPT
        remembered = "\n".join(f"- {fact.content}" for fact in facts)
        return f"{BASE_PROMPT}\n\nThings the user asked you to remember:\n{remembered}"

    def build_messages(self, user_text: str) -> list[dict[str, str]]:
        history = self._memory.recent_messages(self._history_limit)
        return [
            {"role": "system", "content": self.system_prompt()},
            *history,
            {"role": "user", "content": user_text},
        ]

    def reply(self, user_text: str) -> str:
        """Answer one message. Memory is only saved if the model succeeded."""
        answer = self._model.chat(self.build_messages(user_text))
        self._memory.add_message("user", user_text)
        self._memory.add_message("assistant", answer)
        return answer

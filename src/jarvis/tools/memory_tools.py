"""Tool: let the model save facts by itself when you say "remember that...".

The /remember command still works too; this lets you say it naturally.
"""

from jarvis.memory.store import MemoryStore
from jarvis.tools.base import Tool


def make_remember_tool(memory: MemoryStore) -> Tool:
    def remember_fact(fact: str) -> str:
        return "Saved." if memory.add_fact(fact) else "I already knew that."

    return Tool(
        name="remember_fact",
        description=(
            "Save a short fact about the user for future conversations. Use it when the "
            "user asks you to remember something or shares a lasting personal detail."
        ),
        parameters={
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "e.g. 'User's exam is on Friday'"}
            },
            "required": ["fact"],
        },
        run=remember_fact,
    )

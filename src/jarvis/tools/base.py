"""How tools work.

A tool is a normal Python function plus a description the model can read:
its name, what it does, and a JSON Schema for its inputs. We send these
descriptions with every request. When a question needs a tool, the model
answers with a "tool call" instead of text, our code runs the function, and
we send the result back so the model can write the final answer.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Tool:
    name: str
    description: str  # the model reads this to decide when to use the tool, so be specific
    parameters: dict[str, Any]  # JSON Schema describing the inputs
    run: Callable[..., str]  # returns plain text for the model to read

    def schema(self) -> dict[str, Any]:
        """The description in the format Ollama (and OpenAI-style APIs) expect."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Holds the available tools and runs them safely by name."""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool. Errors become text, so a bad call never crashes Jarvis;
        the model sees the error and can try again or explain it."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: there is no tool named '{name}'."
        try:
            return tool.run(**arguments)
        except TypeError as exc:
            return f"Error: wrong arguments for {name}: {exc}"
        except Exception as exc:  # noqa: BLE001 - report any tool failure to the model
            return f"Error while running {name}: {exc}"

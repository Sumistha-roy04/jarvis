"""Skills Jarvis can use. Each tool lives in its own module.

To add a new tool: write a function that returns text, wrap it in a `Tool`
with a clear description, add it to `default_tools`, and write a test.
"""

from pathlib import Path

from jarvis.memory.store import MemoryStore
from jarvis.tools.apps import make_open_app_tool
from jarvis.tools.base import Tool, ToolRegistry
from jarvis.tools.browser import make_open_website_tool
from jarvis.tools.calculator import calculator_tool
from jarvis.tools.contacts import ContactBook, make_call_tool
from jarvis.tools.memory_tools import make_remember_tool
from jarvis.tools.system import make_system_tool
from jarvis.tools.weather import make_weather_tool
from jarvis.tools.web_search import make_search_tool
from jarvis.tools.wikipedia import make_wikipedia_tool
from jarvis.tools.youtube import make_youtube_tool

__all__ = ["Tool", "ToolRegistry", "default_tools"]


def default_tools(
    memory: MemoryStore,
    contacts_path: Path = Path("data/contacts.json"),
    call_app: str = "whatsapp",
) -> ToolRegistry:
    # No clock tool: the current time is sent with every message (see Agent.build_messages),
    # and every tool listed here costs prompt tokens and makes the choice harder for a
    # small model.
    return ToolRegistry(
        [
            calculator_tool,
            make_weather_tool(),
            make_remember_tool(memory),
            make_search_tool(),
            make_wikipedia_tool(),
            make_open_website_tool(),
            make_youtube_tool(),
            make_open_app_tool(),
            make_system_tool(),
            make_call_tool(ContactBook(contacts_path), default_app=call_app),
        ]
    )

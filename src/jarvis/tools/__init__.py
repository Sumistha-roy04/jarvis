"""Skills Jarvis can use. Each tool lives in its own module.

To add a new tool: write a function that returns text, wrap it in a `Tool`
with a clear description, add it to `default_tools`, and write a test.
"""

from jarvis.memory.store import MemoryStore
from jarvis.tools.base import Tool, ToolRegistry
from jarvis.tools.browser import make_open_website_tool
from jarvis.tools.calculator import calculator_tool
from jarvis.tools.clock import make_time_tool
from jarvis.tools.memory_tools import make_remember_tool
from jarvis.tools.weather import make_weather_tool
from jarvis.tools.web_search import make_search_tool
from jarvis.tools.wikipedia import make_wikipedia_tool

__all__ = ["Tool", "ToolRegistry", "default_tools"]


def default_tools(memory: MemoryStore) -> ToolRegistry:
    return ToolRegistry(
        [
            make_time_tool(),
            calculator_tool,
            make_weather_tool(),
            make_remember_tool(memory),
            make_search_tool(),
            make_wikipedia_tool(),
            make_open_website_tool(),
        ]
    )

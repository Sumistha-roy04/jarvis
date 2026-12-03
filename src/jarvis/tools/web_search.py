"""Tool: web search with DuckDuckGo (free, no API key, via the `ddgs` library).

The model gets the top results' titles, links and snippets, and writes an
answer from them. That's how Jarvis can know about things newer than the
model's training data.
"""

from collections.abc import Callable
from typing import Any

from jarvis.tools.base import Tool

SearchFn = Callable[[str, int], list[dict[str, Any]]]


def _duckduckgo(query: str, max_results: int) -> list[dict[str, Any]]:
    from ddgs import DDGS  # imported here so startup stays fast

    return DDGS().text(query, max_results=max_results)


def make_search_tool(search: SearchFn = _duckduckgo, max_results: int = 5) -> Tool:
    """`search` is injectable so tests never hit the internet."""

    def web_search(query: str) -> str:
        try:
            results = search(query, max_results)
        except Exception as error:  # noqa: BLE001 - ddgs raises its own errors for "nothing found"
            results = []
            if "no results" not in str(error).lower():
                return (
                    f"The web search failed ({error}). Try wikipedia, or answer from "
                    "what you know and say it may be out of date."
                )
        if not results:
            return (
                f"No web results for '{query}'. Try a shorter query with fewer words, "
                "or the wikipedia tool."
            )
        lines = [
            f"{i}. {r.get('title', '')}\n   {r.get('body', '')}\n   Source: {r.get('href', '')}"
            for i, r in enumerate(results, start=1)
        ]
        return "\n".join(lines)

    return Tool(
        name="web_search",
        description=(
            "Search the web for current information: news, recent events, prices, "
            "or anything you are not sure about. Mention the source in your answer."
        ),
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to search for"}},
            "required": ["query"],
        },
        run=web_search,
    )

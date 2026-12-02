"""Tool: Wikipedia summaries through Wikipedia's free REST API.

Two calls: search for the best-matching article, then fetch its short summary.
Wikipedia asks API clients to send a descriptive User-Agent header.
"""

import httpx

from jarvis import __version__
from jarvis.tools.base import Tool

SEARCH_URL = "https://en.wikipedia.org/w/rest.php/v1/search/page"
SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{key}"
USER_AGENT = f"JarvisLocalAssistant/{__version__} (personal open-source project)"


def make_wikipedia_tool(http: httpx.Client | None = None) -> Tool:
    client = http or httpx.Client(timeout=10, headers={"User-Agent": USER_AGENT})

    def wikipedia(topic: str) -> str:
        found = client.get(SEARCH_URL, params={"q": topic, "limit": 1})
        found.raise_for_status()
        pages = found.json().get("pages") or []
        if not pages:
            return f"Wikipedia has no article matching '{topic}'."

        summary = client.get(SUMMARY_URL.format(key=pages[0]["key"]))
        summary.raise_for_status()
        data = summary.json()
        url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
        return f"{data['title']}: {data.get('extract', 'No summary available.')}\nSource: {url}"

    return Tool(
        name="wikipedia",
        description=(
            "Get a short encyclopedia summary of a person, place, concept or event. "
            "Prefer this over web_search for general knowledge questions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "e.g. 'Rabindranath Tagore'"}
            },
            "required": ["topic"],
        },
        run=wikipedia,
    )

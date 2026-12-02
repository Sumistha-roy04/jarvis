"""Tool: play something on YouTube in the browser.

YouTube's official API needs a key, so instead we do what a browser does:
load the public search results page and pick the first video id out of it.
If anything goes wrong (no internet, YouTube changes its page), we fall back
to opening the search results, so the user still gets something useful.
"""

import re
import webbrowser
from collections.abc import Callable
from urllib.parse import quote_plus

import httpx

from jarvis.tools.base import Tool

RESULTS_URL = "https://www.youtube.com/results?search_query={query}"
WATCH_URL = "https://www.youtube.com/watch?v={video_id}"
# Video ids are always 11 characters: letters, digits, "-" and "_".
_VIDEO_ID = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')
# YouTube serves a simpler page to clients it doesn't recognise as a browser.
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


def make_youtube_tool(
    http: httpx.Client | None = None, opener: Callable[[str], bool] = webbrowser.open
) -> Tool:
    client = http or httpx.Client(timeout=8, headers=_HEADERS, follow_redirects=True)

    def play_youtube(query: str, play: bool = True) -> str:
        results = RESULTS_URL.format(query=quote_plus(query))
        if play:
            try:
                page = client.get(results)
                page.raise_for_status()
                found = _VIDEO_ID.search(page.text)
            except httpx.HTTPError:
                found = None
            if found:
                opener(WATCH_URL.format(video_id=found.group(1)))
                return f"Playing the top YouTube result for '{query}'."
        opener(results)
        return f"Opened YouTube search results for '{query}'."

    return Tool(
        name="play_youtube",
        description=(
            "Play a video or song on YouTube in the browser, or show YouTube search "
            "results. Use for requests like 'play lo-fi music' or 'search YouTube for X'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what to search for"},
                "play": {
                    "type": "boolean",
                    "description": "true to play the top video, false to only show results",
                },
            },
            "required": ["query"],
        },
        run=play_youtube,
    )

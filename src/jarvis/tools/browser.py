"""Tool: open a website in your default browser.

Only http/https links are allowed, so the model can't use this to open local
files or launch programs. Limiting what a tool can do is called the
"principle of least privilege".
"""

import webbrowser
from collections.abc import Callable
from urllib.parse import urlparse

from jarvis.tools.base import Tool


def make_open_website_tool(opener: Callable[[str], bool] = webbrowser.open) -> Tool:
    def open_website(url: str) -> str:
        if not urlparse(url).scheme:
            url = f"https://{url}"  # "youtube.com" -> "https://youtube.com"
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return "I can only open http or https web addresses."
        opener(url)
        return f"Opened {url} in the browser."

    return Tool(
        name="open_website",
        description="Open a website in the user's web browser, e.g. youtube.com.",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "e.g. 'youtube.com'"}},
            "required": ["url"],
        },
        run=open_website,
    )

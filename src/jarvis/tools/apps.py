"""Tool: open an app on the laptop (Windows).

Safety first: the model can only pick a name from a fixed list below. The
command for each app is written by us, never taken from the model's text, so
the model can't run arbitrary programs or commands. To support another app,
add it to APPS.

How it opens: `cmd /c start "" <target>` asks Windows to open the target the
same way the Run dialog (Win+R) does. Targets ending in ":" are Windows
"URI" links, e.g. "ms-settings:" opens the Settings app.
"""

import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from jarvis.tools.base import Tool

# name the model uses -> what Windows should open
APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "file explorer": "explorer.exe",
    "settings": "ms-settings:",
    "task manager": "taskmgr.exe",
    "camera": "microsoft.windows.camera:",
    "chrome": "chrome",
    "edge": "msedge",
    "vs code": "code",
    "spotify": "spotify:",
    "whatsapp": "whatsapp:",
    "word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
}

# other ways people say the same app
ALIASES: dict[str, str] = {
    "calc": "calculator",
    "explorer": "file explorer",
    "files": "file explorer",
    "my files": "file explorer",
    "google chrome": "chrome",
    "browser": "chrome",
    "microsoft edge": "edge",
    "vscode": "vs code",
    "visual studio code": "vs code",
    "code editor": "vs code",
    "ms word": "word",
    "microsoft word": "word",
}

Runner = Callable[..., Any]


def find_app(name: str) -> str | None:
    """'Google Chrome' -> 'chrome'; unknown names -> None."""
    key = " ".join(re.sub(r"\b(app|application)\b", " ", name.lower()).split())
    key = ALIASES.get(key, key)
    return key if key in APPS else None


def make_open_app_tool(run: Runner = subprocess.Popen, platform: str = sys.platform) -> Tool:
    def open_app(name: str) -> str:
        app = find_app(name)
        if app is None:
            return f"I can't open '{name}'. I can open: {', '.join(APPS)}."
        if platform != "win32":
            return "Opening apps is only supported on Windows for now."
        # A list of arguments (not one string) and our own target: nothing to inject.
        run(["cmd", "/c", "start", "", APPS[app]])
        return f"Opened {app}."

    return Tool(
        name="open_app",
        description="Open an app on the user's laptop. Available: " + ", ".join(APPS) + ".",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "e.g. 'notepad'"}},
            "required": ["name"],
        },
        run=open_app,
    )

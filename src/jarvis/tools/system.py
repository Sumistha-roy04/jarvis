"""Tool: control the laptop itself: volume, media keys, screenshots, lock.

On Windows these run small PowerShell snippets. Like the app tool, the model
only chooses an action name from a fixed list; the PowerShell code is ours.

Volume and media work by "pressing" the keyboard's media keys in software
(virtual key codes 173-179), exactly as if you pressed them yourself.
"""

import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from jarvis.tools.base import Tool

Runner = Callable[..., Any]

VOLUME_STEPS = 5  # each key press changes the volume by 2%


def _press(key_code: int, times: int = 1) -> str:
    keys = f"[char]{key_code}" if times == 1 else f"([string][char]{key_code}) * {times}"
    return f"(New-Object -ComObject WScript.Shell).SendKeys({keys})"


def _screenshot_script(path: Path) -> str:
    quoted = str(path).replace("'", "''")  # PowerShell escapes ' inside '...' by doubling it
    return (
        "Add-Type -AssemblyName System.Windows.Forms, System.Drawing; "
        "$b = [System.Windows.Forms.SystemInformation]::VirtualScreen; "
        "$img = New-Object System.Drawing.Bitmap $b.Width, $b.Height; "
        "$g = [System.Drawing.Graphics]::FromImage($img); "
        "$g.CopyFromScreen($b.Left, $b.Top, 0, 0, $img.Size); "
        f"$img.Save('{quoted}')"
    )


ACTIONS: dict[str, str] = {
    "volume_up": "Turned the volume up.",
    "volume_down": "Turned the volume down.",
    "mute": "Toggled mute.",
    "play_pause": "Pressed play/pause.",
    "next_track": "Skipped to the next track.",
    "previous_track": "Went back to the previous track.",
    "screenshot": "Saved a screenshot to {path}.",
    "lock": "Locked the laptop.",
}


def make_system_tool(
    run: Runner = subprocess.run,
    platform: str = sys.platform,
    pictures: Path | None = None,
    now: Callable[[], datetime] = datetime.now,
) -> Tool:
    def control_laptop(action: str) -> str:
        if action not in ACTIONS:
            return f"Unknown action '{action}'. Choose one of: {', '.join(ACTIONS)}."
        if platform != "win32":
            return "Laptop control is only supported on Windows for now."

        path = (pictures or Path.home() / "Pictures") / f"Jarvis-{now():%Y%m%d-%H%M%S}.png"
        scripts = {
            "volume_up": _press(175, VOLUME_STEPS),
            "volume_down": _press(174, VOLUME_STEPS),
            "mute": _press(173),
            "play_pause": _press(179),
            "next_track": _press(176),
            "previous_track": _press(177),
            "screenshot": _screenshot_script(path),
        }
        if action == "lock":
            run(["rundll32.exe", "user32.dll,LockWorkStation"], check=False)
        else:
            command = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
            run([*command, scripts[action]], check=False, timeout=20)
        return ACTIONS[action].format(path=path)

    return Tool(
        name="control_laptop",
        description=(
            "Control the laptop: change or mute the volume, play/pause or skip media, "
            "take a screenshot, or lock the screen."
        ),
        parameters={
            "type": "object",
            "properties": {"action": {"type": "string", "enum": list(ACTIONS)}},
            "required": ["action"],
        },
        run=control_laptop,
    )

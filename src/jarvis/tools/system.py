"""Tool: control the laptop itself: volume, media keys, screenshots, lock.

Like the app tool, the model only chooses an action name from a fixed list.

Volume and media work by pressing the keyboard's media keys in software,
exactly as if you pressed them yourself. We call Windows' own keybd_event
function directly (through ctypes), inside Jarvis's process. The old way
started PowerShell for every key, which was slow and failed completely when
Jarvis ran hidden (autostart). YouTube in the browser, Spotify and other
players all listen for these keys.
"""

import ctypes
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from jarvis.tools.base import Tool
from jarvis.voice.tts import powershell_path

Runner = Callable[..., Any]
PressKey = Callable[[int, int], None]  # (virtual key code, how many times)

VOLUME_STEPS = 5  # each key press changes the volume by 2%

# Windows virtual key codes for the media keys.
KEYS = {
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next_track": 0xB0,
    "previous_track": 0xB1,
    "play_pause": 0xB3,
}
_EXTENDED_KEY, _KEY_UP = 0x1, 0x2


def press_key(key_code: int, times: int = 1) -> None:
    """Press and release a key, like a finger would (Windows only)."""
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    for _ in range(times):
        user32.keybd_event(key_code, 0, _EXTENDED_KEY, 0)
        user32.keybd_event(key_code, 0, _EXTENDED_KEY | _KEY_UP, 0)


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
    press: PressKey = press_key,
) -> Tool:
    def control_laptop(action: str) -> str:
        if action not in ACTIONS:
            return f"Unknown action '{action}'. Choose one of: {', '.join(ACTIONS)}."
        if platform != "win32":
            return "Laptop control is only supported on Windows for now."

        path = (pictures or Path.home() / "Pictures") / f"Jarvis-{now():%Y%m%d-%H%M%S}.png"
        if action in KEYS:
            press(KEYS[action], VOLUME_STEPS if action.startswith("volume") else 1)
        elif action == "lock":
            run(["rundll32.exe", "user32.dll,LockWorkStation"], check=False)
        else:  # screenshot
            command = [powershell_path(), "-NoProfile", "-NonInteractive", "-Command"]
            run([*command, _screenshot_script(path)], check=False, timeout=20)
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

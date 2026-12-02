"""Start Jarvis automatically, hidden, every time you log in to Windows.

Windows runs everything in this folder at login:
    %APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\Startup

We put a tiny VBScript file there. VBScript (built into Windows) can start a
program with its window hidden, which a normal .bat file can't. It runs
`uv run jarvis voice --wake --orb` from the project folder and writes the
output to data\\jarvis.log, so you can still read what happened.

`jarvis autostart on` writes the file and starts Jarvis right away.
`jarvis autostart off` deletes it. Nothing else on the system is changed.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path, PureWindowsPath

LAUNCHER_NAME = "Jarvis.vbs"
COMMAND = "run jarvis voice --wake --orb"
LOG_FILE = Path("data") / "jarvis.log"

# src/jarvis/startup.py -> the project folder is two levels above "src/jarvis".
PROJECT_DIR = Path(__file__).resolve().parents[2]


def startup_folder() -> Path:
    appdata = os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _vbs_string(text: str) -> str:
    """A VBScript string literal: wrap in quotes, double any quote inside."""
    return '"' + text.replace('"', '""') + '"'


def launcher_script(project: Path, uv: str) -> str:
    """The VBScript that starts Jarvis hidden (window style 0) without waiting for it."""
    # cmd /c "<command>" runs the command and lets us send its output to a log file.
    command = f'cmd /c ""{uv}" {COMMAND} > "{PureWindowsPath(LOG_FILE)}" 2>&1"'
    return "\r\n".join(
        [
            "' Starts Jarvis hidden when you log in. Created by `jarvis autostart on`.",
            "' Remove it with `uv run jarvis autostart off`, or delete this file.",
            'Set shell = CreateObject("WScript.Shell")',
            f"shell.CurrentDirectory = {_vbs_string(str(project))}",
            f"shell.Run {_vbs_string(command)}, 0, False",
            "",
        ]
    )


def autostart(
    action: str,
    folder: Path | None = None,
    project: Path = PROJECT_DIR,
    uv: str | None = None,
    platform: str = sys.platform,
    start: Callable[[Path], None] | None = None,
) -> tuple[int, str]:
    """Turn autostart 'on' or 'off'. Returns (exit code, message for the user)."""
    if platform != "win32":
        return 1, "Autostart is only supported on Windows."
    launcher = (folder or startup_folder()) / LAUNCHER_NAME

    if action == "off":
        if not launcher.exists():
            return 0, "Autostart was already off."
        launcher.unlink()
        return 0, f"Autostart is off. (Deleted {launcher})"

    uv_path = uv or shutil.which("uv")
    if uv_path is None:
        return 1, "Couldn't find uv. Is it installed and on your PATH?"
    (project / LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_text(launcher_script(project, uv_path), encoding="utf-8")
    (start or _start_now)(launcher)
    return 0, (
        "Autostart is on. Jarvis is starting now in the background and will start "
        "every time you log in. Say 'Hey Jarvis' to wake it, 'Jarvis, goodbye' to stop it.\n"
        f"Log file: {project / LOG_FILE}"
    )


def _start_now(launcher: Path) -> None:
    # wscript.exe is Windows' VBScript runner: the same thing that happens at login.
    subprocess.Popen(["wscript.exe", str(launcher)])

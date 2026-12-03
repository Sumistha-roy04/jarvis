"""Tool: call someone from your saved contacts, on WhatsApp or as a phone call.

Your contacts live in data/contacts.json, on your laptop only (data/ is
git-ignored, so phone numbers never end up on GitHub). Add them with:

    uv run jarvis contact add Mom +919876543210

Safety: the model can only pick a *name*. The number always comes from your
saved list, so Jarvis can never dial a number it invented or heard wrong.
Nothing is dialled behind your back either:

- whatsapp: opens the WhatsApp chat with that person; you press the call button.
- phone:    opens Windows Phone Link (your linked phone) with the number ready.
"""

import json
import re
import subprocess
import sys
from collections.abc import Callable
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from jarvis.tools.base import Tool

Runner = Callable[..., Any]
CALL_APPS = ("whatsapp", "phone")


def clean_number(number: str) -> str:
    """'+91 98765-43210' -> '+919876543210'. Raises ValueError if it isn't a number."""
    digits = re.sub(r"\D", "", number)
    if not 8 <= len(digits) <= 15:  # the international maximum is 15 digits
        raise ValueError(f"'{number}' doesn't look like a phone number")
    return f"+{digits}" if number.strip().startswith("+") else digits


class ContactBook:
    """Names and numbers, saved as a small JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def all(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        data: dict[str, str] = json.loads(self.path.read_text(encoding="utf-8"))
        return data

    def _save(self, contacts: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(dict(sorted(contacts.items())), indent=2, ensure_ascii=False)
        self.path.write_text(text + "\n", encoding="utf-8")

    def add(self, name: str, number: str) -> str:
        contacts = self.all()
        contacts[name.strip().lower()] = clean_number(number)
        self._save(contacts)
        return name.strip().lower()

    def remove(self, name: str) -> bool:
        contacts = self.all()
        if contacts.pop(name.strip().lower(), None) is None:
            return False
        self._save(contacts)
        return True

    def find(self, name: str) -> tuple[str, str] | None:
        """Find a contact by name, forgiving small speech-to-text mistakes ("mum" -> "mom")."""
        contacts = self.all()
        key = re.sub(r"[^\w\s]", "", name.lower()).strip()
        key = re.sub(r"^(my|the) ", "", key)
        if key in contacts:
            return key, contacts[key]
        close = get_close_matches(key, list(contacts), n=1, cutoff=0.6)
        return (close[0], contacts[close[0]]) if close else None


def call_link(number: str, app: str) -> str:
    """The link Windows opens to start the call."""
    if app == "phone":
        return f"tel:{number}"
    return f"whatsapp://send?phone={number.lstrip('+')}"


def make_call_tool(
    book: ContactBook,
    default_app: str = "whatsapp",
    run: Runner = subprocess.Popen,
    platform: str = sys.platform,
) -> Tool:
    def call_contact(name: str, app: str = "") -> str:
        app = app.lower().strip() or default_app
        if app not in CALL_APPS:
            app = default_app
        found = book.find(name)
        if found is None:
            known = ", ".join(sorted(book.all())) or "none yet"
            return (
                f"'{name}' is not in your contacts (saved: {known}). Add them with: "
                f"uv run jarvis contact add NAME NUMBER"
            )
        contact, number = found
        if platform != "win32":
            return "Calling only works on Windows."
        run(["cmd", "/c", "start", "", call_link(number, app)])
        if app == "phone":
            return f"Calling {contact.title()} through Phone Link."
        return f"Opened WhatsApp for {contact.title()}. Press the call button to start the call."

    return Tool(
        name="call_contact",
        description=(
            "Call a person from the user's saved contacts, e.g. 'call Mom'. "
            "Use app 'whatsapp' or 'phone' only if the user says so."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "the contact's name, e.g. 'mom'"},
                "app": {"type": "string", "enum": list(CALL_APPS)},
            },
            "required": ["name"],
        },
        run=call_contact,
    )

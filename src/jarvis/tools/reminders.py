"""Tools: reminders and timers, kept in data/reminders.json.

A timer is simply a reminder with no text: "set a timer for 10 minutes" and
"remind me to drink water in 10 minutes" both save a moment in the future.

Three parts work together:
- `ReminderStore` saves reminders to a JSON file, so they survive a restart.
- The tools let you (or the model) add, list and cancel them.
- `ReminderWatcher` is a background thread that looks at the clock every
  second and announces each reminder when its moment arrives.

The watcher and the main loop run on different threads but share the store,
so the store uses a lock: only one thread at a time may read or change the
list. Without it, both could edit the file at once and lose a reminder.
"""

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from jarvis.core.when import describe_due, describe_duration, parse_duration, parse_when
from jarvis.tools.base import Tool

log = logging.getLogger(__name__)

Clock = Callable[[], datetime]

# A reminder that was due more than this long ago was missed (Jarvis was off).
LATE_AFTER = timedelta(minutes=2)


@dataclass(frozen=True)
class Reminder:
    id: int
    text: str  # empty for a timer
    due: datetime
    created: datetime

    @property
    def is_timer(self) -> bool:
        return not self.text

    def label(self) -> str:
        """'call mom' or 'a 10 minute timer'."""
        if self.text:
            return self.text
        length = describe_duration(self.due - self.created)
        return f"a {length.removesuffix('s') if length.count(' ') == 1 else length} timer"

    def announcement(self, now: datetime) -> str:
        """What Jarvis says when the moment arrives."""
        if now - self.due > LATE_AFTER:
            when = describe_due(self.due, now).removeprefix("at ")
            return f"While I was off, you had a reminder for {when}: {self.label()}."
        if self.is_timer:
            return f"Time's up! Your {self.label().removeprefix('a ')} is done."
        return f"Reminder: {self.text}."


class ReminderStore:
    """Reminders in a JSON file. Safe to use from several threads."""

    def __init__(self, path: Path | None) -> None:
        self._path = path  # None = keep them in memory only (used by tests)
        self._lock = threading.Lock()
        self._items: list[Reminder] | None = None  # loaded on first use

    def _load(self) -> list[Reminder]:
        if self._items is None:
            self._items = []
            if self._path and self._path.exists():
                try:
                    for row in json.loads(self._path.read_text(encoding="utf-8")):
                        self._items.append(
                            Reminder(
                                id=int(row["id"]),
                                text=str(row["text"]),
                                due=datetime.fromisoformat(row["due"]),
                                created=datetime.fromisoformat(row["created"]),
                            )
                        )
                except (ValueError, KeyError, TypeError):
                    log.warning("Could not read %s; starting with no reminders.", self._path)
        return self._items

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {**asdict(item), "due": item.due.isoformat(), "created": item.created.isoformat()}
            for item in self._load()
        ]
        # Write a temporary file, then swap it in: a crash mid-write can't leave half a file.
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        temporary.replace(self._path)

    def add(self, text: str, due: datetime, now: datetime) -> Reminder:
        with self._lock:
            items = self._load()
            reminder = Reminder(
                id=max((item.id for item in items), default=0) + 1,
                text=text.strip().rstrip("."),
                due=due,
                created=now,
            )
            items.append(reminder)
            self._save()
            return reminder

    def pending(self) -> list[Reminder]:
        """All reminders still to come, soonest first."""
        with self._lock:
            return sorted(self._load(), key=lambda item: item.due)

    def pop_due(self, now: datetime) -> list[Reminder]:
        """Take out every reminder whose moment has come."""
        with self._lock:
            items = self._load()
            due = [item for item in items if item.due <= now]
            if due:
                self._items = [item for item in items if item.due > now]
                self._save()
            return sorted(due, key=lambda item: item.due)

    def cancel(self, which: str = "all") -> list[Reminder]:
        """Remove reminders: 'all', 'timers', 'reminders', or ones whose text contains `which`."""
        which = which.strip().lower()
        with self._lock:
            items = self._load()

            def chosen(item: Reminder) -> bool:
                if which in {"", "all", "everything"}:
                    return True
                if which in {"timer", "timers"}:
                    return item.is_timer
                if which in {"reminder", "reminders"}:
                    return not item.is_timer
                return bool(item.text) and which in item.text.lower()

            removed = [item for item in items if chosen(item)]
            if removed:
                self._items = [item for item in items if not chosen(item)]
                self._save()
            return removed


def describe_pending(reminders: list[Reminder], now: datetime) -> str:
    """'You have 2 reminders: call mom at 5 PM; a 10 minute timer with 4 minutes left.'"""
    if not reminders:
        return "You have no reminders or timers."
    parts = []
    for item in reminders:
        if item.is_timer:
            parts.append(f"{item.label()} with {describe_duration(item.due - now)} left")
        else:
            parts.append(f"{item.text} {describe_due(item.due, now)}")
    count = len(reminders)
    return f"You have {count} reminder{'' if count == 1 else 's'}: " + "; ".join(parts) + "."


def make_reminder_tools(store: ReminderStore, now: Clock = datetime.now) -> list[Tool]:
    """`set_reminder` (also timers) and `manage_reminders` (list or cancel)."""

    def set_reminder(when: str, text: str = "") -> str:
        moment = now()
        due = parse_when(when, moment)
        if due is None:
            return (
                f"Error: I couldn't understand the time '{when}'. "
                "Try 'in 10 minutes', 'at 5:30 pm' or 'tomorrow at 9 am'."
            )
        if due <= moment:
            return f"Error: {when} has already passed."
        reminder = store.add(text, due, moment)
        if reminder.is_timer:
            return f"Timer set for {describe_duration(due - moment)}."
        # "in 10 minutes" reads better as a countdown; "at 5 PM" as a clock time.
        length = parse_duration(when)
        when_said = (
            f"in {describe_duration(length)}" if length is not None else describe_due(due, moment)
        )
        return f"Okay, I'll remind you {when_said}: {reminder.text}."

    def manage_reminders(action: str = "list", which: str = "all") -> str:
        if action == "cancel":
            removed = store.cancel(which)
            if not removed:
                return "There was nothing to cancel."
            if len(removed) == 1:
                return f"Cancelled {removed[0].label()}."
            return f"Cancelled {len(removed)} reminders and timers."
        return describe_pending(store.pending(), now())

    return [
        Tool(
            name="set_reminder",
            description=(
                "Set a reminder or a timer. Leave text empty for a timer, e.g. "
                "when='10 minutes'. For a reminder: when='at 5 pm', text='call mom'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "when": {
                        "type": "string",
                        "description": "e.g. 'in 10 minutes', 'at 5:30 pm', 'tomorrow at 9 am'",
                    },
                    "text": {"type": "string", "description": "what to remind about"},
                },
                "required": ["when"],
            },
            run=set_reminder,
        ),
        Tool(
            name="manage_reminders",
            description="List the user's reminders and timers, or cancel them.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "cancel"]},
                    "which": {
                        "type": "string",
                        "description": "for cancel: 'all', 'timers', 'reminders' or a word "
                        "from the reminder",
                    },
                },
            },
            run=manage_reminders,
        ),
    ]


class ReminderWatcher:
    """Checks the clock in the background and announces reminders when they are due."""

    def __init__(
        self,
        store: ReminderStore,
        announce: Callable[[str], None],
        now: Clock = datetime.now,
        every_seconds: float = 1.0,
    ) -> None:
        self._store = store
        self._announce = announce
        self._now = now
        self._every = every_seconds

    def check(self) -> int:
        """Announce everything that is due now. Returns how many were announced."""
        moment = self._now()
        due = self._store.pop_due(moment)
        for reminder in due:
            try:
                self._announce(reminder.announcement(moment))
            except Exception:  # noqa: BLE001 - one failed announcement must not stop the rest
                log.exception("Could not announce reminder %s", reminder.id)
        return len(due)

    def start(self) -> threading.Thread:
        def run() -> None:
            while True:
                try:
                    self.check()
                except Exception:  # noqa: BLE001 - e.g. the file is locked for a moment
                    log.exception("Reminder check failed")
                time.sleep(self._every)

        thread = threading.Thread(target=run, daemon=True, name="reminders")
        thread.start()
        return thread

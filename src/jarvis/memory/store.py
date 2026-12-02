"""Long-term memory for Jarvis, stored in a SQLite database file.

Why SQLite? It is a full SQL database that lives in a single file and ships
with Python, so there is no server to install. Phones, browsers and many
desktop apps use it for exactly this kind of local storage.

Two tables:
- messages: every chat turn, so Jarvis can continue where you left off
- facts:    short things you asked Jarvis to remember ("my exam is Friday")
"""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    role       TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT    NOT NULL,
    created_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    content    TEXT    NOT NULL UNIQUE,
    created_at TEXT    NOT NULL
);
"""


@dataclass(frozen=True)
class Fact:
    id: int
    content: str


class MemoryStore:
    """Reads and writes Jarvis's memory. Pass ':memory:' for a throwaway database (tests)."""

    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # ----- conversation history -----

    def add_message(self, role: str, content: str) -> None:
        # The "?" placeholders let SQLite insert values safely.
        # Never build SQL with f-strings: that opens the door to SQL injection.
        with self._db:
            self._db.execute(
                "INSERT INTO messages (role, content, created_at) VALUES (?, ?, ?)",
                (role, content, _now()),
            )

    def recent_messages(self, limit: int) -> list[dict[str, str]]:
        """The last `limit` messages, oldest first, in the format the model expects."""
        rows = self._db.execute(
            "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def clear_messages(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM messages")

    # ----- facts -----

    def add_fact(self, content: str) -> bool:
        """Save a fact. Returns False if it was already saved."""
        content = content.strip()
        if not content:
            return False
        with self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO facts (content, created_at) VALUES (?, ?)",
                (content, _now()),
            )
        return cursor.rowcount == 1

    def list_facts(self) -> list[Fact]:
        rows = self._db.execute("SELECT id, content FROM facts ORDER BY id").fetchall()
        return [Fact(id=row[0], content=row[1]) for row in rows]

    def forget_fact(self, fact_id: int) -> bool:
        """Delete one fact by its number. Returns False if no such fact."""
        with self._db:
            cursor = self._db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        return cursor.rowcount == 1


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

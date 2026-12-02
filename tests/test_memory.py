"""Memory tests use an in-memory SQLite database (':memory:'), so no files are created."""

from pathlib import Path

import pytest

from jarvis.memory.store import MemoryStore


@pytest.fixture
def memory() -> MemoryStore:
    return MemoryStore(":memory:")


def test_recent_messages_returns_latest_in_order(memory: MemoryStore) -> None:
    for i in range(5):
        memory.add_message("user", f"msg {i}")
    assert memory.recent_messages(limit=2) == [
        {"role": "user", "content": "msg 3"},
        {"role": "user", "content": "msg 4"},
    ]


def test_clear_messages(memory: MemoryStore) -> None:
    memory.add_message("user", "hi")
    memory.clear_messages()
    assert memory.recent_messages(limit=10) == []


def test_facts_are_saved_once_and_can_be_forgotten(memory: MemoryStore) -> None:
    assert memory.add_fact("My exam is on Friday")
    assert not memory.add_fact("My exam is on Friday")  # duplicate ignored
    assert not memory.add_fact("   ")  # blank ignored
    facts = memory.list_facts()
    assert [f.content for f in facts] == ["My exam is on Friday"]
    assert memory.forget_fact(facts[0].id)
    assert not memory.forget_fact(facts[0].id)
    assert memory.list_facts() == []


def test_memory_survives_restart(tmp_path: Path) -> None:
    db = tmp_path / "sub" / "jarvis.db"
    first = MemoryStore(db)
    first.add_fact("I live in Kolkata")
    first.add_message("user", "hello")
    first.close()

    second = MemoryStore(db)
    assert [f.content for f in second.list_facts()] == ["I live in Kolkata"]
    assert second.recent_messages(limit=5) == [{"role": "user", "content": "hello"}]
    second.close()


def test_rejects_unknown_role(memory: MemoryStore) -> None:
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        memory.add_message("system", "not allowed")

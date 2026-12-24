"""Reminders, timers and the daily briefing."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from jarvis.core.agent import Agent
from jarvis.core.commands import Command, match_command
from jarvis.core.when import (
    describe_due,
    describe_duration,
    normalise,
    parse_duration,
    parse_when,
    spoken_clock,
)
from jarvis.memory.store import MemoryStore
from jarvis.tools import default_tools
from jarvis.tools.base import ToolRegistry
from jarvis.tools.briefing import greeting, make_briefing_tool
from jarvis.tools.reminders import (
    Reminder,
    ReminderStore,
    ReminderWatcher,
    describe_pending,
    make_reminder_tools,
)

# Thursday 24 December 2026, 4 PM
NOW = datetime(2026, 12, 24, 16, 0)


class Clock:
    """A clock the test can move forward by hand."""

    def __init__(self, start: datetime = NOW) -> None:
        self.time = start

    def __call__(self) -> datetime:
        return self.time


# ----- understanding times -----


def test_normalise_cleans_spoken_times() -> None:
    assert normalise("At 5:30 P.M.!") == "at 5 30 pm"
    assert normalise("9am") == "9 am"
    assert normalise("a 10-minute timer") == "a 10 minute timer"
    assert normalise("5 30 p m") == "5 30 pm"


@pytest.mark.parametrize(
    ("said", "seconds"),
    [
        ("10 minutes", 600),
        ("in 10 minutes", 600),
        ("for 45 seconds", 45),
        ("a minute", 60),
        ("an hour", 3600),
        ("five minutes", 300),
        ("twenty five minutes", 1500),
        ("1 hour and 30 minutes", 5400),
        ("2 hours 15 minutes", 8100),
        ("an hour and a half", 5400),
        ("half an hour", 1800),
        ("10-minute", 600),
        ("3 mins", 180),
    ],
)
def test_parse_duration(said: str, seconds: int) -> None:
    assert parse_duration(said) == timedelta(seconds=seconds)


@pytest.mark.parametrize("said", ["", "soon", "10", "the kitchen in 10 minutes", "potato minutes"])
def test_parse_duration_rejects_other_words(said: str) -> None:
    assert parse_duration(said) is None


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("in 10 minutes", datetime(2026, 12, 24, 16, 10)),
        ("at 5 30 pm", datetime(2026, 12, 24, 17, 30)),
        ("at 5:30 p.m.", datetime(2026, 12, 24, 17, 30)),
        ("at 17:30", datetime(2026, 12, 24, 17, 30)),
        ("5pm", datetime(2026, 12, 24, 17, 0)),
        # no am/pm: the next one still ahead
        ("at 5", datetime(2026, 12, 24, 17, 0)),
        ("at 3", datetime(2026, 12, 25, 3, 0)),
        ("at 9 am", datetime(2026, 12, 25, 9, 0)),  # already past today: tomorrow
        ("at noon", datetime(2026, 12, 25, 12, 0)),
        ("at midnight", datetime(2026, 12, 25, 0, 0)),
        ("tomorrow", datetime(2026, 12, 25, 9, 0)),
        ("tomorrow at 7 30 am", datetime(2026, 12, 25, 7, 30)),
        ("at 9 tomorrow", datetime(2026, 12, 25, 9, 0)),
        ("tomorrow morning", datetime(2026, 12, 25, 9, 0)),
        ("tonight", datetime(2026, 12, 24, 20, 0)),
        ("tonight at 8", datetime(2026, 12, 24, 20, 0)),
        ("this evening", datetime(2026, 12, 24, 18, 0)),
        ("at 6 in the evening", datetime(2026, 12, 24, 18, 0)),
        ("by 6", datetime(2026, 12, 24, 18, 0)),
        ("2026-12-31T23:59", datetime(2026, 12, 31, 23, 59)),
    ],
)
def test_parse_when(said: str, expected: datetime) -> None:
    assert parse_when(said, NOW) == expected


@pytest.mark.parametrize("said", ["", "whenever", "at 25", "at 13 pm", "at 5 99"])
def test_parse_when_rejects_nonsense(said: str) -> None:
    assert parse_when(said, NOW) is None


def test_spoken_times() -> None:
    assert spoken_clock(datetime(2026, 1, 1, 17, 30)) == "5:30 PM"
    assert spoken_clock(datetime(2026, 1, 1, 0, 5)) == "12:05 AM"
    assert spoken_clock(datetime(2026, 1, 1, 9)) == "9 AM"
    assert describe_due(datetime(2026, 12, 24, 17), NOW) == "at 5 PM"
    assert describe_due(datetime(2026, 12, 25, 9), NOW) == "tomorrow at 9 AM"
    assert describe_due(datetime(2026, 12, 26, 9), NOW) == "on Saturday 26 December at 9 AM"
    assert describe_duration(timedelta(minutes=90)) == "1 hour 30 minutes"
    assert describe_duration(timedelta(seconds=1)) == "1 second"
    assert describe_duration(timedelta(seconds=-3)) == "0 seconds"


# ----- the fast lane -----


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        (
            "Remind me to call Mom at 5:30 p.m.",
            Command("set_reminder", {"when": "at 5 30 p m", "text": "call mom"}),
        ),
        (
            "Jarvis, remind me in 10 minutes to drink water.",
            Command("set_reminder", {"when": "in 10 minutes", "text": "drink water"}),
        ),
        (
            "remind me to check the oven in the kitchen in 10 minutes",
            Command(
                "set_reminder", {"when": "in 10 minutes", "text": "check the oven in the kitchen"}
            ),
        ),
        (
            "remind me about the meeting tomorrow at 9 am",
            Command("set_reminder", {"when": "tomorrow at 9 am", "text": "the meeting"}),
        ),
        ("Set a timer for 5 minutes.", Command("set_reminder", {"when": "5 minutes", "text": ""})),
        ("10-minute timer", Command("set_reminder", {"when": "10-minute", "text": ""})),
        ("start a timer for an hour", Command("set_reminder", {"when": "an hour", "text": ""})),
        ("What are my reminders?", Command("manage_reminders", {"action": "list"})),
        ("How much time is left?", Command("manage_reminders", {"action": "list"})),
        (
            "Cancel the timer",
            Command("manage_reminders", {"action": "cancel", "which": "timers"}),
        ),
        (
            "delete all my reminders",
            Command("manage_reminders", {"action": "cancel", "which": "reminders"}),
        ),
        (
            "cancel the reminder to call mom",
            Command("manage_reminders", {"action": "cancel", "which": "call mom"}),
        ),
        ("Good morning, Jarvis!", Command("daily_briefing")),
        ("give me my daily briefing", Command("daily_briefing")),
        ("brief me", Command("daily_briefing")),
    ],
)
def test_reminder_commands_take_the_fast_lane(said: str, expected: Command) -> None:
    assert match_command(said) == expected


@pytest.mark.parametrize(
    "said", ["remind me", "remind me to call mom", "set a timer", "what is a timer"]
)
def test_unclear_reminders_go_to_the_model(said: str) -> None:
    assert match_command(said) is None


def test_old_commands_still_work() -> None:
    assert match_command("stop the music") == Command("control_laptop", {"action": "play_pause"})
    assert match_command("play kesariya") == Command(
        "play_youtube", {"query": "kesariya", "play": True}
    )


# ----- the store -----


def test_store_saves_to_a_file_and_loads_it_back(tmp_path: Path) -> None:
    path = tmp_path / "data" / "reminders.json"
    store = ReminderStore(path)
    first = store.add("call mom.", NOW + timedelta(hours=1), NOW)
    store.add("", NOW + timedelta(minutes=5), NOW)
    assert first == Reminder(1, "call mom", NOW + timedelta(hours=1), NOW)

    again = ReminderStore(path)
    assert [r.text for r in again.pending()] == ["", "call mom"]  # soonest first
    assert json.loads(path.read_text(encoding="utf-8"))[0]["due"] == "2026-12-24T17:00:00"


def test_broken_file_starts_empty(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    path.write_text("not json", encoding="utf-8")
    assert ReminderStore(path).pending() == []


def test_pop_due_takes_only_what_is_due() -> None:
    store = ReminderStore(None)
    store.add("soon", NOW + timedelta(minutes=1), NOW)
    store.add("later", NOW + timedelta(hours=1), NOW)
    assert store.pop_due(NOW) == []
    assert [r.text for r in store.pop_due(NOW + timedelta(minutes=2))] == ["soon"]
    assert [r.text for r in store.pending()] == ["later"]


def test_cancel_by_kind_or_by_word() -> None:
    store = ReminderStore(None)
    store.add("call mom", NOW + timedelta(hours=1), NOW)
    store.add("buy milk", NOW + timedelta(hours=2), NOW)
    store.add("", NOW + timedelta(minutes=5), NOW)
    assert [r.label() for r in store.cancel("timers")] == ["a 5 minute timer"]
    assert [r.text for r in store.cancel("MILK")] == ["buy milk"]
    assert store.cancel("nothing like this") == []
    assert len(store.cancel("all")) == 1
    assert store.pending() == []


def test_announcements() -> None:
    reminder = Reminder(1, "call mom", NOW, NOW - timedelta(hours=1))
    timer = Reminder(2, "", NOW, NOW - timedelta(minutes=10))
    assert reminder.announcement(NOW) == "Reminder: call mom."
    assert timer.announcement(NOW) == "Time's up! Your 10 minute timer is done."
    # Jarvis was off when it was due
    missed = reminder.announcement(NOW + timedelta(hours=3))
    assert missed == "While I was off, you had a reminder for 4 PM: call mom."


def test_describe_pending() -> None:
    items = [
        Reminder(1, "", NOW + timedelta(minutes=4), NOW - timedelta(minutes=6)),
        Reminder(2, "call mom", NOW + timedelta(hours=1), NOW),
    ]
    assert describe_pending([], NOW) == "You have no reminders or timers."
    assert describe_pending(items, NOW) == (
        "You have 2 reminders: a 10 minute timer with 4 minutes left; call mom at 5 PM."
    )


# ----- the tools -----


def reminder_tools(clock: Clock) -> tuple[ToolRegistry, ReminderStore]:
    store = ReminderStore(None)
    return ToolRegistry(make_reminder_tools(store, now=clock)), store


def test_set_reminder_and_timer_tools() -> None:
    tools, store = reminder_tools(Clock())
    assert (
        tools.call("set_reminder", {"when": "at 5 30 p m", "text": "call mom"})
        == "Okay, I'll remind you at 5:30 PM: call mom."
    )
    assert (
        tools.call("set_reminder", {"when": "in 10 minutes", "text": "drink water"})
        == "Okay, I'll remind you in 10 minutes: drink water."
    )
    assert tools.call("set_reminder", {"when": "5 minutes"}) == "Timer set for 5 minutes."
    assert len(store.pending()) == 3
    assert tools.call("manage_reminders", {"action": "list"}).startswith("You have 3 reminders:")
    assert tools.call("manage_reminders", {"action": "cancel", "which": "timers"}) == (
        "Cancelled a 5 minute timer."
    )
    assert tools.call("manage_reminders", {"action": "cancel"}) == (
        "Cancelled 2 reminders and timers."
    )
    assert tools.call("manage_reminders", {"action": "cancel"}) == "There was nothing to cancel."


def test_set_reminder_explains_bad_times() -> None:
    tools, store = reminder_tools(Clock())
    assert tools.call("set_reminder", {"when": "whenever"}).startswith("Error:")
    assert tools.call("set_reminder", {"when": "2020-01-01T10:00"}).startswith("Error:")
    assert store.pending() == []


def test_agent_sets_a_reminder_without_the_model() -> None:
    class NoModel:
        def chat(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("the fast lane should not need the model")

    agent = Agent(NoModel(), MemoryStore(":memory:"), tools=default_tools(MemoryStore(":memory:")))  # type: ignore[arg-type]
    answer = agent.reply("Set a timer for 5 minutes")
    assert answer == "Timer set for 5 minutes."


def test_default_tools_include_reminders_and_briefing() -> None:
    names = default_tools(MemoryStore(":memory:")).names()
    assert {"set_reminder", "manage_reminders", "daily_briefing"} <= set(names)


# ----- the watcher -----


def test_watcher_announces_when_due() -> None:
    clock = Clock()
    store = ReminderStore(None)
    store.add("stretch", NOW + timedelta(minutes=1), NOW)
    heard: list[str] = []
    watcher = ReminderWatcher(store, heard.append, now=clock)

    assert watcher.check() == 0
    clock.time += timedelta(minutes=1)
    assert watcher.check() == 1
    assert heard == ["Reminder: stretch."]
    assert watcher.check() == 0  # said only once
    assert store.pending() == []


def test_watcher_keeps_going_when_speaking_fails() -> None:
    store = ReminderStore(None)
    store.add("one", NOW, NOW)
    store.add("two", NOW, NOW)
    heard: list[str] = []

    def flaky(message: str) -> None:
        if "one" in message:
            raise RuntimeError("no speakers")
        heard.append(message)

    assert ReminderWatcher(store, flaky, now=Clock()).check() == 2
    assert heard == ["Reminder: two."]


def test_watcher_thread_announces(tmp_path: Path) -> None:
    import threading

    store = ReminderStore(tmp_path / "r.json")
    store.add("now", datetime.now() - timedelta(seconds=1), datetime.now())
    said = threading.Event()
    ReminderWatcher(store, lambda _message: said.set(), every_seconds=0.01).start()
    assert said.wait(timeout=2)


# ----- the briefing -----


def test_greeting_follows_the_clock() -> None:
    assert greeting(datetime(2026, 1, 1, 2)) == "Hello, you're up late"
    assert greeting(datetime(2026, 1, 1, 8)) == "Good morning"
    assert greeting(datetime(2026, 1, 1, 13)) == "Good afternoon"
    assert greeting(datetime(2026, 1, 1, 20)) == "Good evening"


def test_briefing_with_weather_and_reminders() -> None:
    store = ReminderStore(None)
    store.add("call mom", NOW + timedelta(hours=1), NOW)
    store.add("next year's plan", NOW + timedelta(days=3), NOW)  # not today: left out
    briefing = make_briefing_tool(
        store, weather=lambda city: f"{city}, India: clear sky, 24°C.", city="Kolkata", now=Clock()
    )
    assert briefing.run() == (
        "Good afternoon! It's 4 PM on Thursday, 24 December. "
        "The weather in Kolkata, India: clear sky, 24°C. "
        "Today you have 1 reminder: call mom at 5 PM."
    )


def test_briefing_without_city_or_internet() -> None:
    store = ReminderStore(None)
    no_city = make_briefing_tool(store, weather=lambda _city: "sunny", now=Clock())
    assert no_city.run() == (
        "Good afternoon! It's 4 PM on Thursday, 24 December. "
        "You have no reminders for the rest of today."
    )

    def offline(_city: str) -> str:
        raise OSError("no internet")

    broken = make_briefing_tool(store, weather=offline, city="Kolkata", now=Clock())
    assert "I couldn't get the weather right now." in broken.run()

    unknown = make_briefing_tool(
        store, weather=lambda c: f"I couldn't find a place called '{c}'.", city="Xyz", now=Clock()
    )
    assert "I couldn't find a place called 'Xyz'." in unknown.run()

"""Tool: a short spoken daily briefing.

"Good morning, Jarvis" gives: a greeting, the day and time, the weather in
your home city (Open-Meteo, free and keyless) and what reminders are coming.

It's built from other parts: the weather tool and the reminder store. Each
part is optional and a failure in one part (say, no internet for the weather)
only drops that sentence, so you always get the rest of the briefing.
"""

import logging
from collections.abc import Callable
from datetime import datetime

from jarvis.core.when import spoken_clock
from jarvis.tools.base import Tool
from jarvis.tools.reminders import ReminderStore, describe_pending

log = logging.getLogger(__name__)


def greeting(moment: datetime) -> str:
    if moment.hour < 5:
        return "Hello, you're up late"
    if moment.hour < 12:
        return "Good morning"
    if moment.hour < 17:
        return "Good afternoon"
    return "Good evening"


def make_briefing_tool(
    reminders: ReminderStore,
    weather: Callable[[str], str] | None = None,
    city: str = "",
    now: Callable[[], datetime] = datetime.now,
) -> Tool:
    """`weather` gets the city name and returns a sentence (the weather tool's run)."""

    def daily_briefing() -> str:
        moment = now()
        lines = [
            f"{greeting(moment)}! It's {spoken_clock(moment)} on "
            f"{moment:%A}, {moment.day} {moment:%B}."
        ]
        if weather and city.strip():
            try:
                report = weather(city.strip())
                found = not report.startswith("I couldn't")
                lines.append(f"The weather in {report}" if found else report)
            except Exception:  # noqa: BLE001 - no internet etc.: skip only the weather
                log.warning("Briefing: could not get the weather", exc_info=True)
                lines.append("I couldn't get the weather right now.")
        upcoming = [item for item in reminders.pending() if item.due.date() == moment.date()]
        if upcoming:
            today = describe_pending(upcoming, moment).replace("You have", "Today you have", 1)
            lines.append(today)
        else:
            lines.append("You have no reminders for the rest of today.")
        return " ".join(lines)

    return Tool(
        name="daily_briefing",
        description="Give the user's daily briefing: time, date, weather and today's reminders.",
        parameters={"type": "object", "properties": {}},
        run=daily_briefing,
    )

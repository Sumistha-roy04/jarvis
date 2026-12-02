"""Tool: current date and time. Models don't know the time on their own."""

from collections.abc import Callable
from datetime import datetime

from jarvis.tools.base import Tool


def make_time_tool(now: Callable[[], datetime] = datetime.now) -> Tool:
    """`now` is injectable so tests can freeze the clock."""

    def get_current_time() -> str:
        return now().strftime("%A, %d %B %Y, %I:%M %p")

    return Tool(
        name="get_current_time",
        description="Get the current local date, day of the week and time.",
        parameters={"type": "object", "properties": {}},
        run=get_current_time,
    )

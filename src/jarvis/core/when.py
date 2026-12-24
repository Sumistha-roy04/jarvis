"""Understand spoken times like "in 10 minutes", "at 5:30 pm" or "tomorrow at 9".

Speech-to-text gives us plain words, and the fast lane (commands.py) has
already removed punctuation, so "5:30 p.m." may arrive as "5 30 p m". This
module turns such phrases into an exact `datetime`, and back into words
Jarvis can say ("at 5:30 PM", "tomorrow at 9 AM").

Everything takes `now` as an argument instead of reading the clock itself.
That keeps the functions "pure": the same input always gives the same
answer, so tests can pretend it is any time of day.
"""

import re
from datetime import datetime, timedelta

NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
}

UNIT_SECONDS: dict[str, int] = {
    "second": 1,
    "sec": 1,
    "minute": 60,
    "min": 60,
    "hour": 3600,
    "hr": 3600,
}

_NUMBER = r"\d+|(?:(?:twenty|thirty|forty|fifty) )?[a-z]+"
_UNIT = r"(?:second|sec|minute|min|hour|hr)s?"
# One "amount + unit" piece, e.g. "10 minutes", "twenty five seconds", "an hour".
_PIECE = re.compile(rf"(?P<n>{_NUMBER}) (?P<unit>{_UNIT})")
_CLOCK = re.compile(
    r"(?P<h>\d{1,2})(?: (?P<m>\d{2}))?(?: ?(?P<ampm>am|pm|a m|p m|o'clock|oclock))?"
)


def normalise(text: str) -> str:
    """'At 5:30 P.M.!' -> 'at 5 30 pm'. Also splits '10-minute' and '9am'."""
    text = text.lower().replace("p.m.", "pm").replace("a.m.", "am")
    text = re.sub(r"[^\w\s']", " ", text)  # punctuation (including ':' and '-') -> space
    text = re.sub(r"(\d)(am|pm)\b", r"\1 \2", text)  # "9am" -> "9 am"
    text = re.sub(r"\b(a|p) m\b", r"\1m", text)  # "p m" -> "pm"
    return " ".join(text.split())


def _number(word: str) -> int | None:
    if word.isdigit():
        return int(word)
    parts = word.split()
    if not parts or any(part not in NUMBER_WORDS for part in parts):
        return None
    return sum(NUMBER_WORDS[part] for part in parts)  # "twenty five" -> 25


def parse_duration(text: str) -> timedelta | None:
    """'10 minutes', 'an hour and a half', '1 hour 30 minutes', 'half an hour'.

    Returns None unless the whole phrase is a duration.
    """
    said = normalise(text)
    said = re.sub(r"^(for|in|after) ", "", said)
    if said in {"half an hour", "half hour", "a half hour"}:
        return timedelta(minutes=30)
    half = said.endswith(" and a half")
    if half:
        said = said.removesuffix(" and a half")

    seconds = 0
    last_unit = 0
    position = 0
    for piece in _PIECE.finditer(said):
        between = said[position : piece.start()].strip()
        if between not in {"", "and"}:
            return None  # words we don't understand between the pieces
        amount = _number(piece["n"])
        if amount is None:
            return None
        last_unit = UNIT_SECONDS[piece["unit"].rstrip("s")]
        seconds += amount * last_unit
        position = piece.end()
    if not seconds or said[position:].strip():
        return None
    if half:
        seconds += last_unit // 2
    return timedelta(seconds=seconds)


def _clock_time(text: str, day: datetime, evening: bool = False) -> datetime | None:
    """'5', '5 30 pm', '17 30', 'noon' on the given day, or None."""
    if text in {"noon", "midday"}:
        return day.replace(hour=12, minute=0, second=0, microsecond=0)
    if text == "midnight":
        return day.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    found = _CLOCK.fullmatch(text)
    if not found:
        return None
    hour, minute = int(found["h"]), int(found["m"] or 0)
    ampm = (found["ampm"] or "").replace(" ", "")
    if hour > 23 or minute > 59 or (ampm in {"am", "pm"} and not 1 <= hour <= 12):
        return None
    if ampm == "pm" and hour != 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    elif evening and hour < 12:
        hour += 12
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def parse_when(text: str, now: datetime) -> datetime | None:
    """When something should happen, or None if the phrase isn't a time.

    Understands:
      in 10 minutes / after an hour / 10 minutes   (from now)
      at 5 / at 5 30 pm / at 17:30 / at noon       (today, or tomorrow if already past)
      tomorrow / tomorrow at 9 am / tonight at 8   (a day word, then a time)
      2026-12-25T09:00                             (the exact format, as a model may send)
    """
    try:
        exact = datetime.fromisoformat(text.strip())
    except ValueError:
        pass
    else:
        # A time with a zone (e.g. "+05:30") is turned into the laptop's own local time.
        return exact.astimezone().replace(tzinfo=None) if exact.tzinfo else exact

    said = normalise(text)
    duration = parse_duration(said)
    if duration is not None:
        return now + duration

    day, evening, day_named = now, False, False
    for word, days in (("tomorrow", 1), ("today", 0), ("tonight", 0)):
        if said == word or said.startswith(word + " ") or said.endswith(" " + word):
            said = said.removeprefix(word).removesuffix(word).strip()
            day, evening, day_named = now + timedelta(days=days), word == "tonight", True
            break
    for word, hour in (("morning", 9), ("afternoon", 15), ("evening", 18)):
        if said in {word, f"in the {word}", f"this {word}"}:
            return now.replace(hour=hour, minute=0, second=0, microsecond=0) + timedelta(
                days=(day - now).days if day_named else int(now.hour >= hour)
            )
    said = re.sub(r"^(at|by|around) ", "", said)
    said = re.sub(r" (in the morning|am)$", " am", said)
    said = re.sub(r" (in the (afternoon|evening)|at night|pm)$", " pm", said)
    if not said and evening:
        return day.replace(hour=20, minute=0, second=0, microsecond=0)  # "tonight"
    if not said:
        return day.replace(hour=9, minute=0, second=0, microsecond=0) if day_named else None

    when = _clock_time(said, day, evening)
    if when is None:
        return None
    if day_named:
        return when
    # "at 5" with no am/pm means the next 5 o'clock still ahead: 5 AM, 5 PM or tomorrow.
    has_ampm = re.search(r"(am|pm)$", said) is not None
    choices = [when, when + timedelta(days=1)]
    if not has_ampm and when.hour < 12:
        choices.insert(1, when + timedelta(hours=12))
    return next(choice for choice in choices if choice > now)


def spoken_clock(moment: datetime) -> str:
    """17:30 -> '5:30 PM', 09:00 -> '9 AM'."""
    hour = moment.hour % 12 or 12
    minutes = f":{moment.minute:02d}" if moment.minute else ""
    return f"{hour}{minutes} {'AM' if moment.hour < 12 else 'PM'}"


def describe_due(due: datetime, now: datetime) -> str:
    """'at 5:30 PM', 'tomorrow at 9 AM', or 'on Friday 26 December at 9 AM'."""
    days = (due.date() - now.date()).days
    clock = f"at {spoken_clock(due)}"
    if days == 0:
        return clock
    if days == 1:
        return f"tomorrow {clock}"
    return f"on {due:%A} {due.day} {due:%B} {clock}"


def describe_duration(length: timedelta) -> str:
    """timedelta(minutes=90) -> '1 hour 30 minutes'; 45 seconds -> '45 seconds'."""
    total = max(0, round(length.total_seconds()))
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [
        f"{value} {unit}{'' if value == 1 else 's'}"
        for value, unit in ((hours, "hour"), (minutes, "minute"), (seconds, "second"))
        if value
    ]
    return " ".join(parts) or "0 seconds"

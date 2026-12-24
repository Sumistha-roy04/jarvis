"""The fast lane: everyday commands that don't need the AI model at all.

Asking the model to pick a tool costs two model calls, about 10 seconds on a
laptop CPU. But "open YouTube" or "volume up" always mean the same thing, so a
few simple patterns (regular expressions) can recognise them in a millisecond
and run the tool directly. Anything the patterns don't recognise still goes
to the model, so nothing is lost: this is only a shortcut.

Real assistants do the same: fixed phrases are handled by fast rules, and
only open-ended questions go to the big model.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from jarvis.core.when import parse_duration, parse_when
from jarvis.tools.apps import find_app

# Well-known websites that can be opened by name.
SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "instagram": "https://www.instagram.com",
    "linkedin": "https://www.linkedin.com",
    "chatgpt": "https://chatgpt.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.in",
    "wikipedia": "https://www.wikipedia.org",
}

# Phrases that each mean one control_laptop action.
LAPTOP_ACTIONS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"^(turn |increase |raise )?(the )?volume up$|^(increase|raise) (the )?volume$|^louder$"
        ),
        "volume_up",
    ),
    (
        re.compile(
            r"^(turn |decrease |lower )?(the )?volume down$"
            r"|^(decrease|lower|reduce) (the )?volume$|^quieter$"
        ),
        "volume_down",
    ),
    (re.compile(r"^(un)?mute( the (sound|volume|audio))?$"), "mute"),
    (re.compile(r"^(pause|resume|stop)( the)?( music| song| video)?$"), "play_pause"),
    (
        re.compile(r"^(next|skip)( song| track| video)?$|^skip (this|the) (song|track|video)$"),
        "next_track",
    ),
    (re.compile(r"^previous( song| track| video)?$|^go back( a)? (song|track)$"), "previous_track"),
    (re.compile(r"^skip( the| this)? (ad|ads|advert|advertisement)$"), "skip_ad"),
    (re.compile(r"^(take|capture) (a )?screenshot$|^screenshot$"), "screenshot"),
    (re.compile(r"^lock( the| my)? (laptop|computer|pc|screen)$"), "lock"),
]

# Polite or filler words around the command: "Jarvis, can you please open YouTube for me?"
_FILLER_START = re.compile(
    r"^((hey|hi|hello|ok|okay) )?(jarvis )?((can|could|would|will) you )?(please )?(just )?"
)
_FILLER_END = re.compile(r"( (please|for me|on my (laptop|computer|pc)|now|right now))+$")


# Words that can start a time phrase: "in 10 minutes", "at 5 pm", "tomorrow at 9".
_TIME_START = re.compile(
    r" (?=(in|after|at|by|tomorrow|tonight|today|this) )| (?=(tomorrow|tonight)$)"
)

_TIMER = (
    re.compile(r"^(set|start|put on|make)( me)?( a| the)? timer (for|of) (?P<d>.+)$"),
    re.compile(r"^(set |start )?(me )?(a |an )?(?P<d>.+?) timer$"),
    re.compile(r"^timer (for )?(?P<d>.+)$"),
)
_LIST_REMINDERS = re.compile(
    r"^((what are|list|show|read|tell me)( me)? )?(all )?(my |the )?(reminders|timers)$"
    r"|^(what|which) (reminders|timers) do i have$|^do i have any (reminders|timers)$"
    r"|^how (much|long) (time )?is left( on (the|my) timer)?$"
)
_CANCEL = re.compile(
    r"^(cancel|delete|remove|clear|stop)( all)?( of)?( my| the)? (?P<which>reminders?|timers?)$"
)
_CANCEL_ONE = re.compile(r"^(cancel|delete|remove)( the| my)? reminder (to|about|for) (?P<w>.+)$")
_BRIEFING = re.compile(
    r"^(good morning|morning)( jarvis)?$"
    r"|^((give|read|tell) me )?(my |the |today's )?(daily |morning )?briefing$"
    r"|^brief me$|^what's my day( look like)?$|^how does my day look$"
)


@dataclass(frozen=True)
class Command:
    """A recognised command: which tool to run, with which arguments."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


def reminder_command(said: str) -> Command | None:
    """'remind me to X in 10 minutes', 'remind me at 5 pm to X', timers, lists, briefing."""
    if _BRIEFING.match(said):
        return Command("daily_briefing")
    if _LIST_REMINDERS.match(said):
        return Command("manage_reminders", {"action": "list"})
    if cancel := _CANCEL.match(said):
        which = cancel["which"].rstrip("s") + "s"
        return Command("manage_reminders", {"action": "cancel", "which": which})
    if cancel_one := _CANCEL_ONE.match(said):
        return Command("manage_reminders", {"action": "cancel", "which": cancel_one["w"]})
    for pattern in _TIMER:
        timer = pattern.match(said)
        if timer and parse_duration(timer["d"]) is not None:
            return Command("set_reminder", {"when": timer["d"], "text": ""})

    rest = re.sub(r"^remind me ", "", said)
    if rest == said:
        return None
    # The time can be at the end ("remind me to X at 5 pm") or at the start
    # ("remind me in 10 minutes to X"). The text itself may contain "in" or "at"
    # ("check the oven in the kitchen in 10 minutes"), so try each place the time
    # could start and keep the first one that really reads as a time.
    now = datetime.now()
    for split in _TIME_START.finditer(rest):
        what, when = rest[: split.start()], rest[split.end() :]
        if parse_when(when, now) is not None:
            text = re.sub(r"^(to|about|that|of) ", "", what)
            if text:
                return Command("set_reminder", {"when": when, "text": text})
    first = re.match(r"^(?P<when>.+?) (to|about|that) (?P<what>.+)$", rest)
    if first and parse_when(first["when"], now) is not None:
        return Command("set_reminder", {"when": first["when"], "text": first["what"]})
    return None


def tidy(text: str) -> str:
    """Lower-case, drop punctuation and polite filler words."""
    text = re.sub(r"[^\w\s'-]", " ", text.lower())
    text = " ".join(text.split())
    text = _FILLER_START.sub("", text)
    return _FILLER_END.sub("", text).strip()


def match_command(text: str) -> Command | None:
    """Recognise an everyday command, or None to let the AI model handle it."""
    said = tidy(text)
    if not said:
        return None

    reminder = reminder_command(said)
    if reminder:
        return reminder

    # "search youtube for X", "search on youtube X", "search X on youtube", "youtube search X"
    search = (
        re.match(r"^(search|find|look up)( on| in)? youtube( for)? (?P<q>.+)$", said)
        or re.match(r"^(search|find|look up)( for)? (?P<q>.+?) (on|in) youtube$", said)
        or re.match(r"^youtube search( for)? (?P<q>.+)$", said)
    )
    if search:
        return Command("play_youtube", {"query": search["q"], "play": False})

    # "call mom", "call mom on whatsapp", "phone dad", "give priya a call"
    call = re.match(
        r"^(call|phone|ring|dial)( to)? (?P<name>.+?)( on (?P<app>whatsapp|phone|mobile))?$", said
    ) or re.match(r"^give (?P<name>.+?) a (call|ring)$", said)
    if call:
        app = call.groupdict().get("app") or ""
        arguments: dict[str, Any] = {"name": call["name"]}
        if app:
            arguments["app"] = "phone" if app == "mobile" else app
        return Command("call_contact", arguments)

    # "play X", "play X on youtube"
    play = re.match(r"^play (?P<q>.+?)( on youtube)?$", said)
    if play and play["q"] not in {"music", "it", "the music", "song"}:
        return Command("play_youtube", {"query": play["q"], "play": True})

    for pattern, action in LAPTOP_ACTIONS:
        if pattern.match(said):
            return Command("control_laptop", {"action": action})

    # "open X", "launch X", "start X": a known website or an app from the allowlist
    opened = re.match(
        r"^(open|launch|start|go to)( the)? (?P<name>.+?)( app| website| site)?$", said
    )
    if opened:
        name = opened["name"]
        if name in SITES:
            return Command("open_website", {"url": SITES[name]})
        app = find_app(name)
        if app:
            return Command("open_app", {"name": app})
    return None

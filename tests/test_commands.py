"""The fast lane: everyday commands recognised without the AI model."""

import pytest

from jarvis.core.commands import Command, match_command, tidy


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        # YouTube search (only show results)
        (
            "Search on YouTube, the top podcast in India.",
            Command("play_youtube", {"query": "the top podcast in india", "play": False}),
        ),
        (
            "search youtube for lofi beats",
            Command("play_youtube", {"query": "lofi beats", "play": False}),
        ),
        (
            "Search Arijit Singh songs on YouTube",
            Command("play_youtube", {"query": "arijit singh songs", "play": False}),
        ),
        # YouTube play
        ("Play Kesariya on YouTube.", Command("play_youtube", {"query": "kesariya", "play": True})),
        (
            "Jarvis, can you please play lo-fi music for me?",
            Command("play_youtube", {"query": "lo-fi music", "play": True}),
        ),
        # websites and apps
        ("Open YouTube on my laptop.", Command("open_website", {"url": "https://www.youtube.com"})),
        ("open gmail", Command("open_website", {"url": "https://mail.google.com"})),
        ("Open WhatsApp.", Command("open_app", {"name": "whatsapp"})),
        ("Could you launch Google Chrome?", Command("open_app", {"name": "chrome"})),
        ("open the calculator app", Command("open_app", {"name": "calculator"})),
        # calls
        ("Call Mom.", Command("call_contact", {"name": "mom"})),
        (
            "Please call Priya on WhatsApp",
            Command("call_contact", {"name": "priya", "app": "whatsapp"}),
        ),
        ("Phone dad on mobile", Command("call_contact", {"name": "dad", "app": "phone"})),
        ("Give Rahul a call", Command("call_contact", {"name": "rahul"})),
        # laptop control
        ("Volume up.", Command("control_laptop", {"action": "volume_up"})),
        ("Turn the volume down please", Command("control_laptop", {"action": "volume_down"})),
        ("Mute.", Command("control_laptop", {"action": "mute"})),
        ("Pause the music", Command("control_laptop", {"action": "play_pause"})),
        ("Next song", Command("control_laptop", {"action": "next_track"})),
        ("Skip the ad", Command("control_laptop", {"action": "skip_ad"})),
        ("Skip ads.", Command("control_laptop", {"action": "skip_ad"})),
        ("Take a screenshot.", Command("control_laptop", {"action": "screenshot"})),
        ("Lock my laptop", Command("control_laptop", {"action": "lock"})),
    ],
)
def test_everyday_commands_are_recognised(said: str, expected: Command) -> None:
    assert match_command(said) == expected


@pytest.mark.parametrize(
    "said",
    [
        "What's the weather in Bhubaneswar?",
        "Who is Rabindranath Tagore?",
        "Open the pod bay doors",  # not a known site or app: the model decides
        "Thank you.",
        "",
    ],
)
def test_everything_else_goes_to_the_model(said: str) -> None:
    assert match_command(said) is None


def test_tidy_removes_filler_and_punctuation() -> None:
    assert tidy("Hey Jarvis, could you please open YouTube for me?") == "open youtube"

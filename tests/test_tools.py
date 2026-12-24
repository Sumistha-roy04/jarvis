from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from jarvis.memory.store import MemoryStore
from jarvis.tools import default_tools
from jarvis.tools.apps import APPS, find_app, make_open_app_tool
from jarvis.tools.base import Tool, ToolRegistry
from jarvis.tools.browser import make_open_website_tool
from jarvis.tools.calculator import calculator_tool, evaluate
from jarvis.tools.clock import make_time_tool
from jarvis.tools.memory_tools import make_remember_tool
from jarvis.tools.system import make_system_tool
from jarvis.tools.weather import make_weather_tool
from jarvis.tools.web_search import make_search_tool
from jarvis.tools.wikipedia import USER_AGENT, make_wikipedia_tool
from jarvis.tools.youtube import make_youtube_tool

# ----- registry -----


def boom() -> str:
    raise RuntimeError("network down")


def test_registry_reports_errors_as_text_instead_of_crashing() -> None:
    registry = ToolRegistry(
        [Tool("boom", "fails", {"type": "object", "properties": {}}, boom), calculator_tool]
    )
    assert registry.call("missing", {}) == "Error: there is no tool named 'missing'."
    assert "network down" in registry.call("boom", {})
    assert "wrong arguments" in registry.call("calculate", {"nope": 1})


def test_default_tools_have_valid_schemas() -> None:
    registry = default_tools(MemoryStore(":memory:"))
    assert registry.names() == [
        "calculate",
        "call_contact",
        "control_laptop",
        "daily_briefing",
        "get_weather",
        "manage_reminders",
        "open_app",
        "open_website",
        "play_youtube",
        "remember_fact",
        "set_reminder",
        "web_search",
        "wikipedia",
    ]
    for schema in registry.schemas():
        assert schema["type"] == "function"
        assert schema["function"]["description"]
        assert schema["function"]["parameters"]["type"] == "object"


# ----- clock -----


def test_time_tool_formats_the_date() -> None:
    tool = make_time_tool(now=lambda: datetime(2026, 12, 2, 13, 5))
    assert tool.run() == "Wednesday, 02 December 2026, 01:05 PM"


# ----- calculator -----


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("2 ** 10", 1024), ("-7 // 2", -4), ("sqrt(16)", 4)],
)
def test_calculator_math(expression: str, expected: float) -> None:
    assert evaluate(expression) == expected


def test_calculator_formats_results() -> None:
    assert calculator_tool.run(expression="10 / 4") == "2.5"
    assert calculator_tool.run(expression="10 / 2") == "5"


@pytest.mark.parametrize(
    "expression", ["__import__('os').system('dir')", "open('x')", "2 ** 1000", "'a' * 3"]
)
def test_calculator_refuses_anything_but_math(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate(expression)


# ----- weather (fake Open-Meteo server) -----


def weather_server(found: bool = True) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "geocoding-api.open-meteo.com":
            assert request.url.params["name"] == "Kolkata"
            results = [{"name": "Kolkata", "country": "India", "latitude": 22.5, "longitude": 88.3}]
            return httpx.Response(200, json={"results": results if found else []})
        assert request.url.params["latitude"] == "22.5"
        current = {
            "temperature_2m": 27.4,
            "apparent_temperature": 29.0,
            "relative_humidity_2m": 61,
            "weather_code": 2,
            "wind_speed_10m": 8.3,
        }
        return httpx.Response(200, json={"current": current})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_weather_tool_describes_current_weather() -> None:
    tool = make_weather_tool(http=weather_server())
    assert tool.run(city="Kolkata") == (
        "Kolkata, India: partly cloudy, 27.4°C (feels like 29.0°C), humidity 61%, wind 8.3 km/h."
    )


def test_weather_tool_unknown_city() -> None:
    tool = make_weather_tool(http=weather_server(found=False))
    assert tool.run(city="Kolkata") == "I couldn't find a place called 'Kolkata'."


# ----- remember -----


def test_remember_tool_saves_to_memory() -> None:
    memory = MemoryStore(":memory:")
    tool = make_remember_tool(memory)
    assert tool.run(fact="User likes cricket") == "Saved."
    assert tool.run(fact="User likes cricket") == "I already knew that."
    assert [f.content for f in memory.list_facts()] == ["User likes cricket"]


# ----- web search (fake search function) -----


def test_web_search_formats_results() -> None:
    def fake_search(query: str, max_results: int) -> list[dict[str, Any]]:
        assert query == "IPL 2026 winner"
        assert max_results == 5
        return [{"title": "IPL final", "body": "Team X won.", "href": "https://example.com/ipl"}]

    tool = make_search_tool(search=fake_search)
    assert tool.run(query="IPL 2026 winner") == (
        "1. IPL final\n   Team X won.\n   Source: https://example.com/ipl"
    )


def test_web_search_no_results() -> None:
    tool = make_search_tool(search=lambda query, n: [])
    assert tool.run(query="zzzz").startswith("No web results for 'zzzz'.")


# ----- wikipedia (fake Wikipedia server) -----


def wikipedia_server(found: bool = True) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search/page"):
            assert request.url.params["q"] == "tagore"
            pages = [{"key": "Rabindranath_Tagore"}] if found else []
            return httpx.Response(200, json={"pages": pages})
        assert request.url.path.endswith("/page/summary/Rabindranath_Tagore")
        return httpx.Response(
            200,
            json={
                "title": "Rabindranath Tagore",
                "extract": "Bengali poet and writer.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/R_T"}},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_wikipedia_returns_summary_with_source() -> None:
    tool = make_wikipedia_tool(http=wikipedia_server())
    assert tool.run(topic="tagore") == (
        "Rabindranath Tagore: Bengali poet and writer.\nSource: https://en.wikipedia.org/wiki/R_T"
    )


def test_wikipedia_no_match() -> None:
    tool = make_wikipedia_tool(http=wikipedia_server(found=False))
    assert tool.run(topic="tagore") == "Wikipedia has no article matching 'tagore'."


def test_wikipedia_failure_points_the_model_to_web_search() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, request=request)

    tool = make_wikipedia_tool(http=httpx.Client(transport=httpx.MockTransport(handler)))
    result = tool.run(topic="tagore")
    assert result.startswith("Wikipedia is not reachable right now")
    assert result.endswith("Use web_search instead.")


def test_wikipedia_user_agent_has_contact_details() -> None:
    # Wikipedia refuses clients that don't say how to reach their maintainer.
    assert "https://github.com/" in USER_AGENT


# ----- open website -----


@pytest.mark.parametrize(
    ("url", "opened"),
    [("youtube.com", "https://youtube.com"), ("http://example.com", "http://example.com")],
)
def test_open_website_adds_https_and_opens(url: str, opened: str) -> None:
    seen: list[str] = []

    def opener(url: str) -> bool:
        seen.append(url)
        return True

    tool = make_open_website_tool(opener=opener)
    assert tool.run(url=url) == f"Opened {opened} in the browser."
    assert seen == [opened]


@pytest.mark.parametrize("url", ["file:///C:/Windows/system32", "javascript:alert(1)", "https://"])
def test_open_website_refuses_non_web_links(url: str) -> None:
    seen: list[str] = []

    def opener(url: str) -> bool:
        seen.append(url)
        return True

    tool = make_open_website_tool(opener=opener)
    assert tool.run(url=url) == "I can only open http or https web addresses."
    assert seen == []


# ----- YouTube -----


def recorder(opened: list[str]) -> Callable[[str], bool]:
    def opener(url: str) -> bool:
        opened.append(url)
        return True

    return opener


def youtube_server(page: str, status: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == "lofi music"
        return httpx.Response(status, text=page)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_youtube_plays_the_first_video() -> None:
    opened: list[str] = []
    page = 'junk "videoId":"abcDEF123_-" more "videoId":"zzzzzzzzzzz"'
    tool = make_youtube_tool(http=youtube_server(page), opener=recorder(opened))

    assert tool.run(query="lofi music") == "Playing the top YouTube result for 'lofi music'."
    assert opened == ["https://www.youtube.com/watch?v=abcDEF123_-"]


@pytest.mark.parametrize(("page", "status"), [("no videos here", 200), ("", 500)])
def test_youtube_falls_back_to_search_results(page: str, status: int) -> None:
    opened: list[str] = []
    tool = make_youtube_tool(http=youtube_server(page, status), opener=recorder(opened))

    assert tool.run(query="lofi music").startswith("Opened YouTube search results")
    assert opened == ["https://www.youtube.com/results?search_query=lofi+music"]


def test_youtube_search_only_does_not_fetch() -> None:
    opened: list[str] = []
    tool = make_youtube_tool(http=youtube_server("unused"), opener=recorder(opened))
    tool.run(query="lofi music", play=False)
    assert opened == ["https://www.youtube.com/results?search_query=lofi+music"]


# ----- open apps -----


@pytest.mark.parametrize(
    ("said", "app"),
    [
        ("Notepad", "notepad"),
        ("calc", "calculator"),
        ("Google Chrome", "chrome"),
        ("VS Code", "vs code"),
        ("whatsapp app", "whatsapp"),
        ("rm -rf /", None),
    ],
)
def test_find_app_understands_common_names(said: str, app: str | None) -> None:
    assert find_app(said) == app


def test_open_app_runs_only_our_own_command() -> None:
    runs: list[list[str]] = []
    tool = make_open_app_tool(run=runs.append, platform="win32")

    assert tool.run(name="Calculator") == "Opened calculator."
    assert runs == [["cmd", "/c", "start", "", APPS["calculator"]]]


def test_open_app_refuses_unknown_apps_and_other_systems() -> None:
    runs: list[list[str]] = []
    assert (
        make_open_app_tool(run=runs.append, platform="win32")
        .run(name="format c drive")
        .startswith("I can't open 'format c drive'. I can open: notepad")
    )
    assert "only supported on Windows" in make_open_app_tool(run=runs.append, platform="linux").run(
        name="notepad"
    )
    assert runs == []


# ----- control the laptop -----


def system_tool(
    runs: list[list[str]],
    platform: str = "win32",
    keys: list[tuple[tuple[int, ...], int]] | None = None,
    title: str = "Jarvis - Windows PowerShell",
    skip_button: bool = True,
) -> Tool:
    def fake_run(command: list[str], **_kwargs: Any) -> None:
        runs.append(command)

    def fake_press(pressed: Sequence[int], times: int) -> None:
        (keys if keys is not None else []).append((tuple(pressed), times))

    return make_system_tool(
        run=fake_run,
        platform=platform,
        pictures=Path("C:/Users/O'Neil/Pictures"),
        now=lambda: datetime(2026, 12, 2, 22, 8, 5),
        press=fake_press,
        window_title=lambda: title,
        skip_ad=lambda: skip_button,
    )


def test_volume_presses_the_volume_key_several_times() -> None:
    runs: list[list[str]] = []
    keys: list[tuple[tuple[int, ...], int]] = []
    assert system_tool(runs, keys=keys).run(action="volume_up") == "Turned the volume up."
    assert keys == [((0xAF,), 5)]
    assert runs == []  # no PowerShell: works even when Jarvis runs hidden


def test_media_actions_press_one_media_key() -> None:
    keys: list[tuple[tuple[int, ...], int]] = []
    tool = system_tool([], keys=keys)
    for action in ("play_pause", "next_track", "previous_track", "mute"):
        tool.run(action=action)
    assert keys == [((0xB3,), 1), ((0xB0,), 1), ((0xB1,), 1), ((0xAD,), 1)]


def test_in_front_of_youtube_media_actions_use_youtube_shortcuts() -> None:
    keys: list[tuple[tuple[int, ...], int]] = []
    tool = system_tool([], keys=keys, title="Lofi beats - YouTube - Google Chrome")
    for action in ("next_track", "previous_track", "play_pause"):
        tool.run(action=action)
    assert keys == [((0x10, 0x4E), 1), ((0xA6,), 1), ((0x4B,), 1)]  # Shift+N, Back, K


def test_skip_ad_presses_the_skip_button_when_there_is_one() -> None:
    yt = "Song - YouTube - Google Chrome"
    assert system_tool([], title=yt).run(action="skip_ad") == "Skipped the ad."
    assert "no Skip button" in system_tool([], title=yt, skip_button=False).run(action="skip_ad")


def test_skip_ad_does_nothing_slow_when_youtube_is_not_in_front() -> None:
    assert "YouTube window" in system_tool([], title="Notepad").run(action="skip_ad")


def test_screenshot_path_is_safely_quoted() -> None:
    runs: list[list[str]] = []
    result = system_tool(runs).run(action="screenshot")
    assert result.endswith("Jarvis-20261202-220805.png.")
    assert "O''Neil" in runs[0][-1]  # the apostrophe can't end the PowerShell string
    assert runs[0][0].endswith("powershell.exe")  # full path, like the speaker


def test_lock_and_unknown_actions() -> None:
    runs: list[list[str]] = []
    assert system_tool(runs).run(action="lock") == "Locked the laptop."
    assert runs == [["rundll32.exe", "user32.dll,LockWorkStation"]]
    assert system_tool(runs).run(action="shutdown").startswith("Unknown action")
    assert "only supported on Windows" in system_tool(runs, "linux").run(action="mute")
    assert len(runs) == 1


# ----- contacts and calling -----


def test_clean_number_keeps_digits_and_plus() -> None:
    from jarvis.tools.contacts import clean_number

    assert clean_number("+91 98765-43210") == "+919876543210"
    assert clean_number("09876543210") == "09876543210"
    with pytest.raises(ValueError):
        clean_number("hello")


def test_contact_book_saves_and_finds_with_small_mistakes(tmp_path: Path) -> None:
    from jarvis.tools.contacts import ContactBook

    book = ContactBook(tmp_path / "contacts.json")
    assert book.add("Mom", "+91 98765 43210") == "mom"
    book.add("Priya Sharma", "+919000000001")
    assert book.find("Mom") == ("mom", "+919876543210")
    assert book.find("my mum") == ("mom", "+919876543210")  # misheard, still found
    assert book.find("Priya Sharma.") == ("priya sharma", "+919000000001")
    assert book.find("Rahul") is None
    assert book.remove("mom") and book.find("mom") is None


def test_call_opens_whatsapp_or_phone_link_for_saved_contacts_only(tmp_path: Path) -> None:
    from jarvis.tools.contacts import ContactBook, make_call_tool

    book = ContactBook(tmp_path / "contacts.json")
    book.add("Mom", "+919876543210")
    commands: list[list[str]] = []
    tool = make_call_tool(book, run=commands.append, platform="win32")

    assert "Opened WhatsApp for Mom" in tool.run(name="mom")
    assert tool.run(name="Mom", app="phone") == "Calling Mom through Phone Link."
    assert commands == [
        ["cmd", "/c", "start", "", "whatsapp://send?phone=919876543210"],
        ["cmd", "/c", "start", "", "tel:+919876543210"],
    ]
    # Unknown names are never dialled.
    assert "not in your contacts (saved: mom)" in tool.run(name="Rahul")
    assert len(commands) == 2

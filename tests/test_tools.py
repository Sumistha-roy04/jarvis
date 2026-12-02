from datetime import datetime
from typing import Any

import httpx
import pytest

from jarvis.memory.store import MemoryStore
from jarvis.tools import default_tools
from jarvis.tools.base import Tool, ToolRegistry
from jarvis.tools.browser import make_open_website_tool
from jarvis.tools.calculator import calculator_tool, evaluate
from jarvis.tools.clock import make_time_tool
from jarvis.tools.memory_tools import make_remember_tool
from jarvis.tools.weather import make_weather_tool
from jarvis.tools.web_search import make_search_tool
from jarvis.tools.wikipedia import USER_AGENT, make_wikipedia_tool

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
        "get_current_time",
        "get_weather",
        "open_website",
        "remember_fact",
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
    assert tool.run(query="zzzz") == "No web results for 'zzzz'."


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

from datetime import datetime

import httpx
import pytest

from jarvis.memory.store import MemoryStore
from jarvis.tools import default_tools
from jarvis.tools.base import Tool, ToolRegistry
from jarvis.tools.calculator import calculator_tool, evaluate
from jarvis.tools.clock import make_time_tool
from jarvis.tools.memory_tools import make_remember_tool
from jarvis.tools.weather import make_weather_tool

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
    assert registry.names() == ["calculate", "get_current_time", "get_weather", "remember_fact"]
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

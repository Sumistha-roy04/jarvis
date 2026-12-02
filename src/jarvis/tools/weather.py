"""Tool: current weather from Open-Meteo (free, no API key, https://open-meteo.com).

Two steps: turn the city name into coordinates (geocoding), then ask for the
current weather at those coordinates.
"""

import httpx

from jarvis.tools.base import Tool

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Open-Meteo returns a WMO weather code; this maps the common ones to words.
WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with hail",
}


def make_weather_tool(http: httpx.Client | None = None) -> Tool:
    client = http or httpx.Client(timeout=10)

    def get_weather(city: str) -> str:
        geo = client.get(GEOCODE_URL, params={"name": city, "count": 1})
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            return f"I couldn't find a place called '{city}'."
        place = results[0]

        forecast = client.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                "weather_code,wind_speed_10m",
            },
        )
        forecast.raise_for_status()
        now = forecast.json()["current"]
        sky = WEATHER_CODES.get(now["weather_code"], "unknown conditions")
        return (
            f"{place['name']}, {place.get('country', '')}: {sky}, "
            f"{now['temperature_2m']}°C (feels like {now['apparent_temperature']}°C), "
            f"humidity {now['relative_humidity_2m']}%, wind {now['wind_speed_10m']} km/h."
        )

    return Tool(
        name="get_weather",
        description="Get the current weather for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Kolkata"}},
            "required": ["city"],
        },
        run=get_weather,
    )

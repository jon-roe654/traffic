"""
weather_service.py
==================
OpenWeather API wrapper for live weather data.
Free tier: 1000 calls/day at https://openweathermap.org/api
"""

import requests
from typing import Optional

OPENWEATHER_BASE = "https://api.openweathermap.org/data/2.5"

CONDITION_ICONS = {
    "clear sky":          "☀️",
    "few clouds":         "🌤️",
    "scattered clouds":   "⛅",
    "broken clouds":      "🌥️",
    "overcast clouds":    "☁️",
    "light rain":         "🌦️",
    "moderate rain":      "🌧️",
    "heavy intensity rain":"🌧️",
    "thunderstorm":       "⛈️",
    "snow":               "❄️",
    "mist":               "🌫️",
    "fog":                "🌫️",
    "haze":               "🌫️",
    "drizzle":            "🌦️",
}

DETECTION_IMPACT = {
    "clear sky":           ("Excellent", "green",  0),
    "few clouds":          ("Excellent", "green",  0),
    "scattered clouds":    ("Good",      "green",  -5),
    "broken clouds":       ("Good",      "green",  -8),
    "overcast clouds":     ("Fair",      "orange", -15),
    "light rain":          ("Fair",      "orange", -20),
    "moderate rain":       ("Poor",      "red",    -35),
    "heavy intensity rain":("Poor",      "red",    -50),
    "thunderstorm":        ("Poor",      "red",    -60),
    "mist":                ("Fair",      "orange", -25),
    "fog":                 ("Poor",      "red",    -45),
    "haze":                ("Fair",      "orange", -20),
    "drizzle":             ("Fair",      "orange", -15),
    "snow":                ("Poor",      "red",    -40),
}


def get_weather_by_city(city: str, api_key: str) -> dict:
    """Fetch current weather for a city name."""
    if not api_key or not city:
        return _empty_weather()
    try:
        r = requests.get(
            f"{OPENWEATHER_BASE}/weather",
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=8,
        )
        r.raise_for_status()
        return _parse_weather(r.json())
    except Exception as e:
        return {**_empty_weather(), "error": str(e)}


def get_weather_by_coords(lat: float, lon: float, api_key: str) -> dict:
    """Fetch current weather by GPS coordinates."""
    if not api_key:
        return _empty_weather()
    try:
        r = requests.get(
            f"{OPENWEATHER_BASE}/weather",
            params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
            timeout=8,
        )
        r.raise_for_status()
        return _parse_weather(r.json())
    except Exception as e:
        return {**_empty_weather(), "error": str(e)}


def get_weather_forecast(lat: float, lon: float, api_key: str) -> list:
    """5-day/3-hour forecast (40 entries)."""
    if not api_key:
        return []
    try:
        r = requests.get(
            f"{OPENWEATHER_BASE}/forecast",
            params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
            timeout=8,
        )
        r.raise_for_status()
        items = r.json().get("list", [])
        return [
            {
                "dt":          item["dt_txt"],
                "temp":        item["main"]["temp"],
                "humidity":    item["main"]["humidity"],
                "wind_speed":  item["wind"]["speed"],
                "condition":   item["weather"][0]["description"],
                "rain_mm":     item.get("rain", {}).get("3h", 0),
            }
            for item in items[:24]   # 3 days
        ]
    except Exception:
        return []


def _parse_weather(data: dict) -> dict:
    cond = data["weather"][0]["description"].lower()
    icon = CONDITION_ICONS.get(cond, "🌡️")
    impact_label, impact_color, accuracy_delta = DETECTION_IMPACT.get(
        cond, ("Good", "green", -10)
    )
    return {
        "city":           data.get("name", "Unknown"),
        "lat":            data["coord"]["lat"],
        "lon":            data["coord"]["lon"],
        "temp_c":         data["main"]["temp"],
        "feels_like_c":   data["main"]["feels_like"],
        "humidity_pct":   data["main"]["humidity"],
        "pressure_hpa":   data["main"]["pressure"],
        "wind_speed_ms":  data["wind"]["speed"],
        "wind_deg":       data["wind"].get("deg", 0),
        "condition":      cond,
        "condition_main": data["weather"][0]["main"],
        "icon_code":      data["weather"][0]["icon"],
        "icon":           icon,
        "visibility_m":   data.get("visibility", 10000),
        "clouds_pct":     data["clouds"]["all"],
        "rain_1h_mm":     data.get("rain", {}).get("1h", 0),
        "detection_impact": impact_label,
        "detection_color":  impact_color,
        "accuracy_delta":   accuracy_delta,
        "error":            None,
    }


def _empty_weather() -> dict:
    return {
        "city": "", "lat": 0, "lon": 0,
        "temp_c": 0, "feels_like_c": 0, "humidity_pct": 0,
        "pressure_hpa": 0, "wind_speed_ms": 0, "wind_deg": 0,
        "condition": "unknown", "condition_main": "Unknown",
        "icon": "❓", "icon_code": "",
        "visibility_m": 10000, "clouds_pct": 0, "rain_1h_mm": 0,
        "detection_impact": "Unknown", "detection_color": "gray",
        "accuracy_delta": 0, "error": "No data",
    }


def weather_to_feature(w: dict) -> dict:
    """Convert weather dict to numeric features for traffic predictor."""
    return {
        "rain_mm":     w.get("rain_1h_mm", 0),
        "temp_c":      w.get("temp_c", 20),
        "humidity":    w.get("humidity_pct", 50) / 100,
        "wind_ms":     w.get("wind_speed_ms", 0),
        "clouds_pct":  w.get("clouds_pct", 0) / 100,
        "visibility":  min(w.get("visibility_m", 10000), 10000) / 10000,
    }

"""Historical rainfall access and a WeatherForecast-compatible archive adapter."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import requests

from urban_flood_twin.environment.weather import (
    DailyForecast,
    HourlyForecast,
    WeatherForecast,
)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
STUDY_DATA = Path(__file__).resolve().parent / "data"


def _get(params: dict, timeout=(5.0, 120.0)):
    response = requests.get(
        ARCHIVE_URL,
        params=params,
        headers={"User-Agent": "FloodwayStudy/1.0"},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def fetch_archive_forecast(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    current_valid_time: str,
    timezone_name: str = "America/New_York",
    retrieved_at: datetime | None = None,
) -> WeatherForecast:
    """Build a WeatherForecast from Open-Meteo's historical reanalysis archive.

    The archive is a model reanalysis, not a rain-gauge observation, and it
    lags real time by several days. ``current_valid_time`` marks the replay
    start; hourly items are the archive's hourly precipitation totals with the
    API's usual convention that each timestamp closes the preceding hour.
    """
    payload = _get(
        {
            "latitude": round(latitude, 4),
            "longitude": round(longitude, 4),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "precipitation,temperature_2m,wind_speed_10m,weather_code",
            "daily": (
                "precipitation_sum,temperature_2m_max,temperature_2m_min,"
                "weather_code,wind_speed_10m_max"
            ),
            "timezone": timezone_name,
        }
    )
    hourly = payload["hourly"]
    times = hourly["time"]
    precipitation = hourly["precipitation"]
    temperature = hourly["temperature_2m"]
    wind = hourly["wind_speed_10m"]
    code = hourly["weather_code"]
    items = tuple(
        HourlyForecast(
            valid_time=str(times[i]),
            precipitation_mm=float(precipitation[i] or 0.0),
            rain_mm=float(precipitation[i] or 0.0),
            precipitation_probability_percent=None,
            temperature_c=float(temperature[i] or 0.0),
            weather_code=int(code[i] or 0),
            wind_speed_kmh=float(wind[i] or 0.0),
        )
        for i in range(len(times))
    )
    daily_data = payload.get("daily") or {}
    daily = tuple(
        DailyForecast(
            valid_date=str(daily_data["time"][i]),
            precipitation_sum_mm=float(daily_data["precipitation_sum"][i] or 0.0),
            temperature_max_c=float(daily_data["temperature_2m_max"][i] or 0.0),
            temperature_min_c=float(daily_data["temperature_2m_min"][i] or 0.0),
            weather_code=int(daily_data["weather_code"][i] or 0),
            maximum_wind_speed_kmh=float(daily_data["wind_speed_10m_max"][i] or 0.0),
        )
        for i in range(len(daily_data.get("time", ())))
    )
    index = next(
        (i for i, item in enumerate(items) if item.valid_time == current_valid_time),
        None,
    )
    current = {}
    if index is not None:
        current = {
            "temperature_2m": items[index].temperature_c,
            "precipitation": items[index].precipitation_mm,
            "wind_speed_10m": items[index].wind_speed_kmh,
            "weather_code": items[index].weather_code,
        }
    return WeatherForecast(
        latitude=float(payload.get("latitude", latitude)),
        longitude=float(payload.get("longitude", longitude)),
        timezone_name=str(payload.get("timezone", timezone_name)),
        retrieved_at=retrieved_at or datetime.now(timezone.utc),
        current_valid_time=current_valid_time,
        current=current,
        hourly=items,
        daily=daily,
        source_status=(
            "Open-Meteo Historical Weather API (ERA5 reanalysis); not gauge observations"
        ),
        model_latitude=float(payload.get("latitude", latitude)),
        model_longitude=float(payload.get("longitude", longitude)),
        model_elevation_m=payload.get("elevation"),
        model_selection="Open-Meteo archive-api/v1/archive best-match reanalysis",
        source_note=(
            "Archived reanalysis rainfall, not a forecast and not a local gauge. "
            "Timestamps close the preceding hourly interval."
        ),
    )


def data_path(name: str) -> Path:
    STUDY_DATA.mkdir(parents=True, exist_ok=True)
    return STUDY_DATA / name


os.environ.setdefault("URBAN_FLOOD_CACHE_DIR", str(STUDY_DATA / "cache"))

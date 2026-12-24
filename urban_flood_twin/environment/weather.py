"""Open-Meteo forecast access with validated, timestamped results."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math

import requests

from urban_flood_twin.environment.data_cache import CacheEntry, DataCache

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
CURRENT_VARIABLES = (
    "temperature_2m,relative_humidity_2m,precipitation,rain,showers,"
    "weather_code,wind_speed_10m,wind_gusts_10m"
)
HOURLY_VARIABLES = (
    "precipitation,rain,precipitation_probability,temperature_2m,weather_code,"
    "wind_speed_10m"
)
DAILY_VARIABLES = (
    "precipitation_sum,temperature_2m_max,temperature_2m_min,"
    "weather_code,wind_speed_10m_max"
)
WEATHER_CODE_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherDataError(RuntimeError):
    """Raised when a weather response is unavailable or invalid."""


def describe_weather_code(code: int) -> str:
    """Return the WMO weather-code label used by the Open-Meteo API."""
    return WEATHER_CODE_DESCRIPTIONS.get(code, f"Weather code {code}")


@dataclass(frozen=True)
class HourlyForecast:
    valid_time: str
    precipitation_mm: float
    rain_mm: float
    precipitation_probability_percent: float | None
    temperature_c: float
    weather_code: int
    wind_speed_kmh: float


@dataclass(frozen=True)
class DailyForecast:
    valid_date: str
    precipitation_sum_mm: float
    temperature_max_c: float
    temperature_min_c: float
    weather_code: int
    maximum_wind_speed_kmh: float


@dataclass(frozen=True)
class WeatherForecast:
    latitude: float
    longitude: float
    timezone_name: str
    retrieved_at: datetime
    current_valid_time: str
    current: dict[str, float]
    hourly: tuple[HourlyForecast, ...]
    daily: tuple[DailyForecast, ...]
    source_status: str
    model_latitude: float | None = None
    model_longitude: float | None = None
    model_elevation_m: float | None = None
    model_selection: str = (
        "Open-Meteo API default model selection; individual forecast member "
        "is not reported by this request."
    )
    source_note: str = (
        "Open-Meteo current values are weather-model data, not necessarily "
        "local station observations. The location may be snapped to a model "
        "grid cell; hourly precipitation is forecast."
    )


def fetch_weather_forecast(
    latitude: float,
    longitude: float,
    cache: DataCache | None = None,
) -> WeatherForecast:
    """Fetch current model conditions and hourly forecasts for a selected point."""
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise ValueError("Weather coordinates must be finite WGS84 values.")
    cache_store = cache or DataCache()
    rounded_lat, rounded_lon = round(latitude, 4), round(longitude, 4)
    key = f"open-meteo-forecast-v1:{rounded_lat}:{rounded_lon}"
    cached = cache_store.read_json(key)
    if cached is not None and _is_fresh(cached, timedelta(minutes=15)):
        return _parse_forecast(
            cached.value,
            latitude,
            longitude,
            cached.stored_at,
            "Cached Open-Meteo forecast (less than 15 minutes old)",
        )

    try:
        response = requests.get(
            FORECAST_URL,
            params={
                "latitude": rounded_lat,
                "longitude": rounded_lon,
                "current": CURRENT_VARIABLES,
                "hourly": HOURLY_VARIABLES,
                "daily": DAILY_VARIABLES,
                "forecast_days": 2,
                "timezone": "auto",
            },
            headers={"User-Agent": "UrbanFloodTwin/0.2"},
            timeout=(4.0, 20.0),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        if cached is not None:
            return _parse_forecast(
                cached.value,
                latitude,
                longitude,
                cached.stored_at,
                "Stale cached Open-Meteo forecast; live refresh failed",
            )
        raise WeatherDataError(
            "Open-Meteo forecast is unavailable. No synthetic weather was used."
        ) from error

    if not isinstance(payload, dict):
        raise WeatherDataError("Open-Meteo returned an unexpected forecast response.")
    cache_store.write_json(key, payload)
    return _parse_forecast(
        payload,
        latitude,
        longitude,
        datetime.now(timezone.utc),
        "Live Open-Meteo forecast response",
    )


def _parse_forecast(
    payload: object,
    latitude: float,
    longitude: float,
    retrieved_at: datetime,
    source_status: str,
) -> WeatherForecast:
    if not isinstance(payload, dict):
        raise WeatherDataError("Cached Open-Meteo data is malformed.")
    current = payload.get("current")
    hourly = payload.get("hourly")
    if not isinstance(current, dict) or not isinstance(hourly, dict):
        raise WeatherDataError("Open-Meteo response is missing current or hourly data.")
    current_time = current.get("time")
    if not isinstance(current_time, str):
        raise WeatherDataError("Open-Meteo response has no current valid time.")

    parsed_current: dict[str, float] = {}
    for key in (
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "showers",
        "wind_speed_10m",
        "wind_gusts_10m",
    ):
        value = current.get(key)
        if value is not None:
            parsed_current[key] = _finite_number(value, f"current.{key}")
            if key in {
                "precipitation",
                "rain",
                "showers",
                "wind_speed_10m",
                "wind_gusts_10m",
            }:
                _nonnegative(parsed_current[key], f"current.{key}")
    humidity = parsed_current.get("relative_humidity_2m")
    if humidity is not None and not 0 <= humidity <= 100:
        raise WeatherDataError("Current relative humidity must be between 0 and 100%.")
    if "weather_code" in current:
        parsed_current["weather_code"] = _weather_code(
            current["weather_code"], "current.weather_code"
        )

    times = hourly.get("time")
    precipitation = hourly.get("precipitation")
    rain = hourly.get("rain")
    probabilities = hourly.get("precipitation_probability")
    temperatures = hourly.get("temperature_2m")
    weather_codes = hourly.get("weather_code")
    wind_speeds = hourly.get("wind_speed_10m")
    series = (times, precipitation, rain, temperatures, weather_codes, wind_speeds)
    if any(not isinstance(values, list) for values in series):
        raise WeatherDataError("Open-Meteo hourly arrays are missing or malformed.")
    arrays = [values for values in series if isinstance(values, list)]
    if not arrays or any(len(values) != len(arrays[0]) for values in arrays):
        raise WeatherDataError("Open-Meteo hourly arrays have inconsistent lengths.")
    if probabilities is not None and (
        not isinstance(probabilities, list) or len(probabilities) != len(arrays[0])
    ):
        raise WeatherDataError("Open-Meteo precipitation probabilities are malformed.")

    hourly_forecasts: list[HourlyForecast] = []
    for index in range(len(arrays[0])):
        valid_time = cast_string(times[index], "hourly.time")
        probability = (
            None
            if probabilities is None
            else _finite_number(probabilities[index], "hourly.precipitation_probability")
        )
        if probability is not None and not 0 <= probability <= 100:
            raise WeatherDataError(
                "Hourly precipitation probability must be between 0 and 100%."
            )
        hourly_forecasts.append(
            HourlyForecast(
                valid_time=valid_time,
                precipitation_mm=_nonnegative(
                    _finite_number(precipitation[index], "hourly.precipitation"),
                    "hourly.precipitation",
                ),
                rain_mm=_nonnegative(
                    _finite_number(rain[index], "hourly.rain"),
                    "hourly.rain",
                ),
                precipitation_probability_percent=probability,
                temperature_c=_finite_number(
                    temperatures[index], "hourly.temperature_2m"
                ),
                weather_code=_weather_code(
                    weather_codes[index], "hourly.weather_code"
                ),
                wind_speed_kmh=_nonnegative(
                    _finite_number(wind_speeds[index], "hourly.wind_speed_10m"),
                    "hourly.wind_speed_10m",
                ),
            )
        )

    daily_data = payload.get("daily")
    if not isinstance(daily_data, dict):
        raise WeatherDataError("Open-Meteo response is missing daily forecast data.")
    daily_fields = (
        daily_data.get("time"),
        daily_data.get("precipitation_sum"),
        daily_data.get("temperature_2m_max"),
        daily_data.get("temperature_2m_min"),
        daily_data.get("weather_code"),
        daily_data.get("wind_speed_10m_max"),
    )
    if any(not isinstance(values, list) for values in daily_fields):
        raise WeatherDataError("Open-Meteo daily forecast arrays are malformed.")
    daily_arrays = [values for values in daily_fields if isinstance(values, list)]
    if any(len(values) != len(daily_arrays[0]) for values in daily_arrays):
        raise WeatherDataError("Open-Meteo daily forecast arrays have inconsistent lengths.")
    daily_forecasts = tuple(
        DailyForecast(
            valid_date=cast_string(daily_arrays[0][index], "daily.time"),
            precipitation_sum_mm=_nonnegative(
                _finite_number(daily_arrays[1][index], "daily.precipitation_sum"),
                "daily.precipitation_sum",
            ),
            temperature_max_c=_finite_number(
                daily_arrays[2][index], "daily.temperature_2m_max"
            ),
            temperature_min_c=_finite_number(
                daily_arrays[3][index], "daily.temperature_2m_min"
            ),
            weather_code=_weather_code(
                daily_arrays[4][index], "daily.weather_code"
            ),
            maximum_wind_speed_kmh=_nonnegative(
                _finite_number(
                    daily_arrays[5][index], "daily.wind_speed_10m_max"
                ),
                "daily.wind_speed_10m_max",
            ),
        )
        for index in range(len(daily_arrays[0]))
    )

    timezone_name = payload.get("timezone", "UTC")
    if not isinstance(timezone_name, str):
        raise WeatherDataError("Open-Meteo returned an invalid timezone.")
    model_latitude = _finite_number(payload.get("latitude", latitude), "latitude")
    model_longitude = _finite_number(payload.get("longitude", longitude), "longitude")
    if not -90 <= model_latitude <= 90 or not -180 <= model_longitude <= 180:
        raise WeatherDataError("Open-Meteo returned invalid model-grid coordinates.")
    elevation_value = payload.get("elevation")
    model_elevation_m = (
        None
        if elevation_value is None
        else _finite_number(elevation_value, "elevation")
    )
    return WeatherForecast(
        latitude=model_latitude,
        longitude=model_longitude,
        timezone_name=timezone_name,
        retrieved_at=retrieved_at,
        current_valid_time=current_time,
        current=parsed_current,
        hourly=tuple(hourly_forecasts),
        daily=daily_forecasts,
        source_status=source_status,
        model_latitude=model_latitude,
        model_longitude=model_longitude,
        model_elevation_m=model_elevation_m,
    )


def _finite_number(value: object, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise WeatherDataError(f"Open-Meteo field {field} is not numeric.") from error
    if not math.isfinite(number):
        raise WeatherDataError(f"Open-Meteo field {field} is not finite.")
    return number


def _nonnegative(value: float, field: str) -> float:
    if value < 0:
        raise WeatherDataError(f"Open-Meteo field {field} cannot be negative.")
    return value


def _weather_code(value: object, field: str) -> int:
    number = _finite_number(value, field)
    if not number.is_integer():
        raise WeatherDataError(f"Open-Meteo field {field} must be an integer code.")
    return int(number)


def cast_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise WeatherDataError(f"Open-Meteo field {field} must be a non-empty string.")
    return value


def _is_fresh(entry: CacheEntry, ttl: timedelta) -> bool:
    return datetime.now(timezone.utc) - entry.stored_at <= ttl

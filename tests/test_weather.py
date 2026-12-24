import pytest
import requests

from urban_flood_twin.environment.data_cache import DataCache
from urban_flood_twin.environment.weather import (
    WeatherDataError,
    fetch_weather_forecast,
)


class MockResponse:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self.payload


def _payload() -> dict[str, object]:
    return {
        "timezone": "Africa/Casablanca",
        "current": {
            "time": "2026-12-18T00:15",
            "temperature_2m": 14.2,
            "relative_humidity_2m": 80,
            "precipitation": 0.2,
            "rain": 0.2,
            "showers": 0,
            "weather_code": 61,
            "wind_speed_10m": 10,
            "wind_gusts_10m": 18,
        },
        "hourly": {
            "time": ["2026-12-18T00:00", "2026-12-18T01:00"],
            "precipitation": [1.5, 2.0],
            "rain": [1.5, 2.0],
            "precipitation_probability": [60, 75],
            "temperature_2m": [14.0, 13.5],
            "weather_code": [61, 63],
            "wind_speed_10m": [10, 12],
        },
        "daily": {
            "time": ["2026-12-18", "2026-12-19"],
            "precipitation_sum": [4.0, 3.0],
            "temperature_2m_max": [16.0, 17.0],
            "temperature_2m_min": [10.0, 11.0],
            "weather_code": [61, 3],
            "wind_speed_10m_max": [20, 18],
        },
    }


def test_weather_provider_validates_and_caches_forecast(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    def fake_get(url: str, **kwargs: object) -> MockResponse:
        captured["url"] = url
        captured.update(kwargs)
        return MockResponse(_payload())

    monkeypatch.setattr("urban_flood_twin.environment.weather.requests.get", fake_get)
    cache = DataCache(tmp_path)

    forecast = fetch_weather_forecast(34.02, -6.84, cache)
    cached = fetch_weather_forecast(34.02, -6.84, cache)

    assert forecast.current["temperature_2m"] == pytest.approx(14.2)
    assert forecast.hourly[1].precipitation_mm == pytest.approx(2.0)
    assert "not necessarily local station observations" in forecast.source_note
    assert "Cached" in cached.source_status
    assert captured["timeout"] == (4.0, 20.0)


def test_weather_provider_reports_unavailable_without_fake_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    def fail_request(*_args: object, **_kwargs: object) -> None:
        raise requests.Timeout("offline")

    monkeypatch.setattr(
        "urban_flood_twin.environment.weather.requests.get",
        fail_request,
    )

    with pytest.raises(WeatherDataError, match="No synthetic weather"):
        fetch_weather_forecast(34.02, -6.84, DataCache(tmp_path))


def test_weather_provider_rejects_negative_precipitation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    payload = _payload()
    payload["hourly"]["precipitation"][0] = -1
    monkeypatch.setattr(
        "urban_flood_twin.environment.weather.requests.get",
        lambda *_args, **_kwargs: MockResponse(payload),
    )

    with pytest.raises(WeatherDataError, match="cannot be negative"):
        fetch_weather_forecast(34.02, -6.84, DataCache(tmp_path))

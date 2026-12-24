import pytest
import requests

from urban_flood_twin.environment.location_search import (
    LocationSearchError,
    PlaceSearchResult,
    place_as_geojson_point,
    search_places,
)


class MockResponse:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self.payload


def test_place_search_parses_and_labels_open_meteo_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MockResponse(
        {
            "results": [
                {
                    "name": "Example Town",
                    "latitude": 40.5,
                    "longitude": -73.9,
                    "admin1": "Example State",
                    "country": "Example Country",
                }
            ]
        }
    )
    captured: dict[str, object] = {}

    def fake_get(url: str, **kwargs: object) -> MockResponse:
        captured["url"] = url
        captured.update(kwargs)
        return response

    monkeypatch.setattr("urban_flood_twin.environment.location_search.requests.get", fake_get)

    result = search_places(" Example Town ")

    assert result[0].display_label == "Example Town, Example State, Example Country"
    assert (result[0].latitude, result[0].longitude) == (40.5, -73.9)
    params = captured["params"]
    assert isinstance(params, dict)
    assert params["name"] == "Example Town"
    assert captured["timeout"] == (3.0, 8.0)


def test_place_destination_uses_wgs84_longitude_latitude_order() -> None:
    place = PlaceSearchResult(
        name="Destination",
        latitude=40.5,
        longitude=-73.9,
        country="Example Country",
        admin_area="Example State",
    )

    feature_collection = place_as_geojson_point(place)

    assert feature_collection["features"][0]["geometry"]["coordinates"] == [
        -73.9,
        40.5,
    ]


def test_place_search_reports_network_unavailability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed_get(*_args: object, **_kwargs: object) -> None:
        raise requests.Timeout("request timed out")

    monkeypatch.setattr("urban_flood_twin.environment.location_search.requests.get", failed_get)

    with pytest.raises(LocationSearchError, match="unavailable"):
        search_places("Example Town")


def test_place_search_rejects_bad_coordinates_and_short_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "urban_flood_twin.environment.location_search.requests.get",
        lambda *_args, **_kwargs: MockResponse(
            {
                "results": [
                    {
                        "name": "Invalid Place",
                        "latitude": 95,
                        "longitude": 10,
                    }
                ]
            }
        ),
    )

    with pytest.raises(ValueError, match="between 2 and 120"):
        search_places(" ")
    with pytest.raises(LocationSearchError, match="invalid place data"):
        search_places("Invalid Place")

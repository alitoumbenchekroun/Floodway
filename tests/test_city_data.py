import pytest
import requests

from urban_flood_twin.environment.city_data import (
    CityDataError,
    _elements_to_geojson,
    fetch_city_layers,
    search_city_boundaries,
)
from urban_flood_twin.environment.data_cache import DataCache


class MockResponse:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self.payload


def _nominatim_result() -> dict[str, object]:
    return {
        "osm_type": "relation",
        "osm_id": 123,
        "display_name": "Example City, Example Country",
        "lat": "40.0",
        "lon": "-73.0",
        "boundingbox": ["39.9", "40.1", "-73.1", "-72.9"],
        "geojson": {
            "type": "Polygon",
            "coordinates": [
                [
                    [-73.1, 39.9],
                    [-72.9, 39.9],
                    [-72.9, 40.1],
                    [-73.1, 40.1],
                    [-73.1, 39.9],
                ]
            ],
        },
    }


def test_city_search_uses_relation_boundary_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    def fake_get(url: str, **kwargs: object) -> MockResponse:
        captured["url"] = url
        captured.update(kwargs)
        return MockResponse([_nominatim_result()])

    monkeypatch.setattr("urban_flood_twin.environment.city_data.requests.get", fake_get)
    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data._respect_nominatim_rate_limit",
        lambda: None,
    )
    cache = DataCache(tmp_path)

    boundaries = search_city_boundaries("Example City", cache)
    cached = search_city_boundaries("Example City", cache)

    assert len(boundaries) == 1
    assert boundaries[0].city_id == "osm-relation-123"
    assert boundaries[0].geometry["type"] == "Polygon"
    assert "Cached" in cached[0].source_status
    assert captured["url"].endswith("/search")
    assert captured["timeout"] == (4.0, 20.0)


def test_city_search_does_not_accept_place_point_as_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    payload = [
        {
            "osm_type": "node",
            "osm_id": 88,
            "display_name": "Example City",
            "lat": "40.0",
            "lon": "-73.0",
            "boundingbox": ["39.9", "40.1", "-73.1", "-72.9"],
            "geojson": {"type": "Point", "coordinates": [-73.0, 40.0]},
        }
    ]
    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data.requests.get",
        lambda *_args, **_kwargs: MockResponse(payload),
    )
    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data._respect_nominatim_rate_limit",
        lambda: None,
    )

    assert search_city_boundaries("Example City", DataCache(tmp_path)) == ()


def test_city_search_uses_stale_cache_only_with_explicit_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cache = DataCache(tmp_path)
    cache.write_json(
        "nominatim-city-search-v1:example city",
        [_nominatim_result()],
    )

    def fail_request(*_args: object, **_kwargs: object) -> None:
        raise requests.Timeout("offline")

    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data.requests.get",
        fail_request,
    )
    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data._respect_nominatim_rate_limit",
        lambda: None,
    )
    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data._is_fresh",
        lambda *_args: False,
    )

    result = search_city_boundaries("Example City", cache)

    assert "Stale cached" in result[0].source_status


def test_overpass_parser_builds_roads_and_facilities() -> None:
    payload = _elements_to_geojson(
        [
            {"type": "node", "id": 1, "lon": -73.0, "lat": 40.0},
            {"type": "node", "id": 2, "lon": -72.99, "lat": 40.0},
            {
                "type": "node",
                "id": 3,
                "lon": -72.98,
                "lat": 40.0,
                "tags": {"amenity": "shelter"},
            },
            {
                "type": "way",
                "id": 10,
                "nodes": [1, 2],
                "tags": {"highway": "residential", "name": "Main Street"},
            },
        ]
    )

    road = payload["roads"]["features"][0]
    facility = payload["facilities"]["features"][0]
    assert road["properties"]["osm_node_ids"] == [1, 2]
    assert facility["properties"]["shelter_verified"] is False
    assert facility["geometry"]["type"] == "Point"


def test_overpass_failure_without_cache_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from urban_flood_twin.environment.city_data import CityBoundary

    boundary = CityBoundary(
        osm_relation_id=123,
        label="Example City",
        latitude=40,
        longitude=-73,
        geometry=_nominatim_result()["geojson"],
        bounds_wgs84=(-73.1, 39.9, -72.9, 40.1),
    )

    def fail_request(*_args: object, **_kwargs: object) -> None:
        raise requests.Timeout("Overpass timeout")

    monkeypatch.setattr(
        "urban_flood_twin.environment.city_data.requests.post",
        fail_request,
    )

    with pytest.raises(CityDataError, match="feature retrieval failed"):
        fetch_city_layers(boundary, DataCache(tmp_path))

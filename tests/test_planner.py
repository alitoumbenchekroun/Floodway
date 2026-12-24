"""Regression tests for the default planner. No remote services required."""

from dataclasses import replace
from datetime import datetime, timezone
from time import monotonic, time

import numpy as np
import pytest
import requests
from urban_flood_twin import riverton as sample
from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

import server
from urban_flood_twin import planner
from urban_flood_twin.environment.city_data import neighborhood_features
from urban_flood_twin.environment.terrain_provider import TerrainDownload
from urban_flood_twin.environment.weather import HourlyForecast, WeatherForecast
from urban_flood_twin.optimization.evacuation import _sample_max_depth

client = TestClient(server.app)


@pytest.fixture
def graph_area(monkeypatch):
    grid = sample.grid()
    with np.load(sample.SAMPLE) as data:
        area = planner.Scenario(
            grid,
            grid.valid_mask,
            data["depth"],
            sample.roads(),
            dict(
                places=sample.places(), rain=data["rain"].tolist(), expires=time() + 60
            ),
        )
    job = server.Job(server.Area(lat=0, lon=0), monotonic(), result=area)
    monkeypatch.setitem(server.jobs, "fixture", job)
    return area


def test_live_home_no_demo_and_png(graph_area):
    home = client.get("/").text
    assert "Floodway" in home
    assert "World monitor" in home
    assert client.get("/api/areas/demo").status_code == 404
    assert len(client.get("/api/areas/fixture").json()["rain"]) == 6
    for path in ("depth/0", "depth/3", "terrain/0"):
        assert client.get("/api/areas/fixture/" + path + ".png").content.startswith(
            b"\x89PNG"
        )


def test_routes_are_computed_and_respond_to_changes(graph_area):
    a, b = graph_area.info["places"][:2]
    body = dict(start=a["pos"], end=b["pos"], mode="walking", threshold=15, hour=3)
    url = "/api/areas/fixture/routes"
    aware, short = client.post(url, json=body).json()["options"]
    assert aware["depth"] < short["depth"]
    assert aware["meters"] > short["meters"]
    restricted = client.post(url, json={**body, "threshold": 1})
    assert restricted.status_code == 400 and "exceeds" in restricted.json()["detail"]
    assert client.post(url, json={**body, "hour": 0}).json()["options"][0]["depth"] == 0
    assert (
        client.post(url, json={**body, "mode": "vehicle"}).json()["options"][0][
            "minutes"
        ]
        < aware["minutes"]
    )
    for changes in (
        {"hour": 7},
        {"start": [43, 14]},
        {"end": a["pos"]},
        {"threshold": 0},
    ):
        assert client.post(url, json={**body, **changes}).status_code >= 400


def test_short_cell_crossing_and_unknown_area():
    depth = np.zeros((3, 3))
    depth[0, 1] = 0.24
    mask = np.ones_like(depth, bool)
    # Crosses the top-middle cell for only a tiny fraction of the segment.
    assert _sample_max_depth((0.2, 0.19), (2.2, 2.19), depth, mask) == 0.24
    mask[0, 1] = False
    assert _sample_max_depth((0.2, 0.19), (2.2, 2.19), depth, mask) is None
    assert _sample_max_depth((2.2, 2.19), (0.2, 0.19), depth, mask) is None


def test_blocked_start_is_not_moved_to_an_adjacent_road(graph_area):
    area = graph_area
    start, end = [p["pos"] for p in area.info["places"][:2]]
    from pyproj import Transformer

    xy = Transformer.from_crs(4326, area.grid.crs, always_xy=True).transform(
        *start[::-1]
    )
    col, row = ~area.grid.transform * xy
    depth = np.zeros_like(area.depths)
    depth[1, int(row), int(col)] = 0.8
    changed = replace(area, depths=depth)
    with pytest.raises(ValueError, match="Point A exceeds"):
        planner.compare(changed, 1, "walking", 15, tuple(start), tuple(end))


def test_expiration_and_missing_area(monkeypatch, graph_area):
    stale = replace(graph_area, info={"demo": False, "expires": time() - 1})
    job = server.Job(server.Area(lat=34, lon=-6), monotonic(), result=stale)
    monkeypatch.setitem(server.jobs, "old", job)
    assert client.get("/api/areas/old").status_code == 410
    assert client.get("/api/areas/unknown").status_code == 404
    assert client.post("/api/areas", json={"lat": 90, "lon": 2}).status_code == 422


@pytest.mark.parametrize("delay", [False, True])
def test_window_provider_and_road_only_fallback(monkeypatch, tmp_path, delay):
    monkeypatch.setenv("URBAN_FLOOD_CACHE_DIR", str(tmp_path))

    class Response:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            assert self.status_code == 200

        def json(self):
            return {
                "elements": [
                    {
                        "type": "way",
                        "id": 8,
                        "nodes": [1, 2],
                        "tags": {"highway": "residential"},
                        "geometry": [
                            {"lon": -6, "lat": 34},
                            {"lon": -6.001, "lat": 34},
                        ],
                    }
                ]
            }

    responses = iter([Response(504), Response(200)])

    def request(*args, **kwargs):
        data = next(responses)
        if delay and data.status_code == 504:
            raise requests.ReadTimeout
        return data

    monkeypatch.setattr("requests.get", request)
    bounds = planner.window(34, -6, 1)
    data = neighborhood_features(bounds)
    assert data["reduced"] and len(data["roads"]["features"]) == 1
    assert neighborhood_features(bounds) == data
    with pytest.raises(ValueError):
        neighborhood_features(planner.window(34, -6, 9))


def test_window_simulation_and_route_with_fixture_data(monkeypatch):
    now = datetime.now(timezone.utc)
    box = planner.window(34, -6, 1)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=35,
            height=35,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_bounds(*box, 35, 35),
        ) as f:
            f.write(np.full((35, 35), 30, dtype="float32"), 1)
            f.set_band_unit(1, "m")
        dem = TerrainDownload(mem.read(), now, "fixture")
    weather = WeatherForecast(
        34,
        -6,
        "UTC",
        now,
        "2026-12-18T00:00",
        {},
        tuple(
            HourlyForecast(f"2026-12-18T0{h}:00", r, r, None, 18, 63, 5)
            for h, r in enumerate([22, 0, 4, 0])
        ),
        (),
        "fixture",
    )
    roads = {
        "features": [
            {
                "properties": {"highway": "residential", "osm_node_ids": [1, 2]},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-6, 34], [-6.002, 34]],
                },
            }
        ]
    }
    data = {"roads": roads, "buildings": {"features": []}, "retrieved": "fixture"}
    monkeypatch.setattr(planner, "fetch_public_copernicus_dem", lambda *_: dem)
    monkeypatch.setattr(planner, "neighborhood_features", lambda *_: data)
    monkeypatch.setattr(planner, "fetch_weather_forecast", lambda *_: weather)
    area = planner.build_area(34, -6, 1, 3, 0, lambda _: None, lambda: None)
    assert area.info["rain"] == (0, 4, 0)
    assert area.depths[1].max() == 0
    assert area.depths[2].max() == pytest.approx(0.004)
    options = planner.compare(area, 2, "walking", 15, (34, -6), (34, -6.002))["options"]
    assert len(options) == 1 and options[0]["depth"] == 0.4
    monkeypatch.setattr(
        planner,
        "fetch_weather_forecast",
        lambda *_: replace(weather, source_status="Stale cached"),
    )
    with pytest.raises(ValueError, match="expired"):
        planner.build_area(34, -6, 1, 3, 0, lambda _: None, lambda: None)


def test_area_and_coordinates():
    from planner_ui import RABAT, location, study_area, weather_location

    assert location(" 34.01325, -6.83255 ") == RABAT
    assert location("Fès, Morocco") is None
    assert weather_location("85, -15") == (85, -15)
    assert weather_location("Fès, Morocco") is None
    with pytest.raises(ValueError):
        location("nan, 2.2")
    with pytest.raises(ValueError):
        weather_location("nan, 2.2")
    assert study_area(RABAT, [None, None], 1) == (RABAT, 1)
    assert study_area(RABAT, [RABAT, (34.01425, -6.83155)], 1) == (RABAT, 1)
    center, size = study_area(RABAT, [(34.03, -5), (34.043, -5)], 1)
    assert center == (34.0365, -5) and size == 2
    with pytest.raises(ValueError, match="too far"):
        study_area(RABAT, [RABAT, (34.03, -5)], 1)


def test_search_city_without_internet(monkeypatch):
    from urban_flood_twin.environment import cities

    def offline(_):
        raise AssertionError("A known city should use the local GeoNames index")

    monkeypatch.setattr(cities, "search_places", offline)
    for term in ("Fès, Morocco", "Fez", "فاس"):
        city = cities.find_places(term)[0]
        assert city.country == "Morocco" and abs(city.longitude + 5) < 0.1
    assert cities.find_places("الرباط")[0].name == "Rabat"


def test_road_service_switch_requires_opt_in(monkeypatch):
    calls = []

    def lookup(bounds, mirror):
        calls.append(mirror)
        if not mirror:
            raise planner.CityDataError("Busy")
        return {"provider": "alternate"}

    monkeypatch.setattr(planner, "neighborhood_features", lookup)
    bounds = planner.window(34, -6, 1)
    with pytest.raises(planner.CityDataError):
        planner.load_roads(bounds, False, False, lambda: None)
    assert calls == [False]
    data = planner.load_roads(bounds, False, True, lambda: None)
    assert data["provider"] == "alternate" and calls == [False, False, True]

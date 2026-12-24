"""Reproducible route changes, input validation and provider regression checks."""

from dataclasses import replace
from xml.etree import ElementTree

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer

import server
from urban_flood_twin import planner
from urban_flood_twin.environment.city_data import neighborhood_features
from urban_flood_twin.experiment import (
    Storm,
    center_on_route,
    dry_route,
    experiment,
    practice_map,
)
from urban_flood_twin.optimization.road_points import (
    RoadPreview,
    split_at_pins,
    suggest_road_points,
)


@pytest.fixture
def practice():
    source = practice_map()
    points = tuple(tuple(p["pos"]) for p in source.info["places"][:2])
    mid = center_on_route(dry_route(source, points, "walking"))
    return source, points, mid


@pytest.mark.parametrize("mode", ["walking", "vehicle"])
def test_demo_dry_detour_and_no_route(practice, mode):
    area, pts, mid = practice
    base, dry, n, _, err = experiment(area, pts, mode, Storm(mid, minutes=0), 15)
    assert not err and dry == base and n == 0
    before, wet, n, _, err = experiment(area, pts, mode, Storm(mid), 15)
    assert not err and wet["meters"] > before["meters"] and wet["depth"] == 0
    assert n > 0 and wet["coords"] != before["coords"]
    assert not np.any(area.depths)
    assert base["coords"] == before["coords"]
    before, wet, n, _, err = experiment(area, pts, mode, Storm(pts[0], 150, 220), 15)
    assert before and not wet and "Point A" in err
    assert experiment(area, pts, mode, Storm(mid, depth_cm=0), 15)[1] == base


def test_demo_changes_when_the_center_moves(practice):
    area, pts, mid = practice
    away = tuple(area.info["places"][6]["pos"])
    dry, wet, _, _, err = experiment(area, pts, "walking", Storm(away, 55, 100), 15)
    assert not err and dry["coords"] == wet["coords"]
    raster = Storm(mid, 60, 350, 30).raster(area)
    assert raster.max() == pytest.approx(0.3)
    assert (raster > 0).sum() < (Storm(mid, 60, 350, 60).raster(area) > 0).sum()
    for invalid in (
        Storm(mid, -1),
        Storm(mid, 100, 20),
        Storm(mid, 100, 100, 70),
        Storm((34, 57)),
    ):
        with pytest.raises(ValueError):
            invalid.raster(area)


def test_no_remote_access_in_practice(monkeypatch, practice):
    def fail(*args, **kwargs):
        pytest.fail("Demo tried to load a network dependency")

    monkeypatch.setattr("requests.sessions.Session.request", fail)
    client = TestClient(server.app)
    assert "Floodway" in client.get("/demo").text
    for encoding in ["gzip", "identity", "gzip"]:
        response = client.get("/assets-town.svg", headers={"Accept-Encoding": encoding})
        assert response.status_code == 200
        assert ElementTree.fromstring(response.content).tag.endswith("svg")
    area, pts, mid = practice
    assert experiment(area, pts, "walking", Storm(mid), 15)[1]


def long_street():
    src = practice_map()

    def pt(x):
        return tuple(
            Transformer.from_crs(3857, 4326, always_xy=True).transform(x, 1505)[::-1]
        )

    features = [
        {
            "geometry": {
                "type": "LineString",
                "coordinates": [pt(500)[::-1], pt(1700)[::-1]],
            },
            "properties": {
                "osm_node_ids": [10, 11],
                "highway": "residential",
                "oneway": "yes",
            },
        }
    ]
    return replace(src, roads={"features": features}), pt


def test_long_edge_routing_preserves_one_way_and_original_graph():
    area, p = long_street()
    # Both positions used to map to the very same intersection over 120 m away.
    a, b = p(810), p(935)
    answer = planner.compare(area, 0, "vehicle", 15, a, b)
    assert answer["options"][0]["meters"] == 125
    assert answer["options"][0]["gaps"] == [0, 0]
    assert not planner.compare(area, 0, "vehicle", 15, b, a)["options"]
    assert planner.compare(area, 0, "walking", 15, b, a)["options"][0]["meters"] == 125
    assert area.roads["features"][0]["properties"]["osm_node_ids"] == [10, 11]
    assert (
        len(
            split_at_pins(area, "walking", a, b)["features"][0]["properties"][
                "osm_node_ids"
            ]
        )
        == 4
    )
    with pytest.raises(ValueError, match="120 m"):
        planner.compare(area, 0, "walking", 15, p(210), b)


def test_hazard_cannot_be_skipped_on_same_road():
    area, p = long_street()
    depth = area.depths.copy()
    depth[0, :, 28] = 0.9
    wet = replace(area, depths=depth)
    assert not planner.compare(wet, 0, "walking", 15, p(810), p(935))["options"]
    assert suggest_road_points(wet, "walking", [p(810), p(935)]) is None
    assert planner.compare(wet, 0, "walking", 15, p(900), p(980))["options"]


def test_preview_and_suggestions(practice):
    area, points, _ = practice
    preview = RoadPreview(area.roads, points[0]).path("walking", *points)
    assert preview and preview[0] == pytest.approx(points[0])
    pins, gaps = suggest_road_points(area, "walking", points)
    assert gaps == [0, 0]
    assert planner.compare(area, 0, "walking", 15, *pins)["options"]


def test_quick_streets_request_and_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("URBAN_FLOOD_CACHE_DIR", str(tmp_path))
    calls = []

    class Response:
        def raise_for_status(self):
            pass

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

    def get(url, params, **kw):
        calls.append(params["data"])
        return Response()

    monkeypatch.setattr("requests.get", get)
    box = planner.window(34, -6, 1)
    for _ in range(2):
        data = neighborhood_features(box, streets_only=True)
        assert len(data["roads"]["features"]) == 1 and not data["buildings"]["features"]
    assert len(calls) == 1 and "building" not in calls[0] and "out geom" in calls[0]


def test_road_preview_still_available_when_weather_missing(monkeypatch, practice):
    area, _, _ = practice

    def missing(*args):
        raise RuntimeError("Weather unavailable")

    monkeypatch.setattr(planner, "load_weather", missing)
    monkeypatch.setattr(planner, "load_roads", lambda *a: {"roads": area.roads})
    monkeypatch.setattr(planner, "fetch_public_copernicus_dem", lambda *a, **kw: None)
    seen = []
    with pytest.raises(RuntimeError, match="Weather unavailable"):
        planner.build_area(
            34, -6, 1, 3, 0, lambda s: None, lambda: None, on_roads=seen.append
        )
    assert seen == [area.roads]


def test_simulation_on_real_geography_does_not_require_weather(monkeypatch, practice):
    area, pins, center = practice

    def unavailable(*args):
        raise RuntimeError("Forecast unavailable")

    monkeypatch.setattr(planner, "load_weather", unavailable)
    monkeypatch.setattr(planner, "load_roads", lambda *a: {"roads": area.roads})
    monkeypatch.setattr(
        planner, "fetch_public_copernicus_dem", lambda *a, **kw: object()
    )
    monkeypatch.setattr(
        planner,
        "_prepare_streets",
        lambda *a: (area.grid, np.zeros_like(area.active, dtype=bool), 0),
    )
    seen = []
    with pytest.raises(RuntimeError, match="Forecast unavailable"):
        planner.build_area(
            34,
            -6,
            1,
            3,
            0,
            lambda s: None,
            lambda: None,
            on_roads=lambda roads: None,
            on_geography=seen.append,
        )
    assert len(seen) == 1 and seen[0].info["practice_only"]
    assert "rain" not in seen[0].info and "expires" not in seen[0].info
    base, wet, _, _, error = experiment(seen[0], pins, "walking", Storm(center), 15)
    assert not error and wet["meters"] > base["meters"]

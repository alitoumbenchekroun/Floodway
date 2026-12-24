from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pyproj import Transformer
from rasterio.transform import from_origin

from urban_flood_twin.analysis.forecast_simulation import run_forecast_simulation
from urban_flood_twin.analysis.notifications import create_in_app_alert
from urban_flood_twin.analysis.risk_analysis import (
    RiskLevel,
    RiskThresholds,
    classify_depth,
)
from urban_flood_twin.analysis.terrain_analysis import AnalysisGrid
from urban_flood_twin.environment.weather import HourlyForecast, WeatherForecast
from urban_flood_twin.optimization.evacuation import calculate_evacuation_routes


def _grid(rows: int = 3, columns: int = 4) -> AnalysisGrid:
    return AnalysisGrid(
        elevation_m=np.zeros((rows, columns), dtype=np.float64),
        valid_mask=np.ones((rows, columns), dtype=np.bool_),
        transform=from_origin(500000, 1090, 30, 30),
        crs="EPSG:32631",
        cell_size_m=30,
        bounds_wgs84=(-0.01, 0, 0.01, 0.01),
        source_crs="EPSG:32631",
        source_cell_size_m=30,
    )


def _lonlat(x: float, y: float) -> list[float]:
    transformer = Transformer.from_crs("EPSG:32631", "EPSG:4326", always_xy=True)
    return list(transformer.transform(x, y))


def _feature(
    node_ids: list[int],
    points: list[tuple[float, float]],
    name: str | None = None,
    extra_properties: dict[str, object] | None = None,
) -> dict[str, object]:
    properties: dict[str, object] = {
        "highway": "residential",
        "osm_node_ids": node_ids,
    }
    if name is not None:
        properties["name"] = name
    if extra_properties is not None:
        properties.update(extra_properties)
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": {
            "type": "LineString",
            "coordinates": [_lonlat(x, y) for x, y in points],
        },
    }


def test_depth_classification_validates_thresholds_and_no_data() -> None:
    depth = np.array([[0.0, 0.05], [0.2, 0.4]])
    classes = classify_depth(depth, valid_mask=np.array([[1, 1], [1, 0]], dtype=bool))

    assert classes.tolist() == [[RiskLevel.SAFE, RiskLevel.MODERATE],
                                [RiskLevel.HIGH, -1]]
    with pytest.raises(ValueError, match="strictly increasing"):
        RiskThresholds(0.2, 0.1, 0.3)


def test_forecast_simulation_uses_hourly_rain_and_preserves_mass() -> None:
    current_time = "2026-12-18T00:00"
    forecast = WeatherForecast(
        latitude=0,
        longitude=0,
        timezone_name="UTC",
        retrieved_at=datetime.now(timezone.utc),
        current_valid_time=current_time,
        current={},
        hourly=(
            HourlyForecast(current_time, 1.0, 1.0, 50, 20, 1, 5),
            HourlyForecast("2026-12-18T01:00", 2.0, 2.0, 70, 19, 2, 6),
        ),
        daily=(),
        source_status="test",
    )
    grid = _grid(4, 4)

    simulation = run_forecast_simulation(grid, forecast, 2)

    expected_rain_m3 = (1.0 + 2.0) / 1000.0 * 16 * 30**2
    assert simulation.hourly_precipitation_mm == (1.0, 2.0)
    assert simulation.result.rainfall_volume_m3[-1] == pytest.approx(expected_rain_m3)
    assert abs(simulation.result.mass_balance_error_m3[-1]) < 1e-8
    assert simulation.result.water_depth_m[-1].min() >= 0


def test_safest_route_can_differ_from_shortest_and_blocks_deep_roads() -> None:
    grid = _grid()
    depth = np.zeros_like(grid.elevation_m)
    depth[1, 1] = 0.10
    start = (500015, 1045)
    destination = (500075, 1045)
    roads = {
        "type": "FeatureCollection",
        "features": [
            _feature([1, 4], [start, destination]),
            _feature([1, 2, 3, 4], [
                start,
                (500015, 1015),
                (500075, 1015),
                destination,
            ]),
        ],
    }
    shelters = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "User-verified destination"},
                "geometry": {"type": "Point", "coordinates": _lonlat(*destination)},
            }
        ],
    }

    routes = calculate_evacuation_routes(
        roads,
        grid,
        depth,
        tuple(_lonlat(*start)),
        shelters,
        accessibility_threshold_m=0.15,
    )

    assert routes.shortest_distance is not None
    assert routes.lowest_exposure is not None
    assert routes.shortest_distance.distance_m < routes.lowest_exposure.distance_m
    assert routes.shortest_distance.maximum_sampled_depth_m == pytest.approx(0.1)
    assert routes.lowest_exposure.maximum_sampled_depth_m == 0
    assert routes.shortest_distance.directions[0].startswith(
        "Start on unnamed residential road"
    )
    assert routes.shortest_distance.directions[-1].startswith("Arrive at")
    assert "experimental rainfall-driven surface model" in routes.source_note
    assert "does not use live road-flood sensors" in routes.source_note


def test_route_directions_name_roads_and_describe_turns() -> None:
    grid = _grid()
    start = (500015, 1045)
    junction = (500015, 1015)
    destination = (500045, 1015)
    roads = {
        "type": "FeatureCollection",
        "features": [
            _feature([1, 2], [start, junction], "South Road"),
            _feature([2, 3], [junction, destination], "East Road"),
        ],
    }
    destination_points = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Clinic"},
                "geometry": {
                    "type": "Point",
                    "coordinates": _lonlat(*destination),
                },
            }
        ],
    }

    routes = calculate_evacuation_routes(
        roads,
        grid,
        np.zeros_like(grid.elevation_m),
        tuple(_lonlat(*start)),
        destination_points,
    )

    assert routes.lowest_exposure is not None
    assert routes.lowest_exposure.directions == (
        "Start on South Road for 30 m.",
        "Turn left onto East Road for 30 m.",
        "Arrive at Clinic.",
    )


def test_vehicle_routing_respects_osm_oneway_but_walking_does_not() -> None:
    grid = _grid()
    start = (500015, 1045)
    destination = (500075, 1045)
    roads = {
        "type": "FeatureCollection",
        "features": [
            _feature(
                [1, 2],
                [start, destination],
                extra_properties={"oneway": "yes"},
            )
        ],
    }
    destination_point = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Start"},
                "geometry": {"type": "Point", "coordinates": _lonlat(*start)},
            }
        ],
    }

    vehicle_routes = calculate_evacuation_routes(
        roads,
        grid,
        np.zeros_like(grid.elevation_m),
        tuple(_lonlat(*destination)),
        destination_point,
        travel_mode="vehicle",
    )
    walking_routes = calculate_evacuation_routes(
        roads,
        grid,
        np.zeros_like(grid.elevation_m),
        tuple(_lonlat(*destination)),
        destination_point,
        travel_mode="walking",
    )

    assert vehicle_routes.shortest_distance is None
    assert walking_routes.shortest_distance is not None


def test_routing_returns_no_path_when_all_roads_exceed_threshold() -> None:
    grid = _grid()
    depth = np.full_like(grid.elevation_m, 0.2)
    start = (500015, 1045)
    destination = (500075, 1045)
    routes = calculate_evacuation_routes(
        {
            "type": "FeatureCollection",
            "features": [_feature([1, 2], [start, destination])],
        },
        grid,
        depth,
        tuple(_lonlat(*start)),
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "Destination"},
                    "geometry": {
                        "type": "Point",
                        "coordinates": _lonlat(*destination),
                    },
                }
            ],
        },
        accessibility_threshold_m=0.15,
    )

    assert routes.shortest_distance is None
    assert routes.lowest_exposure is None
    assert routes.excluded_roads_impassable == 1


def test_alerts_are_deduplicated_until_severity_changes_or_expiry() -> None:
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    moderate = create_in_app_alert(
        "home",
        "Home",
        RiskLevel.MODERATE,
        "Modeled depth exceeds the illustrative threshold.",
        "Next 3 hours",
        (),
        now=now,
    )
    assert moderate is not None
    repeated = create_in_app_alert(
        "home",
        "Home",
        RiskLevel.MODERATE,
        "Repeated cycle",
        "Next 3 hours",
        (moderate,),
        now=now + timedelta(minutes=5),
    )
    escalated = create_in_app_alert(
        "home",
        "Home",
        RiskLevel.HIGH,
        "Risk has increased.",
        "Next 3 hours",
        (moderate,),
        now=now + timedelta(minutes=5),
    )

    assert repeated is None
    assert escalated is not None
    assert escalated.level == RiskLevel.HIGH

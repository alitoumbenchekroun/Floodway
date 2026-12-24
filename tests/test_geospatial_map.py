import json
from datetime import datetime, timezone

import numpy as np

from urban_flood_twin.analysis.terrain_analysis import GridOverlay
from urban_flood_twin.environment.city_data import CityBoundary, CityLayers
from urban_flood_twin.environment.geospatial_data import (
    DemRaster,
    load_geojson_layer,
)
from urban_flood_twin.environment.weather import WeatherForecast
from urban_flood_twin.optimization.evacuation import EvacuationRoutes, RouteOption
from urban_flood_twin.visualization.geospatial_map import build_geospatial_map


def test_folium_map_includes_basemaps_user_layer_and_selected_location() -> None:
    roads = load_geojson_layer(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[-73.99, 40.7], [-73.98, 40.71]],
                        },
                    }
                ],
            }
        ).encode("utf-8"),
        "User roads",
        "roads",
    )

    rendered = build_geospatial_map(
        roads=roads,
        selected_location=(40.705, -73.985),
    ).get_root().render()

    assert "OpenStreetMap" in rendered
    assert "User roads" in rendered
    assert "Selected route start / monitoring location" in rendered


def test_folium_map_renders_reprojected_dem_overlay() -> None:
    dem = DemRaster(
        elevation_values=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        overlay_rgba=np.full((2, 2, 4), 190, dtype=np.uint8),
        bounds_wgs84=(-74.0, 40.0, -73.9, 40.1),
        source_crs="EPSG:32618",
        band_units="m",
    )

    rendered = build_geospatial_map(dem=dem).get_root().render()

    assert "DEM elevation (m)" in rendered
    assert "imageOverlay" in rendered


def test_folium_map_shows_city_weather_flood_and_route_layers() -> None:
    boundary = CityBoundary(
        osm_relation_id=10,
        label="Example City",
        latitude=40.05,
        longitude=-73.05,
        geometry={
            "type": "Polygon",
            "coordinates": [[
                [-73.1, 40.0],
                [-73.0, 40.0],
                [-73.0, 40.1],
                [-73.1, 40.1],
                [-73.1, 40.0],
            ]],
        },
        bounds_wgs84=(-73.1, 40.0, -73.0, 40.1),
    )
    empty_layer = {"type": "FeatureCollection", "features": []}
    facility_layer = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "name": "Mapped clinic",
                    "amenity": "clinic",
                    "healthcare": "clinic",
                    "shelter_verified": False,
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [-73.05, 40.05],
                },
            }
        ],
    }
    city_layers = CityLayers(
        boundary=boundary,
        roads=empty_layer,
        buildings=empty_layer,
        waterways=empty_layer,
        facilities=facility_layer,
        retrieved_at=datetime.now(timezone.utc),
        source_status="mock source",
        skipped_features=0,
    )
    weather = WeatherForecast(
        latitude=40.05,
        longitude=-73.05,
        timezone_name="UTC",
        retrieved_at=datetime.now(timezone.utc),
        current_valid_time="2026-12-18T00:00",
        current={"temperature_2m": 10.0, "precipitation": 0.0},
        hourly=(),
        daily=(),
        source_status="mock forecast",
    )
    route = RouteOption(
        node_ids=(1, 2),
        coordinates_wgs84=((40.0, -73.1), (40.1, -73.0)),
        distance_m=100,
        estimated_travel_minutes=2,
        maximum_sampled_depth_m=0.01,
        total_depth_exposure_m2=1,
        destination_id="Verified destination by user",
    )
    routes = EvacuationRoutes(route, route, 1, 2, "experimental route")
    overlay = GridOverlay(
        image_rgba=np.zeros((2, 2, 4), dtype=np.uint8),
        bounds_wgs84=(-73.1, 40.0, -73.0, 40.1),
    )

    rendered = build_geospatial_map(
        city_boundary=boundary,
        city_layers=city_layers,
        selected_location=(40.05, -73.06),
        selected_destination=(40.06, -73.04),
        weather_forecast=weather,
        terrain_overlay=overlay,
        depth_overlay=overlay,
        routes=routes,
    ).get_root().render()

    assert "Selected OSM city boundary" in rendered
    assert "Weather forecast point (not a rainfall raster)" in rendered
    assert "Experimental flood-depth scenario" in rendered
    assert "Relative low-lying terrain index (not water depth)" in rendered
    assert "Evacuation route options" in rendered
    assert "OSM facilities (not verified shelters)" in rendered
    assert "Selected route start / monitoring location" in rendered
    assert "Selected destination (not verified as a shelter)" in rendered

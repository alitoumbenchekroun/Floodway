import json

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from urban_flood_twin.environment.geospatial_data import (
    load_dem_geotiff,
    load_geojson_layer,
)


def _geotiff_bytes() -> bytes:
    values = np.arange(20, dtype=np.float32).reshape(4, 5)
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype=values.dtype,
            crs="EPSG:4326",
            transform=from_origin(-74.01, 40.72, 0.001, 0.001),
            nodata=-9999.0,
        ) as dataset:
            dataset.write(values, 1)
        return memory_file.read()


def test_geotiff_import_preserves_values_and_builds_wgs84_overlay() -> None:
    dem = load_dem_geotiff(_geotiff_bytes())

    assert dem.elevation_values.shape == (4, 5)
    assert dem.overlay_rgba.shape == (4, 5, 4)
    assert dem.source_crs == "EPSG:4326"
    assert dem.bounds_wgs84[0] == pytest.approx(-74.01)
    assert dem.bounds_wgs84[2] == pytest.approx(-74.005)
    assert np.all(dem.overlay_rgba[..., 3] == 190)


def test_projected_dem_is_reprojected_to_wgs84_for_mapping() -> None:
    values = np.ones((4, 5), dtype=np.float32)
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype=values.dtype,
            crs="EPSG:32618",
            transform=from_origin(583000, 4508000, 30, 30),
        ) as dataset:
            dataset.write(values, 1)
        payload = memory_file.read()

    dem = load_dem_geotiff(payload)

    west, south, east, north = dem.bounds_wgs84
    assert -75 < west < east < -73
    assert 40 < south < north < 42


def test_geotiff_import_rejects_missing_projection() -> None:
    values = np.ones((2, 2), dtype=np.float32)
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype=values.dtype,
            transform=from_origin(10, 20, 1, 1),
        ) as dataset:
            dataset.write(values, 1)
        payload = memory_file.read()

    with pytest.raises(ValueError, match="no coordinate reference system"):
        load_dem_geotiff(payload)


def test_geotiff_nodata_cells_become_transparent_in_map_overlay() -> None:
    values = np.array([[1.0, -9999.0], [3.0, 4.0]], dtype=np.float32)
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype=values.dtype,
            crs="EPSG:4326",
            transform=from_origin(-1, 1, 0.01, 0.01),
            nodata=-9999.0,
        ) as dataset:
            dataset.write(values, 1)
        payload = memory_file.read()

    dem = load_dem_geotiff(payload)

    assert np.isnan(dem.elevation_values[0, 1])
    assert dem.overlay_rgba[0, 1, 3] == 0


def test_geojson_import_validates_geometry_and_coordinates() -> None:
    payload = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "Main Street"},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[-74.0, 40.7], [-73.99, 40.71]],
                    },
                }
            ],
        }
    ).encode("utf-8")

    layer = load_geojson_layer(payload, "Road network", "roads")

    assert layer.feature_count == 1
    assert layer.bounds_wgs84 == pytest.approx((-74.0, 40.7, -73.99, 40.71))
    assert layer.feature_collection["type"] == "FeatureCollection"


def test_geojson_import_accepts_point_destinations() -> None:
    payload = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "Verified municipal destination"},
                    "geometry": {
                        "type": "Point",
                        "coordinates": [-74.0, 40.7],
                    },
                }
            ],
        }
    ).encode("utf-8")

    layer = load_geojson_layer(
        payload,
        "Official destination points",
        "safe_destinations",
    )

    assert layer.feature_count == 1
    assert layer.feature_collection["features"][0]["geometry"]["type"] == "Point"


def test_geojson_rejects_wrong_feature_geometry_type() -> None:
    payload = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Point",
                        "coordinates": [-74.0, 40.7],
                    },
                }
            ],
        }
    ).encode("utf-8")

    with pytest.raises(ValueError, match="only accepts"):
        load_geojson_layer(payload, "Road network", "roads")


def test_geojson_rejects_coordinates_outside_longitude_latitude_range() -> None:
    payload = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[200.0, 40.0], [201.0, 41.0]],
                    },
                }
            ],
        }
    ).encode("utf-8")

    with pytest.raises(ValueError, match="EPSG:4326"):
        load_geojson_layer(payload, "Road network", "roads")

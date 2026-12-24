import numpy as np
import pytest
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Polygon, mapping

from urban_flood_twin.analysis.terrain_analysis import (
    AnalysisGrid,
    calculate_terrain_indicators,
    make_depth_overlay,
    make_lowlying_overlay,
    prepare_analysis_grid,
    rasterize_building_mask,
)
from urban_flood_twin.environment.geospatial_data import load_dem_geotiff


def _projected_dem(values: np.ndarray) -> bytes:
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype=values.dtype,
            crs="EPSG:32618",
            transform=from_origin(583000, 4508000, 30, 30),
            nodata=-9999.0,
        ) as dataset:
            dataset.write(values, 1)
        return memory_file.read()


def test_analysis_grid_is_metric_bounded_and_keeps_nodata_masked() -> None:
    values = np.ones((8, 8), dtype=np.float32)
    values[2, 2] = -9999
    grid = prepare_analysis_grid(
        load_dem_geotiff(_projected_dem(values)),
        elevation_unit_override="m",
    )

    assert grid.crs.startswith("EPSG:326")
    assert grid.cell_size_m >= 30
    assert grid.elevation_m.size <= 120_000
    assert not grid.valid_mask[2, 2]
    assert np.isnan(grid.elevation_m[2, 2])


def test_terrain_indicators_are_relative_and_depth_overlay_has_bounds() -> None:
    values = np.tile(np.arange(8, dtype=np.float32) * 30, (8, 1))
    grid = prepare_analysis_grid(
        load_dem_geotiff(_projected_dem(values)),
        elevation_unit_override="m",
    )
    indicators = calculate_terrain_indicators(grid)
    overlay = make_depth_overlay(grid, np.full(grid.elevation_m.shape, 0.1))
    low_overlay = make_lowlying_overlay(
        grid,
        indicators.relative_low_lying_index,
    )

    assert np.nanmean(indicators.slope_degrees) == pytest.approx(45, abs=1.0)
    assert np.nanmin(indicators.relative_low_lying_index) >= 0
    assert overlay.image_rgba.shape[-1] == 4
    assert overlay.bounds_wgs84[0] < overlay.bounds_wgs84[2]
    assert overlay.bounds_wgs84[1] < overlay.bounds_wgs84[3]
    assert low_overlay.image_rgba.shape[-1] == 4
    assert indicators.flow_accumulation_cells.shape == grid.elevation_m.shape
    assert indicators.flow_direction.shape == grid.elevation_m.shape


def test_d8_flow_routes_to_steepest_neighbor_and_accumulates_upstream_cells() -> None:
    elevation = np.asarray(
        [
            [3.0, 2.0, 1.0],
            [3.0, 2.0, 1.0],
            [3.0, 2.0, 1.0],
        ]
    )
    grid = AnalysisGrid(
        elevation_m=elevation,
        valid_mask=np.ones((3, 3), dtype=bool),
        transform=from_origin(583000, 4508000, 30, 30),
        crs="EPSG:32618",
        cell_size_m=30,
        bounds_wgs84=(-74.0, 40.0, -73.9, 40.1),
        source_crs="EPSG:32618",
        source_cell_size_m=30,
    )

    indicators = calculate_terrain_indicators(grid)

    assert indicators.flow_direction[0, 0] == 2
    assert indicators.flow_accumulation_cells[0, 2] == 3


def test_elevation_units_are_explicit_and_converted_to_metres() -> None:
    feet = load_dem_geotiff(
        _projected_dem(np.full((8, 8), 100.0, dtype=np.float32))
    )

    with pytest.raises(ValueError, match="units are unspecified"):
        prepare_analysis_grid(feet)
    grid = prepare_analysis_grid(feet, elevation_unit_override="ft")

    assert np.nanmean(grid.elevation_m) == pytest.approx(30.48, abs=0.1)


def test_osm_building_polygons_are_rasterized_as_blocked_cells() -> None:
    grid = prepare_analysis_grid(
        load_dem_geotiff(
            _projected_dem(np.ones((8, 8), dtype=np.float32))
        ),
        elevation_unit_override="m",
    )
    transformer = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    center_x, center_y = grid.transform * (3.5, 3.5)
    half_size = grid.cell_size_m * 0.4
    corners = [
        transformer.transform(center_x + dx, center_y + dy)
        for dx, dy in (
            (-half_size, -half_size),
            (half_size, -half_size),
            (half_size, half_size),
            (-half_size, half_size),
            (-half_size, -half_size),
        )
    ]
    polygon = Polygon(corners)
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": mapping(polygon),
            }
        ],
    }

    mask = rasterize_building_mask(grid, collection)

    assert mask.shape == grid.elevation_m.shape
    assert mask.any()
    assert not mask.all()


def test_dem_without_source_transform_cannot_be_analyzed() -> None:
    dem = load_dem_geotiff(
        _projected_dem(np.ones((4, 4), dtype=np.float32))
    )
    from dataclasses import replace

    with pytest.raises(ValueError, match="no source transform"):
        prepare_analysis_grid(
            replace(dem, source_transform=None, source_bounds=None)
        )

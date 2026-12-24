import networkx as nx
import numpy as np
import pytest

from urban_flood_twin.environment.buildings import (
    BuildingFootprint,
    rasterize_buildings,
)
from urban_flood_twin.environment.synthetic_city import (
    SyntheticCityConfig,
    generate_synthetic_city,
)
from urban_flood_twin.environment.terrain import TerrainConfig, generate_terrain


def test_terrain_is_deterministic_and_matches_requested_grid() -> None:
    config = TerrainConfig(rows=12, columns=15, cell_size_m=3.0)

    first = generate_terrain(config)
    second = generate_terrain(config)

    assert first.shape == (12, 15)
    assert first.dtype == np.float64
    np.testing.assert_array_equal(first, second)
    assert first.max() > first.min()


def test_terrain_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        TerrainConfig(rows=3)


def test_building_rasterization_rejects_out_of_grid_footprints() -> None:
    building = BuildingFootprint(0, 3, 4, 9)

    with pytest.raises(ValueError, match="outside the grid"):
        rasterize_buildings((building,), (8, 8))


def test_sample_city_has_connected_roads_and_aligned_layers() -> None:
    city = generate_synthetic_city()

    assert city.elevation_m.shape == (64, 64)
    assert city.road_mask.shape == city.elevation_m.shape
    assert city.building_mask.shape == city.elevation_m.shape
    assert nx.is_connected(city.road_network)
    assert city.buildings
    assert city.drainage_inlets
    assert not np.any(city.road_mask & city.building_mask)
    assert len(city.drainage_inlets) == city.road_network.number_of_nodes()


def test_custom_city_configuration_changes_grid_size() -> None:
    city = generate_synthetic_city(
        SyntheticCityConfig(rows=32, columns=40, block_spacing_cells=10)
    )

    assert city.elevation_m.shape == (32, 40)

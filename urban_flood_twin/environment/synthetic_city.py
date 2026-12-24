"""Reproducible synthetic neighborhood generation."""

from dataclasses import dataclass
import json
from pathlib import Path

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from urban_flood_twin.environment.buildings import (
    BuildingFootprint,
    rasterize_buildings,
)
from urban_flood_twin.environment.road_network import build_road_network
from urban_flood_twin.environment.terrain import TerrainConfig, generate_terrain


@dataclass(frozen=True)
class SyntheticCityConfig:
    """Grid and infrastructure parameters for a generated neighborhood."""

    rows: int = 64
    columns: int = 64
    cell_size_m: float = 5.0
    block_spacing_cells: int = 16
    road_width_cells: int = 2
    drainage_capacity_m3_s: float = 0.003

    def __post_init__(self) -> None:
        if self.rows < 8 or self.columns < 8:
            raise ValueError("A synthetic city needs at least 8 rows and columns.")
        if self.cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive.")
        if self.block_spacing_cells < 4:
            raise ValueError("block_spacing_cells must be at least 4.")
        if self.road_width_cells < 1:
            raise ValueError("road_width_cells must be at least 1.")
        if self.drainage_capacity_m3_s < 0:
            raise ValueError("drainage_capacity_m3_s cannot be negative.")


@dataclass(frozen=True)
class DrainageInlet:
    """A simplified drainage inlet located at a road intersection."""

    row: int
    column: int
    capacity_m3_s: float


@dataclass(frozen=True)
class SyntheticCity:
    """Grid terrain and aligned synthetic infrastructure layers."""

    elevation_m: NDArray[np.float64]
    cell_size_m: float
    road_network: nx.Graph
    road_mask: NDArray[np.bool_]
    buildings: tuple[BuildingFootprint, ...]
    building_mask: NDArray[np.bool_]
    drainage_inlets: tuple[DrainageInlet, ...]


def load_sample_city_config() -> SyntheticCityConfig:
    """Load the bundled, editable sample-city configuration."""
    config_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "sample"
        / "city_config.json"
    )
    with config_path.open(encoding="utf-8") as sample_file:
        values = json.load(sample_file)
    return SyntheticCityConfig(**values)


def _make_buildings(
    config: SyntheticCityConfig, road_mask: NDArray[np.bool_]
) -> tuple[BuildingFootprint, ...]:
    row_streets = list(range(0, config.rows, config.block_spacing_cells))
    column_streets = list(range(0, config.columns, config.block_spacing_cells))
    if row_streets[-1] != config.rows - 1:
        row_streets.append(config.rows - 1)
    if column_streets[-1] != config.columns - 1:
        column_streets.append(config.columns - 1)

    buildings: list[BuildingFootprint] = []
    for row_start, row_end in zip(row_streets, row_streets[1:]):
        for column_start, column_end in zip(column_streets, column_streets[1:]):
            row_span = row_end - row_start
            column_span = column_end - column_start
            if row_span < 6 or column_span < 6:
                continue
            row_offset = max(2, row_span // 4)
            column_offset = max(2, column_span // 4)
            row_size = max(2, row_span // 5)
            column_size = max(2, column_span // 5)
            for row_fraction, column_fraction, kind in (
                (0.25, 0.25, "residential"),
                (0.25, 0.70, "residential"),
                (0.70, 0.25, "residential"),
                (0.70, 0.70, "commercial"),
            ):
                top = row_start + int(row_span * row_fraction)
                left = column_start + int(column_span * column_fraction)
                top = min(max(top, row_start + row_offset), row_end - row_size - 1)
                left = min(
                    max(left, column_start + column_offset),
                    column_end - column_size - 1,
                )
                buildings.append(
                    BuildingFootprint(
                        row_start=top,
                        row_stop=top + row_size,
                        column_start=left,
                        column_stop=left + column_size,
                        building_type=kind,
                    )
                )

    result = tuple(buildings)
    building_mask = rasterize_buildings(result, road_mask.shape)
    if np.any(building_mask & road_mask):
        raise ValueError("Generated buildings overlap the road network.")
    return result


def generate_synthetic_city(
    config: SyntheticCityConfig | None = None,
) -> SyntheticCity:
    """Generate terrain, buildings, roads, and drainage without downloads."""
    city_config = config if config is not None else load_sample_city_config()
    terrain_config = TerrainConfig(
        rows=city_config.rows,
        columns=city_config.columns,
        cell_size_m=city_config.cell_size_m,
    )
    elevation_m = generate_terrain(terrain_config)
    road_network, road_mask = build_road_network(
        shape=(city_config.rows, city_config.columns),
        cell_size_m=city_config.cell_size_m,
        block_spacing_cells=city_config.block_spacing_cells,
        road_width_cells=city_config.road_width_cells,
    )
    buildings = _make_buildings(city_config, road_mask)
    building_mask = rasterize_buildings(buildings, elevation_m.shape)
    drainage_inlets = tuple(
        DrainageInlet(
            row=data["row"],
            column=data["column"],
            capacity_m3_s=city_config.drainage_capacity_m3_s,
        )
        for _, data in road_network.nodes(data=True)
    )
    return SyntheticCity(
        elevation_m=elevation_m,
        cell_size_m=city_config.cell_size_m,
        road_network=road_network,
        road_mask=road_mask,
        buildings=buildings,
        building_mask=building_mask,
        drainage_inlets=drainage_inlets,
    )

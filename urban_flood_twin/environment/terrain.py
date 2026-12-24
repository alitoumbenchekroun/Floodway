"""Deterministic terrain generation for the synthetic sample neighborhood."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TerrainConfig:
    """Parameters for a gently sloped terrain with a shallow central basin."""

    rows: int = 64
    columns: int = 64
    cell_size_m: float = 5.0
    base_elevation_m: float = 12.0
    eastward_slope: float = 0.004
    northward_slope: float = 0.002
    undulation_amplitude_m: float = 0.15
    basin_depth_m: float = 0.45

    def __post_init__(self) -> None:
        if self.rows < 4 or self.columns < 4:
            raise ValueError("Terrain must contain at least 4 rows and 4 columns.")
        if self.cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive.")
        if self.undulation_amplitude_m < 0 or self.basin_depth_m < 0:
            raise ValueError("Terrain relief parameters cannot be negative.")


def generate_terrain(config: TerrainConfig) -> NDArray[np.float64]:
    """Return elevations in metres on a regular row-major grid.

    Column coordinates increase eastward and row coordinates increase
    southward. The broad basin and smooth undulation are illustrative terrain
    features, not a survey-grade digital elevation model.
    """
    x = np.arange(config.columns, dtype=np.float64) * config.cell_size_m
    y = (
        np.arange(config.rows - 1, -1, -1, dtype=np.float64)
        * config.cell_size_m
    )
    x_grid, y_grid = np.meshgrid(x, y)

    width_m = max((config.columns - 1) * config.cell_size_m, config.cell_size_m)
    height_m = max((config.rows - 1) * config.cell_size_m, config.cell_size_m)
    center_x = width_m / 2.0
    center_y = height_m / 2.0
    sigma_x = max(width_m / 4.0, config.cell_size_m)
    sigma_y = max(height_m / 4.0, config.cell_size_m)

    basin = config.basin_depth_m * np.exp(
        -0.5
        * (
            ((x_grid - center_x) / sigma_x) ** 2
            + ((y_grid - center_y) / sigma_y) ** 2
        )
    )
    undulation = config.undulation_amplitude_m * np.sin(
        2.0 * np.pi * x_grid / max(width_m, config.cell_size_m)
    ) * np.sin(2.0 * np.pi * y_grid / max(height_m, config.cell_size_m))

    elevations = (
        config.base_elevation_m
        + config.eastward_slope * x_grid
        + config.northward_slope * y_grid
        + undulation
        - basin
    )
    return np.asarray(elevations, dtype=np.float64)

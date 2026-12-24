"""Drainage capacity rasterization and bounded water removal."""

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from urban_flood_twin.environment.synthetic_city import DrainageInlet


def drainage_capacity_grid(
    shape: tuple[int, int], inlets: Iterable[DrainageInlet]
) -> NDArray[np.float64]:
    """Rasterize inlet capacities in cubic metres per second per cell."""
    capacities = np.zeros(shape, dtype=np.float64)
    rows, columns = shape
    for inlet in inlets:
        if not (0 <= inlet.row < rows and 0 <= inlet.column < columns):
            raise ValueError(f"Drainage inlet is outside the grid: {inlet}")
        if not math.isfinite(inlet.capacity_m3_s) or inlet.capacity_m3_s < 0:
            raise ValueError("Drainage capacity must be finite and non-negative.")
        capacities[inlet.row, inlet.column] += inlet.capacity_m3_s
    return capacities


def apply_drainage(
    water_depth_m: NDArray[np.float64],
    capacity_m3_per_s: NDArray[np.float64],
    cell_area_m2: float,
    timestep_s: float,
    active_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Remove inlet water, limited by both capacity and available depth."""
    if capacity_m3_per_s.shape != water_depth_m.shape:
        raise ValueError("Drainage capacity grid must match water_depth_m.")
    if not math.isfinite(cell_area_m2) or cell_area_m2 <= 0:
        raise ValueError("cell_area_m2 must be finite and positive.")
    if not math.isfinite(timestep_s) or timestep_s <= 0:
        raise ValueError("timestep_s must be finite and positive.")
    if np.any(~np.isfinite(capacity_m3_per_s)) or np.any(capacity_m3_per_s < 0):
        raise ValueError("Drainage capacities must be finite and non-negative.")
    if np.any(~np.isfinite(water_depth_m)) or np.any(water_depth_m < 0):
        raise ValueError("Water depth must be finite and non-negative.")
    if active_mask is not None and active_mask.shape != water_depth_m.shape:
        raise ValueError("active_mask must have the same shape as water_depth_m.")

    eligible = (
        np.ones(water_depth_m.shape, dtype=np.bool_)
        if active_mask is None
        else active_mask
    )
    requested_depth = capacity_m3_per_s * timestep_s / cell_area_m2
    drained = np.where(eligible, np.minimum(water_depth_m, requested_depth), 0.0)
    return water_depth_m - drained, drained

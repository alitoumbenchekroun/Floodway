"""Bounded constant-capacity infiltration."""

import math

import numpy as np
from numpy.typing import NDArray


def apply_infiltration(
    water_depth_m: NDArray[np.float64],
    capacity_m_per_s: float,
    timestep_s: float,
    active_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Remove at most the available water at a constant infiltration rate.

    This phase uses a constant infiltration capacity; soil saturation and
    spatially varying soil properties are intentionally not represented.
    Returns the updated depth and the per-cell depth infiltrated this step.
    """
    if not math.isfinite(capacity_m_per_s) or capacity_m_per_s < 0:
        raise ValueError("Infiltration capacity must be finite and non-negative.")
    if not math.isfinite(timestep_s) or timestep_s <= 0:
        raise ValueError("timestep_s must be finite and positive.")
    if np.any(~np.isfinite(water_depth_m)) or np.any(water_depth_m < 0):
        raise ValueError("Water depth must be finite and non-negative.")
    if active_mask is not None and active_mask.shape != water_depth_m.shape:
        raise ValueError("active_mask must have the same shape as water_depth_m.")

    eligible = (
        np.ones(water_depth_m.shape, dtype=np.bool_)
        if active_mask is None
        else active_mask
    )
    infiltrated = np.minimum(water_depth_m, capacity_m_per_s * timestep_s)
    infiltrated = np.where(eligible, infiltrated, 0.0)
    return water_depth_m - infiltrated, infiltrated

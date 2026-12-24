"""Illustrative depth classes and area summaries for model output."""

from dataclasses import dataclass
from enum import IntEnum
import math

import numpy as np
from numpy.typing import NDArray


class RiskLevel(IntEnum):
    SAFE = 0
    MODERATE = 1
    HIGH = 2
    CRITICAL = 3


@dataclass(frozen=True)
class RiskThresholds:
    """User-adjustable illustrative water-depth thresholds in metres."""

    moderate_m: float = 0.05
    high_m: float = 0.15
    critical_m: float = 0.30

    def __post_init__(self) -> None:
        values = (self.moderate_m, self.high_m, self.critical_m)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Risk thresholds must be finite and positive.")
        if not self.moderate_m < self.high_m < self.critical_m:
            raise ValueError("Risk thresholds must be strictly increasing.")


@dataclass(frozen=True)
class DepthSummary:
    maximum_depth_m: float
    area_above_m2: float
    area_by_level_m2: dict[RiskLevel, float]
    cell_counts_by_level: dict[RiskLevel, int]


def classify_depth(
    depth_m: NDArray[np.float64],
    thresholds: RiskThresholds = RiskThresholds(),
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.int8]:
    """Classify modeled depth; classes are not public-safety standards."""
    if depth_m.ndim != 2:
        raise ValueError("Depth data must be a two-dimensional grid.")
    if np.any(np.isfinite(depth_m) & (depth_m < 0)):
        raise ValueError("Water depth cannot be negative.")
    valid = np.isfinite(depth_m)
    if valid_mask is not None:
        if valid_mask.shape != depth_m.shape:
            raise ValueError("The valid mask must match the depth grid.")
        valid &= valid_mask
    levels = np.full(depth_m.shape, -1, dtype=np.int8)
    levels[valid] = RiskLevel.SAFE
    levels[valid & (depth_m >= thresholds.moderate_m)] = RiskLevel.MODERATE
    levels[valid & (depth_m >= thresholds.high_m)] = RiskLevel.HIGH
    levels[valid & (depth_m >= thresholds.critical_m)] = RiskLevel.CRITICAL
    return levels


def summarize_depth(
    depth_m: NDArray[np.float64],
    cell_area_m2: float,
    thresholds: RiskThresholds = RiskThresholds(),
    valid_mask: NDArray[np.bool_] | None = None,
) -> DepthSummary:
    """Aggregate modeled area by illustrative depth class."""
    if not math.isfinite(cell_area_m2) or cell_area_m2 <= 0:
        raise ValueError("Cell area must be finite and positive.")
    classes = classify_depth(depth_m, thresholds, valid_mask)
    valid = classes >= 0
    if not np.any(valid):
        raise ValueError("No valid depth cells are available for analysis.")
    counts = {
        level: int(np.count_nonzero(classes == level))
        for level in RiskLevel
    }
    areas = {level: count * cell_area_m2 for level, count in counts.items()}
    return DepthSummary(
        maximum_depth_m=float(np.nanmax(np.where(valid, depth_m, np.nan))),
        area_above_m2=sum(
            areas[level] for level in RiskLevel if level != RiskLevel.SAFE
        ),
        area_by_level_m2=areas,
        cell_counts_by_level=counts,
    )

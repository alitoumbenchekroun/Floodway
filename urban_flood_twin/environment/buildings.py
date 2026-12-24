"""Building footprint data structures and rasterization helpers."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BuildingFootprint:
    """A rectangular building footprint expressed with half-open grid bounds."""

    row_start: int
    row_stop: int
    column_start: int
    column_stop: int
    building_type: str = "residential"

    @property
    def cell_count(self) -> int:
        return (self.row_stop - self.row_start) * (
            self.column_stop - self.column_start
        )


def rasterize_buildings(
    buildings: tuple[BuildingFootprint, ...], shape: tuple[int, int]
) -> NDArray[np.bool_]:
    """Create a Boolean footprint mask; bounds outside the grid are rejected."""
    rows, columns = shape
    mask = np.zeros(shape, dtype=np.bool_)
    for building in buildings:
        if not (
            0 <= building.row_start < building.row_stop <= rows
            and 0 <= building.column_start < building.column_stop <= columns
        ):
            raise ValueError(f"Building footprint is outside the grid: {building}")
        mask[
            building.row_start : building.row_stop,
            building.column_start : building.column_stop,
        ] = True
    return mask

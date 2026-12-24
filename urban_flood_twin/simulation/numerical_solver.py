"""Conservative explicit surface-water fluxes on a regular square grid."""

import math

import numpy as np
from numpy.typing import NDArray


def estimate_stable_timestep(
    elevation_m: NDArray[np.float64],
    water_depth_m: NDArray[np.float64],
    cell_size_m: float,
    mannings_n: float,
    cfl: float = 0.45,
) -> float:
    """Estimate an explicit timestep using a conservative wave-speed bound.

    The bound uses the shallow-water gravity-wave speed and a Manning-based
    kinematic-wave speed estimate. The solver itself is a quasi-steady,
    Manning-like flux model, not a momentum-conserving shallow-water solver.
    """
    _validate_grid_inputs(elevation_m, water_depth_m, cell_size_m, mannings_n)
    if not math.isfinite(cfl) or not 0 < cfl <= 1:
        raise ValueError("cfl must be finite and in (0, 1].")

    surface = elevation_m + water_depth_m
    max_slope = 0.0
    if surface.shape[0] > 1:
        max_slope = max(
            max_slope,
            float(np.max(np.abs(np.diff(surface, axis=0))) / cell_size_m),
        )
    if surface.shape[1] > 1:
        max_slope = max(
            max_slope,
            float(np.max(np.abs(np.diff(surface, axis=1))) / cell_size_m),
        )

    max_depth = float(np.max(water_depth_m))
    gravity_wave_speed = math.sqrt(9.81 * max_depth)
    kinematic_wave_speed = (
        (5.0 / (3.0 * mannings_n))
        * max_depth ** (2.0 / 3.0)
        * math.sqrt(max_slope)
    )
    max_wave_speed = gravity_wave_speed + kinematic_wave_speed
    if max_wave_speed == 0:
        return math.inf
    return cfl * cell_size_m / max_wave_speed


def route_surface_water(
    elevation_m: NDArray[np.float64],
    water_depth_m: NDArray[np.float64],
    cell_size_m: float,
    timestep_s: float,
    mannings_n: float = 0.03,
    active_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Move water down water-surface gradients using conservative fluxes.

    A Manning-like discharge per unit width is calculated for each interior
    face. Potential outgoing depth is aggregated per donor and scaled so no
    cell sends more water than it holds. Boundaries are closed (zero flux),
    and inactive cells such as building footprints block flow.
    """
    _validate_grid_inputs(elevation_m, water_depth_m, cell_size_m, mannings_n)
    if not math.isfinite(timestep_s) or timestep_s <= 0:
        raise ValueError("timestep_s must be finite and positive.")
    if active_mask is None:
        active = np.ones(water_depth_m.shape, dtype=np.bool_)
    else:
        if active_mask.shape != water_depth_m.shape:
            raise ValueError("active_mask must have the same shape as the grid.")
        active = active_mask
    if np.any((~active) & (water_depth_m > 0)):
        raise ValueError("Inactive cells cannot contain water.")

    surface = elevation_m + water_depth_m
    outgoing_depth = np.zeros_like(water_depth_m)
    faces: list[
        tuple[
            tuple[slice, slice],
            tuple[slice, slice],
            NDArray[np.bool_],
            NDArray[np.float64],
        ]
    ] = []

    for first_slice, second_slice in (
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ):
        first_surface = surface[first_slice]
        second_surface = surface[second_slice]
        difference = first_surface - second_surface
        first_is_donor = difference > 0
        donor_depth = np.where(
            first_is_donor,
            water_depth_m[first_slice],
            water_depth_m[second_slice],
        )
        face_active = active[first_slice] & active[second_slice]
        slope = np.abs(difference) / cell_size_m
        discharge = (
            donor_depth ** (5.0 / 3.0)
            / mannings_n
            * np.sqrt(slope)
        )
        potential_depth = np.where(
            face_active, discharge * timestep_s / cell_size_m, 0.0
        )
        potential_depth = np.where(difference == 0, 0.0, potential_depth)
        outgoing_depth[first_slice] += np.where(
            first_is_donor, potential_depth, 0.0
        )
        outgoing_depth[second_slice] += np.where(
            first_is_donor, 0.0, potential_depth
        )
        faces.append(
            (first_slice, second_slice, first_is_donor, potential_depth)
        )

    donor_scale = np.ones_like(water_depth_m)
    has_outflow = outgoing_depth > 0
    donor_scale[has_outflow] = np.minimum(
        1.0, water_depth_m[has_outflow] / outgoing_depth[has_outflow]
    )

    updated_depth = water_depth_m.copy()
    for first_slice, second_slice, first_is_donor, potential_depth in faces:
        first_scale = donor_scale[first_slice]
        second_scale = donor_scale[second_slice]
        transfer = potential_depth * np.where(
            first_is_donor, first_scale, second_scale
        )
        updated_depth[first_slice] += np.where(
            first_is_donor, -transfer, transfer
        )
        updated_depth[second_slice] += np.where(
            first_is_donor, transfer, -transfer
        )

    updated_depth[~active] = 0.0
    return np.maximum(updated_depth, 0.0)


def _validate_grid_inputs(
    elevation_m: NDArray[np.float64],
    water_depth_m: NDArray[np.float64],
    cell_size_m: float,
    mannings_n: float,
) -> None:
    if elevation_m.ndim != 2 or water_depth_m.ndim != 2:
        raise ValueError("Elevation and water depth must be two-dimensional.")
    if elevation_m.shape != water_depth_m.shape:
        raise ValueError("Elevation and water depth grids must have the same shape.")
    if min(elevation_m.shape) < 1:
        raise ValueError("Grid dimensions must be non-empty.")
    if np.any(~np.isfinite(elevation_m)):
        raise ValueError("Elevation must contain only finite values.")
    if np.any(~np.isfinite(water_depth_m)) or np.any(water_depth_m < 0):
        raise ValueError("Water depth must be finite and non-negative.")
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("cell_size_m must be finite and positive.")
    if not math.isfinite(mannings_n) or mannings_n <= 0:
        raise ValueError("Manning roughness must be finite and positive.")

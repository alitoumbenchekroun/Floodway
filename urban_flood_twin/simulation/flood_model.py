"""Stateful, mass-accounted rainfall-runoff and surface-water model."""

from dataclasses import dataclass
from typing import Callable
import math

import numpy as np
from numpy.typing import NDArray

from urban_flood_twin.environment.synthetic_city import DrainageInlet
from urban_flood_twin.simulation.drainage import (
    apply_drainage,
    drainage_capacity_grid,
)
from urban_flood_twin.simulation.infiltration import apply_infiltration
from urban_flood_twin.simulation.numerical_solver import (
    estimate_stable_timestep,
    route_surface_water,
)
from urban_flood_twin.simulation.rainfall import RainfallEvent


@dataclass(frozen=True)
class FloodModelConfig:
    """Numerical and simplified soil parameters for the flood model."""

    max_timestep_s: float = 10.0
    mannings_n: float = 0.03
    infiltration_capacity_mm_per_hour: float = 5.0
    stability_cfl: float = 0.45

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_timestep_s) or self.max_timestep_s <= 0:
            raise ValueError("max_timestep_s must be finite and positive.")
        if not math.isfinite(self.mannings_n) or self.mannings_n <= 0:
            raise ValueError("mannings_n must be finite and positive.")
        if (
            not math.isfinite(self.infiltration_capacity_mm_per_hour)
            or self.infiltration_capacity_mm_per_hour < 0
        ):
            raise ValueError(
                "infiltration_capacity_mm_per_hour must be finite and non-negative."
            )
        if not math.isfinite(self.stability_cfl) or not 0 < self.stability_cfl <= 1:
            raise ValueError("stability_cfl must be finite and in (0, 1].")


@dataclass(frozen=True)
class FloodSimulationResult:
    """Saved water-depth states and cumulative water-volume budget."""

    times_s: NDArray[np.float64]
    water_depth_m: NDArray[np.float64]
    rainfall_volume_m3: NDArray[np.float64]
    infiltration_volume_m3: NDArray[np.float64]
    drainage_volume_m3: NDArray[np.float64]
    mass_balance_error_m3: NDArray[np.float64]


class FloodModel:
    """Advance a regular-grid water-depth state under rainfall and drainage.

    The domain has closed, no-flow outer boundaries. Buildings can be excluded
    with ``active_mask=~city.building_mask``; water and rainfall are then
    represented only on active ground cells, so roof runoff is not modeled.
    """

    def __init__(
        self,
        elevation_m: NDArray[np.float64],
        cell_size_m: float,
        rainfall: RainfallEvent,
        config: FloodModelConfig | None = None,
        initial_water_depth_m: NDArray[np.float64] | None = None,
        active_mask: NDArray[np.bool_] | None = None,
        drainage_inlets: tuple[DrainageInlet, ...] = (),
    ) -> None:
        self.elevation_m = np.asarray(elevation_m, dtype=np.float64).copy()
        if self.elevation_m.ndim != 2 or min(self.elevation_m.shape) < 1:
            raise ValueError("elevation_m must be a non-empty 2-D grid.")
        if np.any(~np.isfinite(self.elevation_m)):
            raise ValueError("elevation_m must contain only finite values.")
        if not math.isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError("cell_size_m must be finite and positive.")
        if initial_water_depth_m is None:
            initial_depth = np.zeros_like(self.elevation_m)
        else:
            initial_depth = np.asarray(initial_water_depth_m, dtype=np.float64)
            if initial_depth.shape != self.elevation_m.shape:
                raise ValueError("Initial water depth must match the elevation grid.")
            if np.any(~np.isfinite(initial_depth)) or np.any(initial_depth < 0):
                raise ValueError("Initial water depth must be finite and non-negative.")
            initial_depth = initial_depth.copy()
        if active_mask is None:
            self.active_mask = np.ones(self.elevation_m.shape, dtype=np.bool_)
        else:
            if active_mask.shape != self.elevation_m.shape:
                raise ValueError("active_mask must match the elevation grid.")
            self.active_mask = np.asarray(active_mask, dtype=np.bool_).copy()
        if np.any((~self.active_mask) & (initial_depth > 0)):
            raise ValueError("Inactive cells cannot contain initial water.")

        self.cell_size_m = cell_size_m
        self.cell_area_m2 = cell_size_m**2
        self.rainfall = rainfall
        self.config = config if config is not None else FloodModelConfig()
        self.water_depth_m = initial_depth
        self.water_depth_m[~self.active_mask] = 0.0
        self.drainage_capacity_m3_s = drainage_capacity_grid(
            self.elevation_m.shape, drainage_inlets
        )
        self.drainage_capacity_m3_s[~self.active_mask] = 0.0
        self.time_s = 0.0

        initial_volume = self._water_volume_m3(self.water_depth_m)
        self._times_s = [0.0]
        self._depth_history = [self.water_depth_m.copy()]
        self._rainfall_history = [0.0]
        self._infiltration_history = [0.0]
        self._drainage_history = [0.0]
        self._mass_error_history = [0.0]
        self._initial_volume_m3 = initial_volume
        self._rainfall_total_m3 = 0.0
        self._infiltration_total_m3 = 0.0
        self._drainage_total_m3 = 0.0

    def run_for(
        self,
        duration_s: float,
        output_interval_s: float | None = None,
    ) -> FloodSimulationResult:
        self.advance(duration_s, output_interval_s)
        return self.result()

    def advance(
        self,
        duration_s: float,
        output_interval_s: float | None = None,
        check: Callable[[], None] | None = None,
    ) -> None:
        """Advance the model by ``duration_s`` without copying the full history.

        Calling this method repeatedly resumes from the current state, enabling
        an interactive caller to run, pause between calls, and continue. When
        ``output_interval_s`` is provided, only output snapshots are sampled;
        every internal numerical step is still calculated and mass-accounted.
        """
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("duration_s must be finite and positive.")
        if output_interval_s is not None and (
            not math.isfinite(output_interval_s) or output_interval_s <= 0
        ):
            raise ValueError("output_interval_s must be finite and positive.")

        target_time_s = self.time_s + duration_s
        time_tolerance = max(1e-12, target_time_s * 1e-12)
        has_drains = np.any(self.drainage_capacity_m3_s)
        # No inflow and no stored water: there can be no flux. Preserve
        # the original snapshot cadence and budget without any raster work.
        dry = not self.rainfall.intensity_at(self.time_s) and not np.any(
            self.water_depth_m
        )
        while self.time_s < target_time_s - time_tolerance:
            if check:
                check()
            rainfall_rate = self.rainfall.intensity_at(self.time_s)
            time_to_rain_end = (
                self.rainfall.duration_s - self.time_s
                if rainfall_rate > 0
                else math.inf
            )
            step_limit = min(
                self.config.max_timestep_s,
                target_time_s - self.time_s,
                time_to_rain_end,
            )
            if dry:
                self.time_s += step_limit
                if abs(self.time_s - target_time_s) <= time_tolerance:
                    self.time_s = target_time_s
                self._save_if_due(output_interval_s, target_time_s, time_tolerance)
                continue
            predicted_depth = self.water_depth_m + np.where(
                self.active_mask,
                rainfall_rate * step_limit,
                0.0,
            )
            stable_step = estimate_stable_timestep(
                self.elevation_m,
                predicted_depth,
                self.cell_size_m,
                self.config.mannings_n,
                self.config.stability_cfl,
            )
            timestep_s = min(step_limit, stable_step)
            if not math.isfinite(timestep_s) or timestep_s <= 0:
                raise RuntimeError("The numerical solver produced an invalid timestep.")

            rainfall_depth = np.where(self.active_mask, rainfall_rate * timestep_s, 0.0)
            self.water_depth_m += rainfall_depth
            rainfall_volume = self._water_volume_m3(rainfall_depth)

            if self.config.infiltration_capacity_mm_per_hour:
                self.water_depth_m, infiltrated_depth = apply_infiltration(
                    self.water_depth_m,
                    self.config.infiltration_capacity_mm_per_hour / 3_600_000.0,
                    timestep_s,
                    self.active_mask,
                )
                self._infiltration_total_m3 += self._water_volume_m3(infiltrated_depth)
            self.water_depth_m = route_surface_water(
                self.elevation_m,
                self.water_depth_m,
                self.cell_size_m,
                timestep_s,
                self.config.mannings_n,
                self.active_mask,
            )
            if has_drains:
                self.water_depth_m, drained_depth = apply_drainage(
                    self.water_depth_m,
                    self.drainage_capacity_m3_s,
                    self.cell_area_m2,
                    timestep_s,
                    self.active_mask,
                )
                self._drainage_total_m3 += self._water_volume_m3(drained_depth)

            self.time_s += timestep_s
            if abs(self.time_s - target_time_s) <= time_tolerance:
                self.time_s = target_time_s
            self._rainfall_total_m3 += rainfall_volume
            self._save_if_due(output_interval_s, target_time_s, time_tolerance)

    def _save_if_due(self, output_interval_s, target_time_s, time_tolerance):
        should_save = (
            output_interval_s is None
            or self.time_s - self._times_s[-1] >= output_interval_s - time_tolerance
            or self.time_s >= target_time_s - time_tolerance
        )
        if should_save:
            balance_error = (
                self._water_volume_m3(self.water_depth_m)
                - self._initial_volume_m3
                - self._rainfall_total_m3
                + self._infiltration_total_m3
                + self._drainage_total_m3
            )
            self._times_s.append(self.time_s)
            self._depth_history.append(self.water_depth_m.copy())
            self._rainfall_history.append(self._rainfall_total_m3)
            self._infiltration_history.append(self._infiltration_total_m3)
            self._drainage_history.append(self._drainage_total_m3)
            self._mass_error_history.append(balance_error)

    def result(self) -> FloodSimulationResult:
        """Return immutable-style copies of all saved simulation arrays."""
        return FloodSimulationResult(
            times_s=np.asarray(self._times_s, dtype=np.float64),
            water_depth_m=np.stack(self._depth_history),
            rainfall_volume_m3=np.asarray(self._rainfall_history, dtype=np.float64),
            infiltration_volume_m3=np.asarray(
                self._infiltration_history, dtype=np.float64
            ),
            drainage_volume_m3=np.asarray(self._drainage_history, dtype=np.float64),
            mass_balance_error_m3=np.asarray(
                self._mass_error_history, dtype=np.float64
            ),
        )

    def _water_volume_m3(self, water_depth_m: NDArray[np.float64]) -> float:
        return float(np.sum(water_depth_m, dtype=np.float64) * self.cell_area_m2)

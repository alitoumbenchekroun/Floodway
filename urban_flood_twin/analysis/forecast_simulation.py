"""Experimental, forecast-forced simulation on a real projected DEM grid."""

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from urban_flood_twin.analysis.terrain_analysis import AnalysisGrid
from urban_flood_twin.environment.weather import WeatherForecast
from urban_flood_twin.simulation.flood_model import (
    FloodModel,
    FloodModelConfig,
    FloodSimulationResult,
)
from urban_flood_twin.simulation.rainfall import RainfallEvent

MAX_FORECAST_HOURS = 12


@dataclass(frozen=True)
class ForecastSimulation:
    result: FloodSimulationResult
    hourly_precipitation_mm: tuple[float, ...]
    horizon_hours: int
    infiltration_capacity_mm_per_hour: float
    excluded_building_cells: int
    model_assumptions: tuple[str, ...]


def run_forecast_simulation(
    grid: AnalysisGrid,
    forecast: WeatherForecast,
    horizon_hours: int,
    infiltration_capacity_mm_per_hour: float = 0.0,
    building_mask: NDArray[np.bool_] | None = None,
    check: Callable[[], None] | None = None,
    progress: Callable[[int], None] | None = None,
) -> ForecastSimulation:
    """Run hourly Open-Meteo precipitation through the educational solver.

    This is an experimental scenario, not a calibrated forecast. It assumes
    spatially uniform rainfall over the selected DEM and no drainage unless
    supplied separately in a future, data-backed extension.
    """
    if not 1 <= horizon_hours <= MAX_FORECAST_HOURS:
        raise ValueError("Forecast simulation horizon must be from 1 to 12 hours.")
    if (
        not math.isfinite(infiltration_capacity_mm_per_hour)
        or infiltration_capacity_mm_per_hour < 0
    ):
        raise ValueError("Infiltration capacity must be finite and non-negative.")
    hourly = _select_forecast_hours(forecast, horizon_hours)
    elevation = _fill_invalid(grid.elevation_m, grid.valid_mask)
    if building_mask is None:
        buildings = np.zeros(grid.elevation_m.shape, dtype=np.bool_)
    else:
        if building_mask.shape != grid.elevation_m.shape:
            raise ValueError("Building mask must match the analysis grid.")
        buildings = np.asarray(building_mask, dtype=np.bool_)
    active_mask = grid.valid_mask & ~buildings
    if not np.any(active_mask):
        raise ValueError("No valid non-building cells remain in the analysis grid.")
    model = FloodModel(
        elevation_m=elevation,
        cell_size_m=grid.cell_size_m,
        rainfall=RainfallEvent(0.0, 0.0),
        config=FloodModelConfig(
            max_timestep_s=30.0,
            infiltration_capacity_mm_per_hour=infiltration_capacity_mm_per_hour,
            mannings_n=0.03,
        ),
        active_mask=active_mask,
    )
    for hour, precipitation_mm in enumerate(hourly, 1):
        if progress:
            progress(hour)
        model.rainfall = RainfallEvent(
            intensity_mm_per_hour=precipitation_mm,
            duration_s=model.time_s + 3600.0 + 1e-6,
        )
        model.advance(3600.0, output_interval_s=1800.0, check=check)
    return ForecastSimulation(
        result=model.result(),
        hourly_precipitation_mm=hourly,
        horizon_hours=horizon_hours,
        infiltration_capacity_mm_per_hour=infiltration_capacity_mm_per_hour,
        excluded_building_cells=int(np.count_nonzero(buildings & grid.valid_mask)),
        model_assumptions=(
            "Forecast precipitation is treated as spatially uniform over the DEM.",
            "Each forecast hour's total is applied as a constant hourly-average rate.",
            "Mapped building footprints are excluded as blocked cells when available; OSM coverage is incomplete.",
            "No drainage capacity or river/coastal boundary inflow is assumed.",
            "Infiltration is a user-selected constant scenario, not a measured soil property.",
            "The 2-D Manning-like solver is educational and not hydraulically validated.",
        ),
    )


def _select_forecast_hours(
    forecast: WeatherForecast,
    horizon_hours: int,
) -> tuple[float, ...]:
    current_time = forecast.current_valid_time
    upcoming = [item for item in forecast.hourly if item.valid_time >= current_time]
    if len(upcoming) < horizon_hours:
        raise ValueError(
            f"Only {len(upcoming)} forecast hours are available; "
            f"{horizon_hours} are required."
        )
    selected = tuple(item.precipitation_mm for item in upcoming[:horizon_hours])
    if any(not math.isfinite(value) or value < 0 for value in selected):
        raise ValueError("Forecast precipitation must be finite and non-negative.")
    return selected


def _fill_invalid(
    values: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    if values.shape != valid_mask.shape or not np.any(valid_mask):
        raise ValueError("The DEM must have at least one valid analysis cell.")
    nearest = distance_transform_edt(
        ~valid_mask,
        return_distances=False,
        return_indices=True,
    )
    filled = values.copy()
    filled[~valid_mask] = values[tuple(nearest[:, ~valid_mask])]
    if np.any(~np.isfinite(filled)):
        raise ValueError("Could not fill excluded DEM cells for solver input.")
    return filled

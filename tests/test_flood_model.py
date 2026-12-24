import numpy as np
import pytest

from urban_flood_twin.environment.synthetic_city import DrainageInlet
from urban_flood_twin.simulation.flood_model import FloodModel, FloodModelConfig
from urban_flood_twin.simulation.rainfall import RainfallEvent


def test_zero_rainfall_preserves_dry_state() -> None:
    model = FloodModel(
        np.zeros((4, 4)),
        cell_size_m=1.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=0.0, duration_s=60.0),
    )

    result = model.run_for(20.0)

    np.testing.assert_array_equal(result.water_depth_m, 0.0)
    np.testing.assert_array_equal(result.rainfall_volume_m3, 0.0)
    assert result.times_s[-1] == 20.0


def test_rainfall_stops_at_event_duration_when_simulation_continues() -> None:
    model = FloodModel(
        np.zeros((3, 3)),
        cell_size_m=2.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=36.0, duration_s=10.0),
        config=FloodModelConfig(
            max_timestep_s=2.0, infiltration_capacity_mm_per_hour=0.0
        ),
    )

    result = model.run_for(20.0)

    expected_volume = 0.036 / 3600.0 * 10.0 * 3 * 3 * 4.0
    assert result.rainfall_volume_m3[-1] == pytest.approx(expected_volume)
    np.testing.assert_allclose(result.water_depth_m[-1], 0.0001)


def test_infiltration_and_drainage_cannot_make_depth_negative() -> None:
    initial_depth = np.zeros((4, 4), dtype=np.float64)
    initial_depth[1, 1] = 0.001
    inlet = DrainageInlet(row=1, column=1, capacity_m3_s=1.0)
    model = FloodModel(
        np.zeros((4, 4)),
        cell_size_m=1.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=0.0, duration_s=0.0),
        config=FloodModelConfig(
            max_timestep_s=5.0,
            infiltration_capacity_mm_per_hour=100.0,
        ),
        initial_water_depth_m=initial_depth,
        drainage_inlets=(inlet,),
    )

    result = model.run_for(5.0)

    assert np.all(result.water_depth_m >= 0)
    assert result.mass_balance_error_m3[-1] == pytest.approx(0.0, abs=1e-12)


def test_run_for_resumes_from_previous_state() -> None:
    model = FloodModel(
        np.zeros((3, 3)),
        cell_size_m=1.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=36.0, duration_s=20.0),
        config=FloodModelConfig(
            max_timestep_s=2.0, infiltration_capacity_mm_per_hour=0.0
        ),
    )

    first = model.run_for(10.0)
    second = model.run_for(10.0)

    assert first.times_s[-1] == 10.0
    assert second.times_s[-1] == 20.0
    assert second.rainfall_volume_m3[-1] > first.rainfall_volume_m3[-1]


def test_output_sampling_keeps_final_state_and_mass_budget() -> None:
    model = FloodModel(
        np.zeros((3, 3)),
        cell_size_m=1.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=36.0, duration_s=10.0),
        config=FloodModelConfig(
            max_timestep_s=1.0, infiltration_capacity_mm_per_hour=0.0
        ),
    )

    result = model.run_for(10.0, output_interval_s=4.0)

    np.testing.assert_allclose(result.times_s, [0.0, 4.0, 8.0, 10.0])
    assert np.max(np.abs(result.mass_balance_error_m3)) < 1e-10
    np.testing.assert_allclose(result.water_depth_m[-1], 0.0001)

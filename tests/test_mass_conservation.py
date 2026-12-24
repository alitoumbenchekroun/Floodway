import numpy as np

from urban_flood_twin.simulation.flood_model import FloodModel, FloodModelConfig
from urban_flood_twin.simulation.rainfall import RainfallEvent


def test_closed_domain_mass_budget_accounts_for_rain_infiltration_and_drainage() -> None:
    elevation = np.zeros((8, 8), dtype=np.float64)
    model = FloodModel(
        elevation,
        cell_size_m=2.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=30.0, duration_s=120.0),
        config=FloodModelConfig(
            max_timestep_s=2.0,
            infiltration_capacity_mm_per_hour=4.0,
        ),
    )

    result = model.run_for(180.0)

    assert np.max(np.abs(result.mass_balance_error_m3)) < 1e-10
    np.testing.assert_allclose(
        result.rainfall_volume_m3[-1],
        30.0 / 1000.0 / 3600.0 * 120.0 * 8.0 * 8.0 * 4.0,
        rtol=1e-12,
    )
    assert result.infiltration_volume_m3[-1] > 0

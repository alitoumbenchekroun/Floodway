import numpy as np

from urban_flood_twin.simulation.numerical_solver import route_surface_water


def test_water_moves_from_higher_water_surface_to_lower_neighbor() -> None:
    elevation = np.array([[1.0, 0.0]])
    depth = np.array([[0.1, 0.0]])

    updated = route_surface_water(
        elevation,
        depth,
        cell_size_m=1.0,
        timestep_s=0.1,
        mannings_n=0.03,
    )

    assert updated[0, 0] < depth[0, 0]
    assert updated[0, 1] > depth[0, 1]
    assert np.sum(updated) == np.sum(depth)
    assert np.all(updated >= 0)


def test_inactive_cells_block_flow_and_keep_zero_water() -> None:
    elevation = np.zeros((1, 3))
    depth = np.array([[0.1, 0.0, 0.0]])
    active = np.array([[True, False, True]])

    updated = route_surface_water(
        elevation, depth, cell_size_m=1.0, timestep_s=0.1, active_mask=active
    )

    np.testing.assert_array_equal(updated, depth)


def test_redistribution_preserves_mass_and_prevents_negative_depth() -> None:
    elevation = np.zeros((5, 5))
    depth = np.zeros((5, 5))
    depth[2, 2] = 0.01

    updated = route_surface_water(
        elevation, depth, cell_size_m=1.0, timestep_s=1000.0
    )

    assert np.sum(updated) == np.sum(depth)
    assert np.all(updated >= 0)

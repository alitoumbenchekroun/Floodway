import numpy as np

from urban_flood_twin import generate_synthetic_city
from urban_flood_twin.simulation import FloodModel, RainfallEvent
from urban_flood_twin.visualization.charts import build_simulation_charts
from urban_flood_twin.visualization.flood_maps import build_flood_map


def test_flood_map_contains_grid_and_infrastructure_layers() -> None:
    city = generate_synthetic_city()

    figure = build_flood_map(city, np.zeros_like(city.elevation_m))

    assert figure.data[0].z.shape == city.elevation_m.shape
    assert figure.data[1].name == "Roads"
    assert len(figure.layout.shapes) == len(city.buildings)


def test_flood_map_layer_toggles_remove_selected_overlays() -> None:
    city = generate_synthetic_city()

    figure = build_flood_map(
        city,
        np.zeros_like(city.elevation_m),
        show_roads=False,
        show_buildings=False,
    )

    assert len(figure.data) == 1
    assert len(figure.layout.shapes) == 0


def test_simulation_chart_plots_saved_time_series() -> None:
    model = FloodModel(
        np.zeros((3, 3)),
        cell_size_m=1.0,
        rainfall=RainfallEvent(intensity_mm_per_hour=10.0, duration_s=5.0),
    )
    result = model.run_for(10.0)

    figure = build_simulation_charts(result)

    assert len(figure.data) == 5
    assert len(figure.data[0].x) == len(result.times_s)

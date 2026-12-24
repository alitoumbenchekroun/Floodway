"""Interactive map figures for synthetic terrain and water depth."""

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from urban_flood_twin.environment.synthetic_city import SyntheticCity


def build_flood_map(
    city: SyntheticCity,
    water_depth_m: NDArray[np.float64],
    layer: str = "Water depth",
    show_roads: bool = True,
    show_buildings: bool = True,
) -> go.Figure:
    """Build a grid heatmap with road and building overlays."""
    if water_depth_m.shape != city.elevation_m.shape:
        raise ValueError("water_depth_m must match the synthetic city grid.")
    if layer not in {"Water depth", "Terrain elevation"}:
        raise ValueError("layer must be 'Water depth' or 'Terrain elevation'.")

    if layer == "Water depth":
        values = water_depth_m * 100.0
        title = "Water depth (cm)"
        color_scale = "Blues"
        z_min = 0.0
        z_max = max(float(np.max(values)), 0.5)
        hover_template = "Column %{x}<br>Row %{y}<br>Depth %{z:.2f} cm<extra></extra>"
    else:
        values = city.elevation_m
        title = "Ground elevation (m)"
        color_scale = "Earth"
        z_min = float(np.min(values))
        z_max = float(np.max(values))
        hover_template = "Column %{x}<br>Row %{y}<br>Elevation %{z:.2f} m<extra></extra>"

    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=np.arange(values.shape[1]),
            y=np.arange(values.shape[0]),
            colorscale=color_scale,
            zmin=z_min,
            zmax=z_max,
            colorbar={"title": title},
            hovertemplate=hover_template,
        )
    )

    if show_roads:
        road_x: list[float | None] = []
        road_y: list[float | None] = []
        for start, end in city.road_network.edges:
            start_node = city.road_network.nodes[start]
            end_node = city.road_network.nodes[end]
            road_x.extend(
                [float(start_node["column"]), float(end_node["column"]), None]
            )
            road_y.extend([float(start_node["row"]), float(end_node["row"]), None])
        figure.add_trace(
            go.Scatter(
                x=road_x,
                y=road_y,
                mode="lines",
                name="Roads",
                line={"color": "#f8fafc", "width": 3},
                hoverinfo="skip",
            )
        )

    if show_buildings:
        for building in city.buildings:
            figure.add_shape(
                type="rect",
                x0=building.column_start - 0.5,
                x1=building.column_stop - 0.5,
                y0=building.row_start - 0.5,
                y1=building.row_stop - 0.5,
                line={"color": "#475569", "width": 1},
                fillcolor="rgba(148,163,184,0.78)",
                layer="above",
            )

    figure.update_layout(
        template="plotly_dark",
        title=layer,
        height=650,
        margin={"l": 35, "r": 30, "t": 55, "b": 35},
        xaxis_title="Grid column",
        yaxis_title="Grid row",
        yaxis={"autorange": "reversed", "scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "y": 1.02, "x": 0.0},
    )
    return figure

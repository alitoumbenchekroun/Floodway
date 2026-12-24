"""Time-series figures for flood simulation results."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from urban_flood_twin.simulation.flood_model import FloodSimulationResult


def build_simulation_charts(result: FloodSimulationResult) -> go.Figure:
    """Plot depth evolution and cumulative water-budget terms."""
    times_minutes = result.times_s / 60.0
    maximum_depth_cm = result.water_depth_m.reshape(
        result.water_depth_m.shape[0], -1
    ).max(axis=1) * 100.0
    mean_depth_cm = result.water_depth_m.reshape(
        result.water_depth_m.shape[0], -1
    ).mean(axis=1) * 100.0

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.16,
        subplot_titles=("Water depth over time", "Cumulative water budget"),
    )
    figure.add_trace(
        go.Scatter(
            x=times_minutes,
            y=maximum_depth_cm,
            name="Maximum depth",
            mode="lines",
            line={"color": "#38bdf8", "width": 2.5},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=times_minutes,
            y=mean_depth_cm,
            name="Mean depth",
            mode="lines",
            line={"color": "#a78bfa", "width": 2},
        ),
        row=1,
        col=1,
    )
    for name, values, color in (
        ("Rainfall", result.rainfall_volume_m3, "#38bdf8"),
        ("Infiltration", result.infiltration_volume_m3, "#34d399"),
        ("Drainage", result.drainage_volume_m3, "#fbbf24"),
    ):
        figure.add_trace(
            go.Scatter(
                x=times_minutes,
                y=values,
                name=name,
                mode="lines",
                line={"color": color, "width": 2},
            ),
            row=2,
            col=1,
        )

    figure.update_yaxes(title_text="Depth (cm)", row=1, col=1)
    figure.update_yaxes(title_text="Volume (m³)", row=2, col=1)
    figure.update_xaxes(title_text="Simulation time (minutes)", row=2, col=1)
    figure.update_layout(
        template="plotly_dark",
        height=520,
        margin={"l": 45, "r": 25, "t": 65, "b": 35},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0.0},
    )
    return figure

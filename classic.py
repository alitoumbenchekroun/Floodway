"""Streamlit interface for the Urban Flood Twin sample simulation."""

from dataclasses import replace
from datetime import timezone
import hashlib
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from urban_flood_twin.analysis.forecast_simulation import ForecastSimulation
from urban_flood_twin.analysis.external_notifications import (
    NotificationDeliveryError,
    send_email_alert,
    send_telegram_alert,
)
from urban_flood_twin.analysis.notifications import create_in_app_alert
from urban_flood_twin.analysis.risk_analysis import (
    RiskLevel,
    RiskThresholds,
    classify_depth,
    summarize_depth,
)
from urban_flood_twin.analysis.terrain_analysis import (
    AnalysisGrid,
    GridOverlay,
    TerrainIndicators,
    calculate_terrain_indicators,
    make_depth_overlay,
    make_lowlying_overlay,
    prepare_analysis_grid,
    rasterize_building_mask,
)
from urban_flood_twin import generate_synthetic_city
from urban_flood_twin.environment.city_data import (
    CityBoundary,
    CityDataError,
    CityLayers,
    fetch_city_layers,
    search_city_boundaries,
)
from urban_flood_twin.environment.geospatial_data import (
    DemRaster,
    GeoJSONLayer,
    load_dem_geotiff,
    load_geojson_layer,
)
from urban_flood_twin.environment.terrain_provider import (
    TerrainDataError,
    fetch_public_copernicus_dem,
)
from urban_flood_twin.environment.weather import (
    WeatherDataError,
    WeatherForecast,
    describe_weather_code,
    fetch_weather_forecast,
)
from urban_flood_twin.environment.location_search import (
    LocationSearchError,
    PlaceSearchResult,
    place_as_geojson_point,
    search_places,
)
from urban_flood_twin.environment.synthetic_city import SyntheticCity
from urban_flood_twin.simulation import FloodModel, FloodModelConfig, RainfallEvent
from urban_flood_twin.simulation.flood_model import FloodSimulationResult
from urban_flood_twin.analysis.forecast_simulation import run_forecast_simulation
from urban_flood_twin.optimization.evacuation import (
    EvacuationRoutes,
    calculate_evacuation_routes,
)
from urban_flood_twin.visualization.charts import build_simulation_charts
from urban_flood_twin.visualization.flood_maps import build_flood_map
from urban_flood_twin.visualization.geospatial_map import build_geospatial_map


@st.cache_data(show_spinner="Simulating flood evolution...")
def run_scenario(
    rainfall_intensity_mm_per_hour: float,
    rainfall_duration_minutes: float,
    simulation_duration_minutes: float,
    infiltration_capacity_mm_per_hour: float,
    drainage_multiplier: float,
    initial_depth_cm: float,
    buildings_as_barriers: bool,
) -> tuple[SyntheticCity, FloodSimulationResult, np.ndarray]:
    """Run and cache a reproducible synthetic-city scenario."""
    city = generate_synthetic_city()
    active_mask = (
        ~city.building_mask
        if buildings_as_barriers
        else np.ones(city.elevation_m.shape, dtype=np.bool_)
    )
    initial_depth_m = np.where(
        active_mask, initial_depth_cm / 100.0, 0.0
    )
    inlets = tuple(
        replace(
            inlet,
            capacity_m3_s=inlet.capacity_m3_s * drainage_multiplier,
        )
        for inlet in city.drainage_inlets
    )
    model = FloodModel(
        elevation_m=city.elevation_m,
        cell_size_m=city.cell_size_m,
        rainfall=RainfallEvent(
            intensity_mm_per_hour=rainfall_intensity_mm_per_hour,
            duration_s=rainfall_duration_minutes * 60.0,
        ),
        config=FloodModelConfig(
            infiltration_capacity_mm_per_hour=infiltration_capacity_mm_per_hour
        ),
        initial_water_depth_m=initial_depth_m,
        active_mask=active_mask,
        drainage_inlets=inlets,
    )
    result = model.run_for(
        simulation_duration_minutes * 60.0,
        output_interval_s=30.0,
    )
    return city, result, active_mask


def _render_simulation_workspace() -> None:
    with st.sidebar:
        st.header("Scenario controls")
        with st.form("scenario_controls"):
            rainfall_intensity = st.slider(
                "Rainfall intensity (mm/hour)", 0.0, 150.0, 30.0, 1.0
            )
            rainfall_duration = st.slider(
                "Rainfall duration (minutes)", 1.0, 120.0, 15.0, 1.0
            )
            simulation_duration = st.slider(
                "Simulation duration (minutes)", 1.0, 180.0, 30.0, 1.0
            )
            infiltration_capacity = st.slider(
                "Infiltration capacity (mm/hour)", 0.0, 30.0, 5.0, 0.5
            )
            drainage_multiplier = st.slider(
                "Drainage capacity multiplier", 0.0, 4.0, 1.0, 0.1
            )
            initial_depth = st.slider(
                "Initial water depth (cm)", 0.0, 20.0, 0.0, 0.5
            )
            buildings_as_barriers = st.checkbox(
                "Treat building footprints as dry barriers", value=True
            )
            run_clicked = st.form_submit_button(
                "Run / update simulation", type="primary"
            )
        visible_layers = st.multiselect(
            "Map overlays",
            options=("Roads", "Building footprints"),
            default=("Roads", "Building footprints"),
        )

    if run_clicked or "urban_flood_result" not in st.session_state:
        city, result, active_mask = run_scenario(
            rainfall_intensity,
            rainfall_duration,
            simulation_duration,
            infiltration_capacity,
            drainage_multiplier,
            initial_depth,
            buildings_as_barriers,
        )
        st.session_state["urban_flood_city"] = city
        st.session_state["urban_flood_result"] = result
        st.session_state["urban_flood_active_mask"] = active_mask

    city = st.session_state["urban_flood_city"]
    result = st.session_state["urban_flood_result"]
    active_mask = st.session_state["urban_flood_active_mask"]
    frame_index = st.slider(
        "Simulation time step",
        min_value=0,
        max_value=len(result.times_s) - 1,
        value=len(result.times_s) - 1,
        format="%d",
        help="Move through the saved simulation states to inspect flood evolution.",
    )
    selected_depth = result.water_depth_m[frame_index]
    selected_time_minutes = result.times_s[frame_index] / 60.0

    map_column, details_column = st.columns([1.7, 1])
    with map_column:
        layer = st.radio(
            "Map layer",
            ("Water depth", "Terrain elevation"),
            horizontal=True,
        )
        st.plotly_chart(
            build_flood_map(
                city,
                selected_depth,
                layer,
                show_roads="Roads" in visible_layers,
                show_buildings="Building footprints" in visible_layers,
            ),
            width="stretch",
        )
    with details_column:
        st.subheader(f"At {selected_time_minutes:.1f} minutes")
        maximum_depth_cm = float(np.max(selected_depth) * 100.0)
        threshold_cm = st.number_input(
            "Depth threshold for area estimate (cm)",
            min_value=0.1,
            max_value=100.0,
            value=5.0,
            step=0.5,
            help="Illustrative display threshold only; not a safety standard.",
        )
        active_cells = int(np.count_nonzero(active_mask))
        flooded_cells = int(np.count_nonzero(selected_depth > threshold_cm / 100.0))
        flooded_area_m2 = flooded_cells * city.cell_size_m**2
        metric_one, metric_two = st.columns(2)
        metric_one.metric("Maximum depth", f"{maximum_depth_cm:.2f} cm")
        metric_two.metric("Cells above threshold", f"{flooded_cells:,}")
        st.metric("Area above threshold", f"{flooded_area_m2:,.0f} m²")
        st.metric(
            "Cumulative rainfall",
            f"{result.rainfall_volume_m3[frame_index]:,.1f} m³",
        )
        st.metric(
            "Mass-balance error",
            f"{result.mass_balance_error_m3[frame_index]:.2e} m³",
        )
        st.caption(
            f"Showing {flooded_cells:,} of {active_cells:,} grid cells above "
            f"{threshold_cm:.1f} cm. Thresholds are illustrative."
        )

    st.subheader("Simulation over time")
    st.plotly_chart(build_simulation_charts(result), width="stretch")
    st.info(
        "Assumptions: closed outer boundaries, uniform rainfall over active "
        "cells, constant infiltration capacity, and simplified Manning-like "
        "surface fluxes. Building roofs, validated drainage behavior, and "
        "real-world safety thresholds are not modeled."
    )


@st.cache_data(show_spinner=False)
def _cached_dem(payload: bytes) -> DemRaster:
    return load_dem_geotiff(payload)


@st.cache_data(show_spinner=False)
def _cached_geojson(
    payload: bytes,
    name: str,
    feature_type: str,
) -> GeoJSONLayer:
    return load_geojson_layer(payload, name, feature_type)


@st.cache_data(show_spinner=False)
def _cached_analysis_grid(
    dem_payload: bytes,
    elevation_unit_override: str | None,
) -> AnalysisGrid:
    return prepare_analysis_grid(
        _cached_dem(dem_payload),
        elevation_unit_override=elevation_unit_override,
    )


def _hash_analysis_grid(grid: AnalysisGrid) -> str:
    digest = hashlib.sha256()
    for array in (grid.elevation_m, grid.valid_mask):
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(
        repr(
            (
                grid.transform,
                grid.crs,
                grid.cell_size_m,
                grid.bounds_wgs84,
                grid.source_crs,
                grid.source_cell_size_m,
            )
        ).encode()
    )
    return digest.hexdigest()


@st.cache_data(show_spinner=False, hash_funcs={AnalysisGrid: _hash_analysis_grid})
def _cached_terrain_indicators(grid: AnalysisGrid) -> TerrainIndicators:
    return calculate_terrain_indicators(grid)


@st.cache_data(
    show_spinner="Running the experimental forecast-driven simulation...",
    hash_funcs={AnalysisGrid: _hash_analysis_grid},
)
def _cached_forecast_simulation(
    grid: AnalysisGrid,
    forecast: WeatherForecast,
    horizon_hours: int,
    infiltration_capacity_mm_per_hour: float,
    building_mask: np.ndarray,
) -> ForecastSimulation:
    return run_forecast_simulation(
        grid,
        forecast,
        horizon_hours,
        infiltration_capacity_mm_per_hour,
        building_mask,
    )


@st.cache_data(show_spinner=False, hash_funcs={AnalysisGrid: _hash_analysis_grid})
def _cached_depth_overlay(
    grid: AnalysisGrid,
    water_depth_m: np.ndarray,
    thresholds: RiskThresholds,
) -> GridOverlay:
    return make_depth_overlay(grid, water_depth_m, thresholds)


@st.cache_data(show_spinner=False, hash_funcs={AnalysisGrid: _hash_analysis_grid})
def _cached_lowlying_overlay(
    grid: AnalysisGrid,
    relative_low_lying_index: np.ndarray,
) -> GridOverlay:
    return make_lowlying_overlay(grid, relative_low_lying_index)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_place_search(query: str) -> tuple[PlaceSearchResult, ...]:
    return search_places(query)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_weather_forecast(
    latitude: float,
    longitude: float,
) -> WeatherForecast:
    return fetch_weather_forecast(latitude, longitude)


def _clear_route_map_selection(state_key: str) -> None:
    st.session_state.pop(state_key, None)


def _render_place_suggestions(
    query: str,
    label: str,
    role: str,
    city_key: str,
    map_selection_key: str,
) -> PlaceSearchResult | None:
    map_place = st.session_state.get(map_selection_key)
    if isinstance(map_place, PlaceSearchResult):
        st.info(
            f"{label} set from map: {map_place.latitude:.5f}, "
            f"{map_place.longitude:.5f}."
        )
        if st.button(
            f"Clear map-picked {role}",
            key=f"clear_map_place_{role}_{city_key}",
        ):
            st.session_state.pop(map_selection_key, None)
            st.rerun()
        return map_place

    normalized_query = query.strip()
    if len(normalized_query) < 3:
        st.caption("Type at least 3 characters to see place suggestions.")
        return None

    try:
        results = _cached_place_search(normalized_query)
    except (ValueError, LocationSearchError) as error:
        st.warning(f"{label} suggestions are unavailable: {error}")
        return None
    if not results:
        st.info(f"No {label.lower()} suggestions matched that text.")
        return None

    query_key = hashlib.sha1(normalized_query.casefold().encode()).hexdigest()[:10]
    result_index = st.selectbox(
        f"{label} suggestions",
        options=range(len(results)),
        format_func=lambda index: results[index].display_label,
        key=f"route_{role}_result_{city_key}_{query_key}",
    )
    return results[result_index]


def _read_optional_upload(
    payload: bytes | None,
    layer_name: str,
    feature_type: str | None = None,
) -> DemRaster | GeoJSONLayer | None:
    if payload is None:
        return None
    try:
        if feature_type is None:
            return _cached_dem(payload)
        return _cached_geojson(payload, layer_name, feature_type)
    except ValueError as error:
        st.sidebar.error(f"{layer_name} was not loaded: {error}")
        return None


def _clear_active_city() -> None:
    for key in (
        "active_city_id",
        "active_city_boundary",
        "active_city_layers",
        "active_city_weather",
        "active_city_dem_bytes",
        "active_city_dem_status",
        "active_city_provider_errors",
        "active_city_simulation",
        "active_city_simulation_key",
        "active_city_scenario_comparison",
        "active_city_scenario_comparison_key",
        "active_city_routes",
        "active_city_route_key",
        "active_city_alert_history",
        "active_city_notification_status",
        "selected_map_location",
        "selected_map_location_label",
        "selected_map_destination",
        "route_start_results",
        "route_destination_results",
        "route_place_search_error",
        "last_handled_map_click",
    ):
        st.session_state.pop(key, None)


def _forecast_scenario_key(
    city_id: str,
    dem_signature: str,
    building_signature: str,
    forecast: WeatherForecast,
    horizon_hours: int,
    infiltration_capacity_mm_per_hour: float,
) -> tuple[object, ...]:
    return (
        city_id,
        dem_signature,
        building_signature,
        forecast.latitude,
        forecast.longitude,
        forecast.retrieved_at.isoformat(),
        tuple(
            (item.valid_time, item.precipitation_mm)
            for item in forecast.hourly
        ),
        horizon_hours,
        infiltration_capacity_mm_per_hour,
    )


def _depth_at_location(
    grid: AnalysisGrid,
    depth_m: np.ndarray,
    location_lat_lon: tuple[float, float],
    valid_mask: np.ndarray,
) -> float | None:
    from pyproj import Transformer

    latitude, longitude = location_lat_lon
    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x_m, y_m = transformer.transform(longitude, latitude)
    column, row = (~grid.transform) * (x_m, y_m)
    row_index, column_index = int(np.floor(row)), int(np.floor(column))
    if (
        row_index < 0
        or column_index < 0
        or row_index >= depth_m.shape[0]
        or column_index >= depth_m.shape[1]
        or not valid_mask[row_index, column_index]
    ):
        return None
    value = float(depth_m[row_index, column_index])
    return value if np.isfinite(value) else None


def _render_city_workspace() -> None:
    with st.sidebar:
        st.header("Select a city")
        st.caption(
            "City searches are submitted to OpenStreetMap Nominatim. "
            "This is a user-triggered search, not autocomplete."
        )
        with st.form("city_boundary_search"):
            city_query = st.text_input(
                "City or administrative area",
                max_chars=120,
                key="city_boundary_query",
            )
            search_clicked = st.form_submit_button("Find city boundaries")

        if search_clicked:
            previous_query = st.session_state.get("last_city_search_query", "")
            if city_query.strip().casefold() != previous_query.casefold():
                _clear_active_city()
                st.session_state.pop("last_selected_city_id", None)
            st.session_state.pop("city_boundary_results", None)
            st.session_state["last_city_search_query"] = city_query.strip()
            try:
                st.session_state["city_boundary_results"] = search_city_boundaries(
                    city_query
                )
            except (ValueError, CityDataError) as error:
                st.error(str(error))

        boundary_results = st.session_state.get("city_boundary_results", ())
        selected_boundary: CityBoundary | None = None
        if boundary_results:
            selected_index = st.selectbox(
                "Choose the matching OSM boundary",
                options=range(len(boundary_results)),
                format_func=lambda index: boundary_results[index].label,
                key="city_boundary_selection",
            )
            selected_boundary = boundary_results[selected_index]
        elif search_clicked:
            st.warning(
                "No polygonal OSM administrative boundary matched. "
                "A place marker is not a substitute for a city boundary."
            )

        if selected_boundary is not None:
            previous_selection = st.session_state.get("last_selected_city_id")
            if previous_selection != selected_boundary.city_id:
                _clear_active_city()
                st.session_state["last_selected_city_id"] = selected_boundary.city_id

        acquire_clicked = st.button(
            "Load this city's data",
            type="primary",
            disabled=selected_boundary is None,
            key="load_selected_city",
            help="Fetches OpenStreetMap features and Open-Meteo forecasts. "
            "Terrain is fetched automatically from public Copernicus tiles.",
        )

        st.header("Terrain and scenario")
        city_key = (
            selected_boundary.city_id
            if selected_boundary is not None
            else "no-city-selected"
        )
        st.caption(
            "Terrain is acquired automatically from public Copernicus DEM tiles. "
            "The available product is a coarse surface model, not bare ground."
        )
        forecast_horizon = st.selectbox(
            "Forecast simulation horizon",
            options=(1, 3, 6, 12),
            index=1,
            format_func=lambda hours: f"Next {hours} hours",
            key=f"city_forecast_horizon_{city_key}",
        )
        infiltration_capacity = st.number_input(
            "Illustrative infiltration capacity (mm/hour)",
            min_value=0.0,
            max_value=30.0,
            value=0.0,
            step=0.5,
            help="No local soil measurement is assumed. Zero is the default "
            "no-infiltration scenario, not a measured soil property.",
            key=f"city_infiltration_{city_key}",
        )
        st.caption(
            "The experimental simulation assumes no drainage, spatially "
            "uniform forecast rain, and closed model boundaries."
        )

        st.header("Route places")
        st.caption(
            "Type to see Open-Meteo place suggestions, or choose an endpoint "
            "below and click within the city boundary on the map."
        )
        start_map_key = f"route_start_map_place_{city_key}"
        destination_map_key = f"route_destination_map_place_{city_key}"
        start_query = st.text_input(
            "Starting place or neighborhood",
            key=f"route_start_query_{city_key}",
            help="Suggestions are approximate named-place coordinates.",
            on_change=_clear_route_map_selection,
            args=(start_map_key,),
        )
        selected_start_place = _render_place_suggestions(
            start_query,
            "Starting place",
            "start",
            city_key,
            start_map_key,
        )
        destination_query = st.text_input(
            "Destination place or neighborhood",
            key=f"route_destination_query_{city_key}",
            help="A selected destination is not automatically a verified shelter.",
            on_change=_clear_route_map_selection,
            args=(destination_map_key,),
        )
        selected_destination_place = _render_place_suggestions(
            destination_query,
            "Destination",
            "destination",
            city_key,
            destination_map_key,
        )
        map_pick_target = st.radio(
            "Next map click selects",
            options=("Starting place", "Destination"),
            horizontal=True,
            disabled=selected_boundary is None,
            key=f"route_map_pick_target_{city_key}",
        )
        st.caption("Choose the endpoint, then click its location on the map.")

        if (
            selected_start_place is None
            or selected_destination_place is None
        ):
            st.info("Search for and select both route places.")
        elif selected_boundary is None:
            st.info("Select and load a city boundary before routing.")
        elif st.session_state.get("active_city_id") != selected_boundary.city_id:
            st.info(
                "Load this city's data to retrieve its roads, weather, and terrain."
            )
        else:
            st.caption(
                "After the scenario runs, use the route button below to compare "
                "the shortest and lower-modeled-exposure directions."
            )

        accessibility_threshold_cm = st.slider(
            "Illustrative road closure depth (cm)",
            min_value=1,
            max_value=50,
            value=15,
            help="An experimental routing threshold, not a universal safety standard.",
            key=f"city_route_threshold_{city_key}",
        )
        travel_mode = st.selectbox(
            "Road travel mode",
            ("walking", "vehicle"),
            key=f"city_travel_mode_{city_key}",
        )

        st.header("Monitoring")
        monitor_location = st.checkbox(
            "Generate in-app alerts for the selected map point",
            value=False,
            key=f"city_monitor_{city_key}",
        )
        monitor_label = st.text_input(
            "Monitored location label",
            value="Selected location",
            max_chars=80,
            key=f"city_monitor_label_{city_key}",
            disabled=not monitor_location,
        )
        st.caption(
            "Alerts are experimental, local to this app session, and do not "
            "represent official emergency messages."
        )
        email_opt_in = st.checkbox(
            "Opt in to email delivery for new alerts",
            value=False,
            key=f"city_email_opt_in_{city_key}",
        )
        email_recipient = ""
        if email_opt_in:
            email_recipient = st.text_input(
                "Email recipient",
                max_chars=254,
                key=f"city_email_recipient_{city_key}",
            )
            st.caption(
                "Configure URBAN_FLOOD_SMTP_HOST, URBAN_FLOOD_SMTP_SENDER, "
                "URBAN_FLOOD_SMTP_PORT, and optionally SMTP username/password "
                "in the process environment."
            )
        telegram_opt_in = st.checkbox(
            "Opt in to Telegram delivery for new alerts",
            value=False,
            key=f"city_telegram_opt_in_{city_key}",
        )
        if telegram_opt_in:
            st.caption(
                "Configure URBAN_FLOOD_TELEGRAM_BOT_TOKEN and "
                "URBAN_FLOOD_TELEGRAM_CHAT_ID in the process environment."
            )
        st.caption(
            "Browser push notifications are not implemented by this Python-only "
            "Streamlit interface. No notification is sent without channel opt-in."
        )

        st.header("Map layers")
        show_osm_roads = st.checkbox(
            "OpenStreetMap roads", value=True, key=f"show_roads_{city_key}"
        )
        show_osm_buildings = st.checkbox(
            "OpenStreetMap buildings", value=True, key=f"show_buildings_{city_key}"
        )
        show_osm_waterways = st.checkbox(
            "OpenStreetMap waterways", value=True, key=f"show_waterways_{city_key}"
        )
        show_dem = st.checkbox("Terrain raster", value=True, key=f"show_dem_{city_key}")
        show_terrain_index = st.checkbox(
            "Relative low-lying terrain",
            value=False,
            key=f"show_terrain_index_{city_key}",
        )
        show_flood = st.checkbox(
            "Experimental flood-depth layer",
            value=True,
            key=f"show_flood_{city_key}",
        )
        show_weather = st.checkbox(
            "Weather forecast point",
            value=True,
            key=f"show_weather_{city_key}",
        )
        st.caption(
            "Flood-depth legend: green low, yellow moderate, orange high, red "
            "critical. Thresholds shown in the side panel are illustrative."
        )
        show_facilities = st.checkbox(
            "Mapped facilities (not verified shelters)",
            value=True,
            key=f"show_facilities_{city_key}",
        )

    if selected_boundary is None:
        st.title("Urban Flood Twin")
        st.info("Search for a city and choose its administrative boundary to begin.")
        st.caption(
            "The synthetic flood simulation remains available as a clearly "
            "labeled demo; no city data is loaded until you select a boundary."
        )
        return

    if acquire_clicked:
        _clear_active_city()
        st.session_state["last_selected_city_id"] = selected_boundary.city_id
        st.session_state["active_city_id"] = selected_boundary.city_id
        st.session_state["active_city_boundary"] = selected_boundary
        provider_errors: dict[str, str] = {}
        with st.spinner("Acquiring city layers and weather forecast..."):
            try:
                st.session_state["active_city_layers"] = fetch_city_layers(
                    selected_boundary
                )
            except CityDataError as error:
                provider_errors["OpenStreetMap"] = str(error)
            try:
                st.session_state["active_city_weather"] = fetch_weather_forecast(
                    (
                        selected_start_place.latitude
                        if selected_start_place is not None
                        else selected_boundary.latitude
                    ),
                    (
                        selected_start_place.longitude
                        if selected_start_place is not None
                        else selected_boundary.longitude
                    ),
                )
            except WeatherDataError as error:
                provider_errors["Open-Meteo"] = str(error)
            try:
                terrain = fetch_public_copernicus_dem(
                    selected_boundary.bounds_wgs84
                )
                st.session_state["active_city_dem_bytes"] = terrain.geotiff_bytes
                st.session_state["active_city_dem_status"] = terrain.source_status
            except (ValueError, TerrainDataError) as error:
                provider_errors["Terrain"] = str(error)
        st.session_state["active_city_provider_errors"] = provider_errors

    active_city = st.session_state.get("active_city_id") == selected_boundary.city_id
    city_layers = (
        st.session_state.get("active_city_layers") if active_city else None
    )
    weather = st.session_state.get("active_city_weather") if active_city else None
    city_errors = (
        st.session_state.get("active_city_provider_errors", {})
        if active_city
        else {}
    )
    if active_city:
        st.title(selected_boundary.label.split(",")[0])
        st.caption(
            f"Selected boundary: OSM relation {selected_boundary.osm_relation_id}. "
            "This is an experimental decision-support prototype, not an official warning system."
        )
        for provider, message in city_errors.items():
            if provider == "Terrain":
                st.info(f"{provider}: {message}")
            else:
                st.warning(f"{provider}: {message}")
    else:
        st.title("Urban Flood Twin")
        st.warning("Load the selected city's data before analyzing it.")

    if active_city and selected_start_place is not None:
        try:
            weather = _cached_weather_forecast(
                selected_start_place.latitude,
                selected_start_place.longitude,
            )
            st.session_state["active_city_weather"] = weather
        except WeatherDataError as error:
            weather = None
            st.warning(
                f"Forecast for the selected starting place is unavailable: {error}"
            )

    dem_payload = (
        st.session_state.get("active_city_dem_bytes") if active_city else None
    )
    dem_status = (
        st.session_state.get("active_city_dem_status") if active_city else None
    )
    dem: DemRaster | None = None
    if dem_payload is not None:
        try:
            dem = _cached_dem(dem_payload)
        except ValueError as error:
            st.sidebar.error(f"Terrain raster was not loaded: {error}")

    elevation_unit_override = "m" if dem is not None else None

    grid: AnalysisGrid | None = None
    terrain_indicators = None
    if dem is not None and dem_payload is not None:
        try:
            grid = _cached_analysis_grid(dem_payload, elevation_unit_override)
            terrain_indicators = _cached_terrain_indicators(grid)
        except (ValueError, RuntimeError) as error:
            st.error(f"Terrain analysis is unavailable: {error}")

    building_mask = None
    simulation_mask = None
    if grid is not None:
        try:
            building_collection = (
                city_layers.buildings
                if isinstance(city_layers, CityLayers)
                else None
            )
            building_mask = rasterize_building_mask(grid, building_collection)
            simulation_mask = grid.valid_mask & ~building_mask
        except ValueError as error:
            st.error(f"Building footprints could not be processed: {error}")

    destination_layer = None
    selected_location = (
        (selected_start_place.latitude, selected_start_place.longitude)
        if active_city and selected_start_place is not None
        else None
    )
    selected_map_destination: tuple[float, float] | None = (
        (
            selected_destination_place.latitude,
            selected_destination_place.longitude,
        )
        if active_city and selected_destination_place is not None
        else None
    )
    if selected_location is not None:
        st.session_state["selected_map_location"] = selected_location
        st.session_state["selected_map_location_label"] = (
            selected_start_place.display_label
        )
    else:
        st.session_state.pop("selected_map_location", None)
    if selected_map_destination is not None:
        st.session_state["selected_map_destination"] = selected_map_destination
    else:
        st.session_state.pop("selected_map_destination", None)

    route_destination_collection: dict[str, object] | None = None
    route_destination_signature = ""
    if selected_map_destination is not None and selected_destination_place is not None:
        destination_latitude, destination_longitude = selected_map_destination
        route_destination_collection = place_as_geojson_point(
            selected_destination_place
        )
        route_destination_signature = (
            f"place:{destination_latitude:.6f},{destination_longitude:.6f}"
        )

    simulation = (
        st.session_state.get("active_city_simulation") if active_city else None
    )
    effective_units = (
        elevation_unit_override
        if elevation_unit_override is not None
        else (dem.band_units if dem is not None else "unspecified")
    )
    dem_signature = (
        hashlib.sha256(
            dem_payload + effective_units.encode("utf-8")
        ).hexdigest()
        if dem_payload is not None
        else ""
    )
    building_signature = (
        hashlib.sha256(
            json.dumps(
                city_layers.buildings,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if isinstance(city_layers, CityLayers)
        else "no-building-layer"
    )
    current_scenario_key = (
        _forecast_scenario_key(
            selected_boundary.city_id,
            dem_signature,
            building_signature,
            weather,
            forecast_horizon,
            infiltration_capacity,
        )
        if isinstance(weather, WeatherForecast) and grid is not None
        else None
    )
    simulation_matches = (
        isinstance(simulation, ForecastSimulation)
        and current_scenario_key is not None
        and st.session_state.get("active_city_simulation_key")
        == current_scenario_key
    )
    if not simulation_matches:
        simulation = None

    run_simulation_clicked = st.button(
        "Run experimental flood scenario",
        type="primary",
        disabled=not (
            active_city
            and grid is not None
            and building_mask is not None
            and isinstance(weather, WeatherForecast)
        ),
        help="Uses forecast precipitation and the available DEM; assumptions "
        "are displayed with the results.",
    )
    if (
        run_simulation_clicked
        and grid is not None
        and building_mask is not None
        and isinstance(weather, WeatherForecast)
    ):
        try:
            simulation = _cached_forecast_simulation(
                grid,
                weather,
                forecast_horizon,
                infiltration_capacity,
                building_mask,
            )
            st.session_state["active_city_simulation"] = simulation
            st.session_state["active_city_simulation_key"] = current_scenario_key
            st.session_state.pop("active_city_routes", None)
            st.session_state.pop("active_city_route_key", None)
            simulation_matches = True
        except (ValueError, RuntimeError) as error:
            st.error(f"Flood scenario could not be calculated: {error}")

    selected_time_index = None
    selected_depth = None
    if simulation_matches and isinstance(simulation, ForecastSimulation):
        result = simulation.result
        selected_time_index = st.slider(
            "Flood scenario timeline",
            min_value=0,
            max_value=len(result.times_s) - 1,
            value=len(result.times_s) - 1,
            format="%d",
            key=f"city_timeline_{selected_boundary.city_id}_{forecast_horizon}",
            help="Each point is a simulated state; it is not an observed flood map.",
        )
        selected_depth = result.water_depth_m[selected_time_index]

    route_key = None
    routes = None
    route_terrain_available = (
        grid is not None
        and grid.cell_size_m <= 35.0
        and dem_status is not None
        and "GLO-30" in dem_status
    )
    if (
        simulation_matches
        and selected_depth is not None
        and grid is not None
        and simulation_mask is not None
        and selected_location is not None
        and route_destination_collection is not None
        and isinstance(city_layers, CityLayers)
        and route_terrain_available
    ):
        route_key = (
            selected_boundary.city_id,
            selected_time_index,
            tuple(selected_location),
            accessibility_threshold_cm,
            travel_mode,
            route_destination_signature,
        )
    calculate_route_clicked = st.sidebar.button(
        "Calculate shortest and lower-exposure routes",
        disabled=route_key is None,
        key=f"city_route_button_{selected_boundary.city_id}",
        help="Routes use the selected weather scenario, mapped OSM roads, and "
        "automatic Copernicus GLO-30 terrain. Results are experimental.",
    )
    if (
        calculate_route_clicked
        and route_key is not None
        and route_destination_collection is not None
    ):
        try:
            routes = calculate_evacuation_routes(
                city_layers.roads,
                grid,
                selected_depth,
                (selected_location[1], selected_location[0]),
                route_destination_collection,
                active_mask=simulation_mask,
                accessibility_threshold_m=accessibility_threshold_cm / 100.0,
                travel_mode=travel_mode,
            )
            st.session_state["active_city_routes"] = routes
            st.session_state["active_city_route_key"] = route_key
        except (ValueError, RuntimeError) as error:
            st.sidebar.error(f"Evacuation route could not be calculated: {error}")
    if route_key is not None and st.session_state.get("active_city_route_key") == route_key:
        routes = st.session_state.get("active_city_routes")

    thresholds_valid = True
    try:
        with st.sidebar:
            st.header("Illustrative risk thresholds")
            moderate_cm = st.number_input(
                "Moderate risk begins (cm)",
                min_value=1.0,
                max_value=200.0,
                value=5.0,
                step=1.0,
                key=f"risk_moderate_{selected_boundary.city_id}",
            )
            high_cm = st.number_input(
                "High risk begins (cm)",
                min_value=1.0,
                max_value=200.0,
                value=15.0,
                step=1.0,
                key=f"risk_high_{selected_boundary.city_id}",
            )
            critical_cm = st.number_input(
                "Critical risk begins (cm)",
                min_value=1.0,
                max_value=300.0,
                value=30.0,
                step=1.0,
                key=f"risk_critical_{selected_boundary.city_id}",
            )
        thresholds = RiskThresholds(
            moderate_m=moderate_cm / 100.0,
            high_m=high_cm / 100.0,
            critical_m=critical_cm / 100.0,
        )
    except ValueError as error:
        thresholds_valid = False
        thresholds = RiskThresholds()
        st.sidebar.error(str(error))

    comparison_key = (
        selected_boundary.city_id,
        dem_signature,
        weather.latitude,
        weather.longitude,
        weather.retrieved_at.isoformat(),
        tuple(
            (item.valid_time, item.precipitation_mm)
            for item in weather.hourly
        ),
        building_signature,
        infiltration_capacity,
    ) if isinstance(weather, WeatherForecast) and grid is not None else None
    compare_scenarios_clicked = st.button(
        "Compare 1h / 3h / 6h / 12h scenarios",
        disabled=not (
            active_city
            and grid is not None
            and building_mask is not None
            and isinstance(weather, WeatherForecast)
        ),
        help="Runs four forecast-driven scenarios with the same DEM and model "
        "assumptions. This can take longer than a single run.",
    )
    if (
        compare_scenarios_clicked
        and grid is not None
        and isinstance(weather, WeatherForecast)
        and building_mask is not None
        and thresholds_valid
    ):
        comparison_rows = []
        try:
            with st.spinner("Comparing the four forecast horizons..."):
                for horizon in (1, 3, 6, 12):
                    scenario = _cached_forecast_simulation(
                        grid,
                        weather,
                        horizon,
                        infiltration_capacity,
                        building_mask,
                    )
                    final_depth = scenario.result.water_depth_m[-1]
                    summary = summarize_depth(
                        final_depth,
                        grid.cell_size_m**2,
                        thresholds,
                        simulation_mask if simulation_mask is not None else grid.valid_mask,
                    )
                    comparison_rows.append(
                        {
                            "Horizon (hours)": horizon,
                            "Forecast rain (mm)": sum(
                                scenario.hourly_precipitation_mm
                            ),
                            "Maximum depth (cm)": summary.maximum_depth_m * 100,
                            "Area above safe class (km²)": (
                                summary.area_above_m2 / 1_000_000
                            ),
                            "Mass error (m³)": (
                                scenario.result.mass_balance_error_m3[-1]
                            ),
                        }
                    )
            st.session_state["active_city_scenario_comparison"] = comparison_rows
            st.session_state["active_city_scenario_comparison_key"] = comparison_key
        except (ValueError, RuntimeError) as error:
            st.error(f"Scenario comparison could not be completed: {error}")
    if (
        comparison_key is not None
        and st.session_state.get("active_city_scenario_comparison_key")
        == comparison_key
    ):
        st.subheader("Forecast horizon comparison")
        st.dataframe(
            pd.DataFrame(
                st.session_state["active_city_scenario_comparison"]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "All rows share the selected terrain and model assumptions; "
            "these are experimental scenarios, not validated probabilities."
        )

    depth_overlay = None
    terrain_overlay = None
    depth_summary = None
    current_risk_level = None
    point_depth_m = None
    if (
        simulation_matches
        and selected_depth is not None
        and grid is not None
        and simulation_mask is not None
        and thresholds_valid
    ):
        depth_overlay = _cached_depth_overlay(grid, selected_depth, thresholds)
        depth_summary = summarize_depth(
            selected_depth,
            grid.cell_size_m**2,
            thresholds,
            simulation_mask,
        )
        if selected_location is not None:
            point_depth_m = _depth_at_location(
                grid,
                selected_depth,
                selected_location,
                simulation_mask,
            )
            if point_depth_m is not None:
                point_class = int(
                    classify_depth(
                        np.asarray([[point_depth_m]]),
                        thresholds,
                    )[0, 0]
                )
                current_risk_level = RiskLevel(point_class)

    if grid is not None and terrain_indicators is not None and show_terrain_index:
        terrain_overlay = _cached_lowlying_overlay(
            grid,
            terrain_indicators.relative_low_lying_index,
        )

    if (
        monitor_location
        and selected_location is not None
        and current_risk_level is not None
        and simulation_matches
    ):
        history = tuple(st.session_state.get("active_city_alert_history", ()))
        location_url = (
            "https://www.openstreetmap.org/"
            f"?mlat={selected_location[0]:.6f}"
            f"&mlon={selected_location[1]:.6f}"
            f"#map=16/{selected_location[0]:.6f}/{selected_location[1]:.6f}"
        )
        alert = create_in_app_alert(
            location_id=(
                f"{selected_boundary.city_id}:"
                f"{selected_location[0]:.5f}:{selected_location[1]:.5f}"
            ),
            location_label=monitor_label,
            level=current_risk_level,
            reason=(
                f"Experimental modeled depth at the selected point is "
                f"{point_depth_m * 100:.1f} cm."
            ),
            expected_window=f"Forecast scenario: next {forecast_horizon} hours",
            history=history,
            map_url=location_url,
        )
        if alert is not None:
            st.session_state["active_city_alert_history"] = [*history, alert]
            delivery_status = []
            if email_opt_in:
                try:
                    send_email_alert(email_recipient, alert, alert.map_url)
                    delivery_status.append("Email delivered")
                except (NotificationDeliveryError, ValueError) as error:
                    delivery_status.append(f"Email not delivered: {error}")
            if telegram_opt_in:
                try:
                    send_telegram_alert(alert, alert.map_url)
                    delivery_status.append("Telegram delivered")
                except NotificationDeliveryError as error:
                    delivery_status.append(f"Telegram not delivered: {error}")
            st.session_state.setdefault("active_city_notification_status", {})[
                alert.alert_id
            ] = delivery_status

    city_boundary = selected_boundary
    city_map_layers = city_layers if isinstance(city_layers, CityLayers) else None
    if city_map_layers is not None:
        visible_city_layers = CityLayers(
            boundary=city_map_layers.boundary,
            roads=(
                city_map_layers.roads
                if show_osm_roads
                else {"type": "FeatureCollection", "features": []}
            ),
            buildings=(
                city_map_layers.buildings
                if show_osm_buildings
                else {"type": "FeatureCollection", "features": []}
            ),
            waterways=(
                city_map_layers.waterways
                if show_osm_waterways
                else {"type": "FeatureCollection", "features": []}
            ),
            facilities=(
                city_map_layers.facilities
                if show_facilities
                else {"type": "FeatureCollection", "features": []}
            ),
            retrieved_at=city_map_layers.retrieved_at,
            source_status=city_map_layers.source_status,
            skipped_features=city_map_layers.skipped_features,
        )
    else:
        visible_city_layers = None
    map_view = build_geospatial_map(
        dem=dem if show_dem else None,
        selected_location=selected_location,
        selected_location_label=(
            selected_start_place.display_label
            if selected_start_place is not None
            else None
        ),
        selected_destination=selected_map_destination,
        selected_destination_label=(
            selected_destination_place.display_label
            if selected_destination_place is not None
            else None
        ),
        city_boundary=city_boundary,
        city_layers=visible_city_layers,
        terrain_overlay=terrain_overlay,
        depth_overlay=depth_overlay if show_flood else None,
        destination_layer=destination_layer,
        routes=routes if isinstance(routes, EvacuationRoutes) else None,
        weather_forecast=(
            weather
            if show_weather and isinstance(weather, WeatherForecast)
            else None
        ),
    )
    map_column, details_column = st.columns([1.8, 1])
    with map_column:
        map_pick_role = (
            "start" if map_pick_target == "Starting place" else "destination"
        )
        map_state = st_folium(
            map_view,
            width=None,
            height=680,
            key=f"urban_city_map_{selected_boundary.city_id}_{map_pick_role}",
            returned_objects=["last_clicked"],
        )
        st.caption(
            "Map layers are independently toggleable. OpenStreetMap features "
            "are community-mapped and are not an authoritative inventory."
        )
        st.caption(
            f"Click the map to set the {map_pick_target.lower()}. The blue marker "
            "is the selected start; the green flag is the selected destination."
        )
        clicked = map_state.get("last_clicked") if map_state else None
        if clicked:
            try:
                clicked_latitude = round(float(clicked["lat"]), 6)
                clicked_longitude = round(float(clicked["lng"]), 6)
            except (KeyError, TypeError, ValueError):
                st.warning("The map click did not contain valid coordinates.")
            else:
                click_signature = (
                    f"{clicked_latitude:.6f},{clicked_longitude:.6f}"
                )
                signature_key = (
                    f"route_map_click_{map_pick_role}_{selected_boundary.city_id}"
                )
                if st.session_state.get(signature_key) != click_signature:
                    st.session_state[signature_key] = click_signature
                    west, south, east, north = selected_boundary.bounds_wgs84
                    if not (
                        np.isfinite(clicked_latitude)
                        and np.isfinite(clicked_longitude)
                        and south <= clicked_latitude <= north
                        and west <= clicked_longitude <= east
                    ):
                        st.warning(
                            "Choose a point inside the loaded city's map bounds."
                        )
                    else:
                        map_selection_key = (
                            start_map_key
                            if map_pick_role == "start"
                            else destination_map_key
                        )
                        st.session_state[map_selection_key] = PlaceSearchResult(
                            name=(
                                "Map-selected point "
                                f"({clicked_latitude:.5f}, "
                                f"{clicked_longitude:.5f})"
                            ),
                            latitude=clicked_latitude,
                            longitude=clicked_longitude,
                            country="",
                            admin_area="",
                        )
                        st.rerun()
    with details_column:
        st.subheader("Data and forecast")
        if active_city and isinstance(city_layers, CityLayers):
            road_count = len(city_layers.roads.get("features", []))
            building_count = len(city_layers.buildings.get("features", []))
            water_count = len(city_layers.waterways.get("features", []))
            st.write(
                f"OpenStreetMap: {road_count:,} roads, {building_count:,} "
                f"buildings, {water_count:,} water features."
            )
            st.caption(
                f"{city_layers.source_status}; retrieved "
                f"{city_layers.retrieved_at.isoformat()}. "
                f"{city_layers.skipped_features} malformed features skipped."
            )
            st.caption(
                "OSM-tagged shelter/facility locations are not verified or "
                "used as evacuation destinations."
            )
        elif active_city:
            st.warning("City boundary loaded, but no road/building layers are available.")

        if isinstance(weather, WeatherForecast) and active_city:
            current = weather.current
            st.metric(
                "Current model temperature",
                f"{current.get('temperature_2m', float('nan')):.1f} °C"
                if "temperature_2m" in current
                else "Unavailable",
            )
            st.write(
                f"Current model precipitation: "
                f"{current.get('precipitation', float('nan')):.1f} mm"
                if "precipitation" in current
                else "Current model precipitation: unavailable"
            )
            st.caption(
                f"{weather.source_status}. Valid at "
                f"{weather.current_valid_time} ({weather.timezone_name}); "
                f"retrieved {weather.retrieved_at.astimezone(timezone.utc).isoformat()}."
            )
            st.caption(weather.source_note)
            st.caption(weather.model_selection)
            if "weather_code" in current:
                st.write(
                    "Current condition: "
                    + describe_weather_code(int(current["weather_code"]))
                )
            st.caption(
                f"Forecast model grid point: {weather.latitude:.4f}, "
                f"{weather.longitude:.4f}"
                + (
                    f"; model elevation {weather.model_elevation_m:.0f} m"
                    if weather.model_elevation_m is not None
                    else ""
                )
            )
            hourly_frame = pd.DataFrame(
                [
                    {
                        "Valid time": item.valid_time,
                        "Precipitation (mm)": item.precipitation_mm,
                        "Rain (mm)": item.rain_mm,
                        "Temperature (°C)": item.temperature_c,
                        "Precipitation chance (%)": (
                            item.precipitation_probability_percent
                        ),
                    }
                    for item in weather.hourly[:12]
                ]
            )
            if not hourly_frame.empty:
                st.plotly_chart(
                    px.bar(
                        hourly_frame,
                        x="Valid time",
                        y="Precipitation (mm)",
                        title="Hourly forecast at selected city point",
                    ),
                    width="stretch",
                )
                st.dataframe(hourly_frame, hide_index=True, width="stretch")
            daily_frame = pd.DataFrame(
                [
                    {
                        "Date": item.valid_date,
                        "Rain (mm)": item.precipitation_sum_mm,
                        "Min (°C)": item.temperature_min_c,
                        "Max (°C)": item.temperature_max_c,
                        "Max wind (km/h)": item.maximum_wind_speed_kmh,
                    }
                    for item in weather.daily
                ]
            )
            if not daily_frame.empty:
                st.caption("Daily forecast")
                st.dataframe(daily_frame, hide_index=True, width="stretch")
        elif active_city:
            st.warning(
                "Weather forecast is unavailable. The application does not "
                "substitute fabricated or synthetic weather."
            )
        if dem is not None:
            st.write(
                f"Terrain: {dem_status}; source CRS {dem.source_crs}, "
                f"band units {dem.band_units}."
            )
            if grid is not None and terrain_indicators is not None:
                valid_slope = terrain_indicators.slope_degrees[
                    terrain_indicators.valid_mask
                ]
                st.metric("Analysis grid", f"{grid.elevation_m.shape[1]} × "
                          f"{grid.elevation_m.shape[0]} cells")
                st.write(
                    f"Projected CRS {grid.crs}; cell size "
                    f"{grid.cell_size_m:.1f} m; source resolution "
                    f"approximately {grid.source_cell_size_m:.1f} m."
                )
                st.write(
                    f"Elevation range "
                    f"{np.nanmin(grid.elevation_m):.1f}–"
                    f"{np.nanmax(grid.elevation_m):.1f} m; mean terrain "
                    f"slope {np.nanmean(valid_slope):.1f}°."
                )
                st.caption(
                    "Terrain indicators are relative screening measures. "
                    "Copernicus GLO-30 is a surface model, not street-level ground elevation."
                )
                st.write(
                    "D8 upstream accumulation (cells): "
                    f"maximum {np.nanmax(terrain_indicators.flow_accumulation_cells):,.0f}. "
                    "This routing follows the steepest downslope neighbor without "
                    "depression filling; it is not a calibrated hydrologic model."
                )
        if not active_city:
            st.info("Load this city to retrieve its data.")

    if simulation_matches and depth_summary is not None and selected_depth is not None:
        st.subheader("Experimental flood scenario")
        risk_columns = st.columns(4)
        risk_columns[0].metric(
            "Maximum modeled depth",
            f"{depth_summary.maximum_depth_m * 100:.1f} cm",
        )
        risk_columns[1].metric(
            "Area above illustrative safe class",
            f"{depth_summary.area_above_m2 / 1_000_000:.3f} km²",
        )
        risk_columns[2].metric(
            "Current time",
            f"{simulation.result.times_s[selected_time_index] / 3600:.1f} h",
        )
        risk_columns[3].metric(
            "Mass-balance error",
            f"{simulation.result.mass_balance_error_m3[selected_time_index]:.2e} m³",
        )
        st.caption(
            "Depth classes and thresholds are illustrative, not universal "
            "safety standards or validated flood probabilities."
        )
        level_labels = ("Safe", "Moderate", "High", "Critical")
        counts = depth_summary.cell_counts_by_level
        st.write(
            "Cells by illustrative class: "
            + ", ".join(
                f"{label} {counts[level]:,}"
                for label, level in zip(level_labels, RiskLevel)
            )
        )
        st.warning(
            "This rainfall-driven 2-D simulation is experimental. It assumes "
            "uniform forecast rain, constant illustrative infiltration, no "
            "drainage, a closed boundary, and no river/coastal inflow. It is "
            "not a validated hydraulic forecast or an emergency instruction."
        )
        with st.expander("Model assumptions and water budget"):
            for assumption in simulation.model_assumptions:
                st.write(f"- {assumption}")
            st.write(
                f"Forecast rainfall applied: "
                f"{sum(simulation.hourly_precipitation_mm):.1f} mm over "
                f"{simulation.horizon_hours} hours."
            )
            st.write(
                f"Rainfall volume: "
                f"{simulation.result.rainfall_volume_m3[selected_time_index]:,.2f} m³; "
                f"infiltration: "
                f"{simulation.result.infiltration_volume_m3[selected_time_index]:,.2f} m³; "
                f"drainage: "
                f"{simulation.result.drainage_volume_m3[selected_time_index]:,.2f} m³."
            )
    elif active_city and dem is None:
        st.info(
            "Automatic terrain is unavailable for this boundary. Try a smaller "
            "urban area; no elevation data has been substituted."
        )

    if selected_location is not None:
        st.subheader("Selected monitoring point")
        st.write(
            f"{st.session_state.get('selected_map_location_label', 'Map selection')}: "
            f"{selected_location[0]:.5f}, {selected_location[1]:.5f}"
        )
        if point_depth_m is not None and current_risk_level is not None:
            st.write(
                f"Experimental modeled depth: {point_depth_m * 100:.1f} cm "
                f"({current_risk_level.name.lower()} illustrative class)."
            )
        elif simulation_matches:
            st.info("The selected point is outside valid DEM coverage.")
        if route_destination_collection is None:
            st.info(
                "Search for a starting place and destination in the sidebar "
                "to enable route calculation."
            )
        elif not route_terrain_available:
            st.info(
                "Routing needs public Copernicus GLO-30 terrain with an analysis "
                "grid of about 30 m or finer. Choose a smaller urban boundary; "
                "coarser GLO-90 or oversized city grids are not used for routing."
            )

    if selected_map_destination is not None:
        st.subheader("Selected destination")
        st.write(
            f"{selected_destination_place.display_label}: "
            f"{selected_map_destination[0]:.5f}, "
            f"{selected_map_destination[1]:.5f} — "
            "user-selected point, not verified as a shelter or safe site."
        )

    if isinstance(routes, EvacuationRoutes):
        st.subheader("Route comparison")
        st.caption(
            "Directions use the selected Open-Meteo forecast and simulated "
            "depths at the chosen timeline. They are not live road-closure data."
        )
        if routes.lowest_exposure is None:
            st.error(
                "No route to a user-provided destination is available below the "
                "configured depth threshold. Do not treat this as proof that an "
                "unmodeled alternative is safe; consult official instructions."
            )
        else:
            route_columns = st.columns(2)
            for column, title, route in (
                (route_columns[0], "Shortest-distance route", routes.shortest_distance),
                (
                    route_columns[1],
                    "Lower modeled exposure (scenario recommendation)",
                    routes.lowest_exposure,
                ),
            ):
                if route is not None:
                    column.metric(title, f"{route.distance_m / 1000:.2f} km")
                    column.write(
                        f"Estimated travel time: "
                        f"{route.estimated_travel_minutes:.0f} min; maximum "
                        f"sampled modeled depth: "
                        f"{route.maximum_sampled_depth_m * 100:.1f} cm; "
                        f"destination: {route.destination_id}."
                    )
                    with column.expander("Directions"):
                        for direction in route.directions:
                            column.write(direction)
                else:
                    column.warning("No connected route under the selected assumptions.")
            st.caption(
                f"Excluded roads: {routes.excluded_roads_impassable} above the "
                f"configured threshold; {routes.excluded_roads_unknown} without "
                "valid DEM/depth samples. " + routes.source_note
            )

    alert_history = st.session_state.get("active_city_alert_history", [])
    if monitor_location:
        st.subheader("In-app alert history")
        if alert_history:
            for alert in reversed(alert_history[-10:]):
                st.warning(
                    f"{alert.level.name}: {alert.location_label}. {alert.reason} "
                    f"Expected window: {alert.expected_window}. "
                    f"Precaution: {alert.precaution} "
                    f"(expires {alert.expires_at.astimezone(timezone.utc).isoformat()})"
                )
                if alert.map_url:
                    st.markdown(
                        f"[Open the monitored map location]({alert.map_url})"
                    )
                delivery = st.session_state.get(
                    "active_city_notification_status", {}
                ).get(alert.alert_id, [])
                if delivery:
                    st.caption("; ".join(delivery))
        elif selected_location is None:
            st.info("Select a map point to start monitoring it.")
        else:
            st.info(
                "No alert at or above the configured threshold has been generated "
                "for the current modeled state."
            )

def _render_geospatial_workspace() -> None:
    with st.sidebar:
        st.header("Search for a place")
        st.caption(
            "Submitting a search sends the place name to the Open-Meteo "
            "Geocoding API. Search results are not weather or flood forecasts."
        )
        with st.form("place_search"):
            place_query = st.text_input(
                "City or neighborhood name",
                max_chars=120,
                key="place_search_query",
            )
            search_clicked = st.form_submit_button("Search places")
        search_failed = False
        if search_clicked:
            st.session_state.pop("place_search_results", None)
            try:
                st.session_state["place_search_results"] = _cached_place_search(
                    place_query
                )
            except (ValueError, LocationSearchError) as error:
                st.error(str(error))
                search_failed = True
        search_results = st.session_state.get("place_search_results", ())
        if search_clicked and not search_results and not search_failed:
            st.info("No places matched that search.")
        if search_results:
            selected_result_index = st.selectbox(
                "Search results",
                options=range(len(search_results)),
                format_func=lambda index: search_results[index].display_label,
                key="place_search_selected_index",
            )
            if st.button("Center map on selected place", key="center_map_on_place"):
                place = search_results[selected_result_index]
                st.session_state["selected_map_location"] = (
                    place.latitude,
                    place.longitude,
                )
                st.session_state["selected_map_location_label"] = (
                    place.display_label
                )

        st.header("User-provided map data")
        st.caption(
            "Files stay in this app session. This workspace does not replace "
            "missing data with the synthetic demo."
        )
        dem_upload = st.file_uploader(
            "Elevation raster (GeoTIFF)",
            type=("tif", "tiff"),
            key="geospatial_dem_upload",
        )
        roads_upload = st.file_uploader(
            "Road centerlines (GeoJSON)",
            type=("geojson", "json"),
            key="geospatial_roads_upload",
        )
        buildings_upload = st.file_uploader(
            "Building footprints (GeoJSON)",
            type=("geojson", "json"),
            key="geospatial_buildings_upload",
        )

    dem = _read_optional_upload(
        dem_upload.getvalue() if dem_upload is not None else None,
        "Elevation raster",
    )
    roads = _read_optional_upload(
        roads_upload.getvalue() if roads_upload is not None else None,
        "Road layer",
        feature_type="roads",
    )
    buildings = _read_optional_upload(
        buildings_upload.getvalue() if buildings_upload is not None else None,
        "Building layer",
        feature_type="buildings",
    )
    dem_layer = dem if isinstance(dem, DemRaster) else None
    roads_layer = roads if isinstance(roads, GeoJSONLayer) else None
    buildings_layer = buildings if isinstance(buildings, GeoJSONLayer) else None

    selected_location = st.session_state.get("selected_map_location")
    map_view = build_geospatial_map(
        dem=dem_layer,
        roads=roads_layer,
        buildings=buildings_layer,
        selected_location=selected_location,
    )
    map_column, details_column = st.columns([2.2, 1])
    with map_column:
        map_state = st_folium(
            map_view,
            width=None,
            height=700,
            key="urban_geospatial_map",
            returned_objects=["last_clicked"],
        )
    with details_column:
        st.subheader("Map data")
        if dem_layer is None and roads_layer is None and buildings_layer is None:
            st.warning(
                "No uploaded elevation or vector layers are loaded. The map "
                "shows only its selected basemap."
            )
        if dem_layer is not None:
            finite_elevation = dem_layer.elevation_values[
                np.isfinite(dem_layer.elevation_values)
            ]
            st.metric(
                "DEM elevation range",
                f"{finite_elevation.min():.2f}–"
                f"{finite_elevation.max():.2f} {dem_layer.band_units}",
            )
            st.caption(f"DEM source CRS: {dem_layer.source_crs}")
        if roads_layer is not None:
            st.metric("Uploaded road features", f"{roads_layer.feature_count:,}")
        if buildings_layer is not None:
            st.metric(
                "Uploaded building features",
                f"{buildings_layer.feature_count:,}",
            )

        if selected_location is not None:
            st.subheader("Selected map location")
            st.caption(
                st.session_state.get(
                    "selected_map_location_label",
                    "Selected by clicking the map",
                )
            )
            st.write(
                f"Latitude {selected_location[0]:.6f}, "
                f"longitude {selected_location[1]:.6f}"
            )
        else:
            st.info("Click the map to select a location to monitor.")
        st.warning(
            "Weather forecasts, live flood predictions, official shelters, "
            "and evacuation routing are not connected yet."
        )

    clicked = map_state.get("last_clicked") if map_state else None
    if clicked:
        new_location = (
            round(float(clicked["lat"]), 6),
            round(float(clicked["lng"]), 6),
        )
        previous_click = st.session_state.get("last_handled_map_click")
        if new_location != previous_click:
            st.session_state["last_handled_map_click"] = new_location
            st.session_state["selected_map_location"] = new_location
            st.session_state["selected_map_location_label"] = "Selected by map click"
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Urban Flood Twin",
        page_icon="🌧️",
        layout="wide",
    )
    st.title("Urban Flood Twin")
    st.caption(
        "City data acquisition, experimental flood screening, and map-based "
        "route planning from public sources; the City dashboard requires no "
        "file uploads. This prototype is not an official emergency system."
    )
    with st.sidebar:
        workspace = st.radio(
            "Workspace",
            (
                "City dashboard",
                "Flood simulation demo",
                "Import local GIS (optional)",
            ),
            index=0,
        )

    if workspace == "City dashboard":
        _render_city_workspace()
    elif workspace == "Flood simulation demo":
        _render_simulation_workspace()
    else:
        _render_geospatial_workspace()


if __name__ == "__main__":
    main()

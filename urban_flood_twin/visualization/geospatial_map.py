"""Folium map construction for uploaded geospatial layers."""

import html

import folium
from folium.raster_layers import ImageOverlay

from urban_flood_twin.analysis.terrain_analysis import GridOverlay
from urban_flood_twin.environment.city_data import CityBoundary, CityLayers
from urban_flood_twin.environment.geospatial_data import DemRaster, GeoJSONLayer
from urban_flood_twin.environment.weather import WeatherForecast
from urban_flood_twin.optimization.evacuation import EvacuationRoutes


def build_geospatial_map(
    dem: DemRaster | None = None,
    roads: GeoJSONLayer | None = None,
    buildings: GeoJSONLayer | None = None,
    selected_location: tuple[float, float] | None = None,
    selected_location_label: str | None = None,
    selected_destination: tuple[float, float] | None = None,
    selected_destination_label: str | None = None,
    city_boundary: CityBoundary | None = None,
    city_layers: CityLayers | None = None,
    terrain_overlay: GridOverlay | None = None,
    depth_overlay: GridOverlay | None = None,
    destination_layer: GeoJSONLayer | None = None,
    routes: EvacuationRoutes | None = None,
    weather_forecast: WeatherForecast | None = None,
) -> folium.Map:
    """Build a layer-controlled OpenStreetMap for selected-city analysis."""
    bounds = [
        layer.bounds_wgs84
        for layer in (dem, roads, buildings)
        if layer is not None
    ]
    if city_boundary is not None:
        bounds.append(city_boundary.bounds_wgs84)
    if terrain_overlay is not None:
        bounds.append(terrain_overlay.bounds_wgs84)
    if depth_overlay is not None:
        bounds.append(depth_overlay.bounds_wgs84)
    if destination_layer is not None:
        bounds.append(destination_layer.bounds_wgs84)
    if selected_destination is not None:
        latitude, longitude = selected_destination
        bounds.append(
            (
                longitude - 0.001,
                latitude - 0.001,
                longitude + 0.001,
                latitude + 0.001,
            )
        )
    if weather_forecast is not None:
        bounds.append(
            (
                weather_forecast.longitude - 0.001,
                weather_forecast.latitude - 0.001,
                weather_forecast.longitude + 0.001,
                weather_forecast.latitude + 0.001,
            )
        )
    if selected_location is not None:
        center = [selected_location[0], selected_location[1]]
        zoom_start = 15
    elif city_boundary is not None:
        center = [city_boundary.latitude, city_boundary.longitude]
        zoom_start = 11
    elif bounds:
        center = [
            (min(bound[1] for bound in bounds) + max(bound[3] for bound in bounds))
            / 2.0,
            (min(bound[0] for bound in bounds) + max(bound[2] for bound in bounds))
            / 2.0,
        ]
        zoom_start = 12
    else:
        center = [0.0, 0.0]
        zoom_start = 2

    map_view = folium.Map(
        location=center,
        zoom_start=zoom_start,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
    ).add_to(map_view)
    if terrain_overlay is not None:
        west, south, east, north = terrain_overlay.bounds_wgs84
        ImageOverlay(
            image=terrain_overlay.image_rgba,
            bounds=[[south, west], [north, east]],
            opacity=0.8,
            name="Relative low-lying terrain index (not water depth)",
            interactive=True,
            cross_origin=False,
            zindex=3,
        ).add_to(map_view)
    if dem is not None:
        west, south, east, north = dem.bounds_wgs84
        ImageOverlay(
            image=dem.overlay_rgba,
            bounds=[[south, west], [north, east]],
            opacity=0.75,
            name=f"DEM elevation ({dem.band_units})",
            interactive=True,
            cross_origin=False,
            zindex=2,
        ).add_to(map_view)
    if depth_overlay is not None:
        west, south, east, north = depth_overlay.bounds_wgs84
        ImageOverlay(
            image=depth_overlay.image_rgba,
            bounds=[[south, west], [north, east]],
            opacity=0.85,
            name="Experimental flood-depth scenario",
            interactive=True,
            cross_origin=False,
            zindex=4,
        ).add_to(map_view)
    if weather_forecast is not None:
        current = weather_forecast.current
        temperature = current.get("temperature_2m")
        precipitation = current.get("precipitation")
        label = (
            "Open-Meteo model point; "
            f"temperature {temperature:.1f} °C, "
            f"precipitation {precipitation:.1f} mm"
            if temperature is not None and precipitation is not None
            else "Open-Meteo forecast point; some current values unavailable"
        )
        weather_layer = folium.FeatureGroup(
            name="Weather forecast point (not a rainfall raster)",
            show=True,
        )
        folium.CircleMarker(
            location=(weather_forecast.latitude, weather_forecast.longitude),
            radius=8,
            color="#0ea5e9",
            fill=True,
            fill_color="#38bdf8",
            fill_opacity=0.9,
            tooltip=label,
            popup=(
                f"{html.escape(label)}; valid at "
                f"{html.escape(weather_forecast.current_valid_time)} "
                f"({html.escape(weather_forecast.timezone_name)}); "
                f"{html.escape(weather_forecast.source_status)}"
            ),
        ).add_to(weather_layer)
        weather_layer.add_to(map_view)
    if city_boundary is not None:
        folium.GeoJson(
            city_boundary.geometry,
            name="Selected OSM city boundary",
            style_function=lambda _feature: {
                "color": "#0f172a",
                "weight": 2,
                "fillOpacity": 0.02,
            },
            tooltip=html.escape(city_boundary.label),
        ).add_to(map_view)
    city_roads = city_layers.roads if city_layers is not None else None
    city_buildings = city_layers.buildings if city_layers is not None else None
    city_waterways = city_layers.waterways if city_layers is not None else None
    city_facilities = city_layers.facilities if city_layers is not None else None
    facility_field_aliases = {
        "name": "Name",
        "amenity": "Amenity",
        "healthcare": "Healthcare",
        "emergency": "Emergency tag",
        "shelter_verified": "Shelter verified",
    }
    facility_tooltip_fields: list[str] = []
    if city_facilities is not None:
        facility_features = city_facilities.get("features")
        if isinstance(facility_features, list) and facility_features:
            first_feature = facility_features[0]
            if isinstance(first_feature, dict):
                properties = first_feature.get("properties")
                if isinstance(properties, dict):
                    facility_tooltip_fields = [
                        field
                        for field in facility_field_aliases
                        if field in properties
                    ]
    if city_roads is not None:
        folium.GeoJson(
            city_roads,
            name="OpenStreetMap roads",
            style_function=lambda _feature: {
                "color": "#dc2626",
                "weight": 2,
                "opacity": 0.8,
            },
            tooltip=(
                folium.GeoJsonTooltip(
                    fields=["name", "highway"],
                    aliases=["Road", "Class"],
                    sticky=True,
                )
                if city_roads.get("features")
                else None
            ),
        ).add_to(map_view)
    if roads is not None:
        folium.GeoJson(
            roads.feature_collection,
            name=roads.name,
            style_function=lambda _feature: {
                "color": "#e11d48",
                "weight": 3,
                "opacity": 0.9,
            },
            tooltip=roads.name,
        ).add_to(map_view)
    if city_buildings is not None:
        folium.GeoJson(
            city_buildings,
            name="OpenStreetMap buildings",
            style_function=lambda _feature: {
                "color": "#475569",
                "weight": 1,
                "fillColor": "#94a3b8",
                "fillOpacity": 0.35,
            },
        ).add_to(map_view)
    if buildings is not None:
        folium.GeoJson(
            buildings.feature_collection,
            name=buildings.name,
            style_function=lambda _feature: {
                "color": "#334155",
                "weight": 1,
                "fillColor": "#94a3b8",
                "fillOpacity": 0.45,
            },
            tooltip=buildings.name,
        ).add_to(map_view)
    if city_waterways is not None:
        folium.GeoJson(
            city_waterways,
            name="OpenStreetMap waterways",
            style_function=lambda _feature: {
                "color": "#0284c7",
                "weight": 2,
                "fillColor": "#38bdf8",
                "fillOpacity": 0.3,
            },
            tooltip="OpenStreetMap water feature",
        ).add_to(map_view)
    if city_facilities is not None:
        folium.GeoJson(
            city_facilities,
            name="OSM facilities (not verified shelters)",
            marker=folium.CircleMarker(
                radius=5,
                color="#7c3aed",
                fill=True,
                fill_opacity=0.9,
            ),
            tooltip=(
                folium.GeoJsonTooltip(
                    fields=facility_tooltip_fields,
                    aliases=[
                        facility_field_aliases[field]
                        for field in facility_tooltip_fields
                    ],
                    sticky=True,
                )
                if facility_tooltip_fields
                else None
            ),
        ).add_to(map_view)
    if destination_layer is not None:
        folium.GeoJson(
            destination_layer.feature_collection,
            name="User-provided destinations (verify source)",
            marker=folium.Marker(
                icon=folium.Icon(color="green", icon="flag", prefix="fa")
            ),
            tooltip=destination_layer.name,
        ).add_to(map_view)
    if selected_destination is not None:
        folium.Marker(
            location=selected_destination,
            icon=folium.Icon(color="green", icon="flag", prefix="fa"),
            tooltip=(
                f"Destination: {html.escape(selected_destination_label)} "
                "(not verified as a shelter)"
                if selected_destination_label
                else "Selected destination (not verified as a shelter)"
            ),
        ).add_to(map_view)
    if routes is not None:
        evacuation_layer = folium.FeatureGroup(
            name="Evacuation route options",
            show=True,
        )
        if routes.shortest_distance is not None:
            folium.PolyLine(
                routes.shortest_distance.coordinates_wgs84,
                color="#2563eb",
                weight=6,
                opacity=0.9,
                tooltip="Shortest-distance route",
            ).add_to(evacuation_layer)
        if routes.lowest_exposure is not None:
            folium.PolyLine(
                routes.lowest_exposure.coordinates_wgs84,
                color="#16a34a",
                weight=5,
                opacity=0.95,
                tooltip="Lowest modeled exposure route",
            ).add_to(evacuation_layer)
        evacuation_layer.add_to(map_view)
    if selected_location is not None:
        folium.CircleMarker(
            location=selected_location,
            radius=7,
            color="#1d4ed8",
            fill=True,
            fill_color="#60a5fa",
            fill_opacity=0.95,
            tooltip=(
                "Start: " + html.escape(selected_location_label)
                if selected_location_label
                else "Selected route start / monitoring location"
            ),
        ).add_to(map_view)

    folium.LayerControl(collapsed=False).add_to(map_view)
    if selected_location is None and bounds:
        west = min(bound[0] for bound in bounds)
        south = min(bound[1] for bound in bounds)
        east = max(bound[2] for bound in bounds)
        north = max(bound[3] for bound in bounds)
        if west == east:
            west -= 0.001
            east += 0.001
        if south == north:
            south -= 0.001
            north += 0.001
        map_view.fit_bounds([[south, west], [north, east]])
    return map_view

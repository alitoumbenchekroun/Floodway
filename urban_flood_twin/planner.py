"""Small-area planning, raster display and comparison of modeled routes."""

import html
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer

from urban_flood_twin.analysis.forecast_simulation import run_forecast_simulation
from urban_flood_twin.analysis.terrain_analysis import (
    AnalysisGrid,
    _reproject_scalar_grid,
    prepare_analysis_grid,
    rasterize_building_mask,
)
from urban_flood_twin.environment.city_data import CityDataError, neighborhood_features
from urban_flood_twin.environment.geospatial_data import load_dem_geotiff
from urban_flood_twin.environment.terrain_provider import fetch_public_copernicus_dem
from urban_flood_twin.environment.weather import (
    describe_weather_code,
    fetch_weather_forecast,
)
from urban_flood_twin.optimization.evacuation import calculate_evacuation_routes
from urban_flood_twin.optimization.road_points import split_at_pins

providers = ThreadPoolExecutor(max_workers=6)
earth = Geod(ellps="WGS84")


@dataclass(eq=False)
class Scenario:
    grid: AnalysisGrid
    active: np.ndarray
    depths: np.ndarray
    roads: dict
    info: dict
    created: float = field(default_factory=time.monotonic)

    def metadata(self):
        return {
            **self.info,
            "resolution": round(self.grid.cell_size_m, 1),
            "bounds": self.grid.bounds_wgs84,
            "minimum": round(float(np.nanmin(self.grid.elevation_m))),
            "maximum": round(float(np.nanmax(self.grid.elevation_m))),
        }


def window(lat, lon, size_km):
    # Square of fixed metric size, regardless of administrative boundary.
    radius = size_km * 500
    w = earth.fwd(lon, lat, 270, radius)[0]
    e = earth.fwd(lon, lat, 90, radius)[0]
    s = earth.fwd(lon, lat, 180, radius)[1]
    n = earth.fwd(lon, lat, 0, radius)[1]
    if w >= e or not -79 < s < n < 83:
        raise ValueError("This location is outside the supported projection area.")
    return w, s, e, n


def load_roads(bounds, mirror, fallback, check, streets_only=False):
    opts = {"streets_only": True} if streets_only else {}
    try:
        return neighborhood_features(bounds, mirror, **opts)
    except CityDataError:
        check()
        if not fallback or mirror:
            raise
        return neighborhood_features(bounds, True, **opts)


def load_weather(lat, lon, check):
    check()
    return fetch_weather_forecast(lat, lon)


def _prepare_streets(terrain, layers, report):
    """Align real map data independently of any weather model."""
    if "stale" in terrain.source_status.lower():
        raise ValueError("Only expired terrain is available. Refresh the area.")
    if "GLO-30" not in terrain.dataset:
        raise ValueError(
            "Only coarse terrain is available. This planner needs GLO-30 coverage."
        )
    report("Matching roads and buildings to terrain…")
    grid = prepare_analysis_grid(
        load_dem_geotiff(terrain.geotiff_bytes), minimum_cell_size_m=30
    )
    if grid.cell_size_m > 35:
        raise ValueError("Terrain is too coarse to compare routes here.")
    from shapely.errors import GEOSException
    from shapely.geometry import shape

    usable = []
    for f in layers["buildings"]["features"]:
        try:
            geom = shape(f["geometry"])
            if (
                not geom.is_empty
                and geom.is_valid
                and geom.geom_type in {"Polygon", "MultiPolygon"}
            ):
                usable.append(f)
        except (GEOSException, ValueError, TypeError, KeyError):
            continue
    buildings = rasterize_building_mask(grid, {"features": usable})
    return grid, buildings, len(usable)


def build_area(
    lat,
    lon,
    size,
    hours,
    infiltration,
    report,
    check,
    mirror=False,
    fallback=False,
    streets_only=False,
    on_roads=None,
    on_geography=None,
):
    bounds = window(lat, lon, size)
    # All downloads run concurrently. Consume the results in display order:
    # road preview, terrain for optional scenarios, then forecast analysis.
    futures = {
        "roads": providers.submit(
            load_roads, bounds, mirror, fallback, check, streets_only
        ),
        "weather": providers.submit(load_weather, lat, lon, check),
        "terrain": providers.submit(
            fetch_public_copernicus_dem,
            bounds,
            **({"require_fine": True} if on_roads is not None else {}),
        ),
    }

    def receive(name):
        check()
        pending = [label for label, task in futures.items() if not task.done()]
        if pending:
            report("Loading " + " and ".join(pending) + "…")
        data = futures[name].result()
        check()
        return data

    try:
        layers = receive("roads")
        if on_roads:
            on_roads(layers["roads"])
        if not on_geography:
            forecast = receive("weather")
        terrain = receive("terrain")
        grid, buildings, building_count = _prepare_streets(terrain, layers, report)
        check()
        if on_geography:
            # Only explicit simulations can consume this map. No live result
            # is published unless the actual weather model also completes.
            on_geography(
                Scenario(
                    grid,
                    grid.valid_mask & ~buildings,
                    np.zeros((1, *grid.valid_mask.shape)),
                    layers["roads"],
                    {"center": [lat, lon], "practice_only": True, "places": []},
                )
            )
            forecast = receive("weather")
    finally:
        for task in futures.values():
            task.cancel()
    if "stale" in forecast.source_status.lower():
        raise ValueError(
            "Only expired data is available. Reconnect and refresh the area."
        )
    check()
    # Open-Meteo timestamps mark the end of each precipitation interval.
    forecast = replace(
        forecast,
        hourly=tuple(
            h for h in forecast.hourly if h.valid_time > forecast.current_valid_time
        ),
    )
    simulation = run_forecast_simulation(
        grid,
        forecast,
        hours,
        infiltration,
        buildings,
        check,
        lambda h: report(f"Simulating rainfall · hour {h} of {hours}"),
    )
    # Retain just hourly frames. Choose by time rather than assuming a save interval.
    result = simulation.result
    check()
    indices = [int(np.argmin(abs(result.times_s - h * 3600))) for h in range(hours + 1)]
    if not np.allclose(result.times_s[indices], np.arange(hours + 1) * 3600):
        raise ValueError("Incomplete simulation. Try a shorter period.")
    retrieved = forecast.retrieved_at.astimezone(timezone.utc)
    if (datetime.now(timezone.utc) - retrieved).total_seconds() > 900:
        raise ValueError("The weather data expired. Refresh the area.")
    return Scenario(
        grid,
        grid.valid_mask & ~buildings,
        result.water_depth_m[indices],
        layers["roads"],
        {
            "demo": False,
            "mirror": mirror,
            "buildings": building_count,
            "streets_only": streets_only,
            "roads": len(layers["roads"]["features"]),
            "road_source": layers.get("provider", "OpenStreetMap"),
            "places": [],
            "center": [lat, lon],
            "size": size,
            "infiltration": infiltration,
            "rain": simulation.hourly_precipitation_mm,
            "temperature": forecast.current.get("temperature_2m"),
            "condition": describe_weather_code(
                int(forecast.current.get("weather_code", -1))
            ),
            "valid": forecast.current_valid_time,
            "timezone": forecast.timezone_name,
            "expires": retrieved.timestamp() + 900,
            "source": f"Open-Meteo retrieved {retrieved:%d %b %Y, %H:%M} UTC. OpenStreetMap features retrieved {layers['retrieved']}. {terrain.source_status}.",
        },
    )


def expired(area):
    return time.time() >= area.info["expires"]


def _depth_at(depths, hour):
    """Depth field at a (possibly fractional) hour, interpolated between frames."""
    index = int(np.floor(hour))
    fraction = float(hour) - index
    if fraction > 1e-9 and 0 <= index < len(depths) - 1:
        return depths[index] * (1 - fraction) + depths[index + 1] * fraction
    return depths[min(max(index, 0), len(depths) - 1)]


from scipy.ndimage import gaussian_filter, grey_closing, label, maximum_filter, zoom

DEPTH_M = (0.0, 0.02, 0.05, 0.15, 0.30, 0.60)
WATER_RGB = (
    (185, 150, 110, 55, 25, 12),
    (225, 210, 190, 150, 92, 55),
    (250, 248, 245, 240, 212, 160),
)
WATER_ALPHA = (0, 95, 140, 185, 215, 235)
WATER_ZOOM = 4
POOL_DEPTH_M = 0.03
POOL_CELLS = 4


def _flood_pools(values, mask):
    """Keep connected pools of meaningful water on the model grid (display only).

    Most modeled water sits in scattered single 30 m cells; isolated shallow
    cells are dropped so the map shows pools, not single-pixel droplets.
    """
    depth = np.where(mask & (values >= POOL_DEPTH_M), values, 0.0)
    labels, _ = label(depth > 0, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= POOL_CELLS
    keep[0] = False
    return np.where(keep[labels], depth, 0.0)


def _water_rgba(pixels):
    """Soften pooled water into one continuous surface on the display grid."""
    valid = np.isfinite(pixels)
    depth = np.where(valid, pixels, 0.0).astype(np.float32)
    # Grow, seal gaps and blur so neighbouring cells merge into one water body.
    depth = maximum_filter(depth, size=3)
    depth = grey_closing(depth, size=5)
    depth = gaussian_filter(depth, sigma=1.8)
    depth = zoom(depth, WATER_ZOOM, order=1)
    rgba = np.zeros((*depth.shape, 4), dtype="uint8")
    for channel, ramp in enumerate(WATER_RGB):
        rgba[:, :, channel] = np.interp(depth, DEPTH_M, ramp)
    rgba[:, :, 3] = np.interp(depth, DEPTH_M, WATER_ALPHA)
    unmodeled = ~np.repeat(np.repeat(valid, WATER_ZOOM, axis=0), WATER_ZOOM, axis=1)
    rgba[unmodeled] = (80, 80, 90, 85)
    return rgba


@lru_cache(maxsize=64)
def overlay(area, layer, hour):
    """Reproject before display. Route decisions always use native cell depths."""
    grid = area.grid
    terrain = layer == "terrain"
    values = grid.elevation_m if terrain else _depth_at(area.depths, hour)
    mask = grid.valid_mask if terrain else area.active
    if not terrain:
        values = _flood_pools(values, mask)
    pixels, bounds = _reproject_scalar_grid(grid, values, mask)
    if terrain:
        lo, hi = np.nanpercentile(pixels, [2, 98])
        relative = np.clip((pixels - lo) / max(hi - lo, 0.01), 0, 1)
        rgb = np.stack(
            [
                np.interp(relative, [0, 0.5, 1], channel)
                for channel in ((52, 199, 150), (151, 219, 104), (126, 153, 60))
            ],
            axis=-1,
        )
        rgba = np.zeros((*pixels.shape, 4), dtype="uint8")
        rgba[:, :, :3] = np.nan_to_num(rgb)
        rgba[:, :, 3] = np.isfinite(pixels) * 155
    else:
        rgba = _water_rgba(pixels)
    buf = BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG", compress_level=2)
    return bounds, buf.getvalue()


def within(area, pos):
    w, s, e, n = area.grid.bounds_wgs84
    return s <= pos[0] <= n and w <= pos[1] <= e


@lru_cache(maxsize=72)
def compare(area, hour, mode, threshold, start, end, road_source=None):
    if not all(within(area, p) for p in (start, end)):
        raise ValueError("Choose both points inside the study area.")
    transformer = Transformer.from_crs(4326, area.grid.crs, always_xy=True)
    depths = _depth_at(area.depths, hour)
    unsampled = []
    elevations = []
    for letter, pos in zip("AB", (start, end)):
        x, y = transformer.transform(*pos[::-1])
        col, row = np.floor(~area.grid.transform * (x, y)).astype(int)
        if not (
            0 <= row < area.active.shape[0]
            and 0 <= col < area.active.shape[1]
            and area.active[row, col]
        ):
            unsampled.append(letter)
            elevations.append(None)
        elif depths[row, col] > threshold / 100:
            raise ValueError(
                f"Point {letter} exceeds the {threshold} cm depth cutoff "
                f"({depths[row, col] * 100:.0f} cm of modeled water here). No route shown."
            )
        else:
            elevations.append(round(float(area.grid.elevation_m[row, col])))
    dest = {
        "features": [
            {
                "properties": {"name": "destination road node"},
                "geometry": {"type": "Point", "coordinates": list(end[::-1])},
            }
        ]
    }
    result = calculate_evacuation_routes(
        split_at_pins(road_source or area, mode, start, end),
        area.grid,
        depths,
        start[::-1],
        dest,
        threshold / 100,
        mode,
        120,
        area.active,
        prefer_dry=area.info.get("demo", False),
    )
    options = []
    seen = set()
    for route, title in [
        (result.lowest_exposure, "Flood-aware"),
        (result.shortest_distance, "Shortest"),
    ]:
        if not route or route.node_ids in seen:
            continue
        if len(route.node_ids) < 2:
            raise ValueError(
                "Both points meet the same road node. Choose points farther apart."
            )
        seen.add(route.node_ids)
        points = route.coordinates_wgs84
        gaps = [
            round(earth.inv(*p[::-1], *q[::-1])[2])
            for p, q in ((start, points[0]), (end, points[-1]))
        ]
        options.append(
            {
                "title": title,
                "coords": points,
                "meters": round(route.distance_m),
                "minutes": max(1, round(route.estimated_travel_minutes)),
                "gaps": gaps,
                "depth": round(route.maximum_sampled_depth_m * 100, 1),
                "wet": bool(route.maximum_sampled_depth_m > 0),
                "directions": [html.unescape(step) for step in route.directions],
            }
        )
    if len(options) == 1:
        options[0]["title"] = "Shared route"
    if not options and "destination could" in result.source_note:
        raise ValueError(
            "No destination road node within 120 m. Move B closer to a road."
        )
    return {
        "unsampled": unsampled,
        "elevations": elevations,
        "options": options,
        "blocked": result.excluded_roads_impassable,
        "unknown": result.excluded_roads_unknown,
    }

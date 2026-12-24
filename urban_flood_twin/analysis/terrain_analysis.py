"""Metric-grid preparation and transparent terrain/flood map overlays."""

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from scipy.ndimage import distance_transform_edt
from pyproj import Transformer
from shapely import transform as transform_geometry
from shapely.geometry import shape

from urban_flood_twin.analysis.risk_analysis import RiskThresholds
from urban_flood_twin.environment.geospatial_data import DemRaster

MAX_ANALYSIS_CELLS = 120_000
MAX_DISPLAY_DIMENSION = 1024


@dataclass(frozen=True)
class AnalysisGrid:
    """Elevation on a bounded, square-cell projected grid in metres."""

    elevation_m: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]
    transform: Affine
    crs: str
    cell_size_m: float
    bounds_wgs84: tuple[float, float, float, float]
    source_crs: str
    source_cell_size_m: float


@dataclass(frozen=True)
class TerrainIndicators:
    """Topographic screening indicators; not flood probabilities."""

    slope_degrees: NDArray[np.float64]
    relative_low_lying_index: NDArray[np.float64]
    flow_accumulation_cells: NDArray[np.float64]
    flow_direction: NDArray[np.int8]
    valid_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class GridOverlay:
    """RGBA map overlay and its WGS84 bounds."""

    image_rgba: NDArray[np.uint8]
    bounds_wgs84: tuple[float, float, float, float]


def prepare_analysis_grid(
    dem: DemRaster,
    minimum_cell_size_m: float = 5.0,
    max_cells: int = MAX_ANALYSIS_CELLS,
    elevation_unit_override: str | None = None,
) -> AnalysisGrid:
    """Reproject a DEM to a local metric grid without increasing its detail.

    The output is coarsened to at least 5 m cells and capped in total size.
    No-data cells remain masked and are never interpreted as zero elevation.
    """
    if dem.source_transform is None or dem.source_bounds is None:
        raise ValueError(
            "This DEM has no source transform for metric analysis. "
            "Reload the GeoTIFF from its original file."
        )
    if (
        not math.isfinite(minimum_cell_size_m)
        or minimum_cell_size_m <= 0
        or max_cells < 16
    ):
        raise ValueError("Analysis cell size and grid limit must be positive.")
    source_values = np.asarray(dem.elevation_values, dtype=np.float64)
    if source_values.ndim != 2 or not np.isfinite(source_values).any():
        raise ValueError("The DEM must contain finite elevation cells.")
    elevation_scale = _elevation_scale_to_metres(
        elevation_unit_override or dem.band_units
    )
    source_values = source_values * elevation_scale

    center_lat = (dem.bounds_wgs84[1] + dem.bounds_wgs84[3]) / 2.0
    center_lon = (dem.bounds_wgs84[0] + dem.bounds_wgs84[2]) / 2.0
    target_crs = _local_utm_crs(center_lat, center_lon)
    source_resolution = _source_resolution_m(
        dem.source_transform,
        dem.source_crs,
        target_crs,
        source_values.shape,
    )
    cell_size_m = max(minimum_cell_size_m, source_resolution)
    left, bottom, right, top = transform_bounds(
        dem.source_crs,
        target_crs,
        *dem.source_bounds,
        densify_pts=21,
    )
    width = max(1, math.ceil((right - left) / cell_size_m))
    height = max(1, math.ceil((top - bottom) / cell_size_m))
    cell_count = width * height
    if cell_count > max_cells:
        cell_size_m *= math.sqrt(cell_count / max_cells)
        width = max(1, math.ceil((right - left) / cell_size_m))
        height = max(1, math.ceil((top - bottom) / cell_size_m))
        while width * height > max_cells:
            cell_size_m *= 1.01
            width = max(1, math.ceil((right - left) / cell_size_m))
            height = max(1, math.ceil((top - bottom) / cell_size_m))
    if min(width, height) < 2:
        raise ValueError("The projected DEM must have at least two rows and columns.")
    target_transform = from_origin(left, top, cell_size_m, cell_size_m)
    projected = np.full((height, width), np.nan, dtype=np.float32)
    reproject(
        source=source_values.astype(np.float32),
        destination=projected,
        src_transform=dem.source_transform,
        src_crs=dem.source_crs,
        src_nodata=np.nan,
        dst_transform=target_transform,
        dst_crs=target_crs,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    valid_mask = np.isfinite(projected)
    if np.count_nonzero(valid_mask) < 16:
        raise ValueError("The projected DEM has fewer than 16 valid cells.")
    valid_fraction = float(np.mean(valid_mask))
    if valid_fraction < 0.25:
        raise ValueError(
            "Less than 25% of the projected DEM grid contains valid elevations."
        )

    west, south, east, north = transform_bounds(
        target_crs,
        "EPSG:4326",
        left,
        top - height * cell_size_m,
        left + width * cell_size_m,
        top,
        densify_pts=21,
    )
    return AnalysisGrid(
        elevation_m=projected.astype(np.float64),
        valid_mask=valid_mask,
        transform=target_transform,
        crs=target_crs,
        cell_size_m=cell_size_m,
        bounds_wgs84=(west, south, east, north),
        source_crs=dem.source_crs,
        source_cell_size_m=source_resolution,
    )


def rasterize_building_mask(
    grid: AnalysisGrid,
    feature_collection: dict[str, object] | None,
) -> NDArray[np.bool_]:
    """Rasterize mapped building footprints as blocked ground cells."""
    mask = np.zeros(grid.elevation_m.shape, dtype=np.bool_)
    if feature_collection is None:
        return mask
    features = feature_collection.get("features")
    if not isinstance(features, list):
        raise ValueError("Building GeoJSON must contain a feature list.")
    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    shapes = []
    for feature in features:
        if not isinstance(feature, dict):
            raise ValueError("Building features must be GeoJSON objects.")
        geometry = feature.get("geometry")
        if not isinstance(geometry, dict):
            raise ValueError("Building feature is missing geometry.")
        try:
            polygon = shape(geometry)
        except (TypeError, ValueError) as error:
            raise ValueError("Building feature geometry is invalid.") from error
        if polygon.is_empty or not polygon.is_valid or polygon.geom_type not in {
            "Polygon",
            "MultiPolygon",
        }:
            raise ValueError("Building features must be valid polygon geometries.")
        projected = transform_geometry(
            polygon,
            transformer.transform,
            interleaved=False,
        )
        shapes.append((projected, 1))
    if not shapes:
        return mask
    burned = rasterize(
        shapes,
        out_shape=grid.elevation_m.shape,
        transform=grid.transform,
        fill=0,
        all_touched=False,
        dtype=np.uint8,
    )
    mask[:] = burned.astype(np.bool_)
    return mask


def calculate_terrain_indicators(grid: AnalysisGrid) -> TerrainIndicators:
    """Calculate slope, relative lows, and unfilled-D8 flow accumulation."""
    filled = _fill_invalid_for_derivatives(grid.elevation_m, grid.valid_mask)
    gradient_y, gradient_x = np.gradient(
        filled,
        grid.cell_size_m,
        grid.cell_size_m,
    )
    slope_degrees = np.degrees(np.arctan(np.hypot(gradient_x, gradient_y)))
    valid_elevations = grid.elevation_m[grid.valid_mask]
    sorted_elevations = np.sort(valid_elevations)
    ranks = np.searchsorted(
        sorted_elevations,
        grid.elevation_m[grid.valid_mask],
        side="right",
    )
    low_index = 1.0 - ranks / max(1, len(sorted_elevations))
    relative_low = np.full(grid.elevation_m.shape, np.nan, dtype=np.float64)
    relative_low[grid.valid_mask] = low_index
    slope_degrees[~grid.valid_mask] = np.nan
    flow_accumulation, flow_direction = _d8_flow_accumulation(
        grid.elevation_m,
        grid.valid_mask,
    )
    return TerrainIndicators(
        slope_degrees=slope_degrees,
        relative_low_lying_index=relative_low,
        flow_accumulation_cells=flow_accumulation,
        flow_direction=flow_direction,
        valid_mask=grid.valid_mask.copy(),
    )


def make_lowlying_overlay(
    grid: AnalysisGrid,
    relative_low_lying_index: NDArray[np.float64],
) -> GridOverlay:
    """Render a relative low-elevation ranking, not a flood-depth estimate."""
    if relative_low_lying_index.shape != grid.elevation_m.shape:
        raise ValueError("Terrain indicator and analysis grids must match.")
    display_values, bounds = _reproject_scalar_grid(
        grid,
        relative_low_lying_index,
        grid.valid_mask,
    )
    rgba = _lowlying_color_image(display_values)
    return GridOverlay(image_rgba=rgba, bounds_wgs84=bounds)


def make_depth_overlay(
    grid: AnalysisGrid,
    depth_m: NDArray[np.float64],
    thresholds: RiskThresholds = RiskThresholds(),
) -> GridOverlay:
    """Reproject simulated depths to a bounded WGS84 color overlay."""
    if depth_m.shape != grid.elevation_m.shape:
        raise ValueError("Depth and analysis grids must have matching shapes.")
    if np.any(np.isfinite(depth_m) & (depth_m < 0)):
        raise ValueError("Water depth cannot be negative.")
    display_depth, bounds = _reproject_scalar_grid(
        grid,
        np.where(grid.valid_mask, depth_m, np.nan),
        grid.valid_mask,
    )
    rgba = _depth_color_image(display_depth, thresholds)
    return GridOverlay(image_rgba=rgba, bounds_wgs84=bounds)


def _reproject_scalar_grid(
    grid: AnalysisGrid,
    values: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], tuple[float, float, float, float]]:
    west_src, south_src, east_src, north_src = array_bounds(
        values.shape[0],
        values.shape[1],
        grid.transform,
    )
    scale = min(
        1.0,
        MAX_DISPLAY_DIMENSION / max(values.shape),
    )
    width = max(1, round(values.shape[1] * scale))
    height = max(1, round(values.shape[0] * scale))
    display_transform, _, _ = calculate_default_transform(
        grid.crs,
        "EPSG:4326",
        values.shape[1],
        values.shape[0],
        west_src,
        south_src,
        east_src,
        north_src,
        dst_width=width,
        dst_height=height,
    )
    display_values = np.full((height, width), np.nan, dtype=np.float32)
    reproject(
        source=np.where(valid_mask, values, np.nan).astype(np.float32),
        destination=display_values,
        src_transform=grid.transform,
        src_crs=grid.crs,
        src_nodata=np.nan,
        dst_transform=display_transform,
        dst_crs="EPSG:4326",
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    west, south, east, north = array_bounds(height, width, display_transform)
    return display_values, (west, south, east, north)


def _d8_flow_accumulation(
    elevation_m: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.int8]]:
    offsets = (
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
    )
    rows, columns = elevation_m.shape
    flat_indices = np.arange(elevation_m.size).reshape(elevation_m.shape)
    receivers = np.full(elevation_m.size, -1, dtype=np.int64)
    directions = np.full(elevation_m.shape, -2, dtype=np.int8)
    directions[valid_mask] = -1
    for row, column in zip(*np.nonzero(valid_mask)):
        best_slope = 0.0
        receiver = -1
        direction = -1
        elevation = elevation_m[row, column]
        for direction_index, (row_step, column_step) in enumerate(offsets):
            neighbor_row = row + row_step
            neighbor_column = column + column_step
            if (
                neighbor_row < 0
                or neighbor_column < 0
                or neighbor_row >= rows
                or neighbor_column >= columns
                or not valid_mask[neighbor_row, neighbor_column]
            ):
                continue
            distance = math.hypot(row_step, column_step)
            slope = (
                elevation - elevation_m[neighbor_row, neighbor_column]
            ) / distance
            if slope > best_slope:
                best_slope = slope
                receiver = int(flat_indices[neighbor_row, neighbor_column])
                direction = direction_index
        if receiver >= 0:
            receivers[int(flat_indices[row, column])] = receiver
            directions[row, column] = direction

    accumulation = np.zeros(elevation_m.size, dtype=np.float64)
    valid_indices = flat_indices[valid_mask]
    accumulation[valid_indices] = 1.0
    order = valid_indices[
        np.argsort(elevation_m.ravel()[valid_indices])[::-1]
    ]
    for index in order:
        receiver = receivers[index]
        if receiver >= 0:
            accumulation[receiver] += accumulation[index]
    return accumulation.reshape(elevation_m.shape), directions


def _lowlying_color_image(values: NDArray[np.float32]) -> NDArray[np.uint8]:
    valid = np.isfinite(values)
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    if not np.any(valid):
        return rgba
    stops = np.asarray([0.0, 0.5, 1.0], dtype=np.float32)
    colors = np.asarray(
        [[34, 160, 90], [250, 204, 21], [220, 38, 38]],
        dtype=np.float32,
    )
    for channel in range(3):
        rgba[..., channel][valid] = np.interp(
            np.clip(values[valid], 0, 1),
            stops,
            colors[:, channel],
        ).astype(np.uint8)
    rgba[..., 3][valid] = 150
    return rgba


def _local_utm_crs(latitude: float, longitude: float) -> str:
    zone = min(60, max(1, int((longitude + 180.0) // 6.0) + 1))
    epsg = (32600 if latitude >= 0 else 32700) + zone
    return f"EPSG:{epsg}"


def _elevation_scale_to_metres(units: str) -> float:
    normalized = units.strip().casefold().replace("_", " ")
    if normalized in {"m", "meter", "meters", "metre", "metres"}:
        return 1.0
    if normalized in {"ft", "foot", "feet", "international foot", "international feet"}:
        return 0.3048
    if normalized in {"us survey foot", "us survey feet", "ftus"}:
        return 1200.0 / 3937.0
    raise ValueError(
        "DEM vertical units are unspecified or unsupported. Choose metres or "
        "feet explicitly before running terrain analysis."
    )


def _source_resolution_m(
    transform: Affine,
    source_crs: str,
    target_crs: str,
    shape: tuple[int, int],
) -> float:
    from pyproj import Transformer

    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    center_x, center_y = transform * (shape[1] / 2.0, shape[0] / 2.0)
    origin = transformer.transform(center_x, center_y)
    horizontal = transformer.transform(
        center_x + transform.a,
        center_y + transform.d,
    )
    vertical = transformer.transform(
        center_x + transform.b,
        center_y + transform.e,
    )
    horizontal_size = math.dist(origin, horizontal)
    vertical_size = math.dist(origin, vertical)
    resolution = math.sqrt(horizontal_size * vertical_size)
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Could not determine the source DEM's ground resolution.")
    return resolution


def _fill_invalid_for_derivatives(
    values: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    if not np.any(valid_mask):
        raise ValueError("Terrain derivatives need valid DEM cells.")
    nearest_indices = distance_transform_edt(
        ~valid_mask,
        return_distances=False,
        return_indices=True,
    )
    filled = values.copy()
    filled[~valid_mask] = values[tuple(nearest_indices[:, ~valid_mask])]
    return filled


def _depth_color_image(
    depth_m: NDArray[np.float32],
    thresholds: RiskThresholds,
) -> NDArray[np.uint8]:
    valid = np.isfinite(depth_m)
    rgba = np.zeros((*depth_m.shape, 4), dtype=np.uint8)
    if not np.any(valid):
        return rgba
    depth = np.maximum(depth_m, 0.0)
    stops_m = np.asarray(
        [
            0.0,
            thresholds.moderate_m,
            thresholds.high_m,
            thresholds.critical_m,
        ],
        dtype=np.float32,
    )
    colors = np.asarray(
        [
            [34, 160, 90],
            [250, 204, 21],
            [249, 115, 22],
            [220, 38, 38],
        ],
        dtype=np.float32,
    )
    for channel in range(3):
        rgba[..., channel][valid] = np.interp(
            depth[valid],
            stops_m,
            colors[:, channel],
        ).astype(np.uint8)
    rgba[..., 3][valid & (depth > 0.001)] = 170
    return rgba

"""Terrain features for FloodNet sensors and for the Bushwick replay grid."""

from __future__ import annotations

import os
from pathlib import Path

STUDY = Path(__file__).resolve().parent
DATA = STUDY / "data"
CACHE = DATA / "cache"
os.environ.setdefault("URBAN_FLOOD_CACHE_DIR", str(CACHE))

import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter  # noqa: E402

NYC_BOUNDS = (-74.207, 40.5314, -73.7295, 40.9043)
SMOOTH_SIGMA_CELLS = 8  # ~240 m neighbourhood at 30 m cells
LOCAL_MIN_CELLS = 17  # ~510 m window


def fetch_city_dem(force: bool = False) -> Path:
    path = DATA / "nyc_dem.tif"
    if path.exists() and not force:
        return path
    from urban_flood_twin.environment.data_cache import DataCache
    from urban_flood_twin.environment.terrain_provider import fetch_public_copernicus_dem

    download = fetch_public_copernicus_dem(
        NYC_BOUNDS, cache=DataCache(CACHE), require_fine=True
    )
    path.write_bytes(download.geotiff_bytes)
    (DATA / "nyc_dem_source.txt").write_text(
        f"{download.source_status}\n{download.dataset}\n{download.retrieved_at.isoformat()}\n"
    )
    return path


def _fill(values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("Terrain raster has no valid cells.")
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = values.copy()
    filled[~valid] = values[tuple(nearest[:, ~valid])]
    return filled


def derive_stack(elevation_m: np.ndarray, cell_x_m: float, cell_y_m: float) -> dict[str, np.ndarray]:
    """elevation, slope and two relative-elevation (low-lying) indicators."""
    elevation = np.asarray(elevation_m, dtype=np.float64)
    filled = _fill(elevation)
    gy, gx = np.gradient(filled, cell_y_m, cell_x_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smooth = gaussian_filter(filled, sigma=SMOOTH_SIGMA_CELLS)
    local_min = minimum_filter(filled, size=LOCAL_MIN_CELLS)
    return {
        "elevation_m": elevation,
        "slope_deg": slope_deg,
        "rel_elev_mean_m": filled - smooth,
        "above_local_min_m": filled - local_min,
    }


def city_dem_stack() -> tuple[dict[str, np.ndarray], object, object]:
    import rasterio

    path = fetch_city_dem()
    with rasterio.open(path) as dataset:
        elevation = dataset.read(1).astype(np.float64)
        elevation[elevation == dataset.nodata] = np.nan
        transform = dataset.transform
        crs = dataset.crs
        is_geographic = dataset.crs is not None and dataset.crs.is_geographic
    if is_geographic:
        # Copernicus tiles are in EPSG:4326 degrees; convert cell size to metres at NYC.
        centre_lat = float(np.nanmean([NYC_BOUNDS[1], NYC_BOUNDS[3]]))
        cell_x_m = abs(transform.a) * 111_320.0 * np.cos(np.radians(centre_lat))
        cell_y_m = abs(transform.e) * 110_570.0
    else:
        cell_x_m, cell_y_m = abs(transform.a), abs(transform.e)
    stack = derive_stack(elevation, cell_x_m, cell_y_m)
    return stack, transform, crs


def sample_stack(stack, transform, crs, lats, lons) -> dict[str, np.ndarray]:
    from pyproj import Transformer

    transformer = Transformer.from_crs(4326, crs, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    cols, rows = ~transform * (np.asarray(xs), np.asarray(ys))
    cols = np.clip(np.floor(cols).astype(int), 0, next(iter(stack.values())).shape[1] - 1)
    rows = np.clip(np.floor(rows).astype(int), 0, next(iter(stack.values())).shape[0] - 1)
    return {name: values[rows, cols].astype(float) for name, values in stack.items()}


def grid_terrain_features(elevation_m: np.ndarray, cell_size_m: float, valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    elevation = np.where(valid_mask, elevation_m, np.nan)
    return derive_stack(elevation, cell_size_m, cell_size_m)

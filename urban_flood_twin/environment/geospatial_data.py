"""Validated readers for user-supplied GeoTIFF and GeoJSON urban data."""

from dataclasses import dataclass
import json
import math

import numpy as np
from numpy.typing import NDArray
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.io import MemoryFile
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DEM_CELLS = 4_000_000
MAX_GEOJSON_FEATURES = 50_000
MAX_DISPLAY_DIMENSION = 1024


@dataclass(frozen=True)
class DemRaster:
    """A validated DEM and a downsampled WGS84 image for interactive maps."""

    elevation_values: NDArray[np.float32]
    overlay_rgba: NDArray[np.uint8]
    bounds_wgs84: tuple[float, float, float, float]
    source_crs: str
    band_units: str
    source_transform: Affine | None = None
    source_bounds: tuple[float, float, float, float] | None = None
    source_nodata: float | None = None


@dataclass(frozen=True)
class GeoJSONLayer:
    """A validated GeoJSON FeatureCollection in WGS84 coordinates."""

    name: str
    feature_collection: dict[str, object]
    feature_count: int
    bounds_wgs84: tuple[float, float, float, float]


def load_dem_geotiff(payload: bytes) -> DemRaster:
    """Read a georeferenced single-band DEM and prepare its map overlay."""
    _validate_upload_size(payload)
    try:
        with MemoryFile(payload) as memory_file:
            with memory_file.open() as dataset:
                if dataset.crs is None:
                    raise ValueError("The GeoTIFF has no coordinate reference system.")
                if dataset.count < 1:
                    raise ValueError("The GeoTIFF contains no data bands.")
                if dataset.width * dataset.height > MAX_DEM_CELLS:
                    raise ValueError(
                        f"DEM exceeds the {MAX_DEM_CELLS:,}-cell import limit."
                    )

                raw_values = dataset.read(1, masked=True).astype(np.float32)
                if raw_values.count() == 0:
                    raise ValueError("The GeoTIFF contains no valid DEM cells.")
                scale = float(dataset.scales[0]) if dataset.scales else 1.0
                offset = float(dataset.offsets[0]) if dataset.offsets else 0.0
                elevation_values = raw_values.filled(np.nan) * scale + offset
                valid_values = elevation_values[np.isfinite(elevation_values)]
                if valid_values.size == 0:
                    raise ValueError("The GeoTIFF contains no finite elevation values.")

                display_scale = min(
                    1.0,
                    MAX_DISPLAY_DIMENSION / max(dataset.height, dataset.width),
                )
                display_height = max(1, round(dataset.height * display_scale))
                display_width = max(1, round(dataset.width * display_scale))
                display_transform, _, _ = calculate_default_transform(
                    dataset.crs,
                    "EPSG:4326",
                    dataset.width,
                    dataset.height,
                    *dataset.bounds,
                    dst_width=display_width,
                    dst_height=display_height,
                )
                display_values = np.full(
                    (display_height, display_width), np.nan, dtype=np.float32
                )
                reproject(
                    source=elevation_values,
                    destination=display_values,
                    src_transform=dataset.transform,
                    src_crs=dataset.crs,
                    src_nodata=np.nan,
                    dst_transform=display_transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                if not np.isfinite(display_values).any():
                    raise ValueError(
                        "The DEM could not be reprojected to WGS84 for display."
                    )
                west, south, east, north = array_bounds(
                    display_height, display_width, display_transform
                )
                if not all(
                    math.isfinite(value) for value in (west, south, east, north)
                ):
                    raise ValueError("The GeoTIFF could not be located on a WGS84 map.")
                if west < -180 or east > 180 or south < -90 or north > 90:
                    raise ValueError(
                        "The GeoTIFF bounds are outside the WGS84 coordinate range."
                    )
                units = (
                    str(dataset.units[0])
                    if dataset.units and dataset.units[0]
                    else "unspecified"
                )
                source_crs = dataset.crs.to_string()
                source_transform = dataset.transform
                source_bounds = tuple(float(value) for value in dataset.bounds)
                source_nodata = dataset.nodata
    except RasterioIOError as error:
        raise ValueError("Could not read the upload as a valid GeoTIFF.") from error

    overlay_rgba = _elevation_color_image(display_values)
    return DemRaster(
        elevation_values=elevation_values,
        overlay_rgba=overlay_rgba,
        bounds_wgs84=(west, south, east, north),
        source_crs=source_crs,
        band_units=units,
        source_transform=source_transform,
        source_bounds=source_bounds,
        source_nodata=source_nodata,
    )


def load_geojson_layer(payload: bytes, name: str, feature_type: str) -> GeoJSONLayer:
    """Load a WGS84 GeoJSON layer, validating geometry types and coordinates."""
    _validate_upload_size(payload)
    expected_types = {
        "roads": {"LineString", "MultiLineString"},
        "buildings": {"Polygon", "MultiPolygon"},
        "safe_destinations": {"Point"},
    }
    if feature_type not in expected_types:
        raise ValueError(
            "feature_type must be 'roads', 'buildings', or 'safe_destinations'."
        )

    try:
        parsed = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("The upload is not valid UTF-8 GeoJSON.") from error
    if not isinstance(parsed, dict) or parsed.get("type") != "FeatureCollection":
        raise ValueError("Upload a GeoJSON FeatureCollection.")
    if "crs" in parsed:
        raise ValueError(
            "Legacy GeoJSON CRS declarations are unsupported; use WGS84 coordinates."
        )
    features = parsed.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("The GeoJSON FeatureCollection contains no features.")
    if len(features) > MAX_GEOJSON_FEATURES:
        raise ValueError(
            f"GeoJSON imports are limited to {MAX_GEOJSON_FEATURES:,} features."
        )
    if any(
        not isinstance(feature, dict)
        or feature.get("type") != "Feature"
        or not isinstance(feature.get("geometry"), dict)
        for feature in features
    ):
        raise ValueError("Each GeoJSON feature must have a geometry object.")
    try:
        import geopandas as gpd

        geodataframe = gpd.GeoDataFrame.from_features(
            features,
            crs="EPSG:4326",
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Could not parse GeoJSON feature geometries.") from error
    if geodataframe.empty or geodataframe.geometry.isna().any():
        raise ValueError("Every GeoJSON feature must have a geometry.")
    if geodataframe.geometry.is_empty.any():
        raise ValueError("GeoJSON features cannot have empty geometries.")
    if not geodataframe.geometry.is_valid.all():
        raise ValueError("GeoJSON contains invalid geometries.")

    geometry_types = set(geodataframe.geometry.geom_type)
    if not geometry_types.issubset(expected_types[feature_type]):
        valid = ", ".join(sorted(expected_types[feature_type]))
        raise ValueError(
            f"The {feature_type} layer only accepts these geometry types: {valid}."
        )

    west, south, east, north = map(float, geodataframe.total_bounds)
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise ValueError("GeoJSON coordinates must be finite.")
    if west < -180 or east > 180 or south < -90 or north > 90:
        raise ValueError("GeoJSON coordinates must be longitude/latitude in EPSG:4326.")

    feature_collection = json.loads(geodataframe.to_json(drop_id=True))
    feature_collection.pop("crs", None)
    return GeoJSONLayer(
        name=name,
        feature_collection=feature_collection,
        feature_count=len(geodataframe),
        bounds_wgs84=(west, south, east, north),
    )


def _validate_upload_size(payload: bytes) -> None:
    if not payload:
        raise ValueError("The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Uploads must be no larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )


def _elevation_color_image(
    elevation_values: NDArray[np.float32],
) -> NDArray[np.uint8]:
    valid = np.isfinite(elevation_values)
    low = float(np.min(elevation_values[valid]))
    high = float(np.max(elevation_values[valid]))
    if high > low:
        normalized = np.zeros(elevation_values.shape, dtype=np.float32)
        normalized[valid] = np.clip(
            (elevation_values[valid] - low) / (high - low), 0.0, 1.0
        )
    else:
        normalized = np.zeros(elevation_values.shape, dtype=np.float32)

    color_stops = np.asarray(
        [
            [32, 90, 112],
            [84, 139, 91],
            [190, 166, 103],
            [246, 239, 216],
        ],
        dtype=np.float32,
    )
    position = normalized * (len(color_stops) - 1)
    lower = np.floor(position).astype(np.intp)
    upper = np.minimum(lower + 1, len(color_stops) - 1)
    blend = (position - lower)[..., np.newaxis]
    rgb = color_stops[lower] * (1.0 - blend) + color_stops[upper] * blend
    alpha = np.where(valid, 190, 0).astype(np.uint8)
    return np.dstack((rgb.astype(np.uint8), alpha))

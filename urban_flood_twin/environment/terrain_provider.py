"""Public Copernicus and optional OpenTopography terrain acquisition."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from contextlib import ExitStack
import math
import os

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.io import MemoryFile
from rasterio.merge import merge

from urban_flood_twin.environment.data_cache import CacheEntry, DataCache

OPENTOPOGRAPHY_URL = "https://portal.opentopography.org/API/globaldem"
COPERNICUS_PUBLIC_BUCKETS = {
    10: ("copernicus-dem-30m", "GLO-30"),
    30: ("copernicus-dem-90m", "GLO-90"),
}
MAX_DEM_DOWNLOAD_BYTES = 25 * 1024 * 1024
MAX_DEM_AREA_KM2 = 2_000.0
MAX_ESTIMATED_DEM_CELLS = 3_000_000
MAX_COPERNICUS_TILES = 16


class TerrainDataError(RuntimeError):
    """Raised when a suitable terrain raster cannot be acquired."""


@dataclass(frozen=True)
class TerrainDownload:
    geotiff_bytes: bytes
    retrieved_at: datetime
    source_status: str
    dataset: str = "Copernicus GLO-30 DSM"


def fetch_global_dem(
    bounds_wgs84: tuple[float, float, float, float],
    api_key: str | None = None,
    cache: DataCache | None = None,
) -> TerrainDownload:
    """Download a 30 m Copernicus global DEM for a bounded city extent.

    OpenTopography requires a user-provided API key. The downloaded GLO-30
    product is a digital surface model, not a bare-earth urban terrain model.
    """
    west, south, east, north = bounds_wgs84
    _validate_bounds(bounds_wgs84)
    estimated_area_km2 = _bbox_area_km2(west, south, east, north)
    if estimated_area_km2 > MAX_DEM_AREA_KM2:
        raise TerrainDataError(
            f"DEM extent is approximately {estimated_area_km2:,.0f} km²; "
            f"the automatic download limit is {MAX_DEM_AREA_KM2:,.0f} km². "
            "Use a smaller study boundary or upload a local DEM."
        )
    estimated_cells = estimated_area_km2 * 1_000_000.0 / (30.0 * 30.0)
    if estimated_cells > MAX_ESTIMATED_DEM_CELLS:
        raise TerrainDataError(
            "The requested DEM would exceed the configured raster cell limit."
        )

    rounded_bounds = tuple(round(value, 5) for value in bounds_wgs84)
    cache_store = cache or DataCache()
    key = "opentopography-cop30-v1:" + ":".join(map(str, rounded_bounds))
    cached = cache_store.read_bytes(key)
    if cached is not None and _is_fresh(cached, timedelta(days=365)):
        if not isinstance(cached.value, bytes):
            raise TerrainDataError("The cached terrain payload is malformed.")
        return TerrainDownload(
            geotiff_bytes=cached.value,
            retrieved_at=cached.stored_at,
            source_status="Cached OpenTopography Copernicus GLO-30 DSM",
        )

    credential = api_key or os.environ.get("OPENTOPOGRAPHY_API_KEY")
    if not credential:
        if cached is not None and isinstance(cached.value, bytes):
            return TerrainDownload(
                geotiff_bytes=cached.value,
                retrieved_at=cached.stored_at,
                source_status=(
                    "Stale cached OpenTopography Copernicus GLO-30 DSM; "
                    "no API key is configured for refresh"
                ),
            )
        raise TerrainDataError(
            "Automatic terrain download needs an OpenTopography API key. "
            "Set OPENTOPOGRAPHY_API_KEY or upload a suitable local DEM. "
            "No terrain values were fabricated."
        )

    try:
        response = requests.get(
            OPENTOPOGRAPHY_URL,
            params={
                "demtype": "COP30",
                "south": south,
                "north": north,
                "west": west,
                "east": east,
                "outputFormat": "GTiff",
                "API_Key": credential,
            },
            headers={"User-Agent": "UrbanFloodTwin/0.2"},
            timeout=(5.0, 90.0),
        )
        response.raise_for_status()
        payload = response.content
    except requests.RequestException as error:
        if cached is not None and isinstance(cached.value, bytes):
            return TerrainDownload(
                geotiff_bytes=cached.value,
                retrieved_at=cached.stored_at,
                source_status=(
                    "Stale cached OpenTopography terrain; live refresh failed"
                ),
            )
        raise TerrainDataError(
            "OpenTopography terrain retrieval failed. Upload a local DEM or "
            "retry later; no substitute terrain was used."
        ) from error

    if not payload:
        raise TerrainDataError("OpenTopography returned an empty terrain file.")
    if len(payload) > MAX_DEM_DOWNLOAD_BYTES:
        raise TerrainDataError(
            "The DEM download exceeds the 25 MB safety limit. Select a smaller area."
        )
    if not payload.startswith((b"II*\x00", b"MM\x00*")):
        error_text = payload[:500].decode("utf-8", errors="replace")
        raise TerrainDataError(f"OpenTopography did not return a GeoTIFF: {error_text}")
    cache_store.write_bytes(key, payload)
    return TerrainDownload(
        geotiff_bytes=payload,
        retrieved_at=datetime.now(timezone.utc),
        source_status="Live OpenTopography Copernicus GLO-30 response",
    )


def fetch_public_copernicus_dem(
    bounds_wgs84: tuple[float, float, float, float],
    cache: DataCache | None = None,
    *,
    require_fine: bool = False,
) -> TerrainDownload:
    """Fetch a cropped Copernicus DSM from the anonymous AWS Open Data bucket.

    Only the requested geographic window is read from the public Cloud
    Optimized GeoTIFFs. GLO-90 is tried if a GLO-30 tile is not publicly
    available. Both products are surface models, not bare-earth DTMs.
    """
    _validate_bounds(bounds_wgs84)
    west, south, east, north = bounds_wgs84
    estimated_area_km2 = _bbox_area_km2(west, south, east, north)
    if estimated_area_km2 > MAX_DEM_AREA_KM2:
        raise TerrainDataError(
            f"Terrain extent is approximately {estimated_area_km2:,.0f} km²; "
            f"the automatic download limit is {MAX_DEM_AREA_KM2:,.0f} km². "
            "Choose a smaller urban boundary."
        )

    rounded_bounds = tuple(round(value, 5) for value in bounds_wgs84)
    cache_store = cache or DataCache()
    allowed = {
        k: v
        for k, v in COPERNICUS_PUBLIC_BUCKETS.items()
        if not require_fine or v[1] == "GLO-30"
    }
    cached_by_resolution = {
        arcseconds: cache_store.read_bytes(
            _public_dem_cache_key(arcseconds, rounded_bounds)
        )
        for arcseconds in allowed
    }
    for arcseconds, cached in cached_by_resolution.items():
        if cached is not None and _is_fresh(cached, timedelta(days=365)):
            if not isinstance(cached.value, bytes):
                raise TerrainDataError("The cached Copernicus terrain is malformed.")
            return TerrainDownload(
                geotiff_bytes=cached.value,
                retrieved_at=cached.stored_at,
                source_status=(
                    f"Cached public Copernicus "
                    f"{COPERNICUS_PUBLIC_BUCKETS[arcseconds][1]} DSM"
                ),
                dataset=f"Copernicus {COPERNICUS_PUBLIC_BUCKETS[arcseconds][1]} DSM",
            )

    errors: list[str] = []
    for arcseconds, (bucket, product_name) in allowed.items():
        try:
            payload = _download_public_copernicus_window(
                bounds_wgs84,
                arcseconds,
                bucket,
            )
        except (RasterioIOError, TerrainDataError, ValueError) as error:
            errors.append(f"{product_name}: {error}")
            continue
        if len(payload) > MAX_DEM_DOWNLOAD_BYTES:
            errors.append(f"{product_name}: cropped terrain exceeds 25 MB")
            continue
        cache_store.write_bytes(
            _public_dem_cache_key(arcseconds, rounded_bounds),
            payload,
        )
        return TerrainDownload(
            geotiff_bytes=payload,
            retrieved_at=datetime.now(timezone.utc),
            source_status=f"Public AWS Open Data Copernicus {product_name} DSM",
            dataset=f"Copernicus {product_name} DSM",
        )

    for arcseconds, cached in cached_by_resolution.items():
        if cached is not None and isinstance(cached.value, bytes):
            return TerrainDownload(
                geotiff_bytes=cached.value,
                retrieved_at=cached.stored_at,
                source_status=(
                    f"Stale cached public Copernicus "
                    f"{COPERNICUS_PUBLIC_BUCKETS[arcseconds][1]} DSM; "
                    "live refresh failed"
                ),
                dataset=f"Copernicus {COPERNICUS_PUBLIC_BUCKETS[arcseconds][1]} DSM",
            )
    raise TerrainDataError(
        "Public Copernicus terrain could not be retrieved. "
        + "; ".join(errors)
        + ". No substitute elevations were used."
    )


def _download_public_copernicus_window(
    bounds_wgs84: tuple[float, float, float, float],
    arcseconds: int,
    bucket: str,
) -> bytes:
    tile_names = _copernicus_tile_names(bounds_wgs84)
    if len(tile_names) > MAX_COPERNICUS_TILES:
        raise TerrainDataError(
            f"The selected boundary intersects {len(tile_names)} terrain tiles; "
            f"the limit is {MAX_COPERNICUS_TILES}. Choose a smaller boundary."
        )
    sources = []
    with rasterio.Env(
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_MAX_RETRY="1",
        GDAL_HTTP_TIMEOUT="20",
    ):
        with ExitStack() as stack:
            for tile_name in tile_names:
                object_name = f"Copernicus_DSM_COG_{arcseconds}_{tile_name}_DEM"
                url = (
                    f"/vsicurl/https://{bucket}.s3.amazonaws.com/"
                    f"{object_name}/{object_name}.tif"
                )
                try:
                    if os.getenv("REQUESTS_CA_BUNDLE"):
                        # GDAL wheels may ignore the configured certificate bundle.
                        from .tile_reader import tile_opener

                        opener = tile_opener(url.removeprefix("/vsicurl/"))
                        source = stack.enter_context(
                            rasterio.open(object_name + ".tif", opener=opener)
                        )
                    else:
                        source = stack.enter_context(rasterio.open(url))
                except (RasterioIOError, OSError, requests.RequestException) as error:
                    raise TerrainDataError(
                        f"public tile {tile_name} is unavailable"
                    ) from error
                if source.crs is None:
                    raise TerrainDataError(
                        f"public tile {tile_name} has no coordinate reference system"
                    )
                sources.append(source)

            mosaic, transform = merge(
                sources,
                bounds=bounds_wgs84,
                res=sources[0].res,
                nodata=np.nan,
                dtype="float32",
                resampling=Resampling.average,
            )
            if (
                mosaic.ndim != 3
                or mosaic.shape[0] != 1
                or mosaic.shape[1] * mosaic.shape[2] > MAX_ESTIMATED_DEM_CELLS
            ):
                raise TerrainDataError(
                    "The cropped terrain exceeds the configured raster cell limit."
                )
            valid = np.isfinite(mosaic[0])
            if not np.any(valid) or float(np.mean(valid)) < 0.25:
                raise TerrainDataError(
                    "The public terrain tiles provide insufficient valid coverage."
                )

            with MemoryFile() as memory_file:
                with memory_file.open(
                    driver="GTiff",
                    height=mosaic.shape[1],
                    width=mosaic.shape[2],
                    count=1,
                    dtype="float32",
                    crs=sources[0].crs,
                    transform=transform,
                    nodata=np.nan,
                    compress="DEFLATE",
                    predictor=3,
                ) as output:
                    output.write(mosaic)
                    output.set_band_unit(1, "m")
                    output.update_tags(
                        terrain_source=f"Copernicus {COPERNICUS_PUBLIC_BUCKETS[arcseconds][1]} DSM",
                        vertical_units="m",
                    )
                return memory_file.read()


def _copernicus_tile_names(
    bounds_wgs84: tuple[float, float, float, float],
) -> tuple[str, ...]:
    west, south, east, north = bounds_wgs84
    first_latitude = math.floor(south)
    last_latitude = math.ceil(north) - 1
    first_longitude = math.floor(west)
    last_longitude = math.ceil(east) - 1
    names = []
    for latitude_degree in range(first_latitude, last_latitude + 1):
        latitude_code = (
            f"N{latitude_degree:02d}"
            if latitude_degree >= 0
            else f"S{abs(latitude_degree):02d}"
        )
        for longitude_degree in range(first_longitude, last_longitude + 1):
            longitude_code = (
                f"E{longitude_degree:03d}"
                if longitude_degree >= 0
                else f"W{abs(longitude_degree):03d}"
            )
            names.append(f"{latitude_code}_00_{longitude_code}_00")
    return tuple(names)


def _public_dem_cache_key(
    arcseconds: int,
    bounds: tuple[float, float, float, float],
) -> str:
    return f"copernicus-public-{arcseconds}-v1:" + ":".join(map(str, bounds))


def _validate_bounds(bounds: tuple[float, float, float, float]) -> None:
    if len(bounds) != 4 or any(not math.isfinite(value) for value in bounds):
        raise ValueError("DEM bounds must contain finite WGS84 coordinates.")
    west, south, east, north = bounds
    if (
        not -180 <= west <= 180
        or not -180 <= east <= 180
        or not -90 <= south < north <= 90
        or not west < east
    ):
        raise ValueError("DEM bounds must be an ordered WGS84 bounding box.")


def _bbox_area_km2(
    west: float,
    south: float,
    east: float,
    north: float,
) -> float:
    center_latitude = math.radians((south + north) / 2.0)
    width_km = 111.32 * math.cos(center_latitude) * (east - west)
    height_km = 110.57 * (north - south)
    return abs(width_km * height_km)


def _is_fresh(entry: CacheEntry, ttl: timedelta) -> bool:
    return datetime.now(timezone.utc) - entry.stored_at <= ttl

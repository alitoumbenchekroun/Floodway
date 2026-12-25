"""City boundary discovery and OpenStreetMap feature acquisition."""

import html
import math
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import cast

import requests
from shapely.geometry import shape

from urban_flood_twin.environment.data_cache import CacheEntry, DataCache

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
DEFAULT_OVERPASS_URL = "https://overpass-api.de/api/interpreter"
FALLBACK_OVERPASS_URLS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
MAX_OVERPASS_ELEMENTS = 150_000
MAX_CITY_BBOX_AREA_KM2 = 1_000.0
_nominatim_lock = threading.Lock()
_last_nominatim_request_s = 0.0


class CityDataError(RuntimeError):
    """Raised when a city boundary or its OSM data cannot be trusted."""


@dataclass(frozen=True)
class CityBoundary:
    """A selected OpenStreetMap administrative relation and its polygon."""

    osm_relation_id: int
    label: str
    latitude: float
    longitude: float
    geometry: dict[str, object]
    bounds_wgs84: tuple[float, float, float, float]
    source_status: str = "Live provider response"

    @property
    def city_id(self) -> str:
        return f"osm-relation-{self.osm_relation_id}"


@dataclass(frozen=True)
class CityLayers:
    """Mapped city features with provider freshness and completeness details."""

    boundary: CityBoundary
    roads: dict[str, object]
    buildings: dict[str, object]
    waterways: dict[str, object]
    facilities: dict[str, object]
    retrieved_at: datetime
    source_status: str
    skipped_features: int


def search_city_boundaries(
    query: str,
    cache: DataCache | None = None,
) -> tuple[CityBoundary, ...]:
    """Find polygonal OSM administrative relations for a submitted city query.

    This is a user-submitted search, not autocomplete. Nominatim requests are
    rate-limited to one per second and cached for seven days.
    """
    normalized_query = query.strip()
    if not 2 <= len(normalized_query) <= 120:
        raise ValueError("Enter a city name between 2 and 120 characters.")
    cache_store = cache or DataCache()
    key = f"nominatim-city-search-v1:{normalized_query.casefold()}"
    cached = cache_store.read_json(key)
    if cached is not None and _is_fresh(cached, timedelta(days=7)):
        return _parse_boundary_results(cached.value, "Cached OSM response")

    try:
        _respect_nominatim_rate_limit()
        response = requests.get(
            NOMINATIM_URL,
            params={
                "q": normalized_query,
                "format": "jsonv2",
                "addressdetails": 1,
                "polygon_geojson": 1,
                "limit": 5,
            },
            headers={
                "User-Agent": os.environ.get(
                    "URBAN_FLOOD_USER_AGENT",
                    "UrbanFloodTwin/0.2 (Python educational mapping application)",
                )
            },
            timeout=(4.0, 20.0),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        if cached is not None:
            return _parse_boundary_results(
                cached.value, "Stale cached OSM response; live search failed"
            )
        raise CityDataError(
            "OpenStreetMap city-boundary search is unavailable. Check the "
            "connection and retry; no substitute city data was loaded."
        ) from error

    if not isinstance(payload, list):
        raise CityDataError("Nominatim returned an unexpected city-search response.")
    cache_store.write_json(key, payload)
    return _parse_boundary_results(payload, "Live Nominatim response")


def fetch_city_layers(
    boundary: CityBoundary,
    cache: DataCache | None = None,
    overpass_url: str | None = None,
) -> CityLayers:
    """Retrieve roads, buildings, waterways, and tagged facilities by OSM area."""
    west, south, east, north = boundary.bounds_wgs84
    area = _bbox_area_km2(west, south, east, north)
    if area > MAX_CITY_BBOX_AREA_KM2:
        raise CityDataError(
            f"The selected city boundary covers an approximately {area:,.0f} km² "
            f"bounding box; public Overpass queries are limited here to "
            f"{MAX_CITY_BBOX_AREA_KM2:,.0f} km². Choose a smaller urban boundary."
        )
    cache_store = cache or DataCache()
    cache_key = f"overpass-city-layers-v1:{boundary.city_id}"
    cached = cache_store.read_json(cache_key)
    if cached is not None and _is_fresh(cached, timedelta(days=1)):
        return _parse_city_layers(
            boundary,
            cached.value,
            cached.stored_at,
            "Cached OpenStreetMap data",
        )

    endpoint = overpass_url or os.environ.get("OVERPASS_URL", DEFAULT_OVERPASS_URL)
    query = _overpass_query(boundary.osm_relation_id)
    try:
        response = requests.post(
            endpoint,
            data={"data": query},
            headers={"User-Agent": _user_agent()},
            timeout=(5.0, 120.0),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        if cached is not None:
            return _parse_city_layers(
                boundary,
                cached.value,
                cached.stored_at,
                "Stale cached OpenStreetMap data; live retrieval failed",
            )
        raise CityDataError(
            "OpenStreetMap feature retrieval failed. The city may be too large "
            "for the public Overpass service, or the service may be busy."
        ) from error

    if not isinstance(payload, dict):
        raise CityDataError("Overpass returned an unexpected data response.")
    elements = payload.get("elements")
    if not isinstance(elements, list):
        raise CityDataError("Overpass returned no valid feature list.")
    if len(elements) > MAX_OVERPASS_ELEMENTS:
        raise CityDataError(
            "The requested city response is too large to process safely. "
            "Select a smaller administrative area or use a local extract."
        )
    parsed_payload = _elements_to_geojson(elements)
    cache_store.write_json(cache_key, parsed_payload)
    return _parse_city_layers(
        boundary,
        parsed_payload,
        datetime.now(timezone.utc),
        "Live OpenStreetMap / Overpass response",
    )


def _overpass_query(relation_id: int) -> str:
    return (
        "[out:json][timeout:90];\n"
        f"rel({relation_id});\n"
        "map_to_area -> .city;\n"
        "(\n"
        '  way(area.city)["highway"];\n'
        '  way(area.city)["building"];\n'
        '  way(area.city)["waterway"];\n'
        '  way(area.city)["natural"="water"];\n'
        '  way(area.city)["landuse"="reservoir"];\n'
        '  node(area.city)["amenity"~"shelter|hospital|clinic|fire_station|police"];\n'
        '  node(area.city)["emergency"~"shelter|assembly_point"];\n'
        ");\n"
        "out body;\n"
        ">;\n"
        "out skel qt;"
    )


def _elements_to_geojson(elements: list[object]) -> dict[str, object]:
    nodes: dict[int, tuple[float, float]] = {}
    ways: list[dict[str, object]] = []
    facilities: list[dict[str, object]] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        element_type = element.get("type")
        if element_type == "node":
            try:
                node_id = int(element["id"])
                longitude = float(element["lon"])
                latitude = float(element["lat"])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                math.isfinite(longitude)
                and math.isfinite(latitude)
                and -180 <= longitude <= 180
                and -90 <= latitude <= 90
            ):
                nodes[node_id] = (longitude, latitude)
                tags = element.get("tags", {})
                if isinstance(tags, dict) and (
                    "amenity" in tags or "emergency" in tags
                ):
                    facilities.append(
                        _feature(
                            {
                                **_safe_tags(tags),
                                "osm_id": node_id,
                                "shelter_verified": False,
                            },
                            {"type": "Point", "coordinates": [longitude, latitude]},
                        )
                    )
        elif element_type == "way":
            ways.append(cast(dict[str, object], element))

    roads: list[dict[str, object]] = []
    buildings: list[dict[str, object]] = []
    waterways: list[dict[str, object]] = []
    skipped = 0
    for way in ways:
        tags = way.get("tags")
        node_ids = way.get("nodes")
        if not isinstance(tags, dict) or not isinstance(node_ids, list):
            skipped += 1
            continue
        try:
            coordinates = [list(nodes[int(node_id)]) for node_id in node_ids]
            osm_id = int(way["id"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if len(coordinates) < 2:
            skipped += 1
            continue
        properties = {
            **_safe_tags(tags),
            "osm_id": osm_id,
            "osm_node_ids": [int(node_id) for node_id in node_ids],
            "source": "OpenStreetMap",
        }
        if "highway" in tags:
            roads.append(
                _feature(properties, {"type": "LineString", "coordinates": coordinates})
            )
        if (
            "building" in tags
            and coordinates[0] == coordinates[-1]
            and len(coordinates) >= 4
        ):
            buildings.append(
                _feature(
                    properties,
                    {"type": "Polygon", "coordinates": [coordinates]},
                )
            )
        if "waterway" in tags:
            waterways.append(
                _feature(properties, {"type": "LineString", "coordinates": coordinates})
            )
        elif tags.get("natural") == "water" or tags.get("landuse") == "reservoir":
            if coordinates[0] == coordinates[-1] and len(coordinates) >= 4:
                waterways.append(
                    _feature(
                        properties,
                        {"type": "Polygon", "coordinates": [coordinates]},
                    )
                )
    return {
        "roads": _feature_collection(roads),
        "buildings": _feature_collection(buildings),
        "waterways": _feature_collection(waterways),
        "facilities": _feature_collection(facilities),
        "skipped_features": skipped,
    }


def _feature(
    properties: dict[str, object],
    geometry: dict[str, object],
) -> dict[str, object]:
    return {"type": "Feature", "properties": properties, "geometry": geometry}


def _feature_collection(features: list[dict[str, object]]) -> dict[str, object]:
    return {"type": "FeatureCollection", "features": features}


def _safe_tags(tags: dict[object, object]) -> dict[str, object]:
    return {
        str(key): html.escape(value, quote=True) if isinstance(value, str) else value
        for key, value in tags.items()
    }


def _parse_boundary_results(
    payload: object,
    source_status: str,
) -> tuple[CityBoundary, ...]:
    if not isinstance(payload, list):
        raise CityDataError("Cached or live city results are malformed.")
    boundaries: list[CityBoundary] = []
    for result in payload:
        if not isinstance(result, dict):
            continue
        if result.get("osm_type") != "relation":
            continue
        geometry = result.get("geojson")
        if not isinstance(geometry, dict) or geometry.get("type") not in {
            "Polygon",
            "MultiPolygon",
        }:
            continue
        try:
            polygon = shape(geometry)
        except (TypeError, ValueError):
            continue
        if (
            polygon.is_empty
            or not polygon.is_valid
            or polygon.geom_type not in {"Polygon", "MultiPolygon"}
        ):
            continue
        geometry_west, geometry_south, geometry_east, geometry_north = polygon.bounds
        if (
            not all(
                math.isfinite(value)
                for value in (
                    geometry_west,
                    geometry_south,
                    geometry_east,
                    geometry_north,
                )
            )
            or geometry_west < -180
            or geometry_east > 180
            or geometry_south < -90
            or geometry_north > 90
        ):
            continue
        try:
            relation_id = int(result["osm_id"])
            latitude = float(result["lat"])
            longitude = float(result["lon"])
            bounds_raw = result["boundingbox"]
            if not isinstance(bounds_raw, list) or len(bounds_raw) != 4:
                continue
            south, north, west, east = (float(value) for value in bounds_raw)
        except (KeyError, TypeError, ValueError):
            continue
        if (
            relation_id <= 0
            or not all(
                math.isfinite(value)
                for value in (latitude, longitude, south, north, west, east)
            )
            or not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
            or south > north
            or west > east
            or geometry_west < west - 0.05
            or geometry_east > east + 0.05
            or geometry_south < south - 0.05
            or geometry_north > north + 0.05
        ):
            continue
        label = result.get("display_name")
        if not isinstance(label, str) or not label.strip():
            label = f"OSM administrative relation {relation_id}"
        boundaries.append(
            CityBoundary(
                osm_relation_id=relation_id,
                label=label.strip(),
                latitude=latitude,
                longitude=longitude,
                geometry=geometry,
                bounds_wgs84=(west, south, east, north),
                source_status=source_status,
            )
        )
    return tuple(boundaries)


def _parse_city_layers(
    boundary: CityBoundary,
    payload: object,
    retrieved_at: datetime,
    source_status: str,
) -> CityLayers:
    if not isinstance(payload, dict):
        raise CityDataError("Cached city layers are malformed.")
    layer_names = ("roads", "buildings", "waterways", "facilities")
    layers: dict[str, dict[str, object]] = {}
    for name in layer_names:
        layer = payload.get(name)
        if (
            not isinstance(layer, dict)
            or layer.get("type") != "FeatureCollection"
            or not isinstance(layer.get("features"), list)
        ):
            raise CityDataError(f"Cached OSM {name} layer is malformed.")
        layers[name] = cast(dict[str, object], layer)
    skipped = payload.get("skipped_features", 0)
    if not isinstance(skipped, int) or skipped < 0:
        skipped = 0
    return CityLayers(
        boundary=CityBoundary(
            osm_relation_id=boundary.osm_relation_id,
            label=boundary.label,
            latitude=boundary.latitude,
            longitude=boundary.longitude,
            geometry=boundary.geometry,
            bounds_wgs84=boundary.bounds_wgs84,
            source_status=boundary.source_status,
        ),
        roads=layers["roads"],
        buildings=layers["buildings"],
        waterways=layers["waterways"],
        facilities=layers["facilities"],
        retrieved_at=retrieved_at,
        source_status=source_status,
        skipped_features=skipped,
    )


def _respect_nominatim_rate_limit() -> None:
    global _last_nominatim_request_s
    with _nominatim_lock:
        wait_s = 1.0 - (time.monotonic() - _last_nominatim_request_s)
        if wait_s > 0:
            time.sleep(wait_s)
        _last_nominatim_request_s = time.monotonic()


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


def _user_agent() -> str:
    return os.environ.get(
        "URBAN_FLOOD_USER_AGENT",
        "UrbanFloodTwin/0.2 (Python educational mapping application)",
    )


def _is_fresh(entry: CacheEntry, ttl: timedelta) -> bool:
    return datetime.now(timezone.utc) - entry.stored_at <= ttl


def neighborhood_features(
    bounds: tuple[float, float, float, float],
    mirror: bool = False,
    *,
    streets_only: bool = False,
) -> dict:
    """Request only road and building ways in a small planning window."""
    w, s, e, n = bounds
    if not (
        -180 <= w < e <= 180 and -85 <= s < n <= 85 and _bbox_area_km2(*bounds) <= 26
    ):
        raise ValueError("Choose a smaller area away from the date line and poles.")
    bbox = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    store = DataCache()
    key = f"overpass-window-v2:{streets_only}:{bbox}"
    cached = store.read_json(key)
    if cached is not None and _is_fresh(cached, timedelta(days=1)):
        return cached.value
    if mirror:
        configured = os.environ.get("OVERPASS_FALLBACK_URLS", "")
        endpoints = (
            [url.strip() for url in configured.split(",") if url.strip()]
            if configured
            else list(FALLBACK_OVERPASS_URLS)
        )
    else:
        endpoints = [os.environ.get("OVERPASS_URL", DEFAULT_OVERPASS_URL)]
    streets = f'[out:json][timeout:10];way["highway"]({bbox});out geom qt;'
    detailed = (
        f'[out:json][timeout:12];(way["highway"]({bbox});'
        f'way["building"]({bbox}););out body;>;out skel qt;'
    )

    payload = None
    reduced = streets_only
    provider = "Overpass"
    last_error: Exception | None = None
    for endpoint in endpoints:
        def request(query):
            return requests.get(
                endpoint,
                params={"data": query},
                headers={"User-Agent": _user_agent()},
                timeout=(4, 20),
            )

        try:
            reduced = streets_only
            if not streets_only:
                try:
                    response = request(detailed)
                    reduced = response.status_code in (502, 503, 504)
                except requests.ReadTimeout:
                    reduced = True
            if reduced:
                response = request(streets)
            response.raise_for_status()
            candidate = response.json()
            if (
                not isinstance(candidate, dict)
                or candidate.get("remark")
                or not isinstance(candidate.get("elements"), list)
            ):
                raise ValueError("incomplete road payload")
            if len(candidate["elements"]) > MAX_OVERPASS_ELEMENTS:
                raise ValueError("too many map features")
        except (requests.RequestException, ValueError) as error:
            last_error = error
            continue
        payload = candidate
        provider = (
            "Overpass"
            if not mirror
            else "maps.mail.ru"
            if "maps.mail.ru" in endpoint
            else endpoint.split("/")[2]
        )
        break
    if payload is None:
        raise CityDataError(
            "OpenStreetMap roads could not load. Retry or choose a smaller area."
        ) from last_error
    elements = payload["elements"]
    if reduced:
        nodes = {}
        for way in elements:
            for node, position in zip(way.get("nodes", []), way.get("geometry", [])):
                if position:
                    nodes[node] = {
                        "type": "node",
                        "id": node,
                        "lon": position["lon"],
                        "lat": position["lat"],
                    }
        elements.extend(nodes.values())
    layers = _elements_to_geojson(elements)
    layers["reduced"] = reduced
    layers["provider"] = provider
    if not layers["roads"]["features"]:
        raise CityDataError("No mapped roads here. Choose another location.")
    layers["retrieved"] = datetime.now(timezone.utc).isoformat(timespec="minutes")
    store.write_json(key, layers)
    return layers

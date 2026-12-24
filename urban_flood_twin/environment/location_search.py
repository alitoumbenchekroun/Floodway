"""Place-name search using the Open-Meteo geocoding service."""

from dataclasses import dataclass
import math

import requests


class LocationSearchError(RuntimeError):
    """Raised when place search cannot return trustworthy coordinates."""


@dataclass(frozen=True)
class PlaceSearchResult:
    """A geocoded place name and its WGS84 point."""

    name: str
    latitude: float
    longitude: float
    country: str
    admin_area: str

    @property
    def display_label(self) -> str:
        parts = [self.name]
        if self.admin_area:
            parts.append(self.admin_area)
        if self.country:
            parts.append(self.country)
        return ", ".join(parts)


def place_as_geojson_point(place: PlaceSearchResult) -> dict[str, object]:
    """Represent a geocoded place as one WGS84 GeoJSON destination point."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": place.display_label},
                "geometry": {
                    "type": "Point",
                    "coordinates": [place.longitude, place.latitude],
                },
            }
        ],
    }


def search_places(query: str) -> tuple[PlaceSearchResult, ...]:
    """Search Open-Meteo's place-name index with bounded network timeouts."""
    normalized_query = query.strip()
    if not 2 <= len(normalized_query) <= 120:
        raise ValueError("Enter a place name between 2 and 120 characters.")

    try:
        response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": normalized_query,
                "count": 5,
                "language": "en",
                "format": "json",
            },
            timeout=(3.0, 8.0),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise LocationSearchError(
            "Open-Meteo place search is unavailable. Check your connection and retry."
        ) from error

    try:
        payload = response.json()
    except ValueError as error:
        raise LocationSearchError("Open-Meteo returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise LocationSearchError("Open-Meteo returned an unexpected response.")
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise LocationSearchError("Open-Meteo returned malformed place results.")

    places: list[PlaceSearchResult] = []
    for result in results:
        if not isinstance(result, dict):
            raise LocationSearchError("Open-Meteo returned a malformed place entry.")
        name = result.get("name")
        try:
            latitude = float(result["latitude"])
            longitude = float(result["longitude"])
        except (KeyError, TypeError, ValueError) as error:
            raise LocationSearchError(
                "Open-Meteo returned a place without valid coordinates."
            ) from error
        if (
            not isinstance(name, str)
            or not name.strip()
            or not math.isfinite(latitude)
            or not math.isfinite(longitude)
            or not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
        ):
            raise LocationSearchError(
                "Open-Meteo returned invalid place data; no location was selected."
            )
        admin_area = result.get("admin1", "")
        country = result.get("country", "")
        places.append(
            PlaceSearchResult(
                name=name.strip(),
                latitude=latitude,
                longitude=longitude,
                country=country if isinstance(country, str) else "",
                admin_area=admin_area if isinstance(admin_area, str) else "",
            )
        )
    return tuple(places)

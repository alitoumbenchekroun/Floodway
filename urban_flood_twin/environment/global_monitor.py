"""Current worldwide disaster alerts from the GDACS public RSS feed."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import math
from urllib.parse import urlparse
from xml.etree import ElementTree

import requests

from urban_flood_twin.environment.data_cache import DataCache

GDACS_RSS_URL = "https://www.gdacs.org/xml/rss.xml"
GDACS_NAMESPACES = {
    "gdacs": "http://www.gdacs.org",
    "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
}
MAX_FEED_BYTES = 5 * 1024 * 1024


class GlobalMonitorError(RuntimeError):
    """Raised when the global alert feed cannot be safely read."""


@dataclass(frozen=True)
class GlobalAlert:
    event_type: str
    event_name: str
    title: str
    description: str
    country: str
    alert_level: str
    latitude: float
    longitude: float
    updated_at: str
    url: str


@dataclass(frozen=True)
class GlobalAlertFeed:
    alerts: tuple[GlobalAlert, ...]
    retrieved_at: datetime
    source_status: str


def fetch_global_alerts(cache: DataCache | None = None) -> GlobalAlertFeed:
    """Fetch current global alerts, reusing a clearly labelled recent cache."""
    cache_store = cache or DataCache()
    cached = cache_store.read_bytes("gdacs-current-rss-v1")
    if cached and _is_fresh(cached.stored_at, timedelta(minutes=5)):
        return GlobalAlertFeed(
            _parse_feed(cached.value),
            cached.stored_at,
            "Cached GDACS alert feed (less than 5 minutes old)",
        )

    try:
        response = requests.get(
            GDACS_RSS_URL,
            headers={"User-Agent": "UrbanFloodTwin/0.2"},
            timeout=(4.0, 20.0),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        if cached:
            return GlobalAlertFeed(
                _parse_feed(cached.value),
                cached.stored_at,
                "Stale GDACS alert feed; live refresh failed",
            )
        raise GlobalMonitorError(
            "The global disaster-alert feed is unavailable. No synthetic alerts were used."
        ) from error

    payload = response.content
    if len(payload) > MAX_FEED_BYTES:
        raise GlobalMonitorError("The global alert feed exceeded the size limit.")
    try:
        alerts = _parse_feed(payload)
    except (ElementTree.ParseError, ValueError) as error:
        raise GlobalMonitorError(
            "The global alert provider returned malformed data."
        ) from error
    retrieved_at = datetime.now(timezone.utc)
    cache_store.write_bytes("gdacs-current-rss-v1", payload)
    return GlobalAlertFeed(alerts, retrieved_at, "Live GDACS alert feed")


def _parse_feed(payload: bytes) -> tuple[GlobalAlert, ...]:
    root = ElementTree.fromstring(payload)
    items = root.findall("./channel/item")
    if root.tag != "rss" or not items:
        raise ValueError("GDACS RSS feed has no alert items.")

    alerts: list[GlobalAlert] = []
    for item in items:
        is_current = item.findtext(
            "gdacs:iscurrent", default="", namespaces=GDACS_NAMESPACES
        )
        if is_current.strip().lower() != "true":
            continue
        point = item.find("geo:Point", GDACS_NAMESPACES)
        if point is None:
            continue
        latitude = _coordinate(point.findtext("geo:lat", namespaces=GDACS_NAMESPACES))
        longitude = _coordinate(point.findtext("geo:long", namespaces=GDACS_NAMESPACES))
        if latitude is None or longitude is None:
            continue
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            continue
        url = (item.findtext("link") or "").strip()
        parsed_url = urlparse(url)
        if parsed_url.hostname not in {"gdacs.org", "www.gdacs.org"}:
            url = ""
        else:
            url = parsed_url._replace(scheme="https").geturl()
        alerts.append(
            GlobalAlert(
                event_type=item.findtext(
                    "gdacs:eventtype", default="Unknown", namespaces=GDACS_NAMESPACES
                ).strip(),
                event_name=item.findtext(
                    "gdacs:eventname", default="", namespaces=GDACS_NAMESPACES
                ).strip(),
                title=(item.findtext("title") or "Global alert").strip(),
                description=(item.findtext("description") or "").strip(),
                country=item.findtext(
                    "gdacs:country", default="", namespaces=GDACS_NAMESPACES
                ).strip(),
                alert_level=item.findtext(
                    "gdacs:alertlevel", default="Unknown", namespaces=GDACS_NAMESPACES
                ).strip(),
                latitude=latitude,
                longitude=longitude,
                updated_at=_updated_at(item),
                url=url,
            )
        )
    rank = {"Red": 0, "Orange": 1, "Green": 2}
    alerts.sort(key=lambda alert: rank.get(alert.alert_level, 3))
    return tuple(alerts[:100])


def _coordinate(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _updated_at(item: ElementTree.Element) -> str:
    value = item.findtext(
        "gdacs:datemodified", default="", namespaces=GDACS_NAMESPACES
    ).strip() or (item.findtext("pubDate") or "").strip()
    if not value:
        return "Unknown"
    try:
        timestamp = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        try:
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return "Unknown"
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc).isoformat()


def _is_fresh(stored_at: datetime, maximum_age: timedelta) -> bool:
    if stored_at.tzinfo is None:
        stored_at = stored_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - stored_at <= maximum_age

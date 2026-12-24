from datetime import datetime, timezone

import pytest
import requests
from fastapi.testclient import TestClient

import server
from urban_flood_twin.environment.data_cache import DataCache
from urban_flood_twin.environment.global_monitor import (
    GlobalAlert,
    GlobalAlertFeed,
    GlobalMonitorError,
    fetch_global_alerts,
)


FEED = b"""<?xml version="1.0"?>
<rss version="2.0"
 xmlns:gdacs="http://www.gdacs.org"
 xmlns:geo="http://www.w3.org/2003/01/geo/wgs84_pos#">
 <channel><title>GDACS</title>
  <item>
   <title>Current flood in Exampleland</title>
   <description>Current flood alert.</description>
   <link>http://www.gdacs.org/report.aspx?eventid=12</link>
   <gdacs:iscurrent>true</gdacs:iscurrent>
   <gdacs:eventtype>FL</gdacs:eventtype>
   <gdacs:eventname>Example flood</gdacs:eventname>
   <gdacs:country>Exampleland</gdacs:country>
   <gdacs:alertlevel>Orange</gdacs:alertlevel>
   <gdacs:datemodified>2026-12-23T12:00:00</gdacs:datemodified>
   <geo:Point><geo:lat>12.5</geo:lat><geo:long>-24.5</geo:long></geo:Point>
  </item>
  <item>
   <title>Expired alert</title>
   <gdacs:iscurrent>false</gdacs:iscurrent>
   <geo:Point><geo:lat>12</geo:lat><geo:long>24</geo:long></geo:Point>
  </item>
 </channel>
</rss>"""


class MockResponse:
    content = FEED

    def raise_for_status(self):
        pass


def test_global_alerts_parse_active_events_and_use_fresh_cache(
    monkeypatch, tmp_path
):
    calls = []

    def get(*args, **kwargs):
        calls.append((args, kwargs))
        return MockResponse()

    monkeypatch.setattr(
        "urban_flood_twin.environment.global_monitor.requests.get", get
    )
    cache = DataCache(tmp_path)

    first = fetch_global_alerts(cache)
    second = fetch_global_alerts(cache)

    assert first.source_status == "Live GDACS alert feed"
    assert len(first.alerts) == 1
    assert first.alerts[0] == GlobalAlert(
        event_type="FL",
        event_name="Example flood",
        title="Current flood in Exampleland",
        description="Current flood alert.",
        country="Exampleland",
        alert_level="Orange",
        latitude=12.5,
        longitude=-24.5,
        updated_at="2026-12-23T12:00:00+00:00",
        url="https://www.gdacs.org/report.aspx?eventid=12",
    )
    assert "Cached" in second.source_status
    assert len(calls) == 1


def test_global_alerts_fail_explicitly_without_cached_data(monkeypatch, tmp_path):
    def fail(*_args, **_kwargs):
        raise requests.Timeout("offline")

    monkeypatch.setattr(
        "urban_flood_twin.environment.global_monitor.requests.get", fail
    )

    with pytest.raises(GlobalMonitorError, match="No synthetic alerts"):
        fetch_global_alerts(DataCache(tmp_path))


def test_stale_global_alerts_are_labelled_when_refresh_fails(monkeypatch, tmp_path):
    cache = DataCache(tmp_path)
    cache.write_bytes("gdacs-current-rss-v1", FEED)

    def fail(*_args, **_kwargs):
        raise requests.Timeout("offline")

    monkeypatch.setattr(
        "urban_flood_twin.environment.global_monitor._is_fresh",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "urban_flood_twin.environment.global_monitor.requests.get",
        fail,
    )

    feed = fetch_global_alerts(cache)

    assert feed.source_status == "Stale GDACS alert feed; live refresh failed"
    assert feed.alerts[0].event_name == "Example flood"


def test_world_alert_endpoint_serializes_feed(monkeypatch):
    monkeypatch.setattr(
        server,
        "fetch_global_alerts",
        lambda: GlobalAlertFeed(
            alerts=(
                GlobalAlert(
                    event_type="FL",
                    event_name="Example flood",
                    title="Current flood",
                    description="Flood description",
                    country="Exampleland",
                    alert_level="Orange",
                    latitude=12.5,
                    longitude=-24.5,
                    updated_at="2026-12-23T12:00:00+00:00",
                    url="https://www.gdacs.org/report.aspx?eventid=12",
                ),
            ),
            retrieved_at=datetime.now(timezone.utc),
            source_status="Fixture",
        ),
    )

    response = TestClient(server.app).get("/api/world/alerts")

    assert response.status_code == 200
    assert response.json()["sourceStatus"] == "Fixture"
    assert response.json()["alerts"][0]["eventType"] == "FL"
    assert response.json()["alerts"][0]["latitude"] == 12.5


def test_world_alert_endpoint_reports_provider_unavailable(monkeypatch):
    def fail():
        raise GlobalMonitorError("GDACS is unavailable.")

    monkeypatch.setattr(server, "fetch_global_alerts", fail)

    response = TestClient(server.app).get("/api/world/alerts")

    assert response.status_code == 503
    assert response.json()["detail"] == "GDACS is unavailable."

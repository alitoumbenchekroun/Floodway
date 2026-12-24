"""Fetch hourly precipitation on a 50-point NYC grid for 2020-2026.

Open-Meteo's archive is reanalysis at ~0.1 degree (about 9-11 km). Requesting
hundreds of nearby coordinates mostly returns duplicate or snapped points, so
a regular grid over the sensor footprint is fetched instead and each FloodNet
sensor is matched to its nearest grid point.

Saves study/data/rain_grid.npz with lat, lon, start (UTC ISO), rain_mm (P, T)
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
DATA = Path(__file__).resolve().parent / "data"
START = datetime(2020, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 12, 21, tzinfo=timezone.utc)  # exclusive


def grid_points() -> list[tuple[float, float]]:
    lats = [40.52 + 0.066 * i for i in range(7)]  # 40.52 .. 40.916
    lons = [-74.22 + 0.064 * j for j in range(8)]  # -74.22 .. -73.772
    return [(round(lat, 3), round(lon, 3)) for lat in lats for lon in lons]


def fetch(params: dict) -> list[dict]:
    delay = 5.0
    for attempt in range(8):
        resp = requests.get(
            URL, params=params, headers={"User-Agent": "FloodwayStudy/1.0"}, timeout=180
        )
        if resp.status_code == 429:
            wait = float(resp.headers.get("Retry-After", delay))
            print(f"429, waiting {wait:.0f}s", flush=True)
            time.sleep(min(max(wait, delay), 120))
            delay = min(delay * 1.7, 60)
            continue
        resp.raise_for_status()
        payload = resp.json()
        time.sleep(4.5)
        return payload if isinstance(payload, list) else [payload]
    raise RuntimeError("rate limited repeatedly")


def main():
    points = grid_points()
    total_hours = int((END - START).total_seconds() // 3600)
    rain = np.full((len(points), total_hours), np.nan, dtype=np.float32)
    snapped: list[tuple[float, float] | None] = [None] * len(points)
    years = list(range(START.year, END.year + 1))
    t0 = time.time()
    batch = 25
    for b in range(0, len(points), batch):
        sl = list(range(b, min(b + batch, len(points))))
        for year in years:
            start = max(START, datetime(year, 1, 1, tzinfo=timezone.utc))
            end = min(END, datetime(year + 1, 1, 1, tzinfo=timezone.utc))
            single_year = start.year == end.year - 1 and end.month == 1 and end.day == 1
            end_inclusive = end - timedelta(days=1) if single_year else end - timedelta(hours=1)
            payload = fetch(
                {
                    "latitude": ",".join(str(points[i][0]) for i in sl),
                    "longitude": ",".join(str(points[i][1]) for i in sl),
                    "start_date": start.strftime("%Y-%m-%d"),
                    "end_date": end_inclusive.strftime("%Y-%m-%d"),
                    "hourly": "precipitation",
                    "timezone": "UTC",
                }
            )
            for k, item in enumerate(payload):
                idx = sl[k]
                snapped[idx] = (float(item["latitude"]), float(item["longitude"]))
                times = item["hourly"]["time"]
                values = item["hourly"]["precipitation"]
                offset = int(
                    (
                        datetime.fromisoformat(times[0]).replace(tzinfo=timezone.utc) - START
                    ).total_seconds()
                    // 3600
                )
                arr = np.array([np.nan if v is None else v for v in values], dtype=np.float32)
                end_off = min(offset + len(arr), total_hours)
                rain[idx, offset:end_off] = arr[: end_off - offset]
            print(f"batch {b}-{sl[-1]} year {year} elapsed={time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(
        DATA / "rain_grid.npz",
        lat=np.array([p[0] for p in points]),
        lon=np.array([p[1] for p in points]),
        snapped_lat=np.array([s[0] for s in snapped]),
        snapped_lon=np.array([s[1] for s in snapped]),
        start=np.array(START.strftime("%Y-%m-%dT%H:%M")),
        rain_mm=rain,
    )
    print("saved", rain.shape, "nan fraction", float(np.isnan(rain).mean()))


if __name__ == "__main__":
    sys.exit(main())

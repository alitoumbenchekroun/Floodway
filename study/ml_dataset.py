"""Assemble the FloodNet flood-depth sample table (positives + rain-day negatives)."""

from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from study import terrain_features as tf

DATA = Path(__file__).resolve().parent / "data"
MIN_EVENT_DAY_RAIN_MM = 10.0


def _nth_sunday(year: int, month: int, n: int) -> date:
    first = date(year, month, 1)
    # weekday(): Monday=0 .. Sunday=6
    offset = (6 - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _dst_window_utc(year: int) -> tuple[datetime, datetime]:
    start = datetime.combine(_nth_sunday(year, 3, 2), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=7)
    end = datetime.combine(_nth_sunday(year, 11, 1), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=6)
    return start, end


def is_dst_utc(instant: datetime) -> bool:
    start, end = _dst_window_utc(instant.year)
    return start <= instant < end


def local_from_utc(instant: datetime) -> datetime:
    """Naive US Eastern (EDT/EST) wall-clock time for a UTC instant."""
    offset = 4 if is_dst_utc(instant) else 5
    return (instant - timedelta(hours=offset)).replace(tzinfo=None)


def local_midnight_utc(day: date) -> datetime:
    guess = datetime(day.year, day.month, day.day, 5, 0, tzinfo=timezone.utc)
    if is_dst_utc(guess):
        return datetime(day.year, day.month, day.day, 4, 0, tzinfo=timezone.utc)
    return guess
RAIN_WINDOWS = (1, 2, 3, 6, 12, 24, 72)
FIRST_NEGATIVE_DATE = date(2021, 1, 1)
LAST_SAMPLE_DATE = date(2026, 11, 30)


def load_rain_grid():
    z = np.load(DATA / "rain_grid.npz")
    start = datetime.fromisoformat(str(z["start"])).replace(tzinfo=timezone.utc)
    return {
        "start": start,
        "rain": z["rain_mm"].astype(np.float64),
        "lat": z["snapped_lat"].astype(float),
        "lon": z["snapped_lon"].astype(float),
    }


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest_point(lat, lon, grid) -> int:
    distances = [
        haversine_km(lat, lon, glat, glon) for glat, glon in zip(grid["lat"], grid["lon"])
    ]
    return int(np.argmin(distances))


def rain_features(series: np.ndarray, last_idx: int) -> dict[str, float]:
    """Rainfall totals ending at hour index ``last_idx`` (inclusive)."""

    def window(hours: int) -> np.ndarray:
        lo = last_idx - hours + 1
        if lo < 0:
            raise ValueError("not enough history for rainfall window")
        return series[lo : last_idx + 1]

    feats: dict[str, float] = {}
    for hours in RAIN_WINDOWS:
        feats[f"rain_{hours}h_mm"] = float(window(hours).sum())
    feats["max_1h_6h_mm"] = float(window(6).max())
    feats["max_1h_24h_mm"] = float(window(24).max())
    for hours in (6, 24):
        w = window(hours)
        rolling = np.convolve(w, np.ones(3), mode="valid")
        feats[f"max_3h_{hours}h_mm"] = float(rolling.max())
    feats["wet_hours_24h"] = float((window(24) >= 0.5).sum())
    return feats


def hours_for_local_day(day: date, start: datetime, total_hours: int) -> tuple[int, int]:
    begin = local_midnight_utc(day)
    end = local_midnight_utc(day + timedelta(days=1))
    # rain index k has timestamp start + k hours; its interval ends at that timestamp.
    # The interval ending exactly at local midnight closes the previous local day.
    k0 = int((begin - start).total_seconds() // 3600) + 1
    k1 = int((end - start).total_seconds() // 3600) + 1
    return max(0, k0), min(total_hours, k1)


def day_extra(series: np.ndarray, day: date, start: datetime, total_hours: int) -> dict[str, float]:
    """Whole-local-day storm intensity and previous-day antecedent rain."""
    k0, k1 = hours_for_local_day(day, start, total_hours)
    w = series[k0:k1]
    p0, p1 = hours_for_local_day(day - timedelta(days=1), start, total_hours)
    prev = series[p0:p1]
    rolling3 = np.convolve(w, np.ones(3), mode="valid") if len(w) >= 3 else np.array([w.sum() if len(w) else 0.0])
    return {
        "day_rain_mm": float(w.sum()),
        "day_max_1h_mm": float(w.max()) if len(w) else 0.0,
        "day_max_3h_mm": float(rolling3.max()) if len(rolling3) else 0.0,
        "prev_day_rain_mm": float(prev.sum()),
    }


def main() -> None:
    grid = load_rain_grid()
    start = grid["start"]
    total_hours = grid["rain"].shape[1]
    sensors = json.loads((DATA / "floodnet_sensors.json").read_text())
    events = json.loads((DATA / "floodnet_events.json").read_text())

    stack, transform, crs = tf.city_dem_stack()
    terrain = tf.sample_stack(
        stack,
        transform,
        crs,
        [float(s["latitude"]) for s in sensors],
        [float(s["longitude"]) for s in sensors],
    )
    for name, values in terrain.items():
        terrain[name] = np.nan_to_num(values, nan=float(np.nanmedian(values)))

    sensor_index = {s["sensor_id"]: i for i, s in enumerate(sensors)}
    sensor_rain = [nearest_point(float(s["latitude"]), float(s["longitude"]), grid) for s in sensors]
    sensor_meta = []
    for i, s in enumerate(sensors):
        sensor_meta.append(
            {
                "sensor_id": s["sensor_id"],
                "sensor_name": s.get("sensor_name"),
                "borough": s.get("borough"),
                "tidally_influenced": 1 if str(s.get("tidally_influenced", "")).lower() == "yes" else 0,
                "lowest_point_delta_in": float(s["lowest_point_height_delta_inches"])
                if s.get("lowest_point_height_delta_inches")
                else float("nan"),
                "installed": str(s.get("date_installed", ""))[:10],
                **{k: float(terrain[k][i]) for k in terrain},
            }
        )

    # Positives: one row per sensor and local day with any FloodNet event.
    positives: dict[tuple[str, date], dict] = {}
    for e in events:
        sid = e["sensor_id"]
        if sid not in sensor_index:
            continue
        t_start = datetime.fromisoformat(e["flood_start_time"]).replace(tzinfo=timezone.utc)
        local = local_from_utc(t_start)
        depth = float(e["max_depth_inches"])
        key = (sid, local.date())
        if key not in positives or depth > positives[key]["depth_in"]:
            positives[key] = {
                "start_utc": t_start,
                "depth_in": depth,
                "start_local": local,
                "duration_min": float(e.get("duration_mins") or 0),
            }

    rows: list[dict] = []
    for (sid, day), p in sorted(positives.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        i = sensor_index[sid]
        series = grid["rain"][sensor_rain[i]]
        last_idx = int(math.floor((p["start_utc"] - start).total_seconds() / 3600))
        feats = rain_features(series, last_idx)
        extra = day_extra(series, day, start, total_hours)
        rows.append(
            {
                **sensor_meta[i],
                "date_local": day.isoformat(),
                "flooded": 1,
                "depth_in": p["depth_in"],
                "duration_min": p["duration_min"],
                "event_start_utc": p["start_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event_start_local_hour": p["start_local"].hour + p["start_local"].minute / 60,
                **feats,
                **extra,
                "rain_grid_km": haversine_km(
                    float(sensors[i]["latitude"]),
                    float(sensors[i]["longitude"]),
                    grid["lat"][sensor_rain[i]],
                    grid["lon"][sensor_rain[i]],
                ),
            }
        )

    # Negatives: rain days (>= 10 mm local day) with no FloodNet event that day.
    positive_days = {(sid, day.isoformat()) for (sid, day) in positives}
    n_neg = 0
    for i, s in enumerate(sensors):
        sid = s["sensor_id"]
        series = grid["rain"][sensor_rain[i]]
        installed = str(s.get("date_installed", ""))[:10]
        first = date.fromisoformat(installed) if installed else FIRST_NEGATIVE_DATE
        first = max(first, FIRST_NEGATIVE_DATE)
        day = first
        while day <= LAST_SAMPLE_DATE:
            if (sid, day.isoformat()) not in positive_days:
                k0, k1 = hours_for_local_day(day, start, total_hours)
                if k1 - k0 >= 3:
                    w = series[k0:k1]
                    day_total = float(w.sum())
                    if day_total >= MIN_EVENT_DAY_RAIN_MM:
                        rolling3 = np.convolve(w, np.ones(3), mode="full")  # rolling3[j] sums w[j-2..j]
                        peak = int(np.argmax(rolling3)) - 2 + k0
                        last_idx = min(max(peak, 72), total_hours - 1)
                        feats = rain_features(series, last_idx)
                        extra = day_extra(series, day, start, total_hours)
                        rows.append(
                            {
                                **sensor_meta[i],
                                "date_local": day.isoformat(),
                                "flooded": 0,
                                "depth_in": 0.0,
                                "duration_min": 0.0,
                                "event_start_utc": "",
                                "event_start_local_hour": "",
                                **feats,
                                **extra,
                                "rain_grid_km": haversine_km(
                                    float(s["latitude"]),
                                    float(s["longitude"]),
                                    grid["lat"][sensor_rain[i]],
                                    grid["lon"][sensor_rain[i]],
                                ),
                            }
                        )
                        n_neg += 1
            day += timedelta(days=1)

    fields = list(rows[0].keys())
    with (DATA / "ml_samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"rows={len(rows)} positives={len(positives)} negatives={n_neg}")
    print("features:", fields)


if __name__ == "__main__":
    main()

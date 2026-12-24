"""Historical replay of the 30 October 2025 Bushwick / New York City flash flood.

Reuses Floodway's own pipeline: Copernicus GLO-30 terrain, OpenStreetMap roads,
the same 2-D surface-water solver, hourly frames, display overlays and routing.
Only the weather source differs: archived reanalysis rainfall replaces the
forecast feed.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

STUDY = Path(__file__).resolve().parent
DATA = STUDY / "data"
OUT = STUDY / "output" / "replay"
os.environ.setdefault("URBAN_FLOOD_CACHE_DIR", str(DATA / "cache"))

import numpy as np  # noqa: E402

from urban_flood_twin.analysis.forecast_simulation import run_forecast_simulation  # noqa: E402
from urban_flood_twin.environment.city_data import neighborhood_features  # noqa: E402
from urban_flood_twin.environment.terrain_provider import fetch_public_copernicus_dem  # noqa: E402
from urban_flood_twin.planner import (  # noqa: E402
    Scenario,
    _prepare_streets,
    compare,
    overlay,
    window,
)
from study.weather_archive import fetch_archive_forecast  # noqa: E402

CENTER = (40.7015, -73.9230)  # Knickerbocker Ave / Hart St, Bushwick
SIZE_KM = 5
HOURS = 6
REPLAY_START = "2025-10-30T12:01"  # local EDT; simulation covers 12:00-18:00 local
EVENT_DATE = "2025-10-30"


def report(message: str) -> None:
    print(f"[replay] {message}", flush=True)


def build_replay(force: bool = False) -> tuple[Scenario, dict]:
    """Build (or load from disk) the replayed Scenario and run metadata."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "scenario.npz"
    meta_path = OUT / "scenario_meta.json"
    roads_path = OUT / "roads.geojson"
    if not force and cache.exists() and meta_path.exists() and roads_path.exists():
        meta = json.loads(meta_path.read_text())
        saved = np.load(cache, allow_pickle=False)
        grid = _grid_from_meta(meta["grid"], saved)
        roads = json.loads(roads_path.read_text())
        info = meta["info"]
        info["expires"] = time.time() + 10**9
        area = Scenario(grid, saved["active"], saved["depths"], roads, info)
        return area, meta

    lat, lon = CENTER
    bounds = window(lat, lon, SIZE_KM)
    report(f"Replay window {bounds} around {CENTER}")
    layers = neighborhood_features(bounds, False, streets_only=True)
    terrain = fetch_public_copernicus_dem(bounds, require_fine=True)
    grid, buildings, building_count = _prepare_streets(
        terrain, layers, lambda m: report(m)
    )
    forecast = fetch_archive_forecast(
        lat,
        lon,
        EVENT_DATE,
        EVENT_DATE,
        current_valid_time=REPLAY_START,
        timezone_name="America/New_York",
    )
    report(
        "Archive hourly precipitation (mm, local hour ending): "
        + ", ".join(f"{h.valid_time[-5:]}={h.precipitation_mm:.1f}" for h in forecast.hourly[12:20])
    )
    simulation = run_forecast_simulation(
        grid,
        forecast,
        HOURS,
        0.0,
        buildings,
        check=None,
        progress=lambda h: report(f"Simulating hour {h}/{HOURS}"),
    )
    result = simulation.result
    indices = [int(np.argmin(abs(result.times_s - h * 3600))) for h in range(HOURS + 1)]
    if not np.allclose(result.times_s[indices], np.arange(HOURS + 1) * 3600):
        raise RuntimeError("Incomplete simulation")
    depths = result.water_depth_m[indices].astype(np.float64)
    active = grid.valid_mask & ~buildings
    info = {
        "demo": False,
        "replay": True,
        "event": "30 October 2025 NYC / Bushwick flash flood (historical replay)",
        "mirror": False,
        "buildings": building_count,
        "streets_only": True,
        "roads": len(layers["roads"]["features"]),
        "road_source": layers.get("provider", "OpenStreetMap"),
        "places": [],
        "center": [lat, lon],
        "size": SIZE_KM,
        "infiltration": 0,
        "rain": list(simulation.hourly_precipitation_mm),
        "temperature": forecast.current.get("temperature_2m"),
        "condition": "Historical replay (archive rainfall)",
        "valid": REPLAY_START,
        "timezone": forecast.timezone_name,
        "expires": time.time() + 10**9,
        "source": (
            "Open-Meteo Historical Weather API (ERA5 reanalysis) for "
            f"{EVENT_DATE}; OpenStreetMap features retrieved {layers['retrieved']}; "
            f"{terrain.source_status}."
        ),
        "mass_balance_error_m3": float(np.max(np.abs(result.mass_balance_error_m3))),
        "rainfall_volume_m3": float(np.max(result.rainfall_volume_m3)),
        "excluded_building_cells": int(simulation.excluded_building_cells),
        "model_assumptions": list(simulation.model_assumptions),
    }
    area = Scenario(grid, active, depths, layers["roads"], info)
    meta = {
        "grid": {
            "transform": list(grid.transform)[:6],
            "crs": grid.crs,
            "cell_size_m": grid.cell_size_m,
            "bounds_wgs84": list(grid.bounds_wgs84),
            "source_crs": grid.source_crs,
            "source_cell_size_m": grid.source_cell_size_m,
        },
        "info": {k: v for k, v in info.items() if k != "expires"},
        "depth_hour_local": [
            (12 + h) % 24 for h in range(HOURS + 1)
        ],
    }
    np.savez_compressed(
        cache,
        elevation_m=grid.elevation_m.astype(np.float32),
        valid_mask=grid.valid_mask,
        active=area.active,
        depths=depths.astype(np.float32),
    )
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    roads_path.write_text(json.dumps(layers["roads"]))
    return area, meta


def _grid_from_meta(meta: dict, saved):
    from affine import Affine

    from urban_flood_twin.analysis.terrain_analysis import AnalysisGrid

    t = meta["transform"]
    transform = Affine(t[0], t[1], t[2], t[3], t[4], t[5])
    return AnalysisGrid(
        elevation_m=saved["elevation_m"].astype(np.float64),
        valid_mask=saved["valid_mask"],
        transform=transform,
        crs=meta["crs"],
        cell_size_m=meta["cell_size_m"],
        bounds_wgs84=tuple(meta["bounds_wgs84"]),
        source_crs=meta["source_crs"],
        source_cell_size_m=meta["source_cell_size_m"],
    )


def sample_depth(area: Scenario, lat: float, lon: float, hour: int, radius: int = 1) -> float:
    """Modeled depth (m) at a point, max over active cells in a small neighbourhood."""
    from pyproj import Transformer

    transformer = Transformer.from_crs(4326, area.grid.crs, always_xy=True)
    x, y = transformer.transform(lon, lat)
    col, row = np.floor(~area.grid.transform * (x, y)).astype(int)
    rows = slice(max(0, row - radius), min(area.active.shape[0], row + radius + 1))
    cols = slice(max(0, col - radius), min(area.active.shape[1], col + radius + 1))
    patch = area.depths[hour][rows, cols]
    act = area.active[rows, cols]
    if not np.any(act):
        return float("nan")
    return float(np.nanmax(np.where(act, patch, np.nan)))


def floodnet_on_date(date: str) -> list[dict]:
    sensors = {s["sensor_id"]: s for s in json.loads((DATA / "floodnet_sensors.json").read_text())}
    events = json.loads((DATA / "floodnet_events.json").read_text())
    by_sensor: dict[str, dict] = {}
    for e in events:
        if not e["flood_start_time"].startswith(date):
            continue
        depth = float(e["max_depth_inches"])
        s = sensors.get(e["sensor_id"])
        if s is None:
            continue
        rec = {
            "sensor_id": e["sensor_id"],
            "sensor_name": e.get("sensor_name") or s.get("sensor_name"),
            "lat": float(s["latitude"]),
            "lon": float(s["longitude"]),
            "borough": s.get("borough"),
            "tidally_influenced": s.get("tidally_influenced"),
            "lowest_point_delta_in": float(s["lowest_point_height_delta_inches"])
            if s.get("lowest_point_height_delta_inches")
            else None,
            "observed_max_depth_in": depth,
            "observed_start_utc": e["flood_start_time"],
            "observed_end_utc": e.get("flood_end_time"),
            "observed_duration_min": float(e.get("duration_mins") or 0),
        }
        if e["sensor_id"] not in by_sensor or depth > by_sensor[e["sensor_id"]]["observed_max_depth_in"]:
            by_sensor[e["sensor_id"]] = rec
    return list(by_sensor.values())


def validate(area: Scenario, meta: dict) -> dict:
    w, s, e, n = area.grid.bounds_wgs84
    rows = []
    for rec in floodnet_on_date(EVENT_DATE):
        if not (s <= rec["lat"] <= n and w <= rec["lon"] <= e):
            continue
        modeled_by_hour = [
            sample_depth(area, rec["lat"], rec["lon"], h) for h in range(area.depths.shape[0])
        ]
        rec = dict(rec)
        rec["modeled_max_depth_cm"] = round(max(modeled_by_hour) * 100, 1)
        rec["modeled_depth_hours_cm"] = [round(v * 100, 1) for v in modeled_by_hour]
        rows.append(rec)
    (OUT / "floodnet_validation.json").write_text(json.dumps(rows, indent=2))
    if not rows:
        return {"n": 0}
    from scipy.stats import pearsonr, spearmanr

    obs = np.array([r["observed_max_depth_in"] for r in rows]) * 2.54  # cm
    mod = np.array([r["modeled_max_depth_cm"] for r in rows])
    metrics = {
        "n_sensors": len(rows),
        "observed_mean_cm": round(float(obs.mean()), 1),
        "observed_max_cm": round(float(obs.max()), 1),
        "modeled_mean_cm": round(float(mod.mean()), 2),
        "modeled_max_cm": round(float(mod.max()), 1),
        "pearson_r": round(float(pearsonr(obs, mod)[0]), 3)
        if np.std(mod) > 0
        else None,
        "spearman_rho": round(float(spearmanr(obs, mod)[0]), 3)
        if np.std(mod) > 0
        else None,
        "mae_cm": round(float(np.mean(np.abs(obs - mod))), 2),
        "bias_cm": round(float(np.mean(mod - obs)), 2),
        "baseline_mae_zero_cm": round(float(np.mean(np.abs(obs))), 2),
        "observed_ge_15cm": int((obs >= 15).sum()),
        "modeled_ge_15cm": int((mod >= 15).sum()),
        "both_ge_15cm": int(((obs >= 15) & (mod >= 15)).sum()),
        "within_1cell_max_obs_cm": None,
    }
    (OUT / "floodnet_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(force: bool = False) -> None:
    area, meta = build_replay(force=force)
    summary = {
        "info": {k: v for k, v in area.info.items() if k != "expires"},
        "grid_shape": list(area.grid.elevation_m.shape),
        "cell_size_m": area.grid.cell_size_m,
        "hours_local_hour_ending": [12 + h for h in range(area.depths.shape[0])],
        "depth_by_hour": [],
    }
    for h in range(area.depths.shape[0]):
        d = np.where(area.active, area.depths[h], np.nan)
        summary["depth_by_hour"].append(
            {
                "hour_ending_local": 12 + h,
                "rain_mm_this_hour": area.info["rain"][h - 1] if h > 0 else None,
                "max_cm": round(float(np.nanmax(d)) * 100, 1),
                "p99_cm": round(float(np.nanpercentile(d, 99)) * 100, 1),
                "p95_cm": round(float(np.nanpercentile(d, 95)) * 100, 1),
                "mean_cm": round(float(np.nanmean(d)) * 100, 2),
                "cells_gt_5cm": int(np.nansum(d > 0.05)),
                "cells_gt_15cm": int(np.nansum(d > 0.15)),
                "cells_gt_30cm": int(np.nansum(d > 0.30)),
                "total_cells": int(area.grid.valid_mask.size),
            }
        )
    metrics = validate(area, meta)
    summary["floodnet_validation"] = metrics
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    for h in range(area.depths.shape[0]):
        bounds, png = overlay(area, "depth", h)
        (OUT / f"depth_hour_{12 + h:02d}.png").write_bytes(png)
    bounds, png = overlay(area, "terrain", 0)
    (OUT / "terrain.png").write_bytes(png)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    import sys

    main(force="--force" in sys.argv)

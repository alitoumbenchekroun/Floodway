"""Cached historical flood scenarios served by the web planner.

Two fixed 5 km Bushwick scenarios built by the study pipeline:

* ``bushwick_2025_10_30`` - physics replay of the 30 Oct 2025 storm (archive rain)
* ``ml_2025_10_30`` - out-of-sample ML flood-risk map for the same storm
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "study" / "output" / "replay"
ML = ROOT / "study" / "output" / "ml"

HISTORICAL = {
    "bushwick_2025_10_30": {
        "label": "30 Oct 2025 storm replay",
        "title": "30 Oct 2025 · Bushwick storm replay",
        "description": (
            "ERA5 archive rainfall replayed through Floodway's flood model: six hourly "
            "frames (12:00–18:00 local) over the 5 km Bushwick square. Labels mark FloodNet "
            "sensors with observed maximum depth."
        ),
    },
    "ml_2025_10_30": {
        "label": "30 Oct 2025 ML flood risk",
        "title": "30 Oct 2025 · ML flood-risk prediction",
        "description": (
            "Out-of-sample risk map from the model trained only through 29 Oct 2025: "
            "30 m cells with P(flood) ≥ 0.03 carry their predicted flood depth."
        ),
    },
}


def _require(path: Path, message: str) -> Path:
    if not path.exists():
        raise ValueError(message)
    return path


@lru_cache(maxsize=1)
def _replay_meta() -> dict:
    return json.loads((REPLAY / "scenario_meta.json").read_text())


def bounds(source: str) -> tuple[float, float, float, float]:
    return tuple(_replay_meta()["grid"]["bounds_wgs84"])


def center(source: str) -> tuple[float, float]:
    lat, lon = _replay_meta()["info"]["center"]
    return float(lat), float(lon)


def _grid(meta: dict, saved):
    from affine import Affine

    from urban_flood_twin.analysis.terrain_analysis import AnalysisGrid

    g = meta["grid"]
    t = g["transform"]
    return AnalysisGrid(
        elevation_m=saved["elevation_m"].astype(np.float64),
        valid_mask=saved["valid_mask"],
        transform=Affine(t[0], t[1], t[2], t[3], t[4], t[5]),
        crs=g["crs"],
        cell_size_m=g["cell_size_m"],
        bounds_wgs84=tuple(g["bounds_wgs84"]),
        source_crs=g["source_crs"],
        source_cell_size_m=g["source_cell_size_m"],
    )


@lru_cache(maxsize=4)
def load(source: str):
    """Return the cached Scenario for a historical source."""
    from urban_flood_twin.planner import Scenario

    if source not in HISTORICAL:
        raise ValueError("Unknown historical scenario.")
    _require(
        REPLAY / "scenario_meta.json",
        "Historical replay data is missing. Run: python -m study.replay_bushwick",
    )
    meta = _replay_meta()
    _require(
        REPLAY / "scenario.npz",
        "Historical replay data is missing. Run: python -m study.replay_bushwick",
    )
    _require(
        REPLAY / "roads.geojson",
        "Historical replay roads are missing. Run: python -m study.replay_bushwick",
    )
    saved = np.load(REPLAY / "scenario.npz", allow_pickle=False)
    grid = _grid(meta, saved)
    roads = json.loads((REPLAY / "roads.geojson").read_text())
    info = {
        **meta["info"],
        "expires": 1e12,
        "hours": int(saved["depths"].shape[0]) - 1,
        "hours_local": list(meta.get("depth_hour_local") or []),
        "day_label": "30 Oct 2025",
    }

    if source == "bushwick_2025_10_30":
        metrics_path = REPLAY / "floodnet_metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            keys = (
                "n_sensors",
                "observed_mean_cm",
                "modeled_mean_cm",
                "spearman_rho",
                "mae_cm",
                "both_ge_15cm",
            )
            info["validation"] = {k: metrics[k] for k in keys if k in metrics}
        sensors_path = REPLAY / "floodnet_validation.json"
        if sensors_path.exists():
            info["sensors"] = [
                {
                    "name": r["sensor_name"],
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "observed_cm": round(float(r["observed_max_depth_in"]) * 2.54, 1),
                    "modeled_cm": float(r["modeled_max_depth_cm"]),
                }
                for r in json.loads(sensors_path.read_text())
            ]
        return Scenario(grid, saved["active"], saved["depths"], roads, info)

    ml_path = _require(
        ML / "ml_prediction_2025-10-30_grid.npz",
        "ML prediction grid missing. Run: python -m study.ml_predict_routes",
    )
    pred = np.load(ml_path, allow_pickle=False)
    risk = pred["risk_depth_m"]
    active = pred["active"]
    flagged_cm = risk[risk > 0].astype(np.float64) * 100.0
    percentiles = (
        np.round(np.percentile(flagged_cm, [10, 50, 90]), 1).tolist()
        if flagged_cm.size
        else [0.0, 0.0, 0.0]
    )
    ml_info = {
        "risk_prob_cutoff": 0.03,
        "active_cells": int(active.sum()),
        "flagged_cells": int(flagged_cm.size),
        "flagged_depth_cm_p10_p50_p90": [float(v) for v in percentiles],
        "feature_time_local": "30 Oct 2025, 15:00 EDT",
        "model": "HistGradientBoosting occurrence + depth",
        "trained_through": "2025-10-29",
    }
    info.update(
        {
            "replay": False,
            "ml": ml_info,
            "event": "30 October 2025 Bushwick — ML predicted flood risk (out-of-sample)",
            "condition": "ML flood-risk prediction (model trained through 29 Oct 2025)",
            "valid": "2025-10-30T15:00",
            "rain": [],
            "hours": 0,
            "hours_local": [15],
            "source": (
                "HistGradientBoosting models trained on FloodNet events before 30 Oct 2025, "
                "Open-Meteo ERA5 rain grid and Copernicus GLO-30 terrain; features as of 15:00 EDT. "
                f"Cells with P(flood) >= {ml_info['risk_prob_cutoff']} carry predicted depth."
            ),
        }
    )
    info.pop("validation", None)
    info.pop("sensors", None)
    depths = risk[None, :, :].astype(np.float64)
    return Scenario(grid, active, depths, roads, info)

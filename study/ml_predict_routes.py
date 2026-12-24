"""Predict 30 Oct 2025 flood risk on the Bushwick replay grid with the pre-event ML model and route on it.

The model was trained only on FloodNet events up to 29 Oct 2025, so the 30 Oct 2025
storm is out-of-sample "new data". Per active 30 m cell we compute the portable
features (rain windows as of 15:00 EDT + terrain) and predict:

  * P(flood) from the occurrence classifier
  * expected depth given flooding from the depth regressor

A cell is flagged as at-risk when P(flood) >= RISK_PROB_CUTOFF; flagged cells get
the predicted conditional depth (m) as the routing hazard layer, everything else is 0.
"""

from __future__ import annotations

import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from pyproj import Transformer

from study import ml_dataset as md
from study import terrain_features as tf
from study.ml_train import RAIN_FEATURES, evaluate
from study.replay_bushwick import build_replay
from study.replay_routes import PINS, draw_map
from urban_flood_twin.planner import Scenario, compare, overlay

STUDY = Path(__file__).resolve().parent
ML_OUT = STUDY / "output" / "ml"
FEATURE_TIME_UTC = datetime(2025, 10, 30, 19, 0, tzinfo=timezone.utc)  # 15:00 EDT, modal FloodNet start hour
EVENT_DAY = date(2025, 10, 30)
RISK_PROB_CUTOFF = 0.03  # top ~1.6% of active cells
SCENARIOS = [
    {"mode": "vehicle", "threshold_cm": 10},
    {"mode": "vehicle", "threshold_cm": 15},
    {"mode": "walking", "threshold_cm": 10},
    {"mode": "walking", "threshold_cm": 15},
]


def build_ml_field(area) -> dict:
    artifact = joblib.load(ML_OUT / "flood_depth_model_pre_2025-10-30.joblib")
    features = artifact["features"]
    grid = md.load_rain_grid()
    start = grid["start"]
    total_hours = grid["rain"].shape[1]
    last_idx = int((FEATURE_TIME_UTC - start).total_seconds() // 3600)
    terrain = tf.grid_terrain_features(area.grid.elevation_m, area.grid.cell_size_m, area.grid.valid_mask)

    height, width = area.grid.elevation_m.shape
    rows, cols = np.nonzero(area.active)
    xs, ys = area.grid.transform * (cols + 0.5, rows + 0.5)
    lons, lats = Transformer.from_crs(area.grid.crs, 4326, always_xy=True).transform(xs, ys)
    g_lat = np.radians(grid["lat"]).astype(np.float64)
    g_lon = np.radians(grid["lon"]).astype(np.float64)
    c_lat, c_lon = np.radians(lats), np.radians(lons)
    a = (
        np.sin((g_lat[None, :] - c_lat[:, None]) / 2) ** 2
        + np.cos(c_lat[:, None]) * np.cos(g_lat[None, :]) * np.sin((g_lon[None, :] - c_lon[:, None]) / 2) ** 2
    )
    nearest = np.argmin(2 * 6371.0 * np.arcsin(np.sqrt(a)), axis=1)

    rain_by_point: dict[int, dict[str, float]] = {}
    for point in np.unique(nearest):
        series = grid["rain"][point]
        feats = md.rain_features(series, last_idx)
        feats.update(md.day_extra(series, EVENT_DAY, start, total_hours))
        rain_by_point[int(point)] = feats

    x = np.empty((len(rows), len(features)), dtype=np.float64)
    for j, name in enumerate(features):
        if name in RAIN_FEATURES:
            x[:, j] = [rain_by_point[int(p)][name] for p in nearest]
        else:
            x[:, j] = terrain[name][rows, cols]

    prob = artifact["clf"].predict_proba(x)[:, 1]
    depth_in = np.clip(np.expm1(artifact["reg"].predict(x)), 0.0, None)

    prob_raster = np.zeros((height, width), dtype=np.float32)
    depth_raster = np.zeros((height, width), dtype=np.float32)
    flagged = prob >= RISK_PROB_CUTOFF
    prob_raster[rows, cols] = prob
    depth_raster[rows, cols] = depth_in
    risk_depth_m = np.where(flagged, depth_in * 0.0254, 0.0)
    risk_raster = np.zeros((height, width), dtype=np.float32)
    risk_raster[rows, cols] = risk_depth_m

    used = [int(p) for p in np.unique(nearest)]
    return {
        "prob": prob_raster,
        "depth_in": depth_raster,
        "risk_depth_m": risk_raster,
        "flagged": flagged,
        "n_active": int(len(rows)),
        "n_flagged": int(flagged.sum()),
        "flagged_depth_cm": np.round(np.percentile(depth_in[flagged] * 2.54, [10, 50, 90]), 1).tolist()
        if flagged.any()
        else [],
        "feature_time_utc": FEATURE_TIME_UTC.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rain_grid_points": [
            {
                "lat": round(float(grid["lat"][p]), 4),
                "lon": round(float(grid["lon"][p]), 4),
                "cells": int((nearest == p).sum()),
                **{k: round(float(v), 2) for k, v in rain_by_point[p].items()},
            }
            for p in used
        ],
        "model": {
            "artifact": "study/output/ml/flood_depth_model_pre_2025-10-30.joblib",
            "trained_through": artifact["trained_through"],
            "row_count": int(artifact["row_count"]),
            "features": features,
        },
    }


def validate_predictions() -> dict:
    with (ML_OUT / "predictions_2025-10-30_portable.csv").open(newline="") as handle:
        pred = list(csv.DictReader(handle))
    with (STUDY / "data" / "ml_samples.csv").open(newline="") as handle:
        train = [r for r in csv.DictReader(handle) if r["date_local"] < "2025-10-30"]
    train_pos_median = float(np.median([float(r["depth_in"]) for r in train if r["flooded"] == "1"]))
    for r in pred:
        r["prob"] = float(r["prob_flood"])
        r["depth"] = float(r["pred_depth_in"])
        r["expected"] = float(r["expected_depth_in"])

    def summarize(rows: list[dict], prob_key: str = "prob", depth_key: str = "depth") -> dict:
        prob = np.array([r[prob_key] for r in rows])
        depth = np.array([r[depth_key] for r in rows])
        res = evaluate(rows, prob, depth, train_pos_median)
        res["mean_prob_flooded"] = round(float(prob[np.array([int(r["flooded"]) for r in rows]) == 1].mean()), 4)
        res["mean_prob_dry"] = round(float(prob[np.array([int(r["flooded"]) for r in rows]) == 0].mean()), 4)
        return res

    bushwick = [r for r in pred if r["in_bushwick_box"] == "True"]
    floodnet_mask_ok = [r for r in pred if r["flooded"] == "1"]
    table = [
        {
            "sensor_name": r["sensor_name"],
            "flooded": int(r["flooded"]),
            "observed_depth_in": float(r["depth_in"]),
            "prob_flood": round(r["prob"], 4),
            "pred_depth_in": round(r["depth"], 2),
        }
        for r in sorted(bushwick, key=lambda r: -r["prob"])
    ]
    return {
        "split": "30 Oct 2025 holdout: model trained on all labelled rows with date_local < 2025-10-30",
        "all_oct30_sensors": summarize(pred),
        "bushwick_box": summarize(bushwick),
        "oct30_flooded_sensors": {
            "n": len(floodnet_mask_ok),
            "mean_prob": round(float(np.mean([r["prob"] for r in floodnet_mask_ok])), 4),
            "mean_pred_depth_in": round(float(np.mean([r["depth"] for r in floodnet_mask_ok])), 2),
            "mean_observed_depth_in": round(float(np.mean([float(r["depth_in"]) for r in floodnet_mask_ok])), 2),
            "mean_expected_depth_in": round(float(np.mean([r["expected"] for r in floodnet_mask_ok])), 2),
        },
        "bushwick_box_sensors": table,
    }


def main() -> None:
    ML_OUT.mkdir(parents=True, exist_ok=True)
    area, meta = build_replay()
    field = build_ml_field(area)
    start = (PINS["A"]["lat"], PINS["A"]["lon"])
    end = (PINS["B"]["lat"], PINS["B"]["lon"])
    info = {
        **{k: v for k, v in area.info.items() if k != "expires"},
        "demo": False,
        "replay": False,
        "condition": "ML flood-risk prediction (HistGradientBoosting, trained through 29 Oct 2025)",
        "valid": "2025-10-30T15:00:00",
        "source": (
            "ML prediction: FloodNet events + Open-Meteo ERA5 rain grid + Copernicus GLO-30 terrain; "
            f"features as of {FEATURE_TIME_UTC:%Y-%m-%d %H:%M} UTC; at-risk cells P(flood) >= {RISK_PROB_CUTOFF}."
        ),
        "expires": 10**12,
    }
    area_ml = Scenario(area.grid, area.active, field["risk_depth_m"][None, :, :], area.roads, info)
    bounds, background = overlay(area_ml, "depth", 0)
    (ML_OUT / "risk_map_2025-10-30.png").write_bytes(background)
    np.savez_compressed(
        ML_OUT / "ml_prediction_2025-10-30_grid.npz",
        prob=field["prob"],
        depth_in=field["depth_in"],
        risk_depth_m=field["risk_depth_m"],
        active=area.active,
    )

    output = {
        "event": "30 October 2025 NYC / Bushwick flash flood, ML out-of-sample prediction",
        "pins": PINS,
        "prediction": {
            "feature_time_utc": field["feature_time_utc"],
            "risk_prob_cutoff": RISK_PROB_CUTOFF,
            "active_cells": field["n_active"],
            "flagged_cells": field["n_flagged"],
            "flagged_depth_cm_p10_p50_p90": field["flagged_depth_cm"],
            "rain_grid_points": field["rain_grid_points"],
            "model": field["model"],
        },
        "notes": (
            "The ML hazard layer is P(flood)-flagged cells (out-of-sample, model trained through 29 Oct 2025) "
            "carrying the predicted conditional flood depth; comparing this with the physics replay shows "
            "where a data-driven risk map agrees or disagrees with the simulated water surface."
        ),
        "scenarios": [],
    }
    for spec in SCENARIOS:
        try:
            result = compare(area_ml, 0, spec["mode"], spec["threshold_cm"], start, end)
            options = result["options"]
            note = None if options else "No ML-flagged route: the risk cells disconnect the road network near this pin."
        except ValueError as error:
            result = {"blocked": None, "unknown": None, "unsampled": None}
            options = []
            note = str(error)
        scenario = {
            **spec,
            "options": options,
            "blocked_segments": result.get("blocked"),
            "unknown_segments": result.get("unknown"),
            "note": note,
        }
        output["scenarios"].append(scenario)
        draw_map(
            scenario,
            background,
            bounds,
            ML_OUT / f"ml_route_{spec['mode']}_t{spec['threshold_cm']}.png",
        )
        summary = [f"{o['title']}: {o['meters']} m, {o['minutes']} min, max depth {o['depth']} cm" for o in options]
        print(
            f"ML {spec['mode']:7s} cutoff {spec['threshold_cm']}cm: "
            + ("; ".join(summary) if summary else note)
        )
    (ML_OUT / "ml_routes.json").write_text(json.dumps(output, indent=2))
    validation = validate_predictions()
    (ML_OUT / "ml_validation.json").write_text(json.dumps(validation, indent=2))
    print(
        f"flagged {field['n_flagged']}/{field['n_active']} active cells at P(flood)>={RISK_PROB_CUTOFF}; "
        f"median flagged depth {field['flagged_depth_cm'][1]} cm"
    )
    print("bushwick box occurrence:", json.dumps(validation["bushwick_box"]["occurrence"]))
    print("wrote", ML_OUT / "ml_routes.json", "and", ML_OUT / "ml_validation.json")


if __name__ == "__main__":
    main()

"""Train and evaluate FloodNet flood-risk models (occurrence + depth)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

STUDY = Path(__file__).resolve().parent
DATA = STUDY / "data"
OUT = STUDY / "output" / "ml"

RAIN_FEATURES = [
    "rain_1h_mm",
    "rain_2h_mm",
    "rain_3h_mm",
    "rain_6h_mm",
    "rain_12h_mm",
    "rain_24h_mm",
    "rain_72h_mm",
    "max_1h_6h_mm",
    "max_1h_24h_mm",
    "max_3h_6h_mm",
    "max_3h_24h_mm",
    "wet_hours_24h",
    "day_rain_mm",
    "day_max_1h_mm",
    "day_max_3h_mm",
    "prev_day_rain_mm",
]
TERRAIN_FEATURES = ["elevation_m", "slope_deg", "rel_elev_mean_m", "above_local_min_m"]
PORTABLE_FEATURES = RAIN_FEATURES + TERRAIN_FEATURES
EXTENDED_FEATURES = PORTABLE_FEATURES + ["tidally_influenced", "lowest_point_delta_in"]
BUSHWICK_BOX = {"lat": (40.679, 40.724), "lon": (-73.953, -73.893)}

SEED = 42


def load_rows() -> list[dict]:
    with (DATA / "ml_samples.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def matrix(rows: list[dict], features: list[str]) -> np.ndarray:
    data = np.empty((len(rows), len(features)), dtype=np.float64)
    for j, name in enumerate(features):
        data[:, j] = [float(r[name]) for r in rows]
    return data


def labels(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    flooded = np.array([int(r["flooded"]) for r in rows])
    depth = np.array([float(r["depth_in"]) for r in rows])
    return flooded, depth


class Models:
    def __init__(self, features: list[str]):
        self.features = features
        self.clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=SEED,
        )
        self.reg = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=SEED,
        )

    def fit(self, rows: list[dict]) -> "Models":
        x = matrix(rows, self.features)
        flooded, depth = labels(rows)
        self.clf.fit(x, flooded)
        self.reg.fit(x[flooded == 1], np.log1p(depth[flooded == 1]))
        return self

    def predict(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        x = matrix(rows, self.features)
        prob = self.clf.predict_proba(x)[:, 1]
        depth = np.clip(np.expm1(self.reg.predict(x)), 0.0, None)
        return prob, depth


def evaluate(rows: list[dict], prob: np.ndarray, depth: np.ndarray, train_pos_median: float) -> dict:
    flooded, obs = labels(rows)
    metrics: dict = {"n": len(rows), "n_flooded": int(flooded.sum()), "n_dry": int((1 - flooded).sum())}
    if flooded.sum() and (1 - flooded).sum():
        order = np.argsort(-prob)
        top10 = order[: max(1, int(round(0.10 * len(order))))]
        metrics["occurrence"] = {
            "roc_auc": round(float(roc_auc_score(flooded, prob)), 3),
            "pr_auc": round(float(average_precision_score(flooded, prob)), 3),
            "f1_at_0.5": round(float(f1_score(flooded, prob >= 0.5)), 3),
            "precision_at_0.5": round(float(precision_score(flooded, prob >= 0.5, zero_division=0)), 3),
            "recall_at_0.5": round(float(recall_score(flooded, prob >= 0.5, zero_division=0)), 3),
            "confusion": confusion_matrix(flooded, prob >= 0.5).ravel().tolist(),
            "precision_top10pct": round(float(flooded[top10].mean()), 3),
            "recall_top10pct": round(float(flooded[top10].sum() / flooded.sum()), 3),
            "base_rate": round(float(flooded.mean()), 3),
        }
    pos = flooded == 1
    if pos.sum() >= 2:
        y, p = obs[pos], depth[pos]
        metrics["depth_given_flooded"] = {
            "n": int(pos.sum()),
            "mae_in": round(float(mean_absolute_error(y, p)), 2),
            "rmse_in": round(float(root_mean_squared_error(y, p)), 2),
            "r2": round(float(r2_score(y, p)), 3),
            "r2_log1p": round(float(r2_score(np.log1p(y), np.log1p(p))), 3),
            "mae_log1p_in": round(float(mean_absolute_error(np.log1p(y), np.log1p(p))), 3),
            "spearman": round(float(spearmanr(y, p)[0]), 3)
            if np.std(p) > 0 and np.std(y) > 0
            else None,
            "baseline_mae_train_median_in": round(float(np.mean(np.abs(y - train_pos_median))), 2),
            "predicted_mean_in": round(float(p.mean()), 2),
            "observed_mean_in": round(float(y.mean()), 2),
        }
    return metrics


def with_bushwick_flag(rows: list[dict], sensors: list[dict]) -> None:
    coords = {s["sensor_id"]: (float(s["latitude"]), float(s["longitude"])) for s in sensors}
    for r in rows:
        lat, lon = coords[r["sensor_id"]]
        r["in_bushwick_box"] = (
            BUSHWICK_BOX["lat"][0] <= lat <= BUSHWICK_BOX["lat"][1]
            and BUSHWICK_BOX["lon"][0] <= lon <= BUSHWICK_BOX["lon"][1]
        )


def save_predictions(rows: list[dict], prob: np.ndarray, depth: np.ndarray, path: Path) -> None:
    fields = [
        "sensor_id",
        "sensor_name",
        "borough",
        "date_local",
        "flooded",
        "depth_in",
        "prob_flood",
        "pred_depth_in",
        "expected_depth_in",
        "rain_1h_mm",
        "rain_3h_mm",
        "rain_24h_mm",
        "elevation_m",
        "rel_elev_mean_m",
        "lowest_point_delta_in",
        "event_start_utc",
        "in_bushwick_box",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            writer.writerow(
                {
                    **{k: r.get(k, "") for k in fields},
                    "prob_flood": round(float(prob[i]), 4),
                    "pred_depth_in": round(float(depth[i]), 2),
                    "expected_depth_in": round(float(prob[i] * depth[i]), 2),
                }
            )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    sensors = json.loads((DATA / "floodnet_sensors.json").read_text())
    with_bushwick_flag(rows, sensors)
    report: dict = {
        "dataset": {
            "rows": len(rows),
            "flooded_sensor_days": sum(int(r["flooded"]) for r in rows),
            "date_min": min(r["date_local"] for r in rows),
            "date_max": max(r["date_local"] for r in rows),
            "feature_sets": {"portable": PORTABLE_FEATURES, "extended": EXTENDED_FEATURES},
            "notes": [
                "One row per FloodNet sensor and local day with >= 10 mm reanalysis rain, or a FloodNet event.",
                "Positives: max_depth_inches from FloodNet event summaries (NYU/CUNY/NYC).",
                "Negatives: rain days with no FloodNet event on that sensor, labelled not flooded.",
                "Rain comes from Open-Meteo ERA5 archive on a 56-point NYC grid, nearest point per sensor.",
                "Terrain comes from Copernicus GLO-30 DSM: elevation, slope, 240 m relative elevation, height above 510 m local minimum.",
                "Portable features are available on any 30 m grid cell; extended adds sensor site metadata.",
            ],
        },
        "holdout_bushwick_2025_10_30": {},
        "holdout_recent_2026H2": {},
        "spatial_holdout": {},
        "final": {},
    }

    # ---- Evaluation 1: train before the target event, test on 30 Oct 2025 ----
    train = [r for r in rows if r["date_local"] < "2025-10-30"]
    test = [r for r in rows if r["date_local"] == "2025-10-30"]
    train_pos_median = float(np.median([float(r["depth_in"]) for r in train if r["flooded"] == "1"]))
    for label, features in (("portable", PORTABLE_FEATURES), ("extended", EXTENDED_FEATURES)):
        model = Models(features).fit(train)
        prob, depth = model.predict(test)
        res = evaluate(test, prob, depth, train_pos_median)
        bk = [i for i, r in enumerate(test) if r["in_bushwick_box"]]
        res["bushwick_box"] = evaluate(
            [test[i] for i in bk], prob[bk], depth[bk], train_pos_median
        )
        report["holdout_bushwick_2025_10_30"][label] = res
        if label == "portable":
            joblib.dump(
                {
                    "features": features,
                    "clf": model.clf,
                    "reg": model.reg,
                    "trained_through": "2025-10-29",
                    "row_count": len(train),
                },
                OUT / "flood_depth_model_pre_2025-10-30.joblib",
            )
            save_predictions(test, prob, depth, OUT / "predictions_2025-10-30_portable.csv")
            perm_c = permutation_importance(
                model.clf, matrix(test, features), labels(test)[0],
                scoring="average_precision", n_repeats=5, random_state=SEED,
            )
            pos = labels(test)[0] == 1
            perm_r = permutation_importance(
                model.reg, matrix(test, features)[pos], np.log1p(labels(test)[1][pos]),
                scoring="neg_mean_absolute_error", n_repeats=5, random_state=SEED,
            )
            res["permutation_importance"] = {
                "occurrence_pr_auc_drop": {
                    f: round(float(v), 4)
                    for f, v in sorted(
                        zip(features, perm_c.importances_mean), key=lambda kv: -kv[1]
                    )
                },
                "depth_log_mae_increase": {
                    f: round(float(v), 4)
                    for f, v in sorted(
                        zip(features, perm_r.importances_mean), key=lambda kv: -kv[1]
                    )
                },
            }
        print(f"[2025-10-30 holdout] {label}: {json.dumps(res)[:400]}")

    # ---- Evaluation 2: recent holdout 2026-06-01 .. 2026-11-30 ----
    train = [r for r in rows if r["date_local"] < "2026-06-01"]
    test = [r for r in rows if "2026-06-01" <= r["date_local"] <= "2026-11-30"]
    train_pos_median = float(np.median([float(r["depth_in"]) for r in train if r["flooded"] == "1"]))
    for label, features in (("portable", PORTABLE_FEATURES), ("extended", EXTENDED_FEATURES)):
        model = Models(features).fit(train)
        prob, depth = model.predict(test)
        res = evaluate(test, prob, depth, train_pos_median)
        report["holdout_recent_2026H2"][label] = res
        if label == "portable":
            save_predictions(test, prob, depth, OUT / "predictions_recent_holdout_portable.csv")
        print(f"[2026H2 holdout] {label}: {json.dumps(res)[:300]}")

    # ---- Spatial holdout: 20% of sensors never seen in training (all dates) ----
    rng = np.random.default_rng(SEED)
    sensor_ids = sorted({r["sensor_id"] for r in rows})
    rng.shuffle(sensor_ids)
    held = set(sensor_ids[: max(1, len(sensor_ids) // 5)])
    train = [r for r in rows if r["sensor_id"] not in held]
    test = [r for r in rows if r["sensor_id"] in held]
    train_pos_median = float(np.median([float(r["depth_in"]) for r in train if r["flooded"] == "1"]))
    for label, features in (("portable", PORTABLE_FEATURES), ("extended", EXTENDED_FEATURES)):
        model = Models(features).fit(train)
        prob, depth = model.predict(test)
        res = evaluate(test, prob, depth, train_pos_median)
        res["held_out_sensors"] = len(held)
        report["spatial_holdout"][label] = res
        print(f"[spatial holdout] {label}: {json.dumps(res)[:300]}")

    # ---- Final models on all labelled data ----
    final_portable = Models(PORTABLE_FEATURES).fit(rows)
    final_extended = Models(EXTENDED_FEATURES).fit(rows)
    joblib.dump(
        {
            "portable": {
                "features": PORTABLE_FEATURES,
                "clf": final_portable.clf,
                "reg": final_portable.reg,
            },
            "extended": {
                "features": EXTENDED_FEATURES,
                "clf": final_extended.clf,
                "reg": final_extended.reg,
            },
            "trained_through": "2026-11-30",
            "row_count": len(rows),
        },
        OUT / "flood_depth_model.joblib",
    )
    report["final"] = {
        "trained_rows": len(rows),
        "trained_through": "2026-11-30",
        "artifact": "study/output/ml/flood_depth_model.joblib",
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print("wrote", OUT / "metrics.json")


if __name__ == "__main__":
    main()

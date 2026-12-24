# Floodway-Live validation study: the 30 October 2025 NYC / Bushwick flash flood

This study validates Floodway-Live against a real recent U.S. flood in three steps:

1. **Event + government response** — what happened on 30 Oct 2025 in New York City / Bushwick and how city, state, federal and NWS agencies responded, compared with what Floodway does.
2. **Historical replay** — Floodway's own pipeline (Copernicus GLO-30 terrain, OpenStreetMap roads, its 2-D surface-water solver, hourly overlays, its router) driven by archived reanalysis rainfall, producing depth maps, FloodNet validation and flood-aware routes.
3. **Machine-learning prediction** — a gradient-boosting model trained on 5 years of past FloodNet street-flood events + rain + terrain, applied out-of-sample to the 30 Oct 2025 storm, and used as the hazard layer for routing.

Everything below is produced by scripts in `study/` and reproducible offline from the cached data in `study/data/` and `study/output/`.

---

## 1. The event: 30 October 2025 NYC / Bushwick flash flood

A slow-moving low-pressure system drawing Atlantic moisture stalled over the New York metro area on Thursday 30 October 2025. A band of training thunderstorms produced locally 1–2.5+ inches of rain in a few hours during the afternoon and evening commute, on top of already saturated ground from earlier autumn rain.

### Timeline (local EDT)

| Time (EDT) | What happened |
|---|---|
| Tue 28 – Wed 29 Oct | Forecasts converge on 1–2 in of rain for Thursday afternoon/evening. **NYC Emergency Management issues a Weather Alert (Wed 29 Oct, press release #34-25)** and **activates the City's Flash Flood Emergency Plan**; Governor Hochul urges New Yorkers to prepare. |
| 12:00–15:00 | Rain intensifies. FloodNet street sensors start reporting water. Floodway's replay window (12:00–18:00) covers this period. |
| 15:00–15:13 | First wave of FloodNet street-flood events in Bushwick (8 sensors: Knickerbocker/Hart, Halsey/Throop, Fulton/Malcolm X, Marcy/Hopkins, Marion/Howard, Richardson/N 11th, Wallabout/Throop, Walton/Marcy); across the city 128 FloodNet events are logged that day, 83 of them starting between 19:00 and 19:59 UTC. |
| **15:27 (19:27 UTC)** | **NWS New York (OKX) issues Flash Flood Warning #26** (ETN 26), valid until 17:30 EDT (21:30 UTC), covering nearly all of NYC (except Staten Island) and parts of Westchester. Several Flood Advisories (19:05–23:49 UTC) and an upstate flash-flood warning (Albany, 18:00 EDT) follow. |
| ~16:30 | First fatality: a 39-year-old man is pulled from a flooded basement on Kingston Ave, Prospect Lefferts Gardens, after going in for his dog; FDNY rescue divers recover him; pronounced at Kings County Hospital. |
| ~16:45 | Second fatality: a 43-year-old man found dead in a flooded basement boiler room in Washington Heights. |
| Afternoon–evening | FDNY rescues drivers from submerged vehicles (e.g., Smith St & 9th St, Carroll Gardens). Subway: **G train suspended** between Bedford-Nostrand Av and Court Square (flooding near Greenpoint Ave); 2/5 skipping stops/water at Newkirk Ave; R delays (water on tracks, 86th St Bay Ridge); L delays; C trains removing water at Utica Ave; B/Q delays from a downed tree; LIE flooding; ~500 Staten Island and ~30 Queens outages; **>1,200 U.S. flights cancelled**, NYC airports hardest hit; NYC 311 logs >800 flooding calls. |
| Evening | Rain tapers; no state of emergency and no federal disaster declaration are issued for this event. |

### Records (rain gauges, 30 Oct 2025)

Central Park **1.85 in** (broke the 1917 daily record of 1.64 in), LaGuardia **2.09 in** (broke 1955), JFK ~1.8 in, Newark 1.99 in, White Plains 2.46 in, Teterboro 2.04 in, Fordham 2.34 in, Ozone Park 2.64 in, Sheepshead Bay 2.79 in, Midtown 2.09 in, Prospect Park 1.82 in, Staten Island 2.11 in. Peak wind gusts: JFK 52 mph, Bridgeport 48, LaGuardia and Newark 46, Islip 44.

### How government responded

| Phase | Who | Action |
|---|---|---|
| Preparedness (Wed 29 Oct) | NYC Emergency Management | Weather Alert; **activated the City's Flash Flood Emergency Plan**; forecast 1–2 in, rates briefly 1 in/h; told New Yorkers to avoid flooded roads/subway stations ("Turn around, don't drown"), prepare basement apartments for quick exit, sign up to Notify NYC, **monitor real-time flood sensors at floodnet.nyc**, and: *"If water outside is more than 6 inches deep, it may be too late to evacuate safely. Move to a higher floor immediately… and call 911 if you are in danger."* |
| Preparedness (Thu 30 Oct) | Governor Hochul | Urged New Yorkers to prepare: *"…prepare for the forecasted high-speed wind gusts, heavy rainfall, flooding and possible power outages… text 333111 to check your local forecast"*; 1–2 in expected, up to 2.5 in; gusts 40–50 mph NYC/Long Island; check 511NY.org. *No state of emergency was declared for this storm* (the mid-October state of emergency was for the 12–13 Oct coastal nor'easter). |
| Warning (Thu 15:27) | National Weather Service (OKX) | One Flash Flood Warning (ETN 26, 15:27–17:30 EDT) plus Flood Advisories; disseminated via alerts.weather.gov / cell broadcast / Notify NYC. |
| Response (from ~16:30) | FDNY / NYPD / MTA / NYC Water | Water rescues from cars and basements; subway suspensions and reroutes; pumping; 311 flood calls. |
| Federal | FEMA | **No federal disaster declaration** for this event. The OpenFEMA declarations API returns no NY declaration after 2024-11-15 (disaster 5547, Jennings Creek Fire); the most recent NY major disaster is DR-4839 (Oct 2024 severe storms and flooding). |

### Government response vs. Floodway

| Dimension | Government (as done on 30 Oct 2025) | Floodway-Live |
|---|---|---|
| When information arrives | Forecasts and alerts hours ahead; a single Flash Flood Warning issued **15:27 EDT**, ~27 min before the first flood fatality and at the same hour the first Bushwick sensors flooded. | Hourly depth forecast for each hour of the storm, **plus a trained ML risk estimate** from the storm-day rainfall before/during the event (Section 5–6). |
| Spatial resolution | Area-wide alerts (warning polygon: nearly all NYC); FloodNet gives ~500 point sensors of *observed* water depth. | **30 m grid**, per-road-segment depth; flood-aware vs shortest route with meters, minutes and max depth. |
| What a person gets | "Turn around, don't drown", move to higher ground, call 911; check floodnet.nyc for sensor readings. Which streets are safe is left to the individual at the curb. | **Explicit route choice**: it routes around cells above the cutoff and returns "no route" when the cutoff disconnects the road network — or the least-exposed alternative with its depth. |
| Basement/indoor risk | The two deaths were in **basements**; government messaging explicitly targeted basement-dwelling residents (move up, call 911). | Out of scope: Floodway models streets and open ground, not building interiors. |
| Where the government clearly leads | Real-time observations from FloodNet sensors, emergency dispatch and water rescues, transit operations, phone alerts, human judgment. | Cannot alert, dispatch, or observe in real time; relies on weather models/reanalysis plus static terrain. |

**Reading:** Floodway complements rather than replaces the government response. The warning was timely and the emergency plan was activated, but the street-level decision ("which way is passable right now") is left to residents; that is exactly the layer Floodway adds. Its own gap is resolution and physics: a 30 m DSM cannot resolve the curb, catch-basin and basement-stair micro-topography where the real flooding and deaths occurred.

---

## 2. Historical replay (Floodway's own physics pipeline)

Script: `study/replay_bushwick.py` (driven by `study/weather_archive.py`).

- **Area:** 5 km × 5 km centred on Knickerbocker Ave / Hart St, Bushwick (40.7015, −73.9230); grid 169 × 169 at 30 m; 28,078 active cells; 17,439 OSM road features.
- **Terrain:** public Copernicus GLO-30 DSM (cached GeoTIFF downloaded from the public AWS COG bucket).
- **Rain:** Open-Meteo Historical Weather API (ERA5 reanalysis) hourly precipitation at the area centre.
- **Model settings:** Floodway's own `run_forecast_simulation` — 6 simulated hours (12:00–18:00 local), infiltration 0 (impervious assumption), closed boundaries, no storm-drain or tide/river terms; buildings mask empty (`streets_only=True`).
- **Mass balance check:** max |error| 6.6 × 10⁻⁹ m³; total rainfall volume 528,147 m³.

### Archive hourly rain used (mm, hour ending local)

| Hour ending | 13:00 | 14:00 | 15:00 | 16:00 | 17:00 | 18:00 |
|---|---|---|---|---|---|---|
| mm | 7.3 | 3.6 | 6.1 | 3.0 | 0.8 | 0.1 |

Note: gridded reanalysis smooths the storm — 20.9 mm over these six hours, 40.0 mm for the local day at the nearest 7×8 km grid point — versus 1.85–2.8 in (47–71 mm) at city rain gauges.

### Simulated depth evolution

| Hour ending (local) | Max (cm) | p99 (cm) | p95 (cm) | cells > 5 cm | cells > 15 cm | cells > 30 cm |
|---|---|---|---|---|---|---|
| 12:00 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| 13:00 | 40.9 | 11.9 | 4.7 | 1,299 | 131 | 13 |
| 14:00 | 74.3 | 20.4 | 7.8 | 1,945 | 549 | 81 |
| 15:00 | 108.4 | 31.2 | 12.4 | 2,413 | 1,114 | 315 |
| 16:00 | 131.9 | 37.2 | 15.1 | 2,567 | 1,415 | 486 |
| 17:00 | 143.0 | 39.5 | 16.1 | 2,622 | 1,522 | 549 |
| 18:00 | 145.8 | 40.3 | 16.2 | 2,642 | 1,546 | 564 |

Maps: `study/output/replay/depth_hour_12.png` … `depth_hour_18.png`, `terrain.png`.

### Validation against FloodNet sensors inside the replay window (8 sensors)

| Sensor | Observed max (in) | Observed (cm) | Modeled max (cm) |
|---|---|---|---|
| BK – Fulton St / Malcolm X Blvd | 15.63 | 39.7 | 78.0 |
| BK – Wallabout St / Throop Ave | 18.11 | 46.0 | 55.8 |
| BK – Marion St / Howard Ave | 2.01 | 5.1 | 41.6 |
| BK – Halsey St / Throop Ave | 16.61 | 42.2 | 29.3 |
| BK – Knickerbocker Ave / Hart St | 22.76 | 57.8 | 21.0 |
| BK – Marcy Ave / Hopkins St | 7.17 | 18.2 | 0.6 |
| BK – Walton St / Marcy Ave | 12.56 | 31.9 | 0.3 |
| BK – Richardson St / N 11th St | 10.71 | 27.2 | 0.1 |

Metrics (`study/output/replay/floodnet_metrics.json`): observed mean 33.5 cm, modeled mean 28.3 cm, bias −5.2 cm, **MAE 26.3 cm vs 33.5 cm for a "no flooding" baseline**, Pearson r = 0.22, Spearman ρ = 0.29; 7/8 sensors observed ≥ 15 cm, 5/8 modeled ≥ 15 cm, 4/8 both. The physics model gets the timing (first water at 13:00–14:00, peaking 16:00–18:00) and the area of inundation right, and puts ~30–78 cm of water on the 4 sensors sitting in the lowest modeled cells, but misses three sensors that flooded on higher, locally ponding streets and overpredicts one. That is the expected limit of a 30 m DSM with no drainage network.

### Flood-aware routes (physics replay)

Pins: **A** north (Grand St / Metropolitan Ave area, East Williamsburg; 40.7125, −73.9500) → **B** south (Broadway near Bushwick Ave; 40.6940, −73.9235). "Hour" = hours after the 12:00 local start; thresholds are the router's depth cutoff. `study/output/replay/routes.json`, maps `route_{mode}_h{hour}_t{threshold}.png`.

| Hour ending | Mode | Cutoff | Flood-aware | Shortest | Blocked / unknown segments |
|---|---|---|---|---|---|
| 13:00 | vehicle | 15 cm | 3,740 m, 7 min, max depth 10.1 cm | 3,557 m, 7 min, 10.1 cm | 253 / 1,001 |
| 14:00 | vehicle | 15 cm | 4,521 m, 9 min, 14.2 cm | 4,464 m, 9 min, 13.4 cm | 1,147 / 1,001 |
| 15:00 | vehicle | 15 cm | **no route** (network disconnected) | — | 2,212 / 1,001 |
| 15:00 | vehicle | 30 cm | 3,740 m, 7 min, 26.4 cm | 3,557 m, 7 min, 26.4 cm | 614 / 1,001 |
| 16:00 | vehicle | 30 cm | 4,127 m, 8 min, 28.0 cm | 3,646 m, 7 min, 29.8 cm | 988 / 1,001 |
| 13:00 | walking | 15 cm | 3,870 m, 52 min, 6.2 cm | 3,490 m, 47 min, 14.6 cm | 692 / 1,646 |
| 14:00 | walking | 15 cm | 3,903 m, 52 min, 11.1 cm | 3,668 m, 49 min, 13.5 cm | 3,340 / 1,646 |
| 15:00 | walking | 15 cm | 4,196 m, 56 min, 5.0 cm | 3,748 m, 50 min, 14.8 cm | 6,585 / 1,646 |
| 16:00 | walking | 15 cm | 4,320 m, 58 min, 2.2 cm | 4,155 m, 55 min, 14.7 cm | 8,057 / 1,646 |

What the replay shows: at 14:00–15:00 the simulated water disconnects the road network for cars at the 15 cm cutoff, so the planner refuses a route rather than sending a vehicle through it; at the 30 cm cutoff it returns a route that still crosses 26–30 cm of water. For walking at 15 cm a longer (by 150–420 m) but much drier detour always exists (max depth 2–11 cm vs 13–15 cm for the shortest path). This reproduces the real outcome qualitatively: streets in Bushwick became impassable for vehicles at the peak, while pedestrians still had wet routes.

---

## 3. Machine learning: predicting flood occurrence and depth on new data

Scripts: `study/fetch_rain_grid.py`, `study/terrain_features.py`, `study/ml_dataset.py`, `study/ml_train.py`, `study/ml_predict_routes.py`.

### Data and features

- **Labels:** NYC FloodNet street-flooding events (3,829 events, 2020-11 to 2026-11) and 496 sensors. One row per sensor and local day: **positives** = days with a FloodNet event (max depth in inches); **negatives** = days with ≥ 10 mm local-day rain and no FloodNet event on that sensor.
- **Dataset:** 40,592 rows, **3,267 positives**, 37,325 negatives (`study/data/ml_samples.csv`).
- **Rain:** a 56-point grid over NYC (7 × 8 points, ~7 km spacing), hourly ERA5 precipitation 2020-01-01 → 2026-12-21 (`study/data/rain_grid.npz`); each sensor uses its nearest point. 16 rain features: totals over 1/2/3/6/12/24/72 h ending at event time, max 1 h and 3 h within 6/24 h, wet hours, plus whole-local-day rain, day max 1 h/3 h and previous-day rain.
- **Terrain:** Copernicus GLO-30 (NYC extent): elevation, slope, 240 m relative elevation (`rel_elev_mean_m`), height above local 510 m minimum (`above_local_min_m`).
- **Feature sets:** `portable` = 16 rain + 4 terrain = 20 features (computable on any 30 m cell); `extended` = portable + `tidally_influenced` and `lowest_point_delta_in` (sensor-site metadata only).
- **Models:** `HistGradientBoostingClassifier` (max_iter 300, lr 0.06, leaves 31, min leaf 20, l2 1.0, `class_weight="balanced"`) for occurrence; `HistGradientBoostingRegressor` on log1p(depth) fit on flooded rows only (max_iter 400, lr 0.05, leaves 31, min leaf 20, l2 1.0); seed 42.

### Evaluation

| Split | Test rows (flooded) | Model | ROC AUC | PR AUC | F1 @0.5 | Precision @0.5 | Recall @0.5 | Top-10% precision | Top-10% recall |
|---|---|---|---|---|---|---|---|---|---|
| **30 Oct 2025 holdout** (train < 30 Oct 2025) | 351 (126), base rate 0.36 | portable | 0.707 | 0.615 | 0.17 | 0.80 | 0.095 | 0.83 | 0.23 |
| | | extended | 0.727 | 0.646 | 0.16 | 0.85 | 0.087 | 0.86 | 0.24 |
| **2026 H2 holdout** (train < 1 Jun 2026) | 12,904 (1,132), base rate 0.088 | portable | **0.932** | **0.803** | **0.737** | 0.82 | 0.67 | 0.65 | 0.75 |
| | | extended | 0.923 | 0.787 | 0.725 | 0.78 | 0.68 | 0.63 | 0.72 |
| **Spatial holdout** (20% of sensors unseen, all dates) | 7,832 (607), base rate 0.078 | portable | **0.976** | **0.933** | **0.869** | 0.85 | 0.89 | 0.72 | 0.93 |
| | | extended | 0.981 | 0.936 | 0.878 | 0.87 | 0.89 | 0.71 | 0.92 |

Depth given flooding (portable model):

| Split | n | MAE (in) | Baseline MAE (train median) | RMSE (in) | R² | R² log1p | Spearman | Predicted mean (in) | Observed mean (in) |
|---|---|---|---|---|---|---|---|---|---|
| 30 Oct 2025 | 126 | 4.72 | 4.72 | 6.57 | −0.25 | −0.26 | 0.30 | 4.22 | 7.51 |
| 2026 H2 | 1,132 | 3.72 | 3.66 | 5.89 | −0.03 | −0.08 | 0.21 | 3.96 | 5.54 |
| Spatial | 607 | 2.34 | 2.62 | 3.47 | 0.16 | 0.06 | 0.33 | 4.02 | 4.20 |

Permutation importance on the 30 Oct holdout (portable): occurrence — `rain_1h_mm` 0.159 PR-AUC drop, `day_rain_mm` 0.048, `elevation_m` 0.047, `above_local_min_m` 0.017, `max_3h_6h_mm` 0.012; depth — `day_rain_mm` 0.051 log-MAE increase, `max_1h_24h_mm` 0.004, `rain_1h_mm` 0.003.

**Honest reading of these numbers:**

- **Where the model is strong:** on the recent 2026 H2 holdout (nearly a year of unseen data, including 504 non-tidal rain-driven floods) and on sensors never seen in training, it ranks flooded vs. dry sensor-days well (AUC 0.93 / 0.98; F1 0.74 / 0.87). The *spatial* holdout confirms the portable features generalise to new locations, not just new dates.
- **Where it is weak:** the **30 Oct 2025 event itself** is an out-of-distribution record storm for a model trained through 29 Oct 2025. The pre-event training set (20,887 rows, 1,509 positives) is **86% tidally-influenced sensors**, and non-tidal rain-driven positives are scarce: 212 non-tidal positives in 15,728 non-tidal rows (68 with ≥ 25 mm day rain). So the model **ranks** Bushwick sensibly (box AUC 0.875, 8 flooded in 17 sensors, top-10% precision 1.0) but is badly **under-confident**: mean P(flood) on the 126 flooded sensors is 0.13 (0.029 on dry), no sensor reaches 0.5, and F1@0.5 is 0.17. Recall at the 0.5 cutoff is 9.5%.
- **Depth is the weakest target:** R² is ≈ 0 on temporal holdouts, MAE equals the median baseline on 30 Oct, and 30 Oct predicted depths (mean 4.2 in) underestimate observed (7.5 in); Spearman 0.2–0.3. Predicting point depth from 7 km rain and 30 m terrain is hard; predicted depths should be read as relative severity, not forecasts of a specific sensor's depth.
- **Label caveats:** negatives are rain days without a FloodNet event (small floods may go unrecorded); sensors are not spatially uniform and tidal sites dominate history; day-level features use the whole storm-day rainfall (a hindcast/"given the day's rain" setup).
- **Rain caveats:** the reanalysis grid smooths the storm (Bushwick 40 mm/day vs 47–71 mm at gauges), so the model never sees the true peak intensity.

Reproduce: `python -m study.ml_dataset` (rebuilds `ml_samples.csv`), `python -m study.ml_train` (writes `metrics.json`, `flood_depth_model.joblib` trained through 2026-11-30, `flood_depth_model_pre_2025-10-30.joblib` trained through 29 Oct 2025, and prediction CSVs).

### Out-of-sample predictions on Bushwick, 30 Oct 2025

Saved per-sensor predictions: `study/output/ml/predictions_2025-10-30_portable.csv`; validation summary: `study/output/ml/ml_validation.json`. In the Bushwick box (17 sensors, 8 flooded):

| Sensor | Flooded | Observed (in) | P(flood) | Pred. depth (in) |
|---|---|---|---|---|
| BK – Walton St / Marcy Ave | 1 | 12.56 | 0.0397 | 4.40 |
| BK – Wallabout St / Throop Ave | 1 | 18.11 | 0.0342 | 4.40 |
| BK – Marcy Ave / Hopkins St | 1 | 7.17 | 0.0246 | 3.51 |
| BK – Knickerbocker Ave / Hart St | 1 | 22.76 | 0.0186 | 3.15 |
| BK – Marcy Ave / Flushing Ave | 0 | 0 | 0.0103 | 3.01 |
| BK – Wallabout St / Harrison Ave | 0 | 0 | 0.0091 | 3.10 |
| BK – Halsey St / Throop Ave | 1 | 16.61 | 0.0086 | 2.86 |
| BK – Marion St / Howard Ave | 1 | 2.01 | 0.0080 | 4.49 |
| BK – Fulton St / Malcolm X Blvd | 1 | 15.63 | 0.0060 | 4.14 |
| BK – Tompkins Ave / Fulton St | 0 | 0 | 0.0044 | 4.42 |
| BK – Richardson St / N 11th St | 1 | 10.71 | 0.0041 | 9.21 |
| … 6 more dry sensors | 0 | 0 | 0.0020–0.0036 | 2.58–5.07 |

The four flooded sensors at the top of the list (Walton/Marcy, Wallabout/Throop, Marcy/Hopkins, Knickerbocker/Hart) justify the 0.875 AUC in the box, but three dry sensors interleave with the flooded ones and absolute probabilities are an order of magnitude too low for this record event.

---

## 4. ML-driven routes (prediction → hazard layer → routing)

Script: `study/ml_predict_routes.py`. The pre-event portable model (trained only through 29 Oct 2025) is applied to every active 30 m cell of the replay grid:

1. **Features per cell:** terrain from `grid_terrain_features` on the replay DEM; rain features as of **15:00 EDT (19:00 UTC)** — the modal FloodNet event start hour, matching training alignment — from the nearest of the two rain grid points covering the 5 km area (south point: 40 mm day rain, 17.3 mm in 6 h, max 7.3 mm/h, max 3 h 17.0 mm; north point: 31.5 mm day, 13.4 mm max 3 h).
2. **Prediction:** P(flood) and predicted conditional depth per active cell.
3. **Risk field:** cells with **P(flood) ≥ 0.03** (top 1.6% of the 28,078 active cells — 454 cells) carry the predicted conditional depth as the routing hazard (median 8.5 cm, p10–p90 6.5–12.9 cm); all other cells are 0. A cell-wise expected depth (P × depth) would be < 2 in everywhere because of the model's low probabilities on this out-of-sample event, so classification-then-depth is used instead.
4. **Routing:** Floodway's `compare` on that single-hour scenario, pins A → B.

| Mode | Cutoff | Flood-aware | Shortest | Blocked / unknown segments |
|---|---|---|---|---|
| vehicle | 10 cm | 3,717 m, 7 min, **max depth 0.0 cm** | 3,557 m, 7 min, 9.1 cm | 103 / 1,001 |
| vehicle | 15 cm | 3,717 m, 7 min, 0.0 cm | 3,557 m, 7 min, 9.1 cm | 38 / 1,001 |
| walking | 10 cm | 3,658 m, 49 min, 0.0 cm | 3,490 m, 47 min, 8.6 cm | 291 / 1,646 |
| walking | 15 cm | 3,658 m, 49 min, 0.0 cm | 3,490 m, 47 min, 8.6 cm | 117 / 1,646 |

Outputs: `study/output/ml/ml_routes.json`, `ml_prediction_2025-10-30_grid.npz` (probability, depth and risk rasters), `risk_map_2025-10-30.png`, `ml_route_{mode}_t{threshold}.png`.

**Comparison with the physics replay:**

- Both approaches produce the same qualitative decision: the ML risk cells lie across the direct (shortest) path near pin A, so the flood-aware route detours north and then south (3,717 m vs 3,557 m, +160 m / +2 min) to stay on unflagged cells, while the shortest path crosses 8.6–9.1 cm of predicted water.
- Where they differ is illuminating. The ML risk field concentrates on the **lowest-lying western/southern fringe** of the grid (the Wallabout/Navy Yard side, where `rel_elev_mean_m` and `above_local_min_m` mimic the low tidal sites that dominate training), whereas the physics solver floods the whole low-lying drainage network including the Bushwick interior. That reflects the training bias: the classifier's notion of "flood-prone" is a low relative-elevation site, not a street-drainage network.
- The ML routing hazard is also milder than the physics field: flagged cells carry 6.5–12.9 cm median 8.5 cm vs 26–30 cm water on the physics routes at peak. This is consistent with the model's under-confidence on the record event (Section 3), not evidence that flooding was mild. Calibrating the classifier's probabilities on a recent storm-inclusive period, or blending the ML risk with the physics depth layer, would be the natural next step.

### View the scenarios in the web app

Both 30 Oct 2025 scenarios are built into the Floodway website (`historical_scenarios.py`, `planner_ui.py`, `server.py`), which serves the cached study artifacts from `study/output/`:

1. Start Floodway (`Start-Floodway.bat`, or `.venv\Scripts\python.exe app.py`) and open http://127.0.0.1:8502.
2. In **Route planner**, click **Weather · Live forecast** under Walking / Driving and choose **30 Oct 2025 · Bushwick storm replay** (physics flood depths, six hourly frames 12:00–18:00 EDT, orange labels = FloodNet observed maxima) or **30 Oct 2025 · ML flood-risk prediction** (out-of-sample risk cells). **Load scenario** fits the map to the 5 km Bushwick square.
3. The replay loads at the dry 12:00 start and auto-plays the storm to 18:00 in 15-minute steps (linear interpolation between the hourly physics depth fields, ≈12 s, loops until you click the map). The blue water layer is real modeled data, not random: it is rendered from the cached replay depths in `study/output/replay/scenario.npz`, which `study/replay_bushwick.py` produced by driving the shallow-water solver with ERA5 archive rainfall over the Copernicus GLO-30 terrain (orange labels are FloodNet observed sensor maxima). The layer shows connected pools of modeled water (≥3 cm, at least 4 adjacent cells) softened into continuous bodies, darker blue = deeper; isolated shallow single cells are hidden as display noise and route decisions still use the native cell depths. Use the play/pause button or drag the slider to scrub to any 15-minute time; the clock, rain total and depth layer follow. Choose any start **A** and destination **B** inside the dotted square (click the map or use the magnifier/coordinate dialog), pick Walking or Driving, set the depth cutoff via the sliders button, then **Compare routes**. Routes are recomputed for the displayed time whenever you pause, pick pins, change mode/cutoff or scrub the slider; while the clock plays with both pins set, the route line and options refresh at every 15-minute step (the road network is parsed once and depth sampling is vectorized, so each step takes about 0.1 s instead of several seconds); a pin inside deep water is reported with its modeled depth (e.g. "Point A exceeds the 15 cm depth cutoff (41 cm of modeled water here)"). The weather button on the timeline opens scenario details (rainfall bars, FloodNet check, ML model info).
4. Switching the weather scenario keeps valid pins and re-routes them; the live forecast flow is unchanged (hourly playback, and with both pins set the route refreshes at each forecast hour as well).

---

## 5. Limitations and next steps

- **Physics replay:** no storm-drain/sewer network, infiltration 0, closed boundaries (water cannot leave), no tide/river inflow, no buildings mask (`streets_only=True`), 30 m DSM smooths curbs/catch basins/basement stairs; ERA5 reanalysis smooths the rain peak. The replay therefore gets timing and broad area right but misses street-scale ponding (3 of 8 sensors) and overpredicts one sensor.
- **ML:** tidal-sensor dominance in history, few non-tidal rain-driven positives before 2025, under-confidence on out-of-distribution storms, weak absolute depth regression, coarse 7 km rain grid, whole-day features (hindcast). Improving it needs more non-tidal training events (2025–26 are now better represented), gauge/bias-corrected rainfall, and finer terrain derivatives (e.g., street-level depression/flow accumulation).
- **Routing:** the depth cutoff is a user choice, not a calibrated vehicle-safety threshold; unknown-terrain segments (~1,000–1,600 road edges outside the active grid) are dropped conservatively; the vehicle graph can disconnect at peak (which is a valid "no route" answer).
- **Product:** Floodway does not (yet) ingest real-time FloodNet observations or issue alerts; it is a routing/planning layer that complements official warnings.

## 6. Reproduce

```bash
# Physics replay (cached scenario reused unless --force)
python -m study.replay_bushwick
python -m study.replay_routes

# Rain grid (long, rate-limited; only if study/data/rain_grid.npz is missing)
python -m study.fetch_rain_grid

# ML dataset, training/evaluation, and ML-driven routing
python -m study.ml_dataset
python -m study.ml_train
python -m study.ml_predict_routes
```

Dependencies: project `.venv` with `scikit-learn`, `joblib`, `scipy`, `numpy`, `rasterio`, `pyproj`, `affine`, `pillow`, plus the project's own `urban_flood_twin`. Network calls (Open-Meteo, Overpass, Copernicus AWS, NYC Open Data, IEM) are only needed on a cold cache; all data used here is stored under `study/data/` and `study/data/cache/`.

## 7. Data credits

- **FloodNet** (NYC Office of Technology and Innovation / NYU / CUNY): street-flood events and sensor metadata via NYC Open Data (`aq7i-eu5q`, `kb2e-tjy3`) and floodnet.nyc.
- **Open-Meteo** Historical Weather API (ERA5 reanalysis) and live forecast API.
- **Copernicus DEM GLO-30** public COG bucket (`copernicus-dem-30m.s3.amazonaws.com`).
- **OpenStreetMap** contributors (roads via Overpass).
- **Iowa Environmental Mesonet** NWS watch/warning shapefile (Flash Flood Warning ETN 26).
- **OpenFEMA** Disaster Declarations Summaries API.
- News/official sources for the event and response: NYC Emergency Management press release #34-25 (29 Oct 2025); governor.ny.gov; Hudson Valley Post (30 Oct 2025); ABC News (31 Oct 2025); NY1 (30 Oct 2025); PIX11; NBC New York; New York Daily News (all accessed 23 Dec 2026).

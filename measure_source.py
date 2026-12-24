"""Reproducible, conservative byte count for the live planner and flood demo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "urban_flood_twin"
live = [ROOT / name for name in ("app.py", "server.py", "planner_ui.py", "demo_ui.py")]
live += [
    PKG / "optimization/road_points.py",
    PKG / "riverton.py",
    PKG / "experiment.py",
    PKG / "planner.py",
    PKG / "optimization/evacuation.py",
]
live += [
    PKG / "environment" / (name + ".py")
    for name in (
        "cities",
        "city_data",
        "data_cache",
        "geospatial_data",
        "global_monitor",
        "location_search",
        "terrain_provider",
        "tile_reader",
        "weather",
    )
]
live += [
    PKG / "analysis" / (name + ".py")
    for name in ("forecast_simulation", "terrain_analysis")
]
live += list((PKG / "simulation").glob("*.py"))
other = [
    ROOT / name
    for name in (
        "assets/style.css",
        "assets/mark.svg",
        "Start-Floodway.bat",
        "Start-Flood-Demo.bat",
        "Dockerfile",
    )
]
# Count entire lines containing browser callbacks or icon expressions as JS.
js = sum(
    len(line)
    for module in ("planner_ui.py", "demo_ui.py")
    for line in (ROOT / module).read_bytes().splitlines(keepends=True)
    if b"emitEvent" in line or b"L.divIcon" in line
)
# Count the entire map illustration function as non-Python, including its
# Python geometry calculations. Generated files are not counted a second time.
svg = (PKG / "riverton.py").read_bytes().split(b"def illustration():")[1]
python_size = sum(p.stat().st_size for p in live) - js - len(svg)
total = python_size + js + len(svg) + sum(p.stat().st_size for p in other)
print(
    f"{python_size:,} Python bytes / {total:,} authored runtime source bytes = {100 * python_size / total:.2f}% Python"
)

"""Produce flood-aware and shortest routes for the 30 Oct 2025 Bushwick replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from study.replay_bushwick import OUT, build_replay
from urban_flood_twin.planner import compare, overlay

PINS = {
    "A": {
        "label": "North pin (Grand St / Metropolitan Ave area, East Williamsburg)",
        "lat": 40.7125,
        "lon": -73.9500,
    },
    "B": {
        "label": "South pin (Broadway near Bushwick Ave, Bushwick)",
        "lat": 40.6940,
        "lon": -73.9235,
    },
}

SCENARIOS = [
    {"hour": 1, "mode": "vehicle", "threshold_cm": 15},
    {"hour": 2, "mode": "vehicle", "threshold_cm": 15},
    {"hour": 3, "mode": "vehicle", "threshold_cm": 15},
    {"hour": 3, "mode": "vehicle", "threshold_cm": 30},
    {"hour": 4, "mode": "vehicle", "threshold_cm": 30},
    {"hour": 1, "mode": "walking", "threshold_cm": 15},
    {"hour": 2, "mode": "walking", "threshold_cm": 15},
    {"hour": 3, "mode": "walking", "threshold_cm": 15},
    {"hour": 4, "mode": "walking", "threshold_cm": 15},
]


def draw_map(scenario: dict, background: bytes, bounds, path: Path) -> None:
    image = Image.open(__import__("io").BytesIO(background)).convert("RGBA")
    scale = 4
    image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
    west, south, east, north = bounds
    draw = ImageDraw.Draw(image)

    def project(lon: float, lat: float) -> tuple[float, float]:
        x = (lon - west) / (east - west) * image.width
        y = (north - lat) / (north - south) * image.height
        return x, y

    colors = {"Shortest": (255, 140, 0, 255), "Flood-aware": (23, 91, 236, 255), "Shared route": (23, 91, 236, 255)}
    result = scenario
    for option in result.get("options", []):
        points = [project(lon, lat) for lat, lon in option["coords"]]
        color = colors.get(option["title"], (0, 0, 0, 255))
        dashed = option["title"] == "Shortest" and len(result.get("options", [])) > 1
        width = 7 if option["title"] != "Shortest" or len(result["options"]) == 1 else 5
        if dashed:
            for i in range(0, len(points) - 1, 2):
                draw.line(points[i : i + 2], fill=color, width=width)
        else:
            draw.line(points, fill=color, width=width, joint="curve")
    for letter, color in (("A", (17, 122, 63, 255)), ("B", (190, 30, 45, 255))):
        pin = PINS[letter]
        x, y = project(pin["lon"], pin["lat"])
        r = 14
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255, 255), width=3)
        draw.text((x - 4, y - 6), letter, fill=(255, 255, 255, 255))
    image.save(path)


def run() -> dict:
    area, meta = build_replay()
    start = (PINS["A"]["lat"], PINS["A"]["lon"])
    end = (PINS["B"]["lat"], PINS["B"]["lon"])
    output = {
        "event": "30 October 2025 NYC / Bushwick flash flood (historical replay)",
        "pins": PINS,
        "notes": (
            "hour is hours after the simulated 12:00 local start; hour_ending_local is the "
            "local clock time at the end of each simulated hour. Thresholds are the app's "
            "depth cutoff in cm. Empty options with a note mean the router found no "
            "continuous path under that cutoff."
        ),
        "scenarios": [],
    }
    background_cache: dict[int, tuple] = {}
    for spec in SCENARIOS:
        hour = spec["hour"]
        try:
            result = compare(
                area, hour, spec["mode"], spec["threshold_cm"], start, end
            )
            options = result["options"]
            note = None if options else "No simulated route: the depth cutoff disconnects the road network near this pin."
        except ValueError as error:
            result = {"blocked": None, "unknown": None, "unsampled": None}
            options = []
            note = str(error)
        scenario = {
            **spec,
            "hour_ending_local": f"{12 + hour:02d}:00",
            "options": options,
            "blocked_segments": result.get("blocked"),
            "unknown_segments": result.get("unknown"),
            "note": note,
        }
        output["scenarios"].append(scenario)
        summary = [
            f"{o['title']}: {o['meters']} m, {o['minutes']} min, max depth {o['depth']} cm"
            for o in options
        ]
        print(
            f"hour {hour} ({12 + hour:02d}:00) {spec['mode']:7s} cutoff {spec['threshold_cm']}cm: "
            + ("; ".join(summary) if summary else note)
        )
        if hour not in background_cache:
            background_cache[hour] = overlay(area, "depth", hour)
        bounds, png = background_cache[hour]
        draw_map(
            scenario,
            png,
            bounds,
            OUT / f"route_{spec['mode']}_h{hour}_t{spec['threshold_cm']}.png",
        )
    (OUT / "routes.json").write_text(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    sys.exit(0 if run() else 0)

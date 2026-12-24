"""Fictional, metric map. Its road graph and cartography share one geometry."""

from datetime import datetime, timezone
from math import cos, sin
from pathlib import Path

import numpy as np
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

from urban_flood_twin.analysis.forecast_simulation import run_forecast_simulation
from urban_flood_twin.analysis.terrain_analysis import AnalysisGrid
from urban_flood_twin.environment.weather import HourlyForecast, WeatherForecast

SAMPLE = Path(__file__).resolve().parents[1] / "data/sample/riverton.npz"
RAIN = (8, 16, 24, 12, 6, 2)
W, H = 4200, 3300
geo = Transformer.from_crs(3857, 4326, always_xy=True)


def lonlat(x, y):
    return list(geo.transform(x, H - y))


def river(x):
    return (
        2100
        + 230 * np.sin((x - 1270) / 385)
        + 50 * np.sin(x / 165)
        - 0.115 * (x - 2100)
    )


def grid():
    y, x = (np.indices((110, 140)) + 0.5) * 30
    # Broad floodplain, a few local depressions and uneven ground.
    z = 25 + abs(y - river(x)) * 0.003 + 0.18 * np.sin(x / 215 + y / 265)
    for cx, cy, w, h, d in [
        (2050, 1560, 390, 280, 1.55),
        (970, 1050, 360, 180, 1.65),
        (2950, 1660, 240, 250, 1.2),
        (2360, 590, 260, 175, 1.35),
        (1560, 2750, 420, 250, 1.42),
        (3310, 1010, 170, 330, 1.1),
    ]:
        z -= d * np.exp(-(((x - cx) / w) ** 2) - ((y - cy) / h) ** 2)
    z += gaussian_filter(np.random.default_rng(73).normal(size=z.shape), 1.65) * 0.23
    return AnalysisGrid(
        z,
        np.ones_like(z, dtype=bool),
        from_origin(0, H, 30, 30),
        "EPSG:3857",
        30,
        (*lonlat(0, H), *lonlat(W, 0)),
        "EPSG:3857",
        30,
    )


def point(i, j):
    u, v = i * 131, j * 110
    a = 0.23 - 0.42 / (1 + np.exp(-u / 230))
    return (
        2100 + u * cos(a) - v * sin(a) + 37 * sin(v / 260 + u / 430),
        1530 + u * sin(a) + v * cos(a) + 45 * sin(u / 250 - v / 460),
    )


def name(index, horizontal):
    streets = [
        "Lake",
        "Alder",
        "Summit",
        "Hill",
        "Maple",
        "Cedar",
        "Grant",
        "Spring",
        "Laurel",
        "Garden",
        "Union",
        "Forest",
        "Queen",
        "Bell",
        "Oak",
        "Market",
        "Park",
        "River",
        "Harbor",
        "Water",
        "Church",
        "Elm",
        "South",
        "Station",
        "King",
        "Sunset",
        "Ash",
        "Silver",
        "Mill",
    ]
    avenues = [
        "Castle",
        "Quarry",
        "Clay",
        "Ridge",
        "Olive",
        "Victoria",
        "Linden",
        "Wood",
        "West",
        "Lakeview",
        "Pearl",
        "Main",
        "Pine",
        "Elmwood",
        "Willow",
        "Orchard",
        "Brook",
        "Grand",
        "Museum",
        "Taylor",
        "Central",
        "College",
        "Valley",
        "East",
        "High",
        "Rose",
        "Essex",
        "North",
        "Beacon",
    ]
    return (streets if horizontal else avenues)[(index + 14) % len(streets)] + (
        " Street" if horizontal else " Avenue"
    )


def segments():
    for i in (-2, -1):
        yield (
            (i, -i),
            (i + 1, -i - 1),
            point(i, -i),
            point(i + 1, -i - 1),
            "Broadway",
            True,
        )
    for j in range(-20, 21):
        for i in range(-21, 22):
            for horizontal in (True, False):
                end = i + int(horizontal), j + int(not horizontal)
                a, b = point(i, j), point(*end)
                if max(a[0], b[0]) < -250 or min(a[0], b[0]) > W + 250:
                    continue
                if max(a[1], b[1]) < -250 or min(a[1], b[1]) > H + 250:
                    continue
                if (
                    min(abs(y - river(x)) for x, y in (a, b)) < 110
                    or (a[1] - river(a[0])) * (b[1] - river(b[0])) < 0
                ):
                    continue
                index = j if horizontal else i
                major = index % 4 == 0
                if not major and (
                    (i * 17 + j * 31 + int(horizontal) * 7) % 13 in (0, 1)
                ):
                    continue
                yield (i, j), end, a, b, name(index, horizontal), major


def roads():
    features = []
    for p, q, a, b, label, major in segments():
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "osm_node_ids": [i * 1000 + j for i, j in (p, q)],
                    "highway": "residential",
                    "name": label,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [lonlat(*a), lonlat(*b)],
                },
            }
        )
    return {"features": features, "type": "FeatureCollection"}


def places():
    return [
        {"name": name, "pos": lonlat(*point(i, j))[::-1]}
        for name, i, j in [
            ("Market Square", -5, 5),
            ("Hillcrest School", 5, -3),
            ("Riverton Library", -3, -3),
            ("Central Station", 1, 1),
            ("West Park", -8, -2),
            ("Grand Theater", 3, 0),
            ("North Commons", 0, -6),
            ("East Gardens", 8, -1),
        ]
    ]


def regenerate():
    forecast = WeatherForecast(
        0,
        0,
        "UTC",
        datetime.now(timezone.utc),
        "2026-01-01T00:00",
        {},
        tuple(
            HourlyForecast(f"2026-01-01T{h:02}:00", r, r, None, 18, 63, 5)
            for h, r in enumerate(RAIN, 1)
        ),
        (),
        "Fictional storm",
    )
    simulation = run_forecast_simulation(
        grid(), forecast, len(RAIN), progress=lambda h: print(h, flush=True)
    )
    result = simulation.result
    print(result.times_s, result.mass_balance_error_m3[-1])
    np.savez_compressed(
        SAMPLE, depth=result.water_depth_m[::2].astype("float32"), rain=RAIN
    )


if __name__ == "__main__":
    regenerate()


def illustration():
    """Map in the same projected coordinates as the routing network."""
    import math
    import random

    rnd = random.Random(17)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#eff0eb"/>',
    ]
    add = parts.append
    for i in range(-18, 18):
        for j in range(-17, 18):
            corners = [point(i + a, j + b) for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]]
            x, y = corners[0]
            if (
                y > H + 200
                or x > W + 200
                or y < -200
                or x < -200
                or abs(y - river(x)) < 128
            ):
                continue
            park = (i * 19 + j * 13) % 17 in {0, 5} or (i, j) in {
                (-8, -2),
                (-7, -2),
                (7, -1),
            }

            def pos(u, v, corners=corners):
                coefs = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v]
                return ",".join(
                    str(round(sum(k * a for k, a in zip(coefs, axis))))
                    for axis in zip(*corners)
                )

            if park:
                add(
                    '<polygon points="'
                    + " ".join(pos(a, b) for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)])
                    + '" fill="#c5e2c4"/>'
                )
                for _ in range(6):
                    xx, yy = pos(
                        rnd.uniform(0.12, 0.88), rnd.uniform(0.12, 0.88)
                    ).split(",")
                    add(f'<circle cx="{xx}" cy="{yy}" r="8" fill="#aed6b1"/>')
            else:
                for u in (0.11, 0.54):
                    for v in (0.12, 0.55):
                        w = rnd.uniform(0.21, 0.34)
                        h = rnd.uniform(0.19, 0.33)
                        if rnd.random() < 0.13:
                            continue
                        coords = " ".join(
                            pos(a, b)
                            for a, b in [(u, v), (u + w, v), (u + w, v + h), (u, v + h)]
                        )
                        add(
                            f'<polygon points="{coords}" fill="#e0e1dd" stroke="#dadbd6" stroke-width="1.5"/>'
                        )
    pts = " ".join(f"{x},{river(x):.0f}" for x in range(-50, W + 100, 12))
    for width, color in [(198, "#c5e2c4"), (124, "#9cd0e9"), (112, "#abd8ed")]:
        add(
            f'<polyline fill="none" points="{pts}" stroke="{color}" stroke-width="{width}"/>'
        )
    lines = list(segments())
    for border in [True, False]:
        for _, _, a, b, label, major in lines:
            weight = (19 if major else 11) + (3 if border else 0)
            stroke = "#d5d7d4" if border else "#fff6d6" if major else "#fff"
            add(
                f'<path d="M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}" stroke="{stroke}" stroke-width="{weight}" stroke-linecap="round"/>'
            )
    for (i, j), _, (x, y), (u, v), label, major in lines:
        horizontal = u - x > v - y
        if not major or (i if horizontal else j) % 5 != 2:
            continue
        angle = math.degrees(math.atan2(v - y, u - x)) - (0 if horizontal else 180)
        add(
            f'<text transform="translate({(x + u) / 2:.0f} {(y + v) / 2:.0f}) rotate({angle:.1f})" text-anchor="middle" y="6" font-family="Arial,sans-serif" font-size="17" fill="#77818b">{label}</text>'
        )
    for label, i, j in [
        ("WEST PARK", -8, -3),
        ("NORTH COMMONS", -1, -7),
        ("GARDEN DISTRICT", 6, -5),
        ("SOUTHBANK", -2, 10),
        ("RIVERSIDE", -7, 2),
    ]:
        x, y = point(i, j)
        add(
            f'<text x="{x:.0f}" y="{y - 35:.0f}" text-anchor="middle" font-family="Arial,sans-serif" font-weight="bold" letter-spacing="3" font-size="22" fill="#6b817c" stroke="white" stroke-width="4" paint-order="stroke">{label}</text>'
        )
    return "".join(parts) + "</svg>"

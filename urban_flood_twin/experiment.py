"""Interactive, hypothetical depth fields. Live observations are never changed."""

import base64
import itertools
from dataclasses import dataclass, replace
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
from pyproj import Transformer

from . import riverton as town
from .analysis.terrain_analysis import _reproject_scalar_grid
from .planner import Scenario, compare, earth, within


@lru_cache(maxsize=1)
def practice_map():
    grid = town.grid()
    places = town.places()
    return Scenario(
        grid,
        grid.valid_mask,
        np.zeros((1, *grid.valid_mask.shape)),
        town.roads(),
        {"demo": True, "places": places, "center": town.lonlat(2100, 1500)[::-1]},
    )


@lru_cache(maxsize=5)
def dry_map(source):
    return replace(
        source,
        depths=np.zeros((1, *source.active.shape)),
        info={**source.info, "demo": True, "condition": "Artificial flood", "rain": []},
    )


def center_on_route(route):
    points = route["coords"]
    lengths = [earth.inv(*a[::-1], *b[::-1])[2] for a, b in itertools.pairwise(points)]
    half = sum(lengths) * 0.5
    for s, a, b in zip(lengths, points, points[1:]):
        if s >= half and s > 0:
            return tuple(u + (v - u) * half / s for u, v in zip(a, b))
        half -= s
    return points[len(points) // 2]


@dataclass(frozen=True)
class Storm:
    center: tuple[float, float]
    depth_cm: float = 55
    radius_m: float = 300
    minutes: float = 60

    def raster(self, source):
        """Prescribed rising water, tapered by distance and local surface relief.

        The radius and peak are bounds. Relief suppresses spread on high ground.
        This illustrative field is independent of the live precipitation solver.
        """
        if not (
            0 <= self.depth_cm <= 200
            and 30 <= self.radius_m <= 1500
            and 0 <= self.minutes <= 60
        ):
            raise ValueError(
                "Choose a depth of 0–200 cm, radius of 30–1,500 m and time of 0–60 min."
            )
        if not within(source, self.center):
            raise ValueError("Place the flood center inside the study area.")
        grid = source.grid
        x, y = Transformer.from_crs(4326, grid.crs, always_xy=True).transform(
            *self.center[::-1]
        )
        col, row = (~grid.transform) * (x, y)
        z = grid.elevation_m
        j, i = np.ogrid[: z.shape[0], : z.shape[1]]
        distance = np.hypot(j + 0.5 - row, i + 0.5 - col) * grid.cell_size_m
        if not self.minutes or not self.depth_cm:
            return np.zeros_like(z, dtype=float)
        fraction = self.minutes / 60
        radius = self.radius_m * fraction**0.5
        wet = source.active & np.isfinite(z) & (distance < radius)
        if not wet.any():
            return np.zeros_like(z, dtype=float)
        relative = z[wet] - np.median(z[wet])
        relief = np.clip(1 - relative / (2 + np.std(z[wet]) * 2), 0.35, 1.4)
        profile = (1 - (distance[wet] / radius) ** 2) * relief
        result = np.zeros_like(z, dtype=float)
        result[wet] = (
            self.depth_cm * 0.01 * fraction * profile / max(profile.max(), 1.0e-9)
        )
        return result


def water_image(source, depth, cutoff):
    if source.info.get("demo"):
        values, bounds = depth, source.grid.bounds_wgs84
    else:
        values, bounds = _reproject_scalar_grid(source.grid, depth, source.active)
    rgba = np.zeros((*values.shape, 4), dtype="uint8")
    rgba[values > 0] = (79, 197, 248, 116)
    rgba[values > 0.05] = (22, 153, 238, 155)
    rgba[values > cutoff / 100] = (28, 94, 206, 180)
    rgba[values > max(0.30, cutoff / 100)] = (22, 59, 159, 195)
    buf = BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return bounds, "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def dry_route(source, points, mode):
    options = compare(dry_map(source), 0, mode, 15, *points)["options"]
    if not options:
        raise ValueError(
            "No connected road between A and B even when dry. Move a pin to another street."
        )
    return options[-1]


def experiment(source, points, mode, storm, cutoff):
    depth = storm.raster(source)
    image = water_image(source, depth, cutoff)
    original = None
    try:
        original = dry_route(source, points, mode)
        if not np.any(depth):
            return original, original, 0, image, ""
        # Each changed field has its own identity. Keep that ephemeral result
        # out of the shared route cache, which is reserved for reusable areas.
        flooded = replace(dry_map(source), depths=depth[None, ...])
        result = compare.__wrapped__(
            flooded, 0, mode, cutoff, *points, road_source=dry_map(source)
        )
        if not result["options"]:
            return (
                original,
                None,
                result["blocked"],
                image,
                "No connected detour within the cutoff. The dashed road is for comparison only.",
            )
        return original, result["options"][0], result["blocked"], image, ""
    except ValueError as exc:
        return original, None, None, image, str(exc)

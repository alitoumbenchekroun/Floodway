"""Project A and B onto street segments before examining flood conditions."""

import itertools
from functools import lru_cache

import numpy as np
from pyproj import Transformer

from .evacuation import _is_accessible_road


@lru_cache(maxsize=8)
def segment_arrays(area, mode):
    records = []
    for fi, feature in enumerate(area.roads["features"]):
        props = feature["properties"]
        if not _is_accessible_road(props, mode):
            continue
        pts = feature["geometry"]["coordinates"]
        if len(pts) != len(props["osm_node_ids"]):
            continue
        records.extend(
            (fi, i, *a[:2], *b[:2]) for i, (a, b) in enumerate(itertools.pairwise(pts))
        )
    if not records:
        raise ValueError(
            "No mapped streets support this travel mode. Change mode or area."
        )
    table = np.array(records)
    transformer = Transformer.from_crs(4326, area.grid.crs, always_xy=True)
    a = np.column_stack(transformer.transform(table[:, 2], table[:, 3]))
    b = np.column_stack(transformer.transform(table[:, 4], table[:, 5]))
    v = b - a
    return table, a, v, np.maximum(1.0e-10, (v * v).sum(1)), transformer


@lru_cache(maxsize=24)
def split_at_pins(area, mode, start, end):
    """Split a copy of each affected way, keeping OSM IDs and direction intact.

    Choose the nearest road independently of water and closures. A flooded
    street must never cause the start to jump to a different, dry street.
    """
    table, a, v, denom, transform = segment_arrays(area, mode)
    insertions = {}
    for pin, point in enumerate((start, end)):
        pos = transform.transform(*point[::-1])
        offset = pos - a
        t = np.clip((offset * v).sum(1) / denom, 0, 1)
        dist2 = ((offset - v * t[:, None]) ** 2).sum(1)
        k = int(dist2.argmin())
        if dist2[k] > 120**2:
            raise ValueError(
                f"Point {'AB'[pin]} is {dist2[k] ** 0.5:.0f} m from a mapped street. Choose a point within 120 m."
            )
        fi, seg = map(int, table[k, :2])
        if min(t[k], 1 - t[k]) * denom[k] ** 0.5 < 0.15:
            continue
        xy = table[k, 2:4] + t[k] * (table[k, 4:6] - table[k, 2:4])
        insertions.setdefault(fi, []).append(
            (seg, float(t[k]), xy.tolist(), -(10**15) - pin)
        )
    if not insertions:
        return area.roads
    features = area.roads["features"].copy()
    for fi, changes in insertions.items():
        f = features[fi]
        ids = f["properties"]["osm_node_ids"].copy()
        pts = f["geometry"]["coordinates"].copy()
        for seg, t, point, ident in sorted(changes, reverse=True):
            pts.insert(seg + 1, point)
            ids.insert(seg + 1, ident)
        features[fi] = {
            **f,
            "properties": {**f["properties"], "osm_node_ids": ids},
            "geometry": {**f["geometry"], "coordinates": pts},
        }
    return {**area.roads, "features": features}


def suggest_road_points(area, mode, points):
    """User-confirmed alternative endpoints on a common dry road network.

    Never search past a known hazard. Return actual intersections only when
    there is no modeled water. The caller must explicitly move the pins.
    """
    import networkx as nx

    from .evacuation import _build_graph

    if np.any(area.depths > 0):
        return None
    graph, _, _ = _build_graph(
        area.roads, area.grid, area.depths[0], 0.15, mode, area.active
    )
    parts = nx.strongly_connected_components(graph)
    transformer = Transformer.from_crs(4326, area.grid.crs, always_xy=True)
    positions = [transformer.transform(*p[::-1]) for p in points]
    best = None
    for component in parts:
        if len(component) < 3:
            continue
        nodes = sorted(component)
        xy = np.array([(graph.nodes[i]["x_m"], graph.nodes[i]["y_m"]) for i in nodes])
        distances = np.linalg.norm(
            xy[:, None, :] - np.array(positions)[None, :, :], axis=2
        )
        a, b = distances.argmin(axis=0)
        if a == b:
            continue
        gaps = [round(distances[a, 0]), round(distances[b, 1])]
        if max(gaps) > 350 or (best and sum(gaps) >= sum(best[1])):
            continue
        pins = [
            (graph.nodes[nodes[i]]["latitude"], graph.nodes[nodes[i]]["longitude"])
            for i in (a, b)
        ]
        best = (pins, gaps)
    return best


class RoadPreview:
    """A streets-only path without any estimate of flood conditions."""

    def __init__(self, roads, center):
        from types import SimpleNamespace

        lon = center[1]
        zone = min(60, int((lon + 180) / 6) + 1)
        self.grid = SimpleNamespace(
            crs=f"EPSG:{(32600 if center[0] >= 0 else 32700) + zone}"
        )
        self.roads = roads

    def path(self, mode, start, end):
        from .evacuation import _best_route, _build_graph, _nearest_node, _project_point

        split = split_at_pins(self, mode, start, end)
        graph, _, _ = _build_graph(split, self.grid, None, None, mode, None)
        ids = [
            _nearest_node(graph, _project_point(p[::-1], self.grid.crs), 120)
            for p in (start, end)
        ]
        if ids[0] == ids[1]:
            return None
        route = _best_route(graph, ids[0], {ids[1]: "B"}, "length_m", mode)
        if route:
            return route.coordinates_wgs84
        return None

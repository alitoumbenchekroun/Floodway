"""Flood-aware shortest-distance and risk-weighted road routing."""

from collections import OrderedDict
from dataclasses import dataclass
import math
import threading
from typing import Hashable

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import Point

from urban_flood_twin.analysis.terrain_analysis import AnalysisGrid


@dataclass(frozen=True)
class RouteOption:
    node_ids: tuple[int, ...]
    coordinates_wgs84: tuple[tuple[float, float], ...]
    distance_m: float
    estimated_travel_minutes: float
    maximum_sampled_depth_m: float
    total_depth_exposure_m2: float
    destination_id: str
    directions: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvacuationRoutes:
    shortest_distance: RouteOption | None
    lowest_exposure: RouteOption | None
    excluded_roads_impassable: int
    excluded_roads_unknown: int
    source_note: str


def calculate_evacuation_routes(
    road_feature_collection: dict[str, object],
    grid: AnalysisGrid,
    water_depth_m: NDArray[np.float64],
    start_wgs84: tuple[float, float],
    destination_points: dict[str, object],
    accessibility_threshold_m: float = 0.15,
    travel_mode: str = "walking",
    maximum_snap_distance_m: float = 2_000.0,
    active_mask: NDArray[np.bool_] | None = None,
    *,
    prefer_dry: bool = False,
) -> EvacuationRoutes:
    """Route across sampled accessible roads to user-supplied map points.

    The function does not verify destination identity, official status, or
    whether a location is actually safe to approach.
    """
    if not math.isfinite(accessibility_threshold_m) or accessibility_threshold_m <= 0:
        raise ValueError("Accessibility threshold must be finite and positive.")
    if travel_mode not in {"walking", "vehicle"}:
        raise ValueError("travel_mode must be 'walking' or 'vehicle'.")
    if not math.isfinite(maximum_snap_distance_m) or maximum_snap_distance_m <= 0:
        raise ValueError("Maximum snapping distance must be finite and positive.")
    if water_depth_m.shape != grid.elevation_m.shape:
        raise ValueError("Water-depth raster must match the analysis grid.")
    if active_mask is None:
        valid_mask = grid.valid_mask
    else:
        if active_mask.shape != grid.valid_mask.shape:
            raise ValueError("Active mask must match the analysis grid.")
        valid_mask = np.asarray(active_mask, dtype=np.bool_) & grid.valid_mask

    # Road geometry and the raster cells each street segment crosses do not
    # depend on the water depth, so they are parsed once per road network and
    # reused as the clock advances through forecast or replay hours.
    template = _road_template(road_feature_collection, grid, travel_mode)
    unknown_segments, segment_depth = _segment_depths(template, water_depth_m, valid_mask)
    blocked_segments = ~unknown_segments & (segment_depth > accessibility_threshold_m)
    excluded_unknown = int(unknown_segments.sum())
    excluded_impassable = int(blocked_segments.sum())
    usable = ~(unknown_segments | blocked_segments)
    edges = _depth_edges(template, segment_depth, usable)
    keys, lengths, depths, dir_index, src, dst = edges
    if keys.size == 0:
        return EvacuationRoutes(
            None,
            None,
            excluded_impassable,
            excluded_unknown,
            "No road edges have a valid depth sample below the configured threshold.",
        )
    start_point = _project_point(start_wgs84, grid.crs)
    start_index, offset_m = _nearest_index(
        template.node_x, template.node_y, start_point.x, start_point.y
    )
    if offset_m > maximum_snap_distance_m:
        raise ValueError(
            f"Start location is {offset_m:,.0f} m from the nearest modeled road "
            f"(limit {maximum_snap_distance_m:,.0f} m)."
        )
    points = _destination_points(destination_points, grid.crs)
    reachable = _reachable_nodes(template.n_nodes, src, dst, start_index)
    destinations = _destination_indices(
        template, points, maximum_snap_distance_m, reachable, start_index
    )
    if destinations and not any(reachable[index] for index in destinations):
        # The start may itself sit on a path cut off by flooding while a
        # passable road lies nearby. Retry from the nearest start node that can
        # still reach a destination node inside the snapping limit.
        alternate = _alternate_start(
            template,
            src,
            dst,
            points,
            maximum_snap_distance_m,
            start_point,
            start_index,
        )
        if alternate is not None:
            start_index = alternate
            reachable = _reachable_nodes(template.n_nodes, src, dst, start_index)
            destinations = _destination_indices(
                template, points, maximum_snap_distance_m, reachable, start_index
            )
    if not destinations:
        return EvacuationRoutes(
            None,
            None,
            excluded_impassable,
            excluded_unknown,
            "No selected destination could be connected to the road network.",
        )

    shortest = _template_route(
        template,
        destinations,
        edges,
        lengths,
        src,
        dst,
        start_index,
        travel_mode,
    )
    safe_cost = lengths * (1.0 + 4.0 * depths / accessibility_threshold_m)
    safest = _template_route(
        template,
        destinations,
        edges,
        safe_cost,
        src,
        dst,
        start_index,
        travel_mode,
    )
    if prefer_dry and safest and safest.maximum_sampled_depth_m > 0:
        # In the sandbox, prioritize a path with zero modeled water, even
        # when a shorter path with a shallow crossing has a lower cost.
        dry = depths == 0
        if dry.any():
            dry_choice = _template_route(
                template,
                destinations,
                edges,
                lengths[dry],
                src[dry],
                dst[dry],
                start_index,
                travel_mode,
            )
            if dry_choice is not None:
                safest = dry_choice
    note = (
        "Uses OpenStreetMap road geometry and depths from an experimental "
        "rainfall-driven surface model. It does not use live road-flood sensors "
        "or verify that a destination is safe. This is not official guidance."
    )
    return EvacuationRoutes(
        shortest_distance=shortest,
        lowest_exposure=safest,
        excluded_roads_impassable=excluded_impassable,
        excluded_roads_unknown=excluded_unknown,
        source_note=note,
    )


class _RoadTemplate:
    """Projected road network plus the raster cells each segment traverses."""

    def __init__(self, collection, crs, shape, fields):
        self.collection = collection
        self.crs = crs
        self.height, self.width = shape
        for name, value in fields.items():
            setattr(self, name, value)


_TEMPLATES: "OrderedDict[tuple, _RoadTemplate]" = OrderedDict()
_TEMPLATE_LOCK = threading.Lock()
_TEMPLATE_LIMIT = 8


def _road_template(
    collection: dict[str, object],
    grid: AnalysisGrid,
    travel_mode: str,
) -> _RoadTemplate:
    transform = tuple(~grid.transform)[:6]
    key = (
        id(collection),
        travel_mode,
        str(grid.crs),
        transform,
        grid.elevation_m.shape,
    )
    with _TEMPLATE_LOCK:
        template = _TEMPLATES.get(key)
        if template is not None and template.collection is collection:
            _TEMPLATES.move_to_end(key)
            return template
    template = _build_template(collection, grid, travel_mode)
    with _TEMPLATE_LOCK:
        _TEMPLATES[key] = template
        _TEMPLATES.move_to_end(key)
        while len(_TEMPLATES) > _TEMPLATE_LIMIT:
            _TEMPLATES.popitem(last=False)
    return template


def _traverse_cells(start, end, height, width, out) -> None:
    """Record raster cells a segment crosses, matching _sample_max_depth.

    An out-of-grid cell is recorded as -1 so the segment is treated as having
    unknown depth at any hour.
    """
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    col, row = math.floor(x), math.floor(y)
    last_col, last_row = math.floor(end[0]), math.floor(end[1])
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    tx = (col + (dx > 0) - x) / dx if dx else math.inf
    ty = (row + (dy > 0) - y) / dy if dy else math.inf
    step_x = abs(1 / dx) if dx else math.inf
    step_y = abs(1 / dy) if dy else math.inf
    while True:
        if not (0 <= row < height and 0 <= col < width):
            out.append(-1)
            return
        out.append(row * width + col)
        if col == last_col and row == last_row:
            return
        if col != last_col and (row == last_row or tx < ty):
            col += sx
            tx += step_x
        elif row != last_row and (col == last_col or ty < tx):
            row += sy
            ty += step_y
        else:
            col += sx
            row += sy
            tx += step_x
            ty += step_y


def _build_template(
    collection: dict[str, object],
    grid: AnalysisGrid,
    travel_mode: str,
) -> _RoadTemplate:
    features = collection.get("features")
    if not isinstance(features, list):
        raise ValueError("Road GeoJSON must contain a feature list.")
    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    a, b, c, d, e, f = tuple(~grid.transform)[:6]
    height, width = grid.elevation_m.shape
    streets = []
    all_lons: list[float] = []
    all_lats: list[float] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        if not isinstance(properties, dict) or not isinstance(geometry, dict):
            continue
        if geometry.get("type") != "LineString":
            continue
        coordinates = geometry.get("coordinates")
        node_refs = properties.get("osm_node_ids")
        if (
            not isinstance(coordinates, list)
            or not isinstance(node_refs, list)
            or len(coordinates) != len(node_refs)
            or len(coordinates) < 2
        ):
            continue
        if not _is_accessible_road(properties, travel_mode):
            continue
        oneway_direction = _oneway_direction(properties, travel_mode)
        lons: list[float] = []
        lats: list[float] = []
        ids: list[int] = []
        complete = True
        for coordinate, node_ref in zip(coordinates, node_refs):
            if not isinstance(coordinate, (list, tuple)) or len(coordinate) < 2:
                complete = False
                break
            try:
                longitude, latitude = float(coordinate[0]), float(coordinate[1])
                osm_node_id = int(node_ref)
            except (TypeError, ValueError):
                complete = False
                break
            if not (
                math.isfinite(longitude)
                and math.isfinite(latitude)
                and -180 <= longitude <= 180
                and -90 <= latitude <= 90
            ):
                complete = False
                break
            lons.append(longitude)
            lats.append(latitude)
            ids.append(osm_node_id)
        # Never join across a missing coordinate: drop the whole street.
        if not complete:
            continue
        streets.append(
            (
                ids,
                lons,
                lats,
                oneway_direction,
                properties.get("name"),
                str(properties.get("highway", "road")),
            )
        )
        all_lons.extend(lons)
        all_lats.extend(lats)
    node_index: dict[int, int] = {}
    node_ids: list[int] = []
    node_x: list[float] = []
    node_y: list[float] = []
    node_lon: list[float] = []
    node_lat: list[float] = []
    seg_u: list[int] = []
    seg_v: list[int] = []
    seg_length: list[float] = []
    seg_oneway: list[int] = []
    seg_name: list[object] = []
    seg_class: list[str] = []
    seg_offsets: list[int] = [0]
    cells: list[int] = []
    if streets:
        # One projection call for the whole network instead of one per street.
        projected_x, projected_y = transformer.transform(
            np.asarray(all_lons, dtype=np.float64),
            np.asarray(all_lats, dtype=np.float64),
        )
        px_all = np.asarray(projected_x, dtype=np.float64)
        py_all = np.asarray(projected_y, dtype=np.float64)
        offset = 0
        for (
            ids,
            lons,
            lats,
            oneway_direction,
            road_name,
            road_class,
        ) in streets:
            count = len(ids)
            xs = px_all[offset : offset + count]
            ys = py_all[offset : offset + count]
            offset += count
            if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
                continue
            xs_list = xs.tolist()
            ys_list = ys.tolist()
            indices = []
            for node_id, x_m, y_m, lon, lat in zip(
                ids, xs_list, ys_list, lons, lats
            ):
                index = node_index.get(node_id)
                if index is None:
                    index = len(node_ids)
                    node_index[node_id] = index
                    node_ids.append(node_id)
                    node_x.append(x_m)
                    node_y.append(y_m)
                    node_lon.append(lon)
                    node_lat.append(lat)
                else:
                    node_x[index] = x_m
                    node_y[index] = y_m
                    node_lon[index] = lon
                    node_lat[index] = lat
                indices.append(index)
            columns = (a * xs + b * ys + c).tolist()
            rows = (d * xs + e * ys + f).tolist()
            for i in range(count - 1):
                length = math.dist(
                    (xs_list[i], ys_list[i]), (xs_list[i + 1], ys_list[i + 1])
                )
                if length <= 0:
                    continue
                seg_u.append(indices[i])
                seg_v.append(indices[i + 1])
                seg_length.append(length)
                seg_oneway.append(oneway_direction)
                seg_name.append(road_name)
                seg_class.append(road_class)
                _traverse_cells(
                    (columns[i], rows[i]),
                    (columns[i + 1], rows[i + 1]),
                    height,
                    width,
                    cells,
                )
                seg_offsets.append(len(cells))
    n_nodes = len(node_ids)
    u_arr = np.asarray(seg_u, dtype=np.int64)
    v_arr = np.asarray(seg_v, dtype=np.int64)
    oneway = np.asarray(seg_oneway, dtype=np.int8)
    forward = np.flatnonzero(oneway >= 0)
    backward = np.flatnonzero(oneway <= 0)
    seg_order = np.concatenate((forward, backward))
    reverse = np.concatenate(
        (np.zeros(forward.size, dtype=bool), np.ones(backward.size, dtype=bool))
    )
    order = np.lexsort((reverse, seg_order))
    dir_seg = seg_order[order].astype(np.int64)
    dir_rev = reverse[order]
    dir_from = np.where(dir_rev, v_arr[dir_seg], u_arr[dir_seg])
    dir_to = np.where(dir_rev, u_arr[dir_seg], v_arr[dir_seg])
    return _RoadTemplate(
        collection,
        grid.crs,
        (height, width),
        {
            "n_nodes": n_nodes,
            "node_ids": node_ids,
            "node_x": np.asarray(node_x, dtype=np.float64),
            "node_y": np.asarray(node_y, dtype=np.float64),
            "node_lon": np.asarray(node_lon, dtype=np.float64),
            "node_lat": np.asarray(node_lat, dtype=np.float64),
            "seg_u": u_arr,
            "seg_v": v_arr,
            "seg_length": np.asarray(seg_length, dtype=np.float64),
            "seg_name": seg_name,
            "seg_class": seg_class,
            "seg_offsets": np.asarray(seg_offsets, dtype=np.int64),
            "cell_flat": np.asarray(cells, dtype=np.int32),
            "dir_seg": dir_seg,
            "dir_from": dir_from,
            "dir_to": dir_to,
            "dir_key": dir_from * max(n_nodes, 1) + dir_to,
            "dir_order": np.arange(dir_seg.size, dtype=np.int64),
        },
    )


def _segment_depths(
    template: _RoadTemplate,
    depth_m: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Maximum sampled depth per street segment for one depth raster."""
    if template.cell_flat.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    cells = template.cell_flat
    starts = template.seg_offsets[:-1]
    in_grid = cells >= 0
    safe = np.where(in_grid, cells, 0)
    rows = safe // template.width
    cols = safe % template.width
    values = np.asarray(depth_m[rows, cols], dtype=np.float64)
    ok = in_grid & valid_mask[rows, cols] & np.isfinite(values) & (values >= 0)
    values = np.where(ok, values, 0.0)
    unknown = np.add.reduceat((~ok).astype(np.int32), starts) > 0
    depth = np.maximum.reduceat(values, starts)
    return unknown, depth


def _depth_edges(template: _RoadTemplate, segment_depth, usable):
    """Directed edges with their sampled depth; parallel edges keep the driest."""
    empty = np.empty(0, dtype=np.int64)
    if template.dir_key.size == 0:
        return (
            empty,
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            empty,
            empty,
            empty,
        )
    edge_depth = np.where(
        usable[template.dir_seg], segment_depth[template.dir_seg], np.inf
    )
    order = np.lexsort((template.dir_order, edge_depth, template.dir_key))
    sorted_keys = template.dir_key[order]
    first = np.empty(order.size, dtype=bool)
    first[0] = True
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    winner = order[first]
    depth = edge_depth[winner]
    keep = np.isfinite(depth)
    winner = winner[keep]
    return (
        template.dir_key[winner],
        template.seg_length[template.dir_seg[winner]],
        depth[keep],
        winner,
        template.dir_from[winner],
        template.dir_to[winner],
    )


def _nearest_index(
    node_x: NDArray[np.float64],
    node_y: NDArray[np.float64],
    x: float,
    y: float,
) -> tuple[int, float]:
    dx = node_x - x
    dy = node_y - y
    index = int(np.argmin(dx * dx + dy * dy))
    return index, math.hypot(float(node_x[index]) - x, float(node_y[index]) - y)


def _destination_points(
    collection: dict[str, object], crs: str
) -> list[tuple[float, float, str]]:
    features = collection.get("features")
    if not isinstance(features, list):
        raise ValueError("Destination GeoJSON must contain a feature list.")
    transformer: Transformer | None = None
    results: list[tuple[float, float, str]] = []
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry")
        properties = feature.get("properties")
        if (
            not isinstance(geometry, dict)
            or geometry.get("type") != "Point"
            or not isinstance(properties, dict)
        ):
            continue
        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list) or len(coordinates) < 2:
            continue
        try:
            longitude, latitude = float(coordinates[0]), float(coordinates[1])
        except (TypeError, ValueError):
            continue
        if not (
            math.isfinite(longitude)
            and math.isfinite(latitude)
            and -180 <= longitude <= 180
            and -90 <= latitude <= 90
        ):
            continue
        if transformer is None:
            transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x_m, y_m = transformer.transform(longitude, latitude)
        label = properties.get("name")
        results.append(
            (
                float(x_m),
                float(y_m),
                str(label).strip()
                if isinstance(label, str) and label.strip()
                else f"User-provided destination {index + 1}",
            )
        )
    return results


def _reachable_nodes(
    n_nodes: int,
    src: NDArray[np.int64],
    dst: NDArray[np.int64],
    start: int,
) -> NDArray[np.bool_]:
    graph = csr_matrix(
        (np.ones(src.size, dtype=np.float64), (src, dst)),
        shape=(n_nodes, n_nodes),
    )
    distances = dijkstra(graph, directed=True, indices=start, unweighted=True)
    return np.isfinite(distances)


def _destination_indices(
    template: _RoadTemplate,
    points: list[tuple[float, float, str]],
    max_distance_m: float,
    reachable: NDArray[np.bool_],
    start_index: int,
) -> dict[int, str]:
    results: dict[int, str] = {}
    for x_m, y_m, label in points:
        nearest, distance = _nearest_index(
            template.node_x, template.node_y, x_m, y_m
        )
        if distance > max_distance_m:
            continue
        if not reachable[nearest]:
            # A pin can land beside a path that flooding has cut off from the
            # start. Snap to the closest road node that is still reachable
            # within the same snapping limit, when one exists.
            dx = template.node_x - x_m
            dy = template.node_y - y_m
            squared = dx * dx + dy * dy
            candidates = reachable & (squared <= max_distance_m * max_distance_m)
            candidates[start_index] = False
            if candidates.any():
                nearest = int(np.argmin(np.where(candidates, squared, np.inf)))
        results[nearest] = label
    return results


def _alternate_start(
    template: _RoadTemplate,
    src: NDArray[np.int64],
    dst: NDArray[np.int64],
    points: list[tuple[float, float, str]],
    max_distance_m: float,
    start_point: Point,
    start_index: int,
) -> int | None:
    dx = template.node_x - start_point.x
    dy = template.node_y - start_point.y
    squared = dx * dx + dy * dy
    limit = max_distance_m * max_distance_m
    destinations = np.zeros(template.n_nodes, dtype=bool)
    for x_m, y_m, _ in points:
        ddx = template.node_x - x_m
        ddy = template.node_y - y_m
        destinations |= ddx * ddx + ddy * ddy <= limit
    sources = np.flatnonzero(destinations)
    if sources.size == 0:
        return None
    reverse = csr_matrix(
        (np.ones(src.size, dtype=np.float64), (dst, src)),
        shape=(template.n_nodes, template.n_nodes),
    )
    to_destination = dijkstra(
        reverse, directed=True, indices=sources, unweighted=True, min_only=True
    )
    usable = np.isfinite(to_destination) & (squared <= limit)
    if not usable.any():
        return None
    index = int(np.argmin(np.where(usable, squared, np.inf)))
    return None if index == start_index else index


def _path_nodes(predecessors, start: int, destination: int) -> list[int] | None:
    if destination == start:
        return [start]
    path = [destination]
    node = destination
    while node != start:
        node = int(predecessors[node])
        if node < 0:
            return None
        path.append(node)
    path.reverse()
    return path


def _template_route(
    template: _RoadTemplate,
    destinations: dict[int, str],
    edges,
    weights: NDArray[np.float64],
    src: NDArray[np.int64],
    dst: NDArray[np.int64],
    start: int,
    travel_mode: str,
) -> RouteOption | None:
    keys, lengths, depths, dir_index, _, _ = edges
    weights = np.asarray(weights, dtype=np.float64)
    graph = csr_matrix(
        (weights, (np.asarray(src), np.asarray(dst))),
        shape=(template.n_nodes, template.n_nodes),
    )
    distances, predecessors = dijkstra(
        graph, directed=True, indices=start, return_predecessors=True
    )
    best: tuple[float, int, str] | None = None
    for destination, destination_id in destinations.items():
        cost = float(distances[destination])
        if not math.isfinite(cost):
            continue
        if best is None or cost < best[0]:
            best = (cost, destination, destination_id)
    if best is None:
        return None
    _, destination, destination_id = best
    path = _path_nodes(predecessors, start, destination)
    if path is None:
        return None
    if len(path) > 1:
        step_keys = np.fromiter(
            (
                node_from * template.n_nodes + node_to
                for node_from, node_to in zip(path[:-1], path[1:])
            ),
            dtype=np.int64,
        )
        positions = np.searchsorted(keys, step_keys)
        if np.any(keys[positions] != step_keys):
            return None
        distance_m = sum(float(lengths[p]) for p in positions)
        maximum_depth = max(float(depths[p]) for p in positions)
        exposure = sum(float(lengths[p] * depths[p]) for p in positions)
        step_segments = template.dir_seg[dir_index[positions]]
    else:
        distance_m = 0.0
        maximum_depth = 0.0
        exposure = 0.0
        step_segments = np.empty(0, dtype=np.int64)
    speed_m_per_minute = 75.0 if travel_mode == "walking" else 500.0
    return RouteOption(
        node_ids=tuple(int(template.node_ids[node]) for node in path),
        coordinates_wgs84=tuple(
            (float(template.node_lat[node]), float(template.node_lon[node]))
            for node in path
        ),
        distance_m=distance_m,
        estimated_travel_minutes=distance_m / speed_m_per_minute,
        maximum_sampled_depth_m=maximum_depth,
        total_depth_exposure_m2=exposure,
        destination_id=destination_id,
        directions=_template_directions(template, path, step_segments, destination_id),
    )


def _template_directions(
    template: _RoadTemplate,
    path: list[int],
    segments: NDArray[np.int64],
    destination_id: str,
) -> tuple[str, ...]:
    node_x = template.node_x
    node_y = template.node_y
    turns: list[tuple[str, float, float, float]] = []
    for index, first in enumerate(path[:-1]):
        second = path[index + 1]
        seg = int(segments[index])
        road_label = _road_label(template.seg_name[seg], template.seg_class[seg])
        bearing = (
            math.degrees(
                math.atan2(
                    float(node_x[second]) - float(node_x[first]),
                    float(node_y[second]) - float(node_y[first]),
                )
            )
            % 360.0
        )
        length = float(template.seg_length[seg])
        turns = _add_step(turns, road_label, length, bearing)
    return _describe_directions(turns, destination_id)


def _build_graph(
    collection: dict[str, object],
    grid: AnalysisGrid,
    depth_m: NDArray[np.float64] | None,
    threshold_m: float | None,
    travel_mode: str,
    valid_mask: NDArray[np.bool_] | None,
) -> tuple[nx.DiGraph, int, int]:
    features = collection.get("features")
    if not isinstance(features, list):
        raise ValueError("Road GeoJSON must contain a feature list.")
    graph = nx.DiGraph()
    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    blocked_count = 0
    unknown_count = 0
    cell_threshold = threshold_m
    inverse = ~grid.transform if depth_m is not None else None
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        if not isinstance(properties, dict) or not isinstance(geometry, dict):
            continue
        if geometry.get("type") != "LineString":
            continue
        coordinates = geometry.get("coordinates")
        node_ids = properties.get("osm_node_ids")
        if (
            not isinstance(coordinates, list)
            or not isinstance(node_ids, list)
            or len(coordinates) != len(node_ids)
            or len(coordinates) < 2
        ):
            continue
        if not _is_accessible_road(properties, travel_mode):
            continue
        oneway_direction = _oneway_direction(properties, travel_mode)
        projected_coords: list[tuple[float, float]] = []
        valid_nodes: list[int] = []
        valid_wgs84: list[tuple[float, float]] = []
        for coordinate, node_id in zip(coordinates, node_ids):
            if not isinstance(coordinate, (list, tuple)) or len(coordinate) < 2:
                continue
            try:
                longitude, latitude = float(coordinate[0]), float(coordinate[1])
                osm_node_id = int(node_id)
            except (TypeError, ValueError):
                continue
            if not (
                math.isfinite(longitude)
                and math.isfinite(latitude)
                and -180 <= longitude <= 180
                and -90 <= latitude <= 90
            ):
                continue
            x_m, y_m = transformer.transform(longitude, latitude)
            if not math.isfinite(x_m) or not math.isfinite(y_m):
                continue
            projected_coords.append((x_m, y_m))
            valid_nodes.append(osm_node_id)
            valid_wgs84.append((longitude, latitude))
        # Never join across a missing coordinate. Keep isolated nodes so a
        # blocked street cannot silently move an endpoint to a different road.
        if len(projected_coords) != len(coordinates):
            continue
        for node_id, (x, y), (lon, lat) in zip(
            valid_nodes, projected_coords, valid_wgs84
        ):
            graph.add_node(node_id, x_m=x, y_m=y, longitude=lon, latitude=lat)
        if inverse is not None:
            a, b, c, d, e, f = tuple(inverse)[:6]
            pixels = [
                (a * x + b * y + c, d * x + e * y + f) for x, y in projected_coords
            ]
        for index in range(len(valid_nodes) - 1):
            first, second = valid_nodes[index : index + 2]
            length = math.dist(projected_coords[index], projected_coords[index + 1])
            if length <= 0:
                continue
            max_depth = (
                0.0
                if depth_m is None
                else _sample_max_depth(
                    pixels[index], pixels[index + 1], depth_m, valid_mask
                )
            )
            if max_depth is None:
                unknown_count += 1
                continue
            if depth_m is not None and max_depth > cell_threshold:
                blocked_count += 1
                continue
            exposure = length * max_depth
            safe_cost = (
                length
                if depth_m is None
                else length * (1.0 + 4.0 * max_depth / cell_threshold)
            )
            edge_data = {
                "length_m": length,
                "max_depth_m": max_depth,
                "exposure_m2": exposure,
                "safe_cost": safe_cost,
                "road_name": properties.get("name"),
                "road_class": str(properties.get("highway", "road")),
                "geometry_wgs84": (
                    valid_wgs84[index],
                    valid_wgs84[index + 1],
                ),
            }
            if oneway_direction == 1:
                edge_directions = ((first, second),)
            elif oneway_direction == -1:
                edge_directions = ((second, first),)
            else:
                edge_directions = ((first, second), (second, first))
            for edge_start, edge_end in edge_directions:
                if graph.has_edge(edge_start, edge_end):
                    existing = graph[edge_start][edge_end]
                    if max_depth < existing["max_depth_m"]:
                        graph[edge_start][edge_end].update(edge_data)
                else:
                    graph.add_edge(edge_start, edge_end, **edge_data)
    return graph, unknown_count, blocked_count


def _sample_max_depth(start, end, depth_m, valid_mask) -> float | None:
    """Traverse raster cells between two fractional pixel coordinates.

    Advance to the next vertical or horizontal grid line. This catches even
    short cell crossings and avoids geometry allocation for each sample.
    """
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    col, row = math.floor(x), math.floor(y)
    last_col, last_row = math.floor(end[0]), math.floor(end[1])
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    tx = (col + (dx > 0) - x) / dx if dx else math.inf
    ty = (row + (dy > 0) - y) / dy if dy else math.inf
    step_x = abs(1 / dx) if dx else math.inf
    step_y = abs(1 / dy) if dy else math.inf
    height, width = depth_m.shape
    maximum = 0.0
    while True:
        if not (0 <= row < height and 0 <= col < width and valid_mask[row, col]):
            return None
        value = float(depth_m[row, col])
        if not math.isfinite(value) or value < 0:
            return None
        maximum = max(maximum, value)
        if col == last_col and row == last_row:
            return maximum
        if col != last_col and (row == last_row or tx < ty):
            col += sx
            tx += step_x
        elif row != last_row and (col == last_col or ty < tx):
            row += sy
            ty += step_y
        else:
            col += sx
            row += sy
            tx += step_x
            ty += step_y


def _is_accessible_road(properties: dict[str, object], travel_mode: str) -> bool:
    highway = str(properties.get("highway", ""))
    if str(properties.get("access", "")).lower() in {"no", "private"}:
        return False
    if highway in {"", "construction", "proposed", "abandoned", "platform", "raceway"}:
        return False
    if travel_mode == "walking":
        if str(properties.get("foot", "")).lower() in {"no", "private"}:
            return False
        return highway not in {"motorway", "motorway_link", "construction"}
    if any(
        str(properties.get(k, "")).lower() in {"no", "private"}
        for k in ("motor_vehicle", "vehicle", "motorcar")
    ):
        return False
    return highway not in {
        "footway",
        "path",
        "pedestrian",
        "bridleway",
        "busway",
        "corridor",
        "steps",
        "cycleway",
        "construction",
    }


def _oneway_direction(
    properties: dict[str, object],
    travel_mode: str,
) -> int:
    if travel_mode == "walking":
        value = properties.get("oneway:foot", "no")
    else:
        value = properties.get(
            "oneway:vehicle",
            properties.get("oneway:motor_vehicle", properties.get("oneway")),
        )
        if value is None and properties.get("junction") == "roundabout":
            value = "yes"
    normalized = str(value).strip().casefold()
    if normalized in {"yes", "true", "1"}:
        return 1
    if normalized in {"-1", "reverse"}:
        return -1
    return 0


def _project_point(
    coordinates: tuple[float, float],
    crs: str,
) -> Point:
    longitude, latitude = coordinates
    if (
        not math.isfinite(longitude)
        or not math.isfinite(latitude)
        or not -180 <= longitude <= 180
        or not -90 <= latitude <= 90
    ):
        raise ValueError("Starting location must be finite WGS84 coordinates.")
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_m, y_m = transformer.transform(longitude, latitude)
    return Point(x_m, y_m)


def _nearest_node(
    graph: nx.Graph,
    point: Point,
    max_distance_m: float,
) -> Hashable:
    x, y = point.x, point.y
    node_id, attributes = min(
        graph.nodes(data=True),
        key=lambda item: math.hypot(item[1]["x_m"] - x, item[1]["y_m"] - y),
    )
    distance = math.hypot(attributes["x_m"] - x, attributes["y_m"] - y)
    if distance > max_distance_m:
        raise ValueError(
            f"Start location is {distance:,.0f} m from the nearest modeled road "
            f"(limit {max_distance_m:,.0f} m)."
        )
    return node_id


def _destination_nodes(
    graph: nx.Graph,
    collection: dict[str, object],
    crs: str,
    max_distance_m: float,
) -> dict[Hashable, str]:
    features = collection.get("features")
    if not isinstance(features, list):
        raise ValueError("Destination GeoJSON must contain a feature list.")
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    results: dict[Hashable, str] = {}
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry")
        properties = feature.get("properties")
        if (
            not isinstance(geometry, dict)
            or geometry.get("type") != "Point"
            or not isinstance(properties, dict)
        ):
            continue
        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list) or len(coordinates) < 2:
            continue
        try:
            longitude, latitude = float(coordinates[0]), float(coordinates[1])
        except (TypeError, ValueError):
            continue
        if not (
            math.isfinite(longitude)
            and math.isfinite(latitude)
            and -180 <= longitude <= 180
            and -90 <= latitude <= 90
        ):
            continue
        x_m, y_m = transformer.transform(longitude, latitude)
        nearest = min(
            graph.nodes,
            key=lambda node: math.hypot(
                graph.nodes[node]["x_m"] - x_m,
                graph.nodes[node]["y_m"] - y_m,
            ),
        )
        distance = math.hypot(
            graph.nodes[nearest]["x_m"] - x_m,
            graph.nodes[nearest]["y_m"] - y_m,
        )
        if distance <= max_distance_m:
            label = properties.get("name")
            results[nearest] = (
                str(label).strip()
                if isinstance(label, str) and label.strip()
                else f"User-provided destination {index + 1}"
            )
    return results


def _best_route(
    graph: nx.Graph,
    start: Hashable,
    destinations: dict[Hashable, str],
    weight: str,
    travel_mode: str,
    use_astar: bool = False,
) -> RouteOption | None:
    candidates: list[tuple[float, Hashable, list[Hashable]]] = []
    speed_m_per_minute = 75.0 if travel_mode == "walking" else 500.0
    for destination, destination_id in destinations.items():
        try:
            if use_astar:
                path = nx.astar_path(
                    graph,
                    start,
                    destination,
                    heuristic=lambda first, second: math.hypot(
                        graph.nodes[first]["x_m"] - graph.nodes[second]["x_m"],
                        graph.nodes[first]["y_m"] - graph.nodes[second]["y_m"],
                    ),
                    weight=weight,
                )
                cost = nx.path_weight(graph, path, weight=weight)
            else:
                cost, path = nx.single_source_dijkstra(
                    graph,
                    start,
                    destination,
                    weight=weight,
                )
        except nx.NetworkXNoPath:
            continue
        candidates.append((float(cost), destination, path))
    if not candidates:
        return None
    _, destination_node, path = min(candidates, key=lambda candidate: candidate[0])
    path_edges = [graph[first][second] for first, second in zip(path[:-1], path[1:])]
    distance_m = sum(float(edge["length_m"]) for edge in path_edges)
    maximum_depth = max(
        (float(edge["max_depth_m"]) for edge in path_edges),
        default=0.0,
    )
    exposure = sum(float(edge["exposure_m2"]) for edge in path_edges)
    destination_id = destinations[destination_node]
    directions = _route_directions(graph, path, destination_id)
    return RouteOption(
        node_ids=tuple(int(node) for node in path),
        coordinates_wgs84=tuple(
            (
                float(graph.nodes[node]["latitude"]),
                float(graph.nodes[node]["longitude"]),
            )
            for node in path
        ),
        distance_m=distance_m,
        estimated_travel_minutes=distance_m / speed_m_per_minute,
        maximum_sampled_depth_m=maximum_depth,
        total_depth_exposure_m2=exposure,
        destination_id=destination_id,
        directions=directions,
    )


def _road_label(raw_name, raw_class) -> str:
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    road_class = str(raw_class).replace("_", " ")
    if road_class in {"path", "footway", "steps", "track", "road", "cycleway"}:
        return f"unnamed {road_class}"
    return f"unnamed {road_class} road"


def _add_step(
    segments: list[tuple[str, float, float, float]],
    road_label: str,
    length: float,
    bearing: float,
) -> list[tuple[str, float, float, float]]:
    if segments and segments[-1][0] == road_label:
        previous = segments[-1]
        segments[-1] = (
            road_label,
            previous[1] + length,
            previous[2],
            bearing,
        )
    else:
        segments.append((road_label, length, bearing, bearing))
    return segments


def _describe_directions(
    segments: list[tuple[str, float, float, float]],
    destination_id: str,
) -> tuple[str, ...]:
    directions: list[str] = []
    previous_bearing: float | None = None
    for road_label, length_m, first_bearing, last_bearing in segments:
        if previous_bearing is None:
            instruction = "Start on"
        else:
            turn = (first_bearing - previous_bearing + 180.0) % 360.0 - 180.0
            if abs(turn) >= 150.0:
                instruction = "Make a U-turn onto"
            elif turn >= 30.0:
                instruction = "Turn right onto"
            elif turn <= -30.0:
                instruction = "Turn left onto"
            else:
                instruction = "Continue onto"
        directions.append(f"{instruction} {road_label} for {length_m:.0f} m.")
        previous_bearing = last_bearing
    directions.append(f"Arrive at {destination_id}.")
    return tuple(directions)


def _route_directions(
    graph: nx.Graph,
    path: list[Hashable],
    destination_id: str,
) -> tuple[str, ...]:
    segments: list[tuple[str, float, float, float]] = []
    for first, second in zip(path[:-1], path[1:]):
        edge = graph[first][second]
        road_label = _road_label(
            edge.get("road_name"), edge.get("road_class", "road")
        )
        first_node = graph.nodes[first]
        second_node = graph.nodes[second]
        bearing = (
            math.degrees(
                math.atan2(
                    float(second_node["x_m"]) - float(first_node["x_m"]),
                    float(second_node["y_m"]) - float(first_node["y_m"]),
                )
            )
            % 360.0
        )
        length = float(edge["length_m"])
        segments = _add_step(segments, road_label, length, bearing)
    return _describe_directions(segments, destination_id)

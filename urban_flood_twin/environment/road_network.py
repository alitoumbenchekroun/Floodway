"""Road graph and raster-mask generation for the synthetic neighborhood."""

import networkx as nx
import numpy as np
from numpy.typing import NDArray


def _street_positions(length: int, spacing: int) -> list[int]:
    positions = list(range(0, length, spacing))
    if positions[-1] != length - 1:
        positions.append(length - 1)
    return positions


def build_road_network(
    shape: tuple[int, int],
    cell_size_m: float,
    block_spacing_cells: int,
    road_width_cells: int = 2,
) -> tuple[nx.Graph, NDArray[np.bool_]]:
    """Build a connected orthogonal road graph and its grid-cell mask."""
    rows, columns = shape
    if block_spacing_cells < 4:
        raise ValueError("block_spacing_cells must be at least 4.")
    if road_width_cells < 1:
        raise ValueError("road_width_cells must be at least 1.")

    row_positions = _street_positions(rows, block_spacing_cells)
    column_positions = _street_positions(columns, block_spacing_cells)
    graph = nx.Graph()
    road_mask = np.zeros(shape, dtype=np.bool_)

    half_width = road_width_cells // 2

    def mark_street(axis: int, position: int) -> None:
        start = max(0, position - half_width)
        stop = min((rows if axis == 0 else columns), start + road_width_cells)
        if axis == 0:
            road_mask[start:stop, :] = True
        else:
            road_mask[:, start:stop] = True

    for row in row_positions:
        mark_street(0, row)
    for column in column_positions:
        mark_street(1, column)

    for row_index, row in enumerate(row_positions):
        for column_index, column in enumerate(column_positions):
            node_id = f"{row}:{column}"
            graph.add_node(
                node_id,
                row=row,
                column=column,
                x_m=column * cell_size_m,
                y_m=(rows - 1 - row) * cell_size_m,
            )
            if column_index:
                previous_column = column_positions[column_index - 1]
                previous_id = f"{row}:{previous_column}"
                graph.add_edge(
                    previous_id,
                    node_id,
                    length_m=(column - previous_column) * cell_size_m,
                    road_class="local",
                )
            if row_index:
                previous_row = row_positions[row_index - 1]
                previous_id = f"{previous_row}:{column}"
                graph.add_edge(
                    previous_id,
                    node_id,
                    length_m=(row - previous_row) * cell_size_m,
                    road_class="local",
                )

    return graph, road_mask

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

import classic as app


def _dem_payload() -> bytes:
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=8,
            width=8,
            count=1,
            dtype="float32",
            crs="EPSG:32618",
            transform=from_origin(583000, 4508000, 30, 30),
            nodata=-9999.0,
        ) as dataset:
            dataset.write(np.ones((8, 8), dtype=np.float32), 1)
        return memory_file.read()


def test_cached_terrain_analysis_hashes_dem_and_analysis_grid() -> None:
    grid = app._cached_analysis_grid(_dem_payload(), "m")
    indicators = app._cached_terrain_indicators(grid)

    assert grid.elevation_m.shape == (8, 8)
    assert indicators.slope_degrees.shape == grid.elevation_m.shape

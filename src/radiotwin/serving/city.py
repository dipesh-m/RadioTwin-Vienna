"""Read a patch of the Vienna city model for display.

The explorer extrudes the same building raster the model reads along each link, so the 3D scene
is the model's own view of the city rather than generic map geometry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio

from radiotwin.features.geometry import project_coordinates, unproject_coordinates
from radiotwin.features.rasters import RasterPaths, RasterWindow


def city_patch(
    rasters: RasterPaths,
    centre_longitude: float,
    centre_latitude: float,
    radius_m: float,
    spacing_m: float = 8.0,
) -> pd.DataFrame:
    """Sample terrain and building height on a square grid around a point."""
    centre_x, centre_y = project_coordinates(
        np.array([centre_longitude]), np.array([centre_latitude])
    )
    x0, y0 = float(centre_x[0]), float(centre_y[0])
    steps = np.arange(-radius_m, radius_m + spacing_m, spacing_m)
    grid_x, grid_y = np.meshgrid(x0 + steps, y0 + steps)
    flat_x, flat_y = grid_x.ravel(), grid_y.ravel()
    bounds = (flat_x.min() - 5, flat_y.min() - 5, flat_x.max() + 5, flat_y.max() + 5)

    with (
        rasterio.open(rasters.terrain) as terrain_ds,
        rasterio.open(rasters.building) as building_ds,
    ):
        terrain_values, terrain_inside = RasterWindow(terrain_ds, bounds).lookup(flat_x, flat_y)
        building_values, building_inside = RasterWindow(building_ds, bounds).lookup(flat_x, flat_y)

    inside = terrain_inside & building_inside & np.isfinite(terrain_values)
    longitude, latitude = unproject_coordinates(flat_x, flat_y)
    frame = pd.DataFrame(
        {
            "longitude": longitude,
            "latitude": latitude,
            "terrain_m": np.nan_to_num(terrain_values, nan=0.0),
            "building_m": np.nan_to_num(building_values, nan=0.0),
        }
    )
    return frame.loc[inside].reset_index(drop=True)


def building_blocks(patch: pd.DataFrame, minimum_height_m: float = 2.0) -> pd.DataFrame:
    """Keep the grid cells that carry a building, for the extruded layer."""
    blocks = patch.loc[patch["building_m"] >= minimum_height_m].copy()
    blocks["height_m"] = blocks["building_m"]
    return blocks.reset_index(drop=True)

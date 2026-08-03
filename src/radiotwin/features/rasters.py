"""Terrain and building path profiles sampled from the released Vienna city model.

Both rasters are 1 m GeoTIFFs in EPSG:31287. `glm` is terrain elevation, `bkm` is building
structure height above terrain. Sampling every link point through `rasterio.sample` would mean
tens of millions of independent reads, so a window is read once and indexed with NumPy instead.
A caller sweeping many cells can read one window covering all of them and pass it in as a
`RasterPair`, rather than paying for a fresh read per cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds

RECEIVER_HEIGHT_M = 1.5

PROFILE_CHANNELS = ("terrain", "building_height", "direct_path", "clearance")

SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class RasterPaths:
    building: Path
    terrain: Path


class RasterWindow:
    """A raster window held in memory with nearest-neighbour lookup."""

    def __init__(self, dataset: rasterio.DatasetReader, bounds: tuple[float, float, float, float]):
        left, bottom, right, top = bounds
        raster = dataset.bounds
        window = (
            from_bounds(
                max(left, raster.left),
                max(bottom, raster.bottom),
                min(right, raster.right),
                min(top, raster.top),
                dataset.transform,
            )
            .round_offsets()
            .round_lengths()
        )
        self.window = Window(
            max(0, int(window.col_off)),
            max(0, int(window.row_off)),
            max(1, int(window.width)),
            max(1, int(window.height)),
        )
        self.values = dataset.read(1, window=self.window).astype(np.float32)
        self.transform = dataset.window_transform(self.window)
        self.nodata = dataset.nodata
        self.rows, self.cols = self.values.shape

    def lookup(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (values, inside) for world coordinates, nodata mapped to NaN."""
        col = np.floor((x - self.transform.c) / self.transform.a).astype(np.int64)
        row = np.floor((y - self.transform.f) / self.transform.e).astype(np.int64)
        inside = (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        values = np.full(x.shape, np.nan, dtype=np.float32)
        values[inside] = self.values[row[inside], col[inside]]
        if self.nodata is not None:
            missing = inside & np.isclose(values, self.nodata)
            values[missing] = np.nan
        return values, inside


def _link_bounds(frame: pd.DataFrame, margin: float = 50.0) -> tuple[float, float, float, float]:
    xs = np.concatenate([frame["tx_x"].to_numpy(float), frame["rx_x"].to_numpy(float)])
    ys = np.concatenate([frame["tx_y"].to_numpy(float), frame["rx_y"].to_numpy(float)])
    return (xs.min() - margin, ys.min() - margin, xs.max() + margin, ys.max() + margin)


def _fresnel_radius(link_length: np.ndarray, wavelength_m: np.ndarray, points: int) -> np.ndarray:
    """First Fresnel zone radius at each sample along the link.

    r = sqrt(lambda * d1 * d2 / (d1 + d2)), the standard obstruction criterion: a link is
    treated as clear when at least 60 percent of this radius is unobstructed.
    """
    fraction = np.linspace(0.0, 1.0, points)[None, :]
    total = np.maximum(link_length, 1.0)[:, None]
    near = fraction * total
    far = total - near
    return np.sqrt(np.maximum(wavelength_m[:, None] * near * far / total, 0.0))


def _summaries(
    terrain: np.ndarray,
    building: np.ndarray,
    clearance: np.ndarray,
    link_length: np.ndarray,
    points: int,
    wavelength_m: np.ndarray,
) -> pd.DataFrame:
    # The first and last samples sit on the antenna mast and on the receiver's own pixel.
    # Neither is an obstruction of the link, so every obstruction feature uses the interior
    # of the profile. Applying the rule to only some of them would let a link be flagged
    # line-of-sight while also reporting metres of blockage.
    obstruction = -clearance[:, 1:-1]
    blocked = obstruction > 0.0
    has_building = building > 0.0
    starts = has_building & ~np.column_stack(
        [np.zeros(len(building), dtype=bool), has_building[:, :-1]]
    )
    step = np.maximum(link_length / max(points - 1, 1), 1e-6)
    slopes = np.abs(np.diff(terrain, axis=1)) / step[:, None]

    radius = _fresnel_radius(link_length, wavelength_m, points)[:, 1:-1]
    interior_clearance = clearance[:, 1:-1]
    ratio = interior_clearance / np.maximum(radius, 1e-6)

    # Obstructions close to the receiver bend more energy away than the same obstruction
    # halfway to the mast, so the profile is also summarised with a weighting towards the
    # receiver end of the path.
    weights = np.linspace(0.0, 1.0, points)[1:-1] ** 2
    weighted = (np.maximum(obstruction, 0.0) * weights).sum(axis=1) / max(weights.sum(), 1e-6)

    return pd.DataFrame(
        {
            "receiver_terrain_m": terrain[:, -1],
            "transmitter_terrain_m": terrain[:, 0],
            "elevation_delta_m": terrain[:, 0] - terrain[:, -1],
            "max_obstruction_m": np.maximum(0.0, obstruction.max(axis=1)),
            "blocked_fraction": blocked.mean(axis=1),
            "building_intersections": starts.sum(axis=1).astype(float),
            "mean_terrain_slope": slopes.mean(axis=1),
            "max_terrain_slope": slopes.max(axis=1),
            "line_of_sight": (~blocked.any(axis=1)).astype(float),
            # Clipped because a link 40 Fresnel radii clear behaves no differently from one
            # that is 5 clear, and the unclipped tail would dominate the feature scaling.
            "min_fresnel_ratio": np.clip(ratio.min(axis=1), -5.0, 5.0),
            "fresnel_blocked_fraction": (ratio < 0.6).mean(axis=1),
            "weighted_obstruction_m": weighted,
        }
    )


@dataclass(frozen=True)
class RasterPair:
    """Terrain and building windows held together, so a caller can read them once and reuse.

    Every call to `extract_profiles` otherwise reads a fresh window off disk. That is the right
    trade for one map, and the wrong one for a job that sweeps the whole city cell by cell.
    """

    terrain: RasterWindow
    building: RasterWindow

    @classmethod
    def covering(cls, paths: RasterPaths, bounds: tuple[float, float, float, float]) -> RasterPair:
        with rasterio.open(paths.terrain) as terrain, rasterio.open(paths.building) as building:
            if terrain.crs != building.crs:
                raise ValueError("Building and terrain rasters use different coordinate systems")
            return cls(RasterWindow(terrain, bounds), RasterWindow(building, bounds))


def extract_profiles(
    frame: pd.DataFrame,
    paths: RasterPaths | None = None,
    points: int = 64,
    chunk_size: int = 20000,
    windows: RasterPair | None = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Sample terrain/building profiles for every transmitter-receiver link.

    Returns the profile stack, per-link summary features, and a mask marking links whose
    profile lies fully inside valid raster coverage. Links outside it keep a zeroed row so every
    array stays aligned with the input frame; callers filter by the mask.

    Pass `windows` to reuse rasters already in memory; otherwise `paths` is read for the extent
    of this frame.
    """
    profiles = np.zeros((len(frame), len(PROFILE_CHANNELS), points), dtype=np.float32)
    summaries: list[pd.DataFrame] = []
    valid = np.zeros(len(frame), dtype=bool)
    fraction = np.linspace(0.0, 1.0, points)

    if windows is None:
        if paths is None:
            raise ValueError("extract_profiles needs either paths or windows")
        windows = RasterPair.covering(paths, _link_bounds(frame))
    terrain_win, building_win = windows.terrain, windows.building

    for start in range(0, len(frame), chunk_size):
        chunk = frame.iloc[start : start + chunk_size]
        count = len(chunk)
        tx_x = chunk["tx_x"].to_numpy(float)[:, None]
        tx_y = chunk["tx_y"].to_numpy(float)[:, None]
        rx_x = chunk["rx_x"].to_numpy(float)[:, None]
        rx_y = chunk["rx_y"].to_numpy(float)[:, None]
        x = tx_x + fraction * (rx_x - tx_x)
        y = tx_y + fraction * (rx_y - tx_y)

        terrain, terrain_inside = terrain_win.lookup(x, y)
        building, building_inside = building_win.lookup(x, y)
        # bkm uses 0 as nodata because 0 also means "no building"; outside the raster the
        # only honest reading is missing, so coverage is judged by the window test.
        building = np.nan_to_num(building, nan=0.0)

        covered = (
            terrain_inside.all(axis=1)
            & building_inside.all(axis=1)
            & np.isfinite(terrain).all(axis=1)
        )
        terrain = np.nan_to_num(terrain, nan=0.0)

        antenna = terrain[:, 0] + chunk["tx_height_m"].to_numpy(float)
        receiver = terrain[:, -1] + RECEIVER_HEIGHT_M
        direct = antenna[:, None] + fraction * (receiver - antenna)[:, None]
        surface = terrain + np.maximum(building, 0.0)
        clearance = direct - surface

        profiles[start : start + count] = np.stack(
            [terrain, building, direct, clearance], axis=1
        ).astype(np.float32)
        link_length = np.hypot((rx_x - tx_x).ravel(), (rx_y - tx_y).ravel())
        wavelength = SPEED_OF_LIGHT / (chunk["frequency_mhz"].to_numpy(dtype=float) * 1e6)
        summaries.append(_summaries(terrain, building, clearance, link_length, points, wavelength))
        valid[start : start + count] = covered

    return profiles, pd.concat(summaries, ignore_index=True), valid

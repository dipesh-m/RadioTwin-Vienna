"""Predict coverage for arbitrary receiver positions around a known cell.

The trained model needs a full link description, so every requested point is expanded into
transmitter geometry plus a terrain and building profile before inference. For 5G NR the map is
the strongest SSB beam at each point, which is what a device would camp on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from radiotwin.config import ProjectConfig
from radiotwin.data.load import discover_release
from radiotwin.features.geometry import (
    add_geometry_features,
    project_coordinates,
    unproject_coordinates,
)
from radiotwin.features.rasters import RasterPair, RasterPaths, extract_profiles
from radiotwin.serving.predictor import Predictor

CELL_COLUMNS = [
    "cell_key",
    "site_key",
    "rat",
    "operator",
    "band",
    "channel_number",
    "frequency_khz",
    "tx_longitude",
    "tx_latitude",
    "tx_height_m",
    "azimuth_deg",
]


@dataclass
class CellCatalog:
    cells: pd.DataFrame
    beams: dict[str, list[int]]
    coverage: pd.DataFrame

    @classmethod
    def from_processed(cls, processed: Path) -> CellCatalog:
        frame = pd.read_parquet(processed / "features.parquet")
        cells = frame.drop_duplicates("cell_key")[CELL_COLUMNS].reset_index(drop=True)
        beams = {
            str(key): sorted(int(value) for value in group["beam_index"].unique())
            for key, group in frame.groupby("cell_key", observed=True)
        }
        coverage = (
            frame.groupby("cell_key", observed=True)
            .agg(
                samples=("rsrp_dbm", "size"),
                median_rsrp_dbm=("rsrp_dbm", "median"),
                max_distance_m=("distance_m", "max"),
                median_distance_m=("distance_m", "median"),
            )
            .reset_index()
        )
        return cls(cells=cells, beams=beams, coverage=coverage)

    def get(self, cell_key: str) -> pd.Series:
        match = self.cells.loc[self.cells["cell_key"].eq(cell_key)]
        if match.empty:
            raise KeyError(f"Unknown cell {cell_key!r}")
        return match.iloc[0]

    def reach_m(self, cell_key: str, default: float = 1500.0) -> float:
        row = self.coverage.loc[self.coverage["cell_key"].eq(cell_key)]
        return float(row["max_distance_m"].iloc[0]) if not row.empty else default

    def listing(self) -> pd.DataFrame:
        return self.cells.merge(self.coverage, on="cell_key", how="left")


def raster_paths(config: ProjectConfig) -> RasterPaths:
    files = discover_release(config.paths.raw)
    return RasterPaths(building=files.building, terrain=files.terrain)


def build_links(
    cell: pd.Series,
    longitude: np.ndarray,
    latitude: np.ndarray,
    beams: list[int],
    rasters: RasterPaths | RasterPair,
    profile_points: int = 64,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Expand receiver positions into model-ready link rows, one per beam.

    `rasters` may be paths, read for this frame's extent, or windows already in memory.
    """
    base = pd.DataFrame(
        {
            "longitude": np.repeat(longitude, len(beams)),
            "latitude": np.repeat(latitude, len(beams)),
            "beam_index": np.tile(beams, len(longitude)),
        }
    )
    for column in CELL_COLUMNS:
        if column not in ("cell_key",):
            base[column] = cell[column]
    base["cell_key"] = cell["cell_key"]
    base["beam_label"] = np.where(base["beam_index"].eq(-1), "none", base["beam_index"].astype(str))
    frame = add_geometry_features(base)
    if isinstance(rasters, RasterPair):
        profiles, summaries, valid = extract_profiles(frame, points=profile_points, windows=rasters)
    else:
        profiles, summaries, valid = extract_profiles(frame, rasters, profile_points)
    frame = pd.concat([frame.reset_index(drop=True), summaries], axis=1)
    return frame, profiles, valid


def grid_points(
    centre_x: float, centre_y: float, radius_m: float, spacing_m: float
) -> tuple[np.ndarray, np.ndarray]:
    if radius_m <= 0 or spacing_m <= 0:
        raise ValueError("Map radius and spacing must be positive")
    steps = np.arange(-radius_m, radius_m + spacing_m, spacing_m)
    grid_x, grid_y = np.meshgrid(centre_x + steps, centre_y + steps)
    inside = np.hypot(grid_x - centre_x, grid_y - centre_y) <= radius_m
    return grid_x[inside], grid_y[inside]


def radio_map(
    predictor: Predictor,
    catalog: CellCatalog,
    rasters: RasterPaths,
    cell_key: str,
    radius_m: float,
    spacing_m: float,
    profile_points: int = 64,
    min_distance_m: float = 5.0,
    max_distance_m: float = 30000.0,
) -> pd.DataFrame:
    """Predict RSRP on a disc around a cell, keeping the strongest beam at each point."""
    cell = catalog.get(cell_key)
    centre_x, centre_y = project_coordinates(
        np.array([cell["tx_longitude"]]), np.array([cell["tx_latitude"]])
    )
    x, y = grid_points(float(centre_x[0]), float(centre_y[0]), radius_m, spacing_m)
    longitude, latitude = unproject_coordinates(x, y)
    beams = catalog.beams.get(cell_key, [-1])
    frame, profiles, valid = build_links(cell, longitude, latitude, beams, rasters, profile_points)
    valid &= frame["distance_m"].between(min_distance_m, max_distance_m).to_numpy()
    frame = frame.loc[valid].reset_index(drop=True)
    profiles = profiles[valid]
    if frame.empty:
        return frame.assign(rsrp_dbm=[], interval_lower_dbm=[], interval_upper_dbm=[])
    predictions = predictor.serve(frame, profiles)
    result = pd.concat(
        [
            frame[
                [
                    "longitude",
                    "latitude",
                    "beam_index",
                    "distance_m",
                    "line_of_sight",
                    "blocked_fraction",
                ]
            ],
            predictions,
        ],
        axis=1,
    )
    strongest = result.groupby(["longitude", "latitude"], sort=False)["rsrp_dbm"].idxmax()
    return result.loc[strongest].reset_index(drop=True)


def predict_point(
    predictor: Predictor,
    catalog: CellCatalog,
    rasters: RasterPaths,
    cell_key: str,
    longitude: float,
    latitude: float,
    profile_points: int = 64,
    min_distance_m: float = 5.0,
    max_distance_m: float = 30000.0,
) -> dict[str, Any]:
    cell = catalog.get(cell_key)
    beams = catalog.beams.get(cell_key, [-1])
    frame, profiles, valid = build_links(
        cell, np.array([longitude]), np.array([latitude]), beams, rasters, profile_points
    )
    valid &= frame["distance_m"].between(min_distance_m, max_distance_m).to_numpy()
    if not valid.any():
        raise ValueError(
            "Requested position lies outside the released city-model coverage or training range"
        )
    frame = frame.loc[valid].reset_index(drop=True)
    predictions = predictor.serve(frame, profiles[valid])
    best = int(predictions["rsrp_dbm"].idxmax())
    row = frame.iloc[best]
    return {
        "cell_key": cell_key,
        "rat": str(row["rat"]),
        "operator": str(row["operator"]),
        "band": str(row["band"]),
        "beam_index": int(row["beam_index"]),
        "frequency_mhz": float(row["frequency_mhz"]),
        "distance_m": float(row["distance_m"]),
        "bearing_deg": float(row["bearing_deg"]),
        "sector_offset_deg": float(row["azimuth_diff_deg"]),
        "line_of_sight": bool(row["line_of_sight"]),
        "blocked_fraction": float(row["blocked_fraction"]),
        "max_obstruction_m": float(row["max_obstruction_m"]),
        "rsrp_dbm": float(predictions["rsrp_dbm"].iloc[best]),
        "interval_lower_dbm": float(predictions["interval_lower_dbm"].iloc[best]),
        "interval_upper_dbm": float(predictions["interval_upper_dbm"].iloc[best]),
        "model": predictor.serving_model,
    }

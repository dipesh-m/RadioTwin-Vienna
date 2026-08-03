"""Predict the whole surveyed area once, so the explorer can show all of it at once.

Sweeping the surveyed area costs about five minutes, which is fine for a batch job and hopeless
for a slider. This runs it once and writes the answer down.

Every grid point keeps the strongest cell **per (technology, operator, band)** rather than one
overall winner. Storing only the overall winner would make the explorer's filters cosmetic: you
could not ask what operator B alone covers, because B's cells were already discarded wherever A
was stronger. Keeping a winner per group lets the filters re-derive the best server from what
is left, which is the question a planner actually asks.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from radiotwin.config import ProjectConfig, load_config
from radiotwin.features.geometry import project_coordinates, unproject_coordinates
from radiotwin.features.rasters import RasterPair
from radiotwin.serving.predictor import Predictor
from radiotwin.serving.radio_map import build_links, raster_paths
from radiotwin.train import load_processed

# Predictions are only meaningful out to roughly where a cell was actually observed. Past that
# the model is extrapolating, which the link inspector warns about and a bulk sweep should
# simply not do.
REACH_MARGIN = 1.25
MAX_REACH_M = 2500.0
GRID_MARGIN_M = 250.0


def city_grid(frame: pd.DataFrame, spacing_m: float) -> tuple[np.ndarray, np.ndarray]:
    """A regular grid over the measured extent, in projected metres."""
    if spacing_m <= 0:
        raise ValueError("Grid spacing must be positive")
    x0 = frame["rx_x"].min() - GRID_MARGIN_M
    x1 = frame["rx_x"].max() + GRID_MARGIN_M
    y0 = frame["rx_y"].min() - GRID_MARGIN_M
    y1 = frame["rx_y"].max() + GRID_MARGIN_M
    xs = np.arange(x0, x1 + spacing_m, spacing_m)
    ys = np.arange(y0, y1 + spacing_m, spacing_m)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return grid_x.ravel(), grid_y.ravel()


def _cell_reach(catalog_coverage: pd.DataFrame) -> pd.Series:
    reach = catalog_coverage.set_index("cell_key")["max_distance_m"] * REACH_MARGIN
    return reach.clip(upper=MAX_REACH_M)


def compute_city_coverage(
    predictor: Predictor,
    rasters: RasterPair,
    cells: pd.DataFrame,
    reach: pd.Series,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    profile_points: int,
    beams: dict[str, list[int]],
    min_distance_m: float = 5.0,
    max_distance_m: float = 30000.0,
    progress: Callable[[int, int, str, int], None] | None = None,
) -> pd.DataFrame:
    """Strongest prediction per grid point per (rat, operator, band), one cell at a time."""
    tree = cKDTree(np.column_stack([grid_x, grid_y]))
    longitude, latitude = unproject_coordinates(grid_x, grid_y)
    best: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}

    for position, (_, cell) in enumerate(cells.iterrows()):
        key = str(cell["cell_key"])
        tx_x, tx_y = project_coordinates(
            np.array([cell["tx_longitude"]]), np.array([cell["tx_latitude"]])
        )
        inside = np.asarray(tree.query_ball_point([tx_x[0], tx_y[0]], float(reach[key])), dtype=int)
        if progress is not None:
            progress(position, len(cells), key, len(inside))
        if not len(inside):
            continue

        frame, profiles, valid = build_links(
            cell, longitude[inside], latitude[inside], beams.get(key, [-1]), rasters, profile_points
        )
        valid &= frame["distance_m"].between(min_distance_m, max_distance_m).to_numpy()
        if not valid.any():
            continue
        frame = frame.loc[valid].reset_index(drop=True)
        served = predictor.serve(frame, profiles[valid])

        # build_links repeats each position once per beam, so fold the beams down first.
        rows = pd.DataFrame(
            {
                "point": np.repeat(inside, len(beams.get(key, [-1])))[valid],
                "rsrp_dbm": served["rsrp_dbm"].to_numpy(),
                "width_db": (
                    served["interval_upper_dbm"] - served["interval_lower_dbm"]
                ).to_numpy(),
                "beam_index": frame["beam_index"].to_numpy(),
                "distance_m": frame["distance_m"].to_numpy(),
            }
        )
        rows = rows.loc[rows.groupby("point")["rsrp_dbm"].idxmax()]

        group = (str(cell["rat"]), str(cell["operator"]), str(cell["band"]))
        current = best.get(group)
        if current is None:
            current = {
                "rsrp": np.full(len(grid_x), -np.inf, dtype=np.float32),
                "width": np.zeros(len(grid_x), dtype=np.float32),
                "beam": np.full(len(grid_x), -1, dtype=np.int16),
                "distance": np.zeros(len(grid_x), dtype=np.float32),
                "cell": np.zeros(len(grid_x), dtype=np.int32),
            }
            best[group] = current
        index = rows["point"].to_numpy()
        stronger = rows["rsrp_dbm"].to_numpy() > current["rsrp"][index]
        hit = index[stronger]
        current["rsrp"][hit] = rows["rsrp_dbm"].to_numpy()[stronger]
        current["width"][hit] = rows["width_db"].to_numpy()[stronger]
        current["beam"][hit] = rows["beam_index"].to_numpy()[stronger]
        current["distance"][hit] = rows["distance_m"].to_numpy()[stronger]
        current["cell"][hit] = position

    key_by_position = cells["cell_key"].to_numpy()
    frames = []
    for (rat, operator, band), values in best.items():
        covered = np.isfinite(values["rsrp"])
        frames.append(
            pd.DataFrame(
                {
                    "longitude": longitude[covered].astype(np.float32),
                    "latitude": latitude[covered].astype(np.float32),
                    "rat": rat,
                    "operator": operator,
                    "band": band,
                    "cell_key": key_by_position[values["cell"][covered]],
                    "beam_index": values["beam"][covered],
                    "rsrp_dbm": values["rsrp"][covered],
                    "width_db": values["width"][covered],
                    "distance_m": values["distance"][covered],
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build(config: ProjectConfig, spacing_m: float = 35.0) -> dict[str, object]:
    from radiotwin.serving.radio_map import CellCatalog

    predictor = Predictor.load(config.paths.models, config.paths.processed, config.paths.reports)
    catalog = CellCatalog.from_processed(config.paths.processed)
    frame = load_processed(config).frame
    grid_x, grid_y = city_grid(frame, spacing_m)

    # One window over the whole area, read once. Letting extract_profiles open its own per cell
    # would re-read tens of megabytes fifteen hundred times.
    margin = MAX_REACH_M + GRID_MARGIN_M
    bounds = (
        grid_x.min() - margin,
        grid_y.min() - margin,
        grid_x.max() + margin,
        grid_y.max() + margin,
    )
    rasters = RasterPair.covering(raster_paths(config), bounds)

    cells = catalog.cells
    reach = _cell_reach(catalog.coverage)
    started = time.perf_counter()

    def report(position: int, total: int, key: str, points: int) -> None:
        if position % 100 == 0:
            elapsed = time.perf_counter() - started
            print(f"  cell {position:>5}/{total}  {key:<14} {points:>6} points  {elapsed:6.0f}s")

    coverage = compute_city_coverage(
        predictor,
        rasters,
        cells,
        reach,
        grid_x,
        grid_y,
        config.data.profile_points,
        catalog.beams,
        config.data.min_distance_m,
        config.data.max_distance_m,
        progress=report,
    )
    config.paths.reports.mkdir(parents=True, exist_ok=True)
    target = config.paths.reports / "city_coverage.parquet"
    coverage.to_parquet(target, index=False)

    summary = {
        "spacing_m": spacing_m,
        "candidate_grid_points": len(grid_x),
        "output_grid_points": int(coverage[["longitude", "latitude"]].drop_duplicates().shape[0]),
        "rows": len(coverage),
        "groups": int(coverage.groupby(["rat", "operator", "band"]).ngroups)
        if len(coverage)
        else 0,
        "cells_contributing": int(coverage["cell_key"].nunique()) if len(coverage) else 0,
        "bounds": {
            "west": float(coverage["longitude"].min()) if len(coverage) else None,
            "south": float(coverage["latitude"].min()) if len(coverage) else None,
            "east": float(coverage["longitude"].max()) if len(coverage) else None,
            "north": float(coverage["latitude"].max()) if len(coverage) else None,
        },
        "seconds": round(time.perf_counter() - started, 1),
        "file": str(target),
        "megabytes": round(target.stat().st_size / 1e6, 1),
    }
    (config.paths.reports / "city_coverage.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_coverage(config_path: Path | None = None, spacing_m: float = 35.0) -> None:
    print(json.dumps(build(load_config(config_path), spacing_m), indent=2))

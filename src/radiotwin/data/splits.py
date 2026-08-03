"""Split measurements by location so no receiver position is shared between splits.

Tiles have hard edges, so rows within `buffer_m` of an earlier split are dropped: urban shadow
fading decorrelates over 20-50 m, and closer pairs are effectively the same observation. The
buffer is applied cumulatively in split order, so test is separated from calibration and
validation as well as from train - otherwise model selection and interval calibration would both
have seen points metres from the test set. Calibration gets its own tiles because validation
residuals, having driven early stopping and model selection, are too optimistic to size an
interval.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SPLIT_RATIOS: dict[str, float] = {
    "train": 0.62,
    "validation": 0.13,
    "calibration": 0.10,
    "test": 0.15,
}

DEFAULT_BUFFER_M = 50.0


def tile_id(x: pd.Series, y: pd.Series, tile_size_m: int) -> pd.Series:
    return (
        np.floor(x / tile_size_m).astype("int64").astype(str)
        + ":"
        + np.floor(y / tile_size_m).astype("int64").astype(str)
    )


def _tile_score(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_spatial_splits(
    frame: pd.DataFrame,
    tile_size_m: int = 250,
    seed: int = 42,
    buffer_m: float = DEFAULT_BUFFER_M,
) -> pd.DataFrame:
    """Assign each receiver tile to one split, then drop buffered rows near training ground."""
    result = frame.copy()
    result["receiver_tile"] = tile_id(result["rx_x"], result["rx_y"], tile_size_m)

    # Each tile is assigned independently from its hash, so the seed genuinely changes the
    # partition rather than only breaking ties in a greedy fill.
    bounds: list[tuple[str, float]] = []
    running = 0.0
    for name, ratio in SPLIT_RATIOS.items():
        running += ratio
        bounds.append((name, running))
    scores = {tile: _tile_score(tile, seed) for tile in result["receiver_tile"].unique()}
    mapping = {
        tile: next(name for name, edge in bounds if score < edge or name == bounds[-1][0])
        for tile, score in scores.items()
    }
    result["split"] = result["receiver_tile"].map(mapping)

    if buffer_m > 0:
        for index, name in enumerate(SPLIT_RATIOS):
            earlier = result.loc[
                result["split"].isin(list(SPLIT_RATIOS)[:index]), ["rx_x", "rx_y"]
            ].drop_duplicates()
            if earlier.empty:
                continue
            current = (result["split"] == name).to_numpy()
            if not current.any():
                continue
            distance, _ = cKDTree(earlier.to_numpy(dtype=float)).query(
                result.loc[current, ["rx_x", "rx_y"]].to_numpy(dtype=float)
            )
            keep = np.ones(len(result), dtype=bool)
            keep[current] = distance >= buffer_m
            result = result.loc[keep].copy()
    return result.reset_index(drop=True)


def split_diagnostics(frame: pd.DataFrame) -> dict[str, object]:
    """Closest approach between every pair of splits, which is what the buffer has to enforce."""
    positions = {
        name: group[["rx_x", "rx_y"]].drop_duplicates().to_numpy(dtype=float)
        for name, group in frame.groupby("split")
    }
    pairs: dict[str, float] = {}
    names = [name for name in SPLIT_RATIOS if name in positions and len(positions[name])]
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            distance, _ = cKDTree(positions[first]).query(positions[second])
            pairs[f"{first}_to_{second}"] = float(distance.min())
    if "train" not in positions or "test" not in positions:
        return {"minimum_separation_m": pairs}
    distance, _ = cKDTree(positions["train"]).query(positions["test"])
    return {
        "unique_test_locations": len(positions["test"]),
        "minimum_separation_m": pairs,
        "test_to_train_distance_m": {
            "min": float(distance.min()),
            "median": float(np.median(distance)),
            "mean": float(distance.mean()),
        },
    }


def write_split_lock(frame: pd.DataFrame, path: Path, tile_size_m: int, seed: int) -> None:
    payload = {
        "method": "sha256 tile hash with training buffer",
        "crs": "EPSG:31287",
        "tile_size_m": tile_size_m,
        "buffer_m": DEFAULT_BUFFER_M,
        "seed": seed,
        "ratios": SPLIT_RATIOS,
        "tile_counts": frame.drop_duplicates("receiver_tile")["split"].value_counts().to_dict(),
        "sample_counts": frame["split"].value_counts().to_dict(),
        "diagnostics": split_diagnostics(frame),
        "tiles": (
            frame[["receiver_tile", "split"]]
            .drop_duplicates()
            .sort_values("receiver_tile")
            .to_dict("records")
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

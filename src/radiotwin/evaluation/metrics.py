from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float | int | None]:
    absolute = np.abs(np.asarray(target) - np.asarray(prediction))
    return {
        "mae": float(mean_absolute_error(target, prediction)),
        "rmse": float(mean_squared_error(target, prediction) ** 0.5),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.quantile(absolute, 0.9)),
        # Undefined for a single sample, which happens in the thinner subgroup breakdowns.
        "r2": float(r2_score(target, prediction)) if len(target) > 1 else None,
        "sample_count": len(target),
    }


def tile_bootstrap_mae(
    target: np.ndarray,
    prediction: np.ndarray,
    tiles: np.ndarray,
    iterations: int = 500,
    seed: int = 42,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    unique = np.unique(tiles)
    tile_indices = {tile: np.flatnonzero(tiles == tile) for tile in unique}
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([tile_indices[tile] for tile in sampled])
        estimates[index] = np.abs(target[rows] - prediction[rows]).mean()
    return {
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
        "iterations": iterations,
        "resampling_unit": "receiver_tile",
    }


def grouped_metrics(
    frame: Any, target_column: str, prediction_column: str, group_column: str
) -> dict[str, dict[str, float | int | None]]:
    return {
        str(name): regression_metrics(
            group[target_column].to_numpy(), group[prediction_column].to_numpy()
        )
        for name, group in frame.groupby(group_column, observed=True, dropna=False)
    }

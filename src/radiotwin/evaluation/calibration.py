from __future__ import annotations

import math

import numpy as np


def conformal_quantile(
    target: np.ndarray,
    prediction: np.ndarray,
    sigma: np.ndarray | None = None,
    coverage: float = 0.90,
) -> float:
    scale = np.ones_like(target, dtype=float) if sigma is None else np.clip(sigma, 1e-3, None)
    scores = np.abs(np.asarray(target) - np.asarray(prediction)) / scale
    level = min(1.0, math.ceil((len(scores) + 1) * coverage) / len(scores))
    return float(np.quantile(scores, level, method="higher"))


def prediction_interval(
    prediction: np.ndarray, correction: float, sigma: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    scale = np.ones_like(prediction, dtype=float) if sigma is None else np.clip(sigma, 1e-3, None)
    half_width = correction * scale
    return prediction - half_width, prediction + half_width


def interval_metrics(target: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, float]:
    return {
        "coverage": float(((target >= lower) & (target <= upper)).mean()),
        "mean_width_db": float(np.mean(upper - lower)),
    }

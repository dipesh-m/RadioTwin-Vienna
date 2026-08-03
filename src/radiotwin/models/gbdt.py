"""The gradient-boosted model, defined once.

Pinned to CPU so the fitted trees come out identical on every machine, which is what lets a
clean clone reproduce the served number to four decimals.
"""

from __future__ import annotations

import xgboost as xgb


def booster(estimators: int, seed: int, early_stopping: int | None = 50) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=estimators,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.9,
        min_child_weight=5,
        objective="reg:squarederror",
        tree_method="hist",
        device="cpu",
        random_state=seed,
        early_stopping_rounds=early_stopping,
    )

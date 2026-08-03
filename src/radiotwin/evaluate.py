"""Score every model on untouched test tiles and pick the one that gets served.

The neural numbers describe the exact checkpoint `radiotwin train` wrote, with no ensembling,
because an ensemble is not what the API loads. Selection uses validation only; test metrics come
afterwards. Intervals are calibrated on the `calibration` split, which neither early stopping nor
selection has seen, and model comparisons are paired bootstraps over receiver tiles.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from radiotwin.config import ProjectConfig, load_config
from radiotwin.evaluation.calibration import (
    conformal_quantile,
    interval_metrics,
    prediction_interval,
)
from radiotwin.evaluation.metrics import grouped_metrics, regression_metrics, tile_bootstrap_mae
from radiotwin.models.baselines import CALIBRATION_COLUMN, CellCalibration, LogDistanceRegressor
from radiotwin.models.gbdt import booster
from radiotwin.models.tabular import FeaturePreprocessor
from radiotwin.serving.predictor import MODEL_NAMES, Predictor
from radiotwin.train import ProcessedData, load_processed

TARGET = "rsrp_dbm"
COVERAGE = 0.90

ABLATIONS: dict[str, list[str]] = {
    "geometry_only": ["log10_distance", "frequency_mhz", "log10_frequency_mhz", "tx_height_m"],
    "geometry_plus_sector": [
        "log10_distance",
        "frequency_mhz",
        "log10_frequency_mhz",
        "tx_height_m",
        "azimuth_diff_sin",
        "azimuth_diff_cos",
        "elevation_angle_deg",
    ],
}


def _predictions(predictor: Predictor, data: ProcessedData, split: str) -> pd.DataFrame:
    frame, profiles = data.split(split)
    frame = frame.reset_index(drop=True)
    output = predictor.all_models(frame, profiles)
    output.insert(0, TARGET, frame[TARGET].to_numpy())
    return pd.concat([frame, output.drop(columns=[TARGET])], axis=1)


def paired_tile_bootstrap(
    frame: pd.DataFrame,
    better: str,
    worse: str,
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap the per-tile MAE difference on shared resamples.

    Comparing two marginal confidence intervals understates significance because both models
    are scored on the same tiles; the difference has to be resampled jointly.
    """
    rng = np.random.default_rng(seed)
    target = frame[TARGET].to_numpy()
    left = np.abs(target - frame[worse].to_numpy())
    right = np.abs(target - frame[better].to_numpy())
    tiles = frame["receiver_tile"].to_numpy()
    unique = np.unique(tiles)
    index = {tile: np.flatnonzero(tiles == tile) for tile in unique}
    estimates = np.empty(iterations, dtype=float)
    for step in range(iterations):
        rows = np.concatenate([index[tile] for tile in rng.choice(unique, len(unique), True)])
        estimates[step] = left[rows].mean() - right[rows].mean()
    return {
        "mean_improvement_db": float(left.mean() - right.mean()),
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
        "probability_better": float((estimates > 0).mean()),
        "iterations": iterations,
    }


# Roughly "how much machinery does serving this involve", used only to break ties.
COMPLEXITY: dict[str, int] = {
    "group_median": 0,
    "uma_reference": 1,
    "log_distance": 2,
    "xgboost": 3,
    "link_profile_net": 4,
}


def select_model(
    validation: pd.DataFrame, models: dict[str, Any], seed: int
) -> tuple[str, dict[str, Any]]:
    """Choose what to serve, using validation data only.

    Taking the lowest validation MAE outright makes the decision turn on differences far
    smaller than the noise in the estimate. Instead the best model is compared against each
    rival with a paired bootstrap over receiver tiles, and among the models it cannot be shown
    to beat, the simplest one wins. This is the one-standard-error idea: prefer the plainer
    model unless the complicated one has earned it.
    """
    leader = min(MODEL_NAMES, key=lambda name: models[name]["validation"]["mae"])
    comparisons: dict[str, dict[str, float | int]] = {}
    tied = [leader]
    for name in MODEL_NAMES:
        if name == leader:
            continue
        result = paired_tile_bootstrap(validation, leader, name, iterations=1000, seed=seed)
        comparisons[name] = result
        if result["lower"] <= 0:
            tied.append(name)
    selected = min(tied, key=lambda name: (COMPLEXITY[name], models[name]["validation"]["mae"]))
    return selected, {
        "rule": "lowest validation MAE, then simplest model within bootstrap noise of it",
        "validation_leader": leader,
        "statistically_tied_with_leader": sorted(tied, key=lambda name: COMPLEXITY[name]),
        "leader_vs_others_on_validation": comparisons,
    }


def _subgroups(
    test: pd.DataFrame, validation: pd.DataFrame, model: str
) -> dict[str, dict[str, Any]]:
    enriched = test.copy()
    # Bin edges come from validation so the reported groups do not depend on test values.
    for column, source in (("blocked_fraction", "obstruction"), ("distance_m", "distance")):
        edges = np.unique(np.quantile(validation[column], [0, 0.25, 0.5, 0.75, 1.0]))
        # Both outer edges have to reach past the test range, or a test row outside the
        # validation span falls into a "nan" bucket in the published breakdown.
        edges[0] = min(edges[0], enriched[column].min()) - 1e-9
        edges[-1] = max(edges[-1], enriched[column].max()) + 1e-9
        enriched[f"{source}_quartile"] = pd.cut(enriched[column], edges.tolist()).astype(str)
    groups = ["rat", "operator", "band", "distance_quartile", "obstruction_quartile"]
    if enriched["rat"].eq("NR").any():
        groups.append("beam_label")
    return {name: grouped_metrics(enriched, TARGET, model, name) for name in groups}


def beam_selection(
    test: pd.DataFrame, train: pd.DataFrame, models: tuple[str, ...]
) -> dict[str, Any]:
    """Which SSB beam should a receiver use? Measured against the strongest observed beam."""
    nr = test.loc[test["rat"].eq("NR")].copy()
    if nr.empty:
        return {"applicable": False}
    location = ["cell_key", "rx_grid_x", "rx_grid_y"]
    counts = nr.groupby(location)["beam_index"].transform("size")
    nr = nr.loc[counts >= 2].copy()
    if nr.empty:
        return {"applicable": False}

    grouped = nr.groupby(location, sort=False)
    measured_best = grouped[TARGET].idxmax()
    best_rsrp = nr.loc[measured_best, TARGET].to_numpy()
    truth = nr.loc[measured_best, "beam_index"].to_numpy()

    nr_train = train.loc[train["rat"].eq("NR")]
    popular = (
        nr_train.loc[nr_train.groupby(location, sort=False)[TARGET].idxmax(), "beam_index"]
        .value_counts()
        .idxmax()
        if not nr_train.empty
        else 0
    )

    results: dict[str, Any] = {
        "applicable": True,
        "locations": len(measured_best),
        "mean_beams_per_location": float(grouped.size().mean()),
        "strategies": {},
    }

    def score(chosen_index: Any, label: str) -> None:
        chosen_beam = nr.loc[chosen_index, "beam_index"].to_numpy()
        chosen_rsrp = nr.loc[chosen_index, TARGET].to_numpy()
        results["strategies"][label] = {
            "top1_accuracy": float((chosen_beam == truth).mean()),
            "mean_rsrp_loss_db": float(np.mean(best_rsrp - chosen_rsrp)),
            "median_rsrp_loss_db": float(np.median(best_rsrp - chosen_rsrp)),
        }

    score(grouped["beam_index"].idxmin(), "lowest_beam_index")
    fixed = nr.assign(_match=(nr["beam_index"] == popular).astype(int))
    score(fixed.groupby(location, sort=False)["_match"].idxmax(), f"always_beam_{popular}")
    for name in models:
        score(grouped[name].idxmax(), name)
    return results


def _ablations(data: ProcessedData, predictor: Predictor, config: ProjectConfig) -> dict[str, Any]:
    """Retrain the tree model on reduced feature sets to show what the city model contributes."""
    train_frame, _ = data.split("train")
    validation_frame, _ = data.split("validation")
    test_frame, _ = data.split("test")
    categorical = predictor.preprocessor.categorical_features
    results: dict[str, Any] = {}
    full = predictor.preprocessor.continuous_features
    variants = dict(ABLATIONS)
    variants["geometry_plus_city_model"] = [name for name in full if name != CALIBRATION_COLUMN]
    variants["plus_cell_calibration"] = full

    for name, columns in variants.items():

        def matrix(frame: pd.DataFrame, columns: list[str] = columns) -> np.ndarray:
            numerical = frame[columns].to_numpy(dtype=np.float32)
            encoded = predictor.preprocessor.categorical(frame).astype(np.float32)
            return np.column_stack([numerical, encoded])

        model = booster(config.training.xgb_estimators, config.data.seed)
        model.fit(
            matrix(train_frame),
            train_frame[TARGET],
            eval_set=[(matrix(validation_frame), validation_frame[TARGET])],
            verbose=False,
        )
        results[name] = {
            "features": len(columns) + len(categorical),
            "validation": regression_metrics(
                validation_frame[TARGET].to_numpy(), model.predict(matrix(validation_frame))
            ),
            "test": regression_metrics(
                test_frame[TARGET].to_numpy(), model.predict(matrix(test_frame))
            ),
        }
    return results


def coverage_holes(
    test: pd.DataFrame, models: tuple[str, ...], threshold_dbm: float = -110.0
) -> dict[str, Any]:
    """Can the model find weak-coverage spots it has never visited?

    Planners care less about the exact dB than about where service falls below a usable level,
    so the regression is also scored as a detection problem at a fixed threshold.
    """
    actual = (test[TARGET] < threshold_dbm).to_numpy()
    result: dict[str, Any] = {
        "threshold_dbm": threshold_dbm,
        "actual_rate": float(actual.mean()),
        "positives": int(actual.sum()),
        "models": {},
    }
    if actual.all() or not actual.any():
        return result
    for name in models:
        predicted = (test[name] < threshold_dbm).to_numpy()
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, average="binary", zero_division=0
        )
        result["models"][name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc_score(actual, -test[name].to_numpy())),
        }
    return result


def permutation_importance(
    predictor: Predictor, test: pd.DataFrame, seed: int = 42, repeats: int = 3
) -> list[dict[str, float | str]]:
    """Rank features by how much shuffling one of them costs the tree model."""
    rng = np.random.default_rng(seed)
    columns = predictor.preprocessor.tabular_columns
    matrix = predictor.preprocessor.tabular(test)
    target = test[TARGET].to_numpy()
    reference = float(np.abs(target - predictor.booster.predict(matrix)).mean())
    scores: list[dict[str, float | str]] = []
    for index, name in enumerate(columns):
        deltas = []
        for _ in range(repeats):
            shuffled = matrix.copy()
            shuffled[:, index] = rng.permutation(shuffled[:, index])
            deltas.append(float(np.abs(target - predictor.booster.predict(shuffled)).mean()))
        scores.append(
            {
                "feature": name,
                "mae_increase_db": float(np.mean(deltas) - reference),
                "mae_increase_std": float(np.std(deltas)),
            }
        )
    return sorted(scores, key=lambda row: float(row["mae_increase_db"]), reverse=True)


def unseen_cell_generalisation(
    data: ProcessedData, predictor: Predictor, config: ProjectConfig
) -> dict[str, Any]:
    """How well does the model do on transmitters it has never seen?

    The primary split holds out locations, not cells, so every test cell also appears in
    training. This repartitions by cell instead. It holds out transmitters but not locations, so
    it answers "a new cell in a surveyed area" rather than "a new cell in unmapped ground".
    The tree model is used here because it retrains in seconds.
    """
    frame = data.frame
    keys = frame["cell_key"].astype(str)
    held_out = keys.map(
        lambda key: (
            int.from_bytes(
                hashlib.sha256(f"cell:{config.data.seed}:{key}".encode()).digest()[:8], "big"
            )
            / 2**64
            < 0.20
        )
    )
    train_frame = frame.loc[~held_out]
    test_frame = frame.loc[held_out]
    if train_frame.empty or test_frame.empty:
        return {"applicable": False}

    # Refit every learned component after the cell holdout. Reusing the primary experiment's
    # baseline or preprocessor would expose the held-out cells' targets through fitted state.
    log_distance = LogDistanceRegressor().fit(train_frame)
    calibration = CellCalibration().fit(train_frame, log_distance.predict(train_frame))
    train_frame = calibration.apply(train_frame.drop(columns=CALIBRATION_COLUMN, errors="ignore"))
    test_frame = calibration.apply(test_frame.drop(columns=CALIBRATION_COLUMN, errors="ignore"))
    preprocessor = FeaturePreprocessor.fit(train_frame)

    model = booster(config.training.xgb_estimators, config.data.seed, early_stopping=None)
    model.fit(preprocessor.tabular(train_frame), train_frame[TARGET], verbose=False)
    prediction = model.predict(preprocessor.tabular(test_frame))
    baseline = log_distance.predict(test_frame)
    return {
        "applicable": True,
        "train_cells": int(train_frame["cell_key"].nunique()),
        "held_out_cells": int(test_frame["cell_key"].nunique()),
        "held_out_rows": len(test_frame),
        "xgboost": regression_metrics(test_frame[TARGET].to_numpy(), prediction),
        "log_distance": regression_metrics(test_frame[TARGET].to_numpy(), baseline),
    }


def evaluate(config: ProjectConfig) -> dict[str, Any]:
    data = load_processed(config)
    predictor = Predictor.load(config.paths.models, config.paths.processed, config.paths.reports)
    data.frame = predictor.with_calibration(data.frame)
    splits = {
        name: _predictions(predictor, data, name) for name in ("validation", "calibration", "test")
    }
    validation, calibration, test = splits["validation"], splits["calibration"], splits["test"]
    train_frame, _ = data.split("train")

    models: dict[str, Any] = {}
    for name in MODEL_NAMES:
        models[name] = {
            "validation": regression_metrics(
                validation[TARGET].to_numpy(), validation[name].to_numpy()
            ),
            "test": regression_metrics(test[TARGET].to_numpy(), test[name].to_numpy()),
        }
        models[name]["test"]["mae_95_ci"] = tile_bootstrap_mae(
            test[TARGET].to_numpy(),
            test[name].to_numpy(),
            test["receiver_tile"].to_numpy(),
            seed=config.data.seed,
        )

    selected, selection = select_model(validation, models, config.data.seed)

    # Calibrated around the model that ships. The network's variance head supplies
    # the per-point scale even when a tree model provides the point estimate; the conformal step
    # then fixes the width so the interval means what it says for whatever is served.
    correction = conformal_quantile(
        calibration[TARGET].to_numpy(),
        calibration[selected].to_numpy(),
        calibration["link_profile_net_sigma"].to_numpy(),
        COVERAGE,
    )
    lower, upper = prediction_interval(
        test[selected].to_numpy(), correction, test["link_profile_net_sigma"].to_numpy()
    )
    conformal = {
        "target_coverage": COVERAGE,
        "correction": correction,
        "calibration_split": "calibration",
        "calibration_rows": len(calibration),
        **interval_metrics(test[TARGET].to_numpy(), lower, upper),
    }
    conformal["coverage_by_rat"] = {
        str(rat): float(
            (
                (group[TARGET] >= group[selected] - correction * group["link_profile_net_sigma"])
                & (group[TARGET] <= group[selected] + correction * group["link_profile_net_sigma"])
            ).mean()
        )
        for rat, group in test.groupby("rat", observed=True)
    }

    comparisons = {
        f"{selected}_vs_log_distance": paired_tile_bootstrap(
            test, selected, "log_distance", seed=config.data.seed
        ),
        "link_profile_net_vs_xgboost": paired_tile_bootstrap(
            test, "link_profile_net", "xgboost", seed=config.data.seed
        ),
    }

    manifest_path = config.paths.models / "training_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )

    metrics: dict[str, Any] = {
        "models": models,
        "selected_model": selected,
        "selection": selection,
        "conformal": conformal,
        "comparisons": comparisons,
        "subgroups": _subgroups(test, validation, selected),
        "beam_selection": beam_selection(
            test, train_frame, ("log_distance", "xgboost", "link_profile_net")
        ),
        "coverage_holes": coverage_holes(test, MODEL_NAMES),
        "feature_importance": permutation_importance(predictor, test, config.data.seed),
        "unseen_cells": unseen_cell_generalisation(data, predictor, config),
        "ablations": _ablations(data, predictor, config),
        "neural_seeds": manifest.get("neural_runs", []),
        "split_counts": {name: len(frame) for name, frame in splits.items()},
        "device": manifest.get("device"),
    }

    reports = config.paths.reports
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    keep = [
        "rat",
        "operator",
        "band",
        "beam_index",
        "beam_label",
        "cell_key",
        "receiver_tile",
        "latitude",
        "longitude",
        "rx_x",
        "rx_y",
        "distance_m",
        "blocked_fraction",
        "line_of_sight",
        "observation_count",
        TARGET,
        *MODEL_NAMES,
        "link_profile_net_sigma",
    ]
    test_output = test[keep].copy()
    test_output["interval_lower"] = lower
    test_output["interval_upper"] = upper
    test_output.to_parquet(reports / "test_predictions.parquet", index=False)
    validation[keep].to_parquet(reports / "validation_predictions.parquet", index=False)
    calibration[keep].to_parquet(reports / "calibration_predictions.parquet", index=False)

    baseline_mae = models["log_distance"]["test"]["mae"]
    artifact = {
        "link_profile_net": "link_profile_net.pt",
        "xgboost": "xgboost.json",
    }.get(selected, "baselines.pkl")
    registry = {
        "selected_serving_model": selected,
        "artifact_path": str(config.paths.models / artifact),
        "validation_mae": models[selected]["validation"]["mae"],
        "test_metrics": models[selected]["test"],
        "improvement_over_log_distance": float(
            (baseline_mae - models[selected]["test"]["mae"]) / baseline_mae
        ),
        "conformal": conformal,
        "dataset": {
            key: predictor.metadata.get(key)
            for key in ("samples", "rat_counts", "receiver_grid_m", "split_tile_m")
        },
        "device": manifest.get("device"),
    }
    (reports / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return metrics


def run_evaluation(config_path: Path | None = None) -> None:
    metrics = evaluate(load_config(config_path))
    summary = {
        "selected_model": metrics["selected_model"],
        "test_mae": {
            name: round(metrics["models"][name]["test"]["mae"], 3) for name in MODEL_NAMES
        },
        "conformal_coverage": round(metrics["conformal"]["coverage"], 4),
        "beam_selection": metrics["beam_selection"].get("strategies", {}),
    }
    print(json.dumps(summary, indent=2, default=str))

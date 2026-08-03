"""Fit the baselines, the gradient-boosted model and LinkProfileNet.

Everything learned here - scaler statistics, category vocabularies, baseline coefficients,
boosting rounds, network weights - is estimated on training tiles only. Validation tiles are
used for early stopping and for choosing which model gets served; test tiles are never touched
in this module.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch.utils.data import DataLoader, TensorDataset

from radiotwin.config import ProjectConfig, load_config
from radiotwin.models.baselines import (
    CellCalibration,
    GroupMedianRegressor,
    LogDistanceRegressor,
    UmaReference,
    calibrated_baseline,
)
from radiotwin.models.gbdt import booster
from radiotwin.models.link_profile_net import (
    LinkProfileNet,
    heteroscedastic_loss,
    parameter_count,
)
from radiotwin.models.tabular import FeaturePreprocessor


@dataclass
class ProcessedData:
    frame: pd.DataFrame
    profiles: np.ndarray

    def split(self, name: str) -> tuple[pd.DataFrame, np.ndarray]:
        mask = self.frame["split"].eq(name).to_numpy()
        return self.frame.loc[mask], self.profiles[mask]


def load_processed(config: ProjectConfig) -> ProcessedData:
    features = config.paths.processed / "features.parquet"
    profiles = config.paths.processed / "profiles.npy"
    if not features.exists() or not profiles.exists():
        raise FileNotFoundError(
            f"No processed dataset in {config.paths.processed}. Run 'radiotwin prepare' first."
        )
    frame = pd.read_parquet(features).reset_index(drop=True)
    stack = np.load(profiles)
    if len(frame) != len(stack):
        raise ValueError("features.parquet and profiles.npy disagree on row count")
    return ProcessedData(frame=frame, profiles=stack)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _profile_stats(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = profiles.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = profiles.std(axis=(0, 2), keepdims=True).clip(min=1e-5).astype(np.float32)
    return mean, std


def _dataset(
    frame: pd.DataFrame,
    profiles: np.ndarray,
    preprocessor: FeaturePreprocessor,
    baseline: LogDistanceRegressor,
    mean: np.ndarray,
    std: np.ndarray,
) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(preprocessor.numerical(frame)),
        torch.from_numpy(preprocessor.categorical(frame)),
        torch.from_numpy(((profiles - mean) / std).astype(np.float32)),
        torch.from_numpy(calibrated_baseline(baseline, frame).astype(np.float32)),
        torch.from_numpy(frame["rsrp_dbm"].to_numpy(dtype=np.float32)),
    )


@torch.inference_mode()
def _mean_absolute_error(
    model: LinkProfileNet, loader: DataLoader[Any], device: torch.device
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for numerical, categorical, profile, baseline, target in loader:
        numerical = numerical.to(device)
        categorical = categorical.to(device)
        profile = profile.to(device)
        baseline = baseline.to(device)
        target = target.to(device)
        residual, _ = model(numerical, categorical, profile)
        total += torch.abs(target - (baseline + residual)).sum().item()
        count += target.numel()
    return total / max(count, 1)


def train_neural(
    data: ProcessedData,
    config: ProjectConfig,
    preprocessor: FeaturePreprocessor,
    baseline: LogDistanceRegressor,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_frame, train_profiles = data.split("train")
    validation_frame, validation_profiles = data.split("validation")
    mean, std = _profile_stats(train_profiles)

    train_loader = DataLoader(
        _dataset(train_frame, train_profiles, preprocessor, baseline, mean, std),
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.workers,
        drop_last=False,
    )
    validation_loader = DataLoader(
        _dataset(validation_frame, validation_profiles, preprocessor, baseline, mean, std),
        batch_size=max(config.training.batch_size, 2048),
        shuffle=False,
        num_workers=config.training.workers,
    )

    model = LinkProfileNet(
        numerical_features=len(preprocessor.continuous_features),
        category_sizes=preprocessor.category_sizes,
        profile_channels=data.profiles.shape[1],
        hidden_dim=config.training.hidden_dim,
        dropout=config.training.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.training.epochs)

    best_mae = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, config.training.epochs + 1):
        model.train()
        running = 0.0
        batches = 0
        for numerical, categorical, profile, baseline_value, target in train_loader:
            numerical = numerical.to(device)
            categorical = categorical.to(device)
            profile = profile.to(device)
            baseline_value = baseline_value.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            residual, log_variance = model(numerical, categorical, profile)
            loss = heteroscedastic_loss(residual, log_variance, baseline_value, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        schedule.step()

        validation_mae = _mean_absolute_error(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(batches, 1),
                "validation_mae": validation_mae,
            }
        )
        if validation_mae < best_mae - 1e-4:
            best_mae = validation_mae
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= config.training.patience:
                break

    return {
        "seed": seed,
        "validation_mae": best_mae,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "parameter_count": parameter_count(model),
        "seconds": round(time.perf_counter() - started, 1),
        "state": best_state,
        "profile_mean": mean,
        "profile_std": std,
        "history": history,
    }


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def train(config: ProjectConfig) -> dict[str, Any]:
    data = load_processed(config)
    train_frame, _ = data.split("train")
    validation_frame, _ = data.split("validation")
    if train_frame.empty or validation_frame.empty:
        raise ValueError("Both the train and validation splits must contain rows")

    output = config.paths.models
    output.mkdir(parents=True, exist_ok=True)
    device = select_device()

    group_median = GroupMedianRegressor().fit(train_frame)
    log_distance = LogDistanceRegressor().fit(train_frame)
    uma_reference = UmaReference().fit(train_frame)

    # Fitted on training rows only, then attached to every split so the learned models can use
    # it as an ordinary feature.
    calibration = CellCalibration().fit(train_frame, log_distance.predict(train_frame))
    data.frame = calibration.apply(data.frame)
    train_frame, _ = data.split("train")
    validation_frame, _ = data.split("validation")

    preprocessor = FeaturePreprocessor.fit(train_frame)

    with (output / "preprocessor.pkl").open("wb") as handle:
        pickle.dump(preprocessor, handle)
    with (output / "baselines.pkl").open("wb") as handle:
        pickle.dump(
            {
                "group_median": group_median,
                "log_distance": log_distance,
                "uma_reference": uma_reference,
                "calibration": calibration,
            },
            handle,
        )

    tree = booster(config.training.xgb_estimators, config.data.seed)
    tree.fit(
        preprocessor.tabular(train_frame),
        train_frame["rsrp_dbm"],
        eval_set=[(preprocessor.tabular(validation_frame), validation_frame["rsrp_dbm"])],
        verbose=False,
    )
    tree.save_model(output / "xgboost.json")

    runs = [
        train_neural(data, config, preprocessor, log_distance, seed, device)
        for seed in config.training.seeds
    ]
    best = min(runs, key=lambda run: run["validation_mae"])
    torch.save(
        {
            "model_state": best["state"],
            "profile_mean": best["profile_mean"],
            "profile_std": best["profile_std"],
            "seed": best["seed"],
            "validation_mae": best["validation_mae"],
            "hidden_dim": config.training.hidden_dim,
            "dropout": config.training.dropout,
            "numerical_features": len(preprocessor.continuous_features),
            "category_sizes": preprocessor.category_sizes,
            "profile_channels": int(data.profiles.shape[1]),
        },
        output / "link_profile_net.pt",
    )
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "device": device.type,
        "torch": torch.__version__,
        "xgboost": xgb.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_commit": _git_commit(),
        "config": config.model_dump(mode="json"),
        "continuous_features": preprocessor.continuous_features,
        "categorical_features": preprocessor.categorical_features,
        "train_rows": len(train_frame),
        "validation_rows": len(validation_frame),
        "calibrated_cells": calibration.coverage,
        "xgboost_best_iteration": int(tree.best_iteration),
        "neural_runs": [
            {
                key: run[key]
                for key in (
                    "seed",
                    "validation_mae",
                    "best_epoch",
                    "epochs_run",
                    "seconds",
                    "parameter_count",
                )
            }
            for run in runs
        ],
        "selected_neural_seed": best["seed"],
        "artifacts": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in ("link_profile_net.pt", "xgboost.json")
        },
    }
    (output / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_training(config_path: Path | None = None) -> None:
    manifest = train(load_config(config_path))
    print(
        json.dumps(
            {
                "device": manifest["device"],
                "neural_runs": manifest["neural_runs"],
                "selected_neural_seed": manifest["selected_neural_seed"],
            },
            indent=2,
        )
    )

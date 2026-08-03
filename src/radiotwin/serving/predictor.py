"""Load trained artifacts and turn feature rows into predictions.

Shared by the evaluation pass, the HTTP API and the Streamlit app, so all three agree on what
"the model" is. Only the checkpoint written by `radiotwin train` is loaded here; there is no
ensembling, because an ensemble is not what gets served.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from radiotwin.models.baselines import (
    CALIBRATION_COLUMN,
    CellCalibration,
    GroupMedianRegressor,
    LogDistanceRegressor,
    UmaReference,
    calibrated_baseline,
)
from radiotwin.models.link_profile_net import LinkProfileNet
from radiotwin.models.tabular import FeaturePreprocessor

# Ordered from knowing nothing about geometry to knowing everything about the environment.
MODEL_NAMES: tuple[str, ...] = (
    "group_median",
    "uma_reference",
    "log_distance",
    "xgboost",
    "link_profile_net",
)


@dataclass
class Predictor:
    preprocessor: FeaturePreprocessor
    group_median: GroupMedianRegressor
    uma_reference: UmaReference
    log_distance: LogDistanceRegressor
    calibration: CellCalibration
    booster: xgb.XGBRegressor
    network: LinkProfileNet
    profile_mean: np.ndarray
    profile_std: np.ndarray
    device: torch.device
    metadata: dict[str, Any]
    registry: dict[str, Any]

    @classmethod
    def load(cls, models: Path, processed: Path, reports: Path) -> Predictor:
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with (models / "preprocessor.pkl").open("rb") as handle:
            preprocessor = pickle.load(handle)
        with (models / "baselines.pkl").open("rb") as handle:
            baselines = pickle.load(handle)
        booster = xgb.XGBRegressor()
        booster.load_model(models / "xgboost.json")
        booster.set_params(device="cpu")
        payload = torch.load(models / "link_profile_net.pt", map_location="cpu", weights_only=False)
        network = LinkProfileNet(
            numerical_features=payload["numerical_features"],
            category_sizes=payload["category_sizes"],
            profile_channels=payload["profile_channels"],
            hidden_dim=payload["hidden_dim"],
            dropout=payload["dropout"],
        )
        network.load_state_dict(payload["model_state"])
        network.eval().to(target)

        # The registry only exists once `radiotwin evaluate` has run, so a model that has been
        # trained but not yet scored still loads, with the defaults below standing in.
        def read(path: Path) -> dict[str, Any]:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

        return cls(
            preprocessor=preprocessor,
            group_median=baselines["group_median"],
            uma_reference=baselines["uma_reference"],
            log_distance=baselines["log_distance"],
            calibration=baselines["calibration"],
            booster=booster,
            network=network,
            profile_mean=payload["profile_mean"],
            profile_std=payload["profile_std"],
            device=target,
            metadata=read(processed / "metadata.json"),
            registry=read(reports / "model_registry.json"),
        )

    @torch.inference_mode()
    def neural(
        self, frame: pd.DataFrame, profiles: np.ndarray, batch_size: int = 8192
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted RSRP in dBm and the model's aleatoric standard deviation in dB."""
        frame = self.with_calibration(frame)
        baseline = calibrated_baseline(self.log_distance, frame)
        numerical = self.preprocessor.numerical(frame)
        categorical = self.preprocessor.categorical(frame)
        normalized = ((profiles - self.profile_mean) / self.profile_std).astype(np.float32)
        means: list[np.ndarray] = []
        sigmas: list[np.ndarray] = []
        for start in range(0, len(frame), batch_size):
            stop = start + batch_size
            residual, log_variance = self.network(
                torch.from_numpy(numerical[start:stop]).to(self.device),
                torch.from_numpy(categorical[start:stop]).to(self.device),
                torch.from_numpy(normalized[start:stop]).to(self.device),
            )
            means.append(residual.float().cpu().numpy())
            sigmas.append(torch.exp(0.5 * log_variance.float()).cpu().numpy())
        return baseline + np.concatenate(means), np.concatenate(sigmas)

    def with_calibration(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Attach the per-cell offset unless the caller already supplied it."""
        if CALIBRATION_COLUMN in frame:
            return frame
        return self.calibration.apply(frame)

    def all_models(self, frame: pd.DataFrame, profiles: np.ndarray) -> pd.DataFrame:
        frame = self.with_calibration(frame)
        mean, sigma = self.neural(frame, profiles)
        return pd.DataFrame(
            {
                "group_median": self.group_median.predict(frame),
                "uma_reference": self.uma_reference.predict(frame),
                "log_distance": self.log_distance.predict(frame),
                "xgboost": self.booster.predict(self.preprocessor.tabular(frame)).astype(float),
                "link_profile_net": mean,
                "link_profile_net_sigma": sigma,
            },
            index=frame.index,
        )

    @property
    def serving_model(self) -> str:
        return str(self.registry.get("selected_serving_model", "link_profile_net"))

    @property
    def interval_correction(self) -> float:
        return float(self.registry.get("conformal", {}).get("correction", 1.645))

    def serve(self, frame: pd.DataFrame, profiles: np.ndarray) -> pd.DataFrame:
        """Predict with the selected model and attach the calibrated 90% interval."""
        frame = self.with_calibration(frame)
        mean, sigma = self.neural(frame, profiles)
        points = {
            "group_median": lambda: self.group_median.predict(frame),
            "uma_reference": lambda: self.uma_reference.predict(frame),
            "log_distance": lambda: self.log_distance.predict(frame),
            "xgboost": lambda: self.booster.predict(self.preprocessor.tabular(frame)).astype(float),
            "link_profile_net": lambda: mean,
        }
        try:
            point = points[self.serving_model]()
        except KeyError as error:
            raise ValueError(f"Unknown serving model {self.serving_model!r}") from error
        half_width = self.interval_correction * np.clip(sigma, 1e-3, None)
        return pd.DataFrame(
            {
                "rsrp_dbm": point,
                "interval_lower_dbm": point - half_width,
                "interval_upper_dbm": point + half_width,
                "sigma_db": sigma,
            },
            index=frame.index,
        )

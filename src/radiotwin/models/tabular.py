from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# Everything here is computable for an arbitrary receiver position from the cell descriptor and
# the city model alone. Quantities that only exist because a van happened to drive past - the
# observation count, the measured spread - are deliberately excluded, otherwise the model could
# not be evaluated on the map grid it is meant to produce.
CONTINUOUS_FEATURES = [
    "log10_distance",
    "azimuth_diff_sin",
    "azimuth_diff_cos",
    "elevation_angle_deg",
    "frequency_mhz",
    "log10_frequency_mhz",
    "tx_height_m",
    "receiver_terrain_m",
    "transmitter_terrain_m",
    "elevation_delta_m",
    "max_obstruction_m",
    "blocked_fraction",
    "building_intersections",
    "mean_terrain_slope",
    "max_terrain_slope",
    "line_of_sight",
    "min_fresnel_ratio",
    "fresnel_blocked_fraction",
    "weighted_obstruction_m",
    # Estimated on training rows only; see CellCalibration for why this is not target leakage.
    "cell_calibration_db",
]

# Cell identity, site identity, receiver tile and raw coordinates are all excluded on purpose:
# with them the network can memorise where the van drove instead of learning propagation.
CATEGORICAL_FEATURES = ["rat", "operator", "band", "beam_label"]

# Display names, used by the figures and the explorer so neither shows raw column names.
FEATURE_LABELS = {
    "log10_distance": "log distance",
    "azimuth_diff_sin": "sector offset (sin)",
    "azimuth_diff_cos": "sector offset (cos)",
    "elevation_angle_deg": "depression angle",
    "frequency_mhz": "carrier frequency",
    "log10_frequency_mhz": "log frequency",
    "tx_height_m": "antenna height",
    "receiver_terrain_m": "receiver terrain",
    "transmitter_terrain_m": "transmitter terrain",
    "elevation_delta_m": "terrain rise",
    "max_obstruction_m": "max obstruction",
    "blocked_fraction": "blocked fraction",
    "building_intersections": "buildings crossed",
    "mean_terrain_slope": "mean slope",
    "max_terrain_slope": "max slope",
    "line_of_sight": "line of sight",
    "min_fresnel_ratio": "worst Fresnel clearance",
    "fresnel_blocked_fraction": "Fresnel-blocked fraction",
    "weighted_obstruction_m": "obstruction near receiver",
    "cell_calibration_db": "per-cell offset",
    "rat": "technology",
    "operator": "operator",
    "band": "band",
    "beam_label": "SSB beam",
}


@dataclass
class FeaturePreprocessor:
    scaler: StandardScaler
    encoder: OrdinalEncoder
    continuous_features: list[str]
    categorical_features: list[str]

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> FeaturePreprocessor:
        scaler = StandardScaler().fit(frame[CONTINUOUS_FEATURES].astype(float))
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
        ).fit(frame[CATEGORICAL_FEATURES].astype(str))
        return cls(scaler, encoder, CONTINUOUS_FEATURES.copy(), CATEGORICAL_FEATURES.copy())

    def numerical(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            self.scaler.transform(frame[self.continuous_features].astype(float)), dtype=np.float32
        )

    def categorical(self, frame: pd.DataFrame) -> np.ndarray:
        encoded = self.encoder.transform(frame[self.categorical_features].astype(str))
        # Shift by one so the unknown sentinel (-1) becomes index 0 in every embedding table.
        return np.asarray(encoded + 1, dtype=np.int64)

    def tabular(self, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.numerical(frame), self.categorical(frame)]).astype(np.float32)

    @property
    def category_sizes(self) -> list[int]:
        return [len(categories) + 1 for categories in self.encoder.categories_]

    @property
    def tabular_columns(self) -> list[str]:
        return [*self.continuous_features, *self.categorical_features]

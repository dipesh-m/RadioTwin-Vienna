from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from radiotwin.features.rasters import RECEIVER_HEIGHT_M

GLOBAL_GROUP = "pooled"


@dataclass
class GroupMedianRegressor:
    """Predict the training median of the most specific group available.

    This is the "how well can you do knowing nothing about geometry" reference point.
    """

    medians: dict[tuple[str, str], float] = field(default_factory=dict)
    rat_medians: dict[str, float] = field(default_factory=dict)
    global_median: float = 0.0

    def fit(self, frame: pd.DataFrame, target: str = "rsrp_dbm") -> GroupMedianRegressor:
        grouped = frame.groupby(["rat", "band"], observed=True)[target].median()
        self.medians = {
            (str(key[0]), str(key[1])): float(value)
            for key, value in zip(grouped.index, grouped.to_numpy(), strict=True)
        }
        self.rat_medians = {
            str(rat): float(value)
            for rat, value in frame.groupby("rat", observed=True)[target].median().items()
        }
        self.global_median = float(frame[target].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        rats = frame["rat"].astype(str)
        bands = frame["band"].astype(str)
        return np.fromiter(
            (
                self.medians.get((rat, band), self.rat_medians.get(rat, self.global_median))
                for rat, band in zip(rats, bands, strict=True)
            ),
            dtype=float,
            count=len(frame),
        )


CALIBRATION_COLUMN = "cell_calibration_db"


def calibrated_baseline(model: LogDistanceRegressor, frame: pd.DataFrame) -> np.ndarray:
    """Log-distance path loss plus the per-cell offset.

    This is the anchor LinkProfileNet corrects. Folding the offset in here rather than leaving
    it as one more input means the learned residual is purely environmental, instead of the
    network having to rediscover a known systematic correction from a standardised feature.
    """
    return model.predict(frame) + frame[CALIBRATION_COLUMN].to_numpy(dtype=float)


@dataclass
class CellCalibration:
    """Per-cell power offset estimated from training measurements.

    The release publishes cell positions but not transmit power or antenna gain, which vary by
    several dB between sites. Survey-driven planning tools solve this the same way: fit a generic
    model, then calibrate a constant per site. The offset is the median log-distance residual over
    that cell's training rows, falling back to the site median and then to zero.
    """

    cell_offsets: dict[str, float] = field(default_factory=dict)
    site_offsets: dict[str, float] = field(default_factory=dict)
    min_rows: int = 3

    def fit(
        self, frame: pd.DataFrame, baseline: np.ndarray, target: str = "rsrp_dbm"
    ) -> CellCalibration:
        residual = frame[target].to_numpy(dtype=float) - np.asarray(baseline, dtype=float)
        work = pd.DataFrame(
            {
                "cell_key": frame["cell_key"].astype(str).to_numpy(),
                "site_key": frame["site_key"].astype(str).to_numpy(),
                "residual": residual,
            }
        )
        by_site = work.groupby("site_key")["residual"].agg(["median", "size"])
        self.site_offsets = {
            str(key): float(row["median"])
            for key, row in by_site.iterrows()
            if row["size"] >= self.min_rows
        }
        by_cell = work.groupby("cell_key")["residual"].agg(["median", "size"])
        self.cell_offsets = {
            str(key): float(row["median"])
            for key, row in by_cell.iterrows()
            if row["size"] >= self.min_rows
        }
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        cells = frame["cell_key"].astype(str)
        sites = frame["site_key"].astype(str)
        return np.fromiter(
            (
                self.cell_offsets.get(cell, self.site_offsets.get(site, 0.0))
                for cell, site in zip(cells, sites, strict=True)
            ),
            dtype=float,
            count=len(frame),
        )

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(**{CALIBRATION_COLUMN: self.transform(frame)})

    @property
    def coverage(self) -> int:
        return len(self.cell_offsets)


@dataclass
class UmaReference:
    """3GPP TR 38.901 urban-macro NLOS path loss with one fitted power offset.

    Nothing about the propagation is learned; the distance and frequency terms are the published
    constants. The single fitted scalar stands in for radiated power, which the dataset does not
    publish. It answers how far the textbook model gets you on this city.
    """

    offset_db: float = 0.0

    @staticmethod
    def path_loss_db(frame: pd.DataFrame) -> np.ndarray:
        distance_2d = frame["distance_m"].to_numpy(dtype=float).clip(min=10.0)
        tx_height = frame["tx_height_m"].to_numpy(dtype=float)
        distance_3d = np.hypot(distance_2d, tx_height - RECEIVER_HEIGHT_M)
        frequency_ghz = frame["frequency_mhz"].to_numpy(dtype=float) / 1000.0
        # The published formula's -0.6*(h_UE - 1.5) term vanishes at street level.
        return 13.54 + 39.08 * np.log10(distance_3d) + 20.0 * np.log10(frequency_ghz)

    def fit(self, frame: pd.DataFrame, target: str = "rsrp_dbm") -> UmaReference:
        residual = frame[target].to_numpy(dtype=float) + self.path_loss_db(frame)
        self.offset_db = float(np.median(residual))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.offset_db - self.path_loss_db(frame)


@dataclass
class LogDistanceRegressor:
    """Calibrated log-distance path loss with a sector-pattern term.

    For each radio technology and band a least-squares fit of

        RSRP = a + b*log10(distance_m) + c*cos(bearing - sector azimuth)

    is estimated on training rows only. `b` is the fitted path-loss slope and `c` absorbs the
    horizontal antenna pattern.

    A group keeps its own fit only if it has enough rows and the fitted slope is negative.
    Signal cannot grow with distance, so a non-negative slope means the group's geometry did not
    constrain the fit - too few points, or all at much the same range - and the pooled fit is
    used instead.
    """

    coefficients: dict[str, list[float]] = field(default_factory=dict)
    fallback: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    min_rows: int = 200

    @staticmethod
    def _design(frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [
                np.ones(len(frame)),
                frame["log10_distance"].to_numpy(dtype=float),
                frame["azimuth_diff_cos"].to_numpy(dtype=float),
            ]
        )

    @classmethod
    def _fit_group(cls, frame: pd.DataFrame, target: str) -> list[float]:
        design = cls._design(frame)
        solution, *_ = np.linalg.lstsq(design, frame[target].to_numpy(dtype=float), rcond=None)
        return [float(value) for value in solution]

    @staticmethod
    def _key(rat: str, band: str) -> str:
        return f"{rat} {band}"

    def fit(self, frame: pd.DataFrame, target: str = "rsrp_dbm") -> LogDistanceRegressor:
        self.fallback = self._fit_group(frame, target)
        self.coefficients = {}
        for (rat, band), group in frame.groupby(["rat", "band"], observed=True):
            key = self._key(str(rat), str(band))
            fitted = self._fit_group(group, target) if len(group) >= self.min_rows else None
            self.coefficients[key] = (
                fitted if fitted is not None and fitted[1] < 0 else self.fallback
            )
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        design = self._design(frame)
        keys = [
            self._key(str(rat), str(band))
            for rat, band in zip(frame["rat"], frame["band"], strict=True)
        ]
        coefficients = np.array(
            [self.coefficients.get(key, self.fallback) for key in keys], dtype=float
        )
        return np.einsum("ij,ij->i", design, coefficients)

    def report(self) -> pd.DataFrame:
        rows = [
            {
                "group": key,
                "intercept_db": values[0],
                "log10_distance_slope_db": values[1],
                "sector_cosine_db": values[2],
            }
            for key, values in sorted(self.coefficients.items())
        ]
        rows.append(
            {
                "group": GLOBAL_GROUP,
                "intercept_db": self.fallback[0],
                "log10_distance_slope_db": self.fallback[1],
                "sector_cosine_db": self.fallback[2],
            }
        )
        return pd.DataFrame(rows)

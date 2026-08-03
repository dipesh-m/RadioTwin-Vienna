from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer

from radiotwin.features.bands import band_from_channel

# MGI / Austria Lambert. Metric, and the CRS the released city-model rasters use.
VIENNA_CRS = "EPSG:31287"

# Vienna sits well inside these. Both front ends refuse coordinates outside them rather than
# projecting a receiver on the far side of the planet and calling the result out of coverage.
LATITUDE_RANGE = (47.9, 48.5)
LONGITUDE_RANGE = (16.0, 16.7)

_TO_VIENNA = Transformer.from_crs("EPSG:4326", VIENNA_CRS, always_xy=True)
_TO_WGS84 = Transformer.from_crs(VIENNA_CRS, "EPSG:4326", always_xy=True)


def project_coordinates(
    longitude: np.ndarray | pd.Series, latitude: np.ndarray | pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    x, y = _TO_VIENNA.transform(
        np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)
    )
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def unproject_coordinates(
    x: np.ndarray | pd.Series, y: np.ndarray | pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    longitude, latitude = _TO_WGS84.transform(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    )
    return np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)


def distance_m(
    tx_x: np.ndarray, tx_y: np.ndarray, rx_x: np.ndarray, rx_y: np.ndarray
) -> np.ndarray:
    return np.asarray(
        np.hypot(np.asarray(rx_x) - np.asarray(tx_x), np.asarray(rx_y) - np.asarray(tx_y)),
        dtype=float,
    )


def bearing_deg(
    tx_lon: np.ndarray | pd.Series | float,
    tx_lat: np.ndarray | pd.Series | float,
    rx_lon: np.ndarray | pd.Series | float,
    rx_lat: np.ndarray | pd.Series | float,
) -> np.ndarray:
    """Initial great-circle bearing from transmitter to receiver, degrees clockwise from north.

    The released sector azimuths are referenced to true north, so the comparison angle has to
    be a true-north bearing rather than a grid bearing in the projected CRS.
    """
    tx_lon_r, tx_lat_r, rx_lon_r, rx_lat_r = map(np.radians, (tx_lon, tx_lat, rx_lon, rx_lat))
    delta = rx_lon_r - tx_lon_r
    east = np.sin(delta) * np.cos(rx_lat_r)
    north = np.cos(tx_lat_r) * np.sin(rx_lat_r) - np.sin(tx_lat_r) * np.cos(rx_lat_r) * np.cos(
        delta
    )
    return np.asarray((np.degrees(np.arctan2(east, north)) + 360.0) % 360.0, dtype=float)


def wrap_angle_deg(angle: np.ndarray | float) -> np.ndarray:
    """Wrap an angle in degrees to [-180, 180)."""
    return np.asarray((np.asarray(angle, dtype=float) + 180.0) % 360.0 - 180.0, dtype=float)


def add_geometry_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    rx_x, rx_y = project_coordinates(result["longitude"], result["latitude"])
    tx_x, tx_y = project_coordinates(result["tx_longitude"], result["tx_latitude"])
    result["rx_x"] = rx_x
    result["rx_y"] = rx_y
    result["tx_x"] = tx_x
    result["tx_y"] = tx_y
    result["distance_m"] = distance_m(tx_x, tx_y, rx_x, rx_y)
    result["log10_distance"] = np.log10(result["distance_m"].clip(lower=1.0))
    result["bearing_deg"] = bearing_deg(
        result["tx_longitude"], result["tx_latitude"], result["longitude"], result["latitude"]
    )
    result["azimuth_diff_deg"] = wrap_angle_deg(
        result["bearing_deg"].to_numpy() - result["azimuth_deg"].to_numpy()
    )
    angle = np.radians(result["azimuth_diff_deg"])
    result["azimuth_diff_sin"] = np.sin(angle)
    result["azimuth_diff_cos"] = np.cos(angle)
    # Depression angle from the antenna down to the receiver; separates tall masts from
    # street-level small cells at the same ground distance.
    result["elevation_angle_deg"] = np.degrees(
        np.arctan2(
            result["tx_height_m"].to_numpy(dtype=float), result["distance_m"].clip(lower=1.0)
        )
    )
    result["frequency_mhz"] = result["frequency_khz"] / 1000.0
    result["log10_frequency_mhz"] = np.log10(result["frequency_mhz"])
    return result


def add_band(frame: pd.DataFrame, rat: str) -> pd.DataFrame:
    result = frame.copy()
    result["band"] = band_from_channel(result["channel_number"], rat)
    return result

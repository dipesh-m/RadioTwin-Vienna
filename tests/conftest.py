"""Shared fixtures.

The synthetic release mimics the structure of the published dataset closely enough to exercise
discovery, joining, aggregation, raster sampling and splitting, without needing the 6 GB
download. It is only ever used by tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from radiotwin.features.geometry import project_coordinates

# Inner Vienna, so the projected coordinates land where the real rasters would be.
CENTRE_LON = 16.37
CENTRE_LAT = 48.20


def _write_raster(
    path: Path, values: np.ndarray, origin_x: float, origin_y: float, nodata: float
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:31287",
        transform=from_origin(origin_x, origin_y, 1.0, 1.0),
        nodata=nodata,
    ) as dataset:
        dataset.write(values.astype(np.float32), 1)


def _cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    lte = pd.DataFrame(
        {
            "operator": ["A", "A", "B", "C"],
            "technology": "LTE",
            "enb_id": [100, 100, 200, 300],
            "sector_id": [1, 2, 1, 1],
            "cell_id": [1001, 1002, 2001, 3001],
            "pci": [10, 11, 20, 30],
            # EARFCNs chosen to land in bands B20, B3, B3 and B7.
            "channel_number": [6250, 1700, 1300, 2850],
            "longitude": [CENTRE_LON, CENTRE_LON, CENTRE_LON + 0.006, CENTRE_LON - 0.006],
            "latitude": [CENTRE_LAT, CENTRE_LAT, CENTRE_LAT + 0.004, CENTRE_LAT - 0.004],
            "height_m": [30, 30, 25, 40],
            "azimuth_deg": [0.0, 120.0, 240.0, 60.0],
        }
    )
    nr = pd.DataFrame(
        {
            "operator": "A",
            "technology": "5GNR",
            "gnb_id_dummy": [1, 1],
            "cell_id_dummy": [1, 2],
            "pci": [100, 101],
            "channel_number": [636000, 636000],
            "longitude": [CENTRE_LON + 0.002, CENTRE_LON - 0.002],
            "latitude": [CENTRE_LAT + 0.001, CENTRE_LAT - 0.001],
            "height_m": [28.0, 32.0],
            "azimuth_deg": [90.0, 270.0],
        }
    )
    return lte, nr


def _receivers(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (
        CENTRE_LON + rng.uniform(-0.012, 0.012, count),
        CENTRE_LAT + rng.uniform(-0.008, 0.008, count),
    )


def _scanner(
    cells: pd.DataFrame, key: str, rows: int, seed: int, beams: int | None
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    longitude, latitude = _receivers(rows, seed)
    chosen = rng.integers(0, len(cells), rows)
    frame = pd.DataFrame(
        {
            "measurement_id": np.arange(rows, dtype=np.int32),
            "time": pd.Timestamp("2024-07-01") + pd.to_timedelta(np.arange(rows), unit="s"),
            "longitude": longitude,
            "latitude": latitude,
            key: cells[key].to_numpy()[chosen],
            "operator": cells["operator"].to_numpy()[chosen],
            "channel_number": cells["channel_number"].to_numpy()[chosen],
            "pci": cells["pci"].to_numpy()[chosen],
        }
    )
    frame["frequency_khz"] = np.where(frame["channel_number"] == 6250, 801_000.0, 1_855_000.0)
    if beams is not None:
        frame = frame.loc[frame.index.repeat(beams)].reset_index(drop=True)
        frame["beam_index"] = np.tile(np.arange(beams), rows)
        frame["frequency_khz"] = 3_540_000.0
    tx_lon = cells.set_index(key).loc[frame[key], "longitude"].to_numpy()
    tx_lat = cells.set_index(key).loc[frame[key], "latitude"].to_numpy()
    tx_x, tx_y = project_coordinates(tx_lon, tx_lat)
    rx_x, rx_y = project_coordinates(frame["longitude"], frame["latitude"])
    distance = np.hypot(rx_x - tx_x, rx_y - tx_y).clip(min=20)
    noise = np.random.default_rng(seed + 1).normal(0, 3, len(frame))
    frame["rsrp_dbm"] = -40 - 28 * np.log10(distance) + noise
    if beams is not None:
        frame["rsrp_dbm"] -= frame["beam_index"] * 1.5
    frame["rsrp_dbm"] = frame["rsrp_dbm"].clip(-155, -35)
    frame["rsrq_db"] = -10.0
    frame["rssi_dbm"] = frame["rsrp_dbm"] + 20
    return frame


@pytest.fixture(scope="session")
def synthetic_release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("release") / "v0.0.1" / "Vienna-synthetic"
    lte_cells, nr_cells = _cells()

    lte = _scanner(lte_cells, "cell_id", 900, 11, None)
    lte["enb_id"] = 0
    lte["sector_id"] = 0
    lte["cinr_db"] = 5.0
    nr = _scanner(nr_cells, "cell_id_dummy", 400, 22, 3)
    nr["gnb_id_dummy"] = 1
    nr["cell_id"] = 0
    nr["gnb_id"] = 0
    nr["sector_id"] = 0
    nr["sinr_db"] = 5.0

    (root / "scanner").mkdir(parents=True, exist_ok=True)
    (root / "estimated_cell_info").mkdir(parents=True, exist_ok=True)
    (root / "phone").mkdir(parents=True, exist_ok=True)
    lte.to_parquet(root / "scanner" / "scanner_data_lte.parquet", index=False)
    nr.to_parquet(root / "scanner" / "scanner_data_5g.parquet", index=False)
    lte.head(50).to_parquet(root / "phone" / "phone_data_lte.parquet", index=False)
    nr.head(50).to_parquet(root / "phone" / "phone_data_5g.parquet", index=False)
    lte_cells.to_parquet(root / "estimated_cell_info" / "cell_info_final_lte.parquet", index=False)
    nr_cells.to_parquet(root / "estimated_cell_info" / "cell_info_final_5g.parquet", index=False)

    # A raster generous enough to cover every synthetic link, with a ridge and some blocks.
    corners_x, corners_y = project_coordinates(
        np.array([CENTRE_LON - 0.03, CENTRE_LON + 0.03]),
        np.array([CENTRE_LAT - 0.02, CENTRE_LAT + 0.02]),
    )
    origin_x = float(corners_x.min())
    origin_y = float(corners_y.max())
    width = int(corners_x.max() - corners_x.min()) + 10
    height = int(corners_y.max() - corners_y.min()) + 10

    rows = np.arange(height)[:, None]
    columns = np.arange(width)[None, :]
    terrain = 150.0 + 6.0 * np.sin(columns / 260.0) + 3.0 * np.cos(rows / 190.0)
    buildings = np.where(((rows // 45) % 2 == 0) & ((columns // 45) % 2 == 0), 18.0, 0.0)

    city = root / "vienna_city_model"
    _write_raster(city / "glm_complete_31287.tif", terrain, origin_x, origin_y, -9999.0)
    _write_raster(city / "bkm_complete_31287.tif", buildings, origin_x, origin_y, 0.0)
    return root.parents[1]

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from radiotwin.features.bands import band_from_channel
from radiotwin.features.geometry import (
    bearing_deg,
    distance_m,
    project_coordinates,
    unproject_coordinates,
    wrap_angle_deg,
)
from radiotwin.features.rasters import RasterPaths, extract_profiles


@pytest.mark.parametrize(
    ("channel", "expected"),
    [
        (6250, "B20"),
        (6400, "B20"),
        (1700, "B3"),
        (1300, "B3"),
        (325, "B1"),
        (2850, "B7"),
        (3500, "B8"),
    ],
)
def test_lte_channels_map_to_published_bands(channel: int, expected: str) -> None:
    assert band_from_channel(pd.Series([channel]), "LTE").iloc[0] == expected


@pytest.mark.parametrize(
    ("channel", "expected"), [(425090, "n1"), (636000, "n78"), (649920, "n78")]
)
def test_nr_channels_map_to_published_bands(channel: int, expected: str) -> None:
    assert band_from_channel(pd.Series([channel]), "NR").iloc[0] == expected


def test_unrecognised_channel_is_flagged_not_guessed() -> None:
    assert band_from_channel(pd.Series([999999]), "LTE").iloc[0] == "unknown"


def test_projection_round_trips() -> None:
    longitude = np.array([16.37, 16.30])
    latitude = np.array([48.20, 48.18])
    x, y = project_coordinates(longitude, latitude)
    back_lon, back_lat = unproject_coordinates(x, y)
    assert back_lon == pytest.approx(longitude, abs=1e-7)
    assert back_lat == pytest.approx(latitude, abs=1e-7)


def test_distance_matches_a_known_separation() -> None:
    x, y = project_coordinates(np.array([16.37, 16.37]), np.array([48.20, 48.209]))
    assert distance_m(x[:1], y[:1], x[1:], y[1:])[0] == pytest.approx(1000, rel=0.02)


@pytest.mark.parametrize(
    ("target_lon", "target_lat", "expected"),
    [(16.37, 48.30, 0.0), (16.50, 48.20, 90.0), (16.37, 48.10, 180.0), (16.24, 48.20, 270.0)],
)
def test_bearing_points_the_right_way(
    target_lon: float, target_lat: float, expected: float
) -> None:
    result = bearing_deg(16.37, 48.20, target_lon, target_lat)
    assert float(result) == pytest.approx(expected, abs=0.5)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [(0, 0), (90, 90), (-90, -90), (180, -180), (181, -179), (-181, 179), (360, 0), (540, -180)],
)
def test_angles_wrap_into_a_single_turn(angle: float, expected: float) -> None:
    """The half-open convention is [-180, 180), so a half turn comes back as -180."""
    assert float(wrap_angle_deg(angle)) == pytest.approx(expected)


@pytest.fixture
def flat_city(tmp_path):
    """20 m of flat ground at 100 m, with a 30 m block occupying columns 8 to 12."""
    terrain = np.full((20, 20), 100.0, dtype=np.float32)
    buildings = np.zeros((20, 20), dtype=np.float32)
    buildings[:, 8:13] = 30.0
    paths = RasterPaths(building=tmp_path / "b.tif", terrain=tmp_path / "t.tif")
    for path, values, nodata in (
        (paths.terrain, terrain, -9999.0),
        (paths.building, buildings, 0.0),
    ):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=20,
            width=20,
            count=1,
            dtype="float32",
            crs="EPSG:31287",
            transform=from_origin(0.0, 20.0, 1.0, 1.0),
            nodata=nodata,
        ) as dataset:
            dataset.write(values, 1)
    return paths


def _link(tx_x: float, rx_x: float, tx_height: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tx_x": [tx_x],
            "tx_y": [10.5],
            "rx_x": [rx_x],
            "rx_y": [10.5],
            "tx_height_m": [tx_height],
            "frequency_mhz": [1800.0],
        }
    )


def test_a_tall_block_between_the_endpoints_blocks_the_path(flat_city) -> None:
    _, summary, valid = extract_profiles(_link(1.5, 18.5, 5.0), flat_city, points=64)
    assert valid.all()
    row = summary.iloc[0]
    assert row["line_of_sight"] == 0.0
    assert row["max_obstruction_m"] > 20
    assert row["blocked_fraction"] > 0.15
    assert row["building_intersections"] == 1


def test_an_antenna_high_enough_to_clear_the_block_keeps_line_of_sight(flat_city) -> None:
    # The path descends towards the receiver, so it has to clear the far edge of the block,
    # not just its near edge. Below roughly 90 m the far edge still cuts the path.
    _, summary, _ = extract_profiles(_link(1.5, 18.5, 150.0), flat_city, points=64)
    row = summary.iloc[0]
    assert row["line_of_sight"] == 1.0
    assert row["max_obstruction_m"] == 0.0
    # Obstruction features must agree with each other; they all read the profile interior.
    assert row["blocked_fraction"] == 0.0


def test_terrain_readings_come_back_at_the_raster_value(flat_city) -> None:
    _, summary, _ = extract_profiles(_link(1.5, 18.5, 5.0), flat_city, points=64)
    assert summary.iloc[0]["receiver_terrain_m"] == pytest.approx(100.0)
    assert summary.iloc[0]["transmitter_terrain_m"] == pytest.approx(100.0)
    assert summary.iloc[0]["elevation_delta_m"] == pytest.approx(0.0)


def test_links_leaving_raster_coverage_are_reported_not_silently_zeroed(flat_city) -> None:
    _, summary, valid = extract_profiles(_link(1.5, 500.0, 5.0), flat_city, points=64)
    assert not valid.any()
    assert len(summary) == 1


@pytest.fixture
def open_ground(tmp_path):
    """2 km of flat, empty ground, long enough for a realistic Fresnel zone."""
    terrain = np.full((12, 2100), 100.0, dtype=np.float32)
    buildings = np.zeros((12, 2100), dtype=np.float32)
    paths = RasterPaths(building=tmp_path / "b.tif", terrain=tmp_path / "t.tif")
    for path, values, nodata in (
        (paths.terrain, terrain, -9999.0),
        (paths.building, buildings, 0.0),
    ):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=12,
            width=2100,
            count=1,
            dtype="float32",
            crs="EPSG:31287",
            transform=from_origin(0.0, 12.0, 1.0, 1.0),
            nodata=nodata,
        ) as dataset:
            dataset.write(values, 1)
    return paths


def _long_link(frequency_mhz: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tx_x": [50.0],
            "tx_y": [6.0],
            "rx_x": [2050.0],
            "rx_y": [6.0],
            "tx_height_m": [30.0],
            "frequency_mhz": [frequency_mhz],
        }
    )


def test_fresnel_clearance_tightens_as_frequency_drops(open_ground) -> None:
    """A lower carrier has a fatter Fresnel zone, so the same clear geometry clears less of it."""
    _, high, _ = extract_profiles(_long_link(3500.0), open_ground, points=64)
    _, low, _ = extract_profiles(_long_link(800.0), open_ground, points=64)
    high_ratio = high.iloc[0]["min_fresnel_ratio"]
    low_ratio = low.iloc[0]["min_fresnel_ratio"]
    assert 0 < low_ratio < high_ratio < 5.0
    # Nothing physically blocks this link, so it is line of sight at either carrier.
    assert high.iloc[0]["line_of_sight"] == 1.0
    assert low.iloc[0]["line_of_sight"] == 1.0


def test_a_clear_link_reports_no_fresnel_blockage(open_ground) -> None:
    _, summary, _ = extract_profiles(_long_link(1800.0), open_ground, points=64)
    assert summary.iloc[0]["fresnel_blocked_fraction"] == 0.0
    assert summary.iloc[0]["weighted_obstruction_m"] == 0.0

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from radiotwin.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH, ProjectConfig, load_config
from radiotwin.data.splits import SPLIT_RATIOS, assign_spatial_splits, split_diagnostics
from radiotwin.evaluation.calibration import conformal_quantile, prediction_interval
from radiotwin.models.baselines import (
    CALIBRATION_COLUMN,
    CellCalibration,
    GroupMedianRegressor,
    LogDistanceRegressor,
    UmaReference,
)
from radiotwin.models.link_profile_net import LinkProfileNet, heteroscedastic_loss, parameter_count
from radiotwin.models.tabular import CONTINUOUS_FEATURES, FeaturePreprocessor
from radiotwin.serving.radio_map import grid_points


def test_the_shipped_config_states_the_defaults_it_claims_to() -> None:
    """configs/default.yaml repeats every default in ProjectConfig, so they can drift apart.

    Pin the file and model defaults together so omitted fields cannot change a run.
    """
    assert load_config(DEFAULT_CONFIG_PATH) == ProjectConfig()


def test_an_explicit_missing_config_is_rejected(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(tmp_path / "missing.yaml")


def test_the_config_environment_variable_is_honoured(tmp_path, monkeypatch) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text("data:\n  receiver_grid_m: 25\n", encoding="utf-8")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(path))
    assert load_config().data.receiver_grid_m == 25


def test_map_grid_dimensions_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        grid_points(0.0, 0.0, 100.0, 0.0)


def _grid(count: int = 1500, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "rx_x": rng.uniform(0, 4000, count),
            "rx_y": rng.uniform(0, 4000, count),
            "rsrp_dbm": rng.normal(-95, 10, count),
        }
    )


def test_every_tile_belongs_to_exactly_one_split() -> None:
    result = assign_spatial_splits(_grid(), tile_size_m=250, seed=1, buffer_m=0)
    assert result.groupby("receiver_tile")["split"].nunique().max() == 1
    assert set(result["split"]) <= set(SPLIT_RATIOS)


def test_held_out_rows_keep_their_distance_from_training_ground() -> None:
    buffer = 60.0
    result = assign_spatial_splits(_grid(4000), tile_size_m=250, seed=1, buffer_m=buffer)
    diagnostics = split_diagnostics(result)
    assert diagnostics["test_to_train_distance_m"]["min"] >= buffer


def test_every_pair_of_splits_respects_the_buffer() -> None:
    """Test must also be clear of calibration and validation, not just of train.

    Otherwise model selection and interval calibration both see points metres from the test set.
    """
    buffer = 60.0
    result = assign_spatial_splits(_grid(6000), tile_size_m=250, seed=4, buffer_m=buffer)
    separations = split_diagnostics(result)["minimum_separation_m"]
    assert separations, "expected pairwise separations to be reported"
    for pair, distance in separations.items():
        assert distance >= buffer, f"{pair} only {distance:.2f} m apart"


def test_the_buffer_actually_removes_rows() -> None:
    frame = _grid(4000)
    unbuffered = assign_spatial_splits(frame, 250, 1, buffer_m=0)
    buffered = assign_spatial_splits(frame, 250, 1, buffer_m=60)
    assert len(buffered) < len(unbuffered)


def test_the_seed_changes_the_partition() -> None:
    """A seed that only breaks ties would leave the partition effectively fixed."""
    frame = _grid(3000)
    first = assign_spatial_splits(frame, 250, seed=1, buffer_m=0)
    second = assign_spatial_splits(frame, 250, seed=2, buffer_m=0)
    agreement = (first["split"].to_numpy() == second["split"].to_numpy()).mean()
    assert agreement < 0.9


def _training_frame(count: int = 400, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distance = rng.uniform(50, 3000, count)
    frame = pd.DataFrame(
        {
            "rat": rng.choice(["LTE", "NR"], count),
            "operator": rng.choice(["A", "B"], count),
            "band": rng.choice(["B3", "n78"], count),
            "beam_label": rng.choice(["none", "0", "1"], count),
            "cell_key": rng.choice(["LTE:1", "LTE:2", "NR:1"], count),
            "site_key": "LTE:100",
            "distance_m": distance,
            "log10_distance": np.log10(distance),
            "azimuth_diff_cos": rng.uniform(-1, 1, count),
            "azimuth_diff_sin": rng.uniform(-1, 1, count),
            "elevation_angle_deg": rng.uniform(1, 30, count),
            "frequency_mhz": rng.choice([800.0, 3540.0], count),
            "tx_height_m": rng.uniform(15, 50, count),
        }
    )
    frame["log10_frequency_mhz"] = np.log10(frame["frequency_mhz"])
    for column in CONTINUOUS_FEATURES:
        if column not in frame:
            frame[column] = rng.normal(0, 1, count)
    frame["rsrp_dbm"] = -40 - 28 * frame["log10_distance"] + rng.normal(0, 3, count)
    return frame


def test_log_distance_recovers_a_negative_path_loss_slope() -> None:
    model = LogDistanceRegressor().fit(_training_frame())
    report = model.report()
    assert (report["log10_distance_slope_db"] < 0).all()


def test_a_group_that_fits_an_unphysical_slope_falls_back_to_the_pooled_fit() -> None:
    """Signal cannot rise with distance; such a group has not constrained its own fit."""
    frame = _training_frame(count=1200, seed=8)
    odd = frame["band"].eq("n78")
    # Invert the relationship inside one band only.
    frame.loc[odd, "rsrp_dbm"] = -120 + 20 * frame.loc[odd, "log10_distance"]
    model = LogDistanceRegressor().fit(frame)
    assert model.coefficients["NR n78"] == model.fallback
    assert (model.report()["log10_distance_slope_db"] < 0).all()


def test_uma_reference_falls_off_with_distance_and_frequency() -> None:
    frame = _training_frame()
    model = UmaReference().fit(frame)
    near = frame.assign(distance_m=100.0, tx_height_m=30.0, frequency_mhz=800.0)
    far = near.assign(distance_m=2000.0)
    assert model.predict(far).mean() < model.predict(near).mean()


def test_group_median_never_reads_beyond_the_frame_it_was_fitted_on() -> None:
    train = _training_frame(seed=1)
    model = GroupMedianRegressor().fit(train)
    unseen = train.head(5).assign(band="does-not-exist", rat="LTE")
    assert np.isfinite(model.predict(unseen)).all()


def test_a_completely_unseen_transmitter_gets_no_calibration() -> None:
    frame = _training_frame(seed=2)
    baseline = LogDistanceRegressor().fit(frame)
    train = frame.iloc[:200]
    held_out = frame.iloc[200:].assign(cell_key="NEVER-SEEN", site_key="NEVER-SEEN")
    calibration = CellCalibration().fit(train, baseline.predict(train))
    assert calibration.transform(held_out).tolist() == [0.0] * len(held_out)


def test_an_unseen_cell_on_a_known_site_falls_back_to_the_site_offset() -> None:
    """A new sector on a surveyed mast is better served by its neighbours than by nothing."""
    frame = _training_frame(seed=2)
    baseline = LogDistanceRegressor().fit(frame)
    calibration = CellCalibration().fit(frame, baseline.predict(frame))
    new_sector = frame.head(5).assign(cell_key="LTE:brand-new")
    offsets = calibration.transform(new_sector)
    assert offsets.tolist() == [calibration.site_offsets["LTE:100"]] * 5


def test_cell_calibration_recovers_a_deliberate_offset() -> None:
    frame = _training_frame(seed=4)
    frame.loc[frame["cell_key"].eq("LTE:1"), "rsrp_dbm"] += 6.0
    baseline = LogDistanceRegressor().fit(frame)
    calibration = CellCalibration().fit(frame, baseline.predict(frame))
    offsets = calibration.cell_offsets
    assert offsets["LTE:1"] > offsets["LTE:2"] + 3.0


def test_preprocessor_statistics_come_from_the_training_rows_alone() -> None:
    train = _training_frame(seed=6)
    preprocessor = FeaturePreprocessor.fit(train)
    expected = train["log10_distance"].mean()
    index = preprocessor.continuous_features.index("log10_distance")
    assert preprocessor.scaler.mean_[index] == pytest.approx(expected)

    poisoned = train.copy()
    poisoned["log10_distance"] = 999.0
    assert preprocessor.scaler.mean_[index] == pytest.approx(expected)
    # Transforming unseen data must not update the fitted statistics.
    preprocessor.numerical(poisoned)
    assert preprocessor.scaler.mean_[index] == pytest.approx(expected)


def test_unknown_categories_fall_into_the_reserved_slot() -> None:
    train = _training_frame()
    preprocessor = FeaturePreprocessor.fit(train)
    unseen = train.head(3).assign(operator="Z")
    encoded = preprocessor.categorical(unseen)
    assert encoded.min() >= 0
    assert (encoded < np.array(preprocessor.category_sizes)).all()


def test_calibration_column_is_a_model_feature() -> None:
    assert CALIBRATION_COLUMN in CONTINUOUS_FEATURES


def _network() -> LinkProfileNet:
    return LinkProfileNet(
        numerical_features=6, category_sizes=[3, 4], profile_channels=4, hidden_dim=32
    )


def test_network_returns_one_mean_and_one_log_variance_per_row() -> None:
    model = _network()
    residual, log_variance = model(
        torch.randn(8, 6), torch.randint(0, 3, (8, 2)), torch.randn(8, 4, 64)
    )
    assert residual.shape == (8,)
    assert log_variance.shape == (8,)


def test_network_stays_small_enough_to_ship() -> None:
    assert parameter_count(_network()) < 5_000_000


def test_loss_is_finite_and_produces_gradients() -> None:
    model = _network()
    residual, log_variance = model(
        torch.randn(16, 6), torch.randint(0, 3, (16, 2)), torch.randn(16, 4, 64)
    )
    loss = heteroscedastic_loss(
        residual, log_variance, torch.full((16,), -95.0), torch.full((16,), -92.0)
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_the_profile_branch_reacts_to_where_an_obstruction_sits() -> None:
    """Global average pooling would make these two profiles indistinguishable."""
    model = _network().eval()
    near = torch.zeros(1, 4, 64)
    near[0, 3, :10] = -20.0
    far = torch.zeros(1, 4, 64)
    far[0, 3, -10:] = -20.0
    with torch.no_grad():
        first, _ = model(torch.zeros(1, 6), torch.zeros(1, 2, dtype=torch.long), near)
        second, _ = model(torch.zeros(1, 6), torch.zeros(1, 2, dtype=torch.long), far)
    assert not torch.allclose(first, second)


def test_conformal_interval_reaches_its_nominal_coverage_on_the_calibration_sample() -> None:
    rng = np.random.default_rng(0)
    target = rng.normal(-95, 8, 4000)
    prediction = target + rng.normal(0, 4, 4000)
    sigma = np.full(4000, 4.0)
    correction = conformal_quantile(target, prediction, sigma, 0.9)
    lower, upper = prediction_interval(prediction, correction, sigma)
    assert ((target >= lower) & (target <= upper)).mean() >= 0.89


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_forward_and_backward_run_on_the_gpu() -> None:
    device = torch.device("cuda")
    model = _network().to(device)
    residual, log_variance = model(
        torch.randn(8, 6, device=device),
        torch.randint(0, 3, (8, 2), device=device),
        torch.randn(8, 4, 64, device=device),
    )
    loss = heteroscedastic_loss(
        residual,
        log_variance,
        torch.full((8,), -95.0, device=device),
        torch.full((8,), -92.0, device=device),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert residual.detach().cpu().shape == (8,)

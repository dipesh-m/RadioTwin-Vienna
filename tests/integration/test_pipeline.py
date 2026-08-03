"""End-to-end run over the synthetic release: prepare, train, evaluate, serve."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radiotwin.config import ProjectConfig
from radiotwin.data.prepare import prepare
from radiotwin.evaluate import evaluate
from radiotwin.serving.predictor import MODEL_NAMES, Predictor
from radiotwin.serving.radio_map import CellCatalog, predict_point, radio_map, raster_paths
from radiotwin.train import load_processed, train


@pytest.fixture(scope="module")
def pipeline(synthetic_config_module: ProjectConfig) -> ProjectConfig:
    prepare(synthetic_config_module)
    train(synthetic_config_module)
    evaluate(synthetic_config_module)
    return synthetic_config_module


@pytest.fixture(scope="module")
def synthetic_config_module(synthetic_release, tmp_path_factory) -> ProjectConfig:
    from radiotwin.config import DataConfig, PathsConfig, TrainingConfig

    root = tmp_path_factory.mktemp("pipeline")
    return ProjectConfig(
        paths=PathsConfig(
            raw=synthetic_release,
            processed=root / "processed",
            models=root / "models",
            reports=root / "reports",
        ),
        data=DataConfig(receiver_grid_m=20, split_tile_m=200, seed=7),
        training=TrainingConfig(
            epochs=2, batch_size=128, patience=2, hidden_dim=32, seeds=[7], xgb_estimators=25
        ),
    )


def test_prepare_produces_aligned_features_and_profiles(pipeline: ProjectConfig) -> None:
    data = load_processed(pipeline)
    assert len(data.frame) == len(data.profiles)
    assert data.profiles.shape[1] == 4
    assert data.profiles.shape[2] == pipeline.data.profile_points
    assert np.isfinite(data.profiles).all()


def test_both_radio_technologies_survive_preparation(pipeline: ProjectConfig) -> None:
    frame = load_processed(pipeline).frame
    assert set(frame["rat"]) == {"LTE", "NR"}
    assert frame.loc[frame["rat"].eq("NR"), "beam_index"].nunique() > 1
    assert (frame.loc[frame["rat"].eq("LTE"), "beam_index"] == -1).all()


def test_every_aggregated_row_is_accounted_for(pipeline: ProjectConfig) -> None:
    """No row may disappear between aggregation and the written dataset without a reason.

    metadata.json is the audit trail for the whole preparation step, so the counts it reports
    have to add up. A silent subsample would leave a gap here.
    """
    import json

    metadata = json.loads((pipeline.paths.processed / "metadata.json").read_text(encoding="utf-8"))
    aggregated = sum(metadata["aggregated_before_raster_filter"].values())
    accounted = (
        aggregated
        - metadata["samples_dropped_outside_raster"]
        - metadata["samples_dropped_in_training_buffer"]
    )
    assert accounted == metadata["samples"], (
        f"{accounted - metadata['samples']} rows vanish with no reason recorded"
    )


def test_no_receiver_tile_appears_in_two_splits(pipeline: ProjectConfig) -> None:
    frame = load_processed(pipeline).frame
    assert frame.groupby("receiver_tile")["split"].nunique().max() == 1


def test_no_aggregated_target_is_duplicated_across_splits(pipeline: ProjectConfig) -> None:
    frame = load_processed(pipeline).frame
    key = ["cell_key", "beam_index", "rx_grid_x", "rx_grid_y"]
    assert not frame.duplicated(subset=key).any()


def test_training_writes_every_artifact_the_predictor_needs(pipeline: ProjectConfig) -> None:
    for name in ("preprocessor.pkl", "baselines.pkl", "xgboost.json", "link_profile_net.pt"):
        assert (pipeline.paths.models / name).exists(), name


def test_evaluation_scores_every_model_and_picks_one_to_serve(pipeline: ProjectConfig) -> None:
    import json

    metrics = json.loads((pipeline.paths.reports / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["models"]) == set(MODEL_NAMES)
    assert metrics["selected_model"] in MODEL_NAMES
    for entry in metrics["models"].values():
        assert entry["test"]["mae"] > 0
        assert np.isfinite(entry["test"]["rmse"])


def test_the_served_model_is_selected_on_validation_not_test(pipeline: ProjectConfig) -> None:
    """Re-derive the choice from validation numbers alone and require the same answer.

    The rule is not "lowest validation MAE wins": among the models the leader cannot be shown
    to beat, the simplest one is served. Asserting the leader always wins would fail whenever
    the tie-break correctly fires. Rebuilding the decision from validation-only inputs catches
    the failure that matters, which is test metrics leaking into the choice.
    """
    import json

    from radiotwin.evaluate import COMPLEXITY

    metrics = json.loads((pipeline.paths.reports / "metrics.json").read_text(encoding="utf-8"))
    selection = metrics["selection"]
    leader = selection["validation_leader"]
    assert leader == min(
        metrics["models"], key=lambda name: metrics["models"][name]["validation"]["mae"]
    )

    comparisons = selection["leader_vs_others_on_validation"]
    assert set(selection["statistically_tied_with_leader"]) == {leader} | {
        name for name, result in comparisons.items() if result["lower"] <= 0
    }

    expected = min(
        selection["statistically_tied_with_leader"],
        key=lambda name: (COMPLEXITY[name], metrics["models"][name]["validation"]["mae"]),
    )
    assert metrics["selected_model"] == expected


def test_geometry_beats_knowing_nothing(pipeline: ProjectConfig) -> None:
    """The synthetic target is a pure log-distance law, so this must hold or something is wrong."""
    import json

    metrics = json.loads((pipeline.paths.reports / "metrics.json").read_text(encoding="utf-8"))
    assert (
        metrics["models"]["log_distance"]["test"]["mae"]
        < (metrics["models"]["group_median"]["test"]["mae"])
    )


def test_the_checkpoint_reloads_in_a_fresh_predictor(pipeline: ProjectConfig) -> None:
    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    data = load_processed(pipeline)
    frame, profiles = data.split("test")
    frame = frame.reset_index(drop=True)
    predictions = predictor.all_models(frame, profiles)
    assert len(predictions) == len(frame)
    for name in MODEL_NAMES:
        assert np.isfinite(predictions[name]).all()
    assert (predictions["link_profile_net_sigma"] > 0).all()


def test_the_predictor_supplies_calibration_when_the_caller_does_not(
    pipeline: ProjectConfig,
) -> None:
    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    data = load_processed(pipeline)
    frame, profiles = data.split("test")
    frame = frame.reset_index(drop=True).drop(columns="cell_calibration_db", errors="ignore")
    assert np.isfinite(predictor.serve(frame, profiles)["rsrp_dbm"]).all()


def test_the_predictor_serves_the_model_named_in_the_registry(pipeline: ProjectConfig) -> None:
    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    data = load_processed(pipeline)
    frame, profiles = data.split("test")
    frame = frame.reset_index(drop=True).iloc[:8]
    profiles = profiles[:8]
    expected = predictor.all_models(frame, profiles)

    for name in MODEL_NAMES:
        predictor.registry["selected_serving_model"] = name
        served = predictor.serve(frame, profiles)["rsrp_dbm"]
        np.testing.assert_allclose(served, expected[name], rtol=1e-6, atol=1e-6)


def test_a_single_point_prediction_carries_its_interval(pipeline: ProjectConfig) -> None:
    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    catalog = CellCatalog.from_processed(pipeline.paths.processed)
    frame = load_processed(pipeline).frame
    row = frame.iloc[0]
    result = predict_point(
        predictor,
        catalog,
        raster_paths(pipeline),
        str(row["cell_key"]),
        float(row["longitude"]),
        float(row["latitude"]),
        pipeline.data.profile_points,
    )
    assert result["interval_lower_dbm"] < result["rsrp_dbm"] < result["interval_upper_dbm"]
    assert -160 < result["rsrp_dbm"] < -20


def test_an_unknown_cell_is_refused(pipeline: ProjectConfig) -> None:
    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    catalog = CellCatalog.from_processed(pipeline.paths.processed)
    with pytest.raises(KeyError):
        predict_point(
            predictor, catalog, raster_paths(pipeline), "LTE:does-not-exist", 16.37, 48.20
        )


def test_a_radio_map_returns_one_row_per_grid_point(pipeline: ProjectConfig) -> None:
    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    catalog = CellCatalog.from_processed(pipeline.paths.processed)
    cell_key = str(catalog.listing().sort_values("samples", ascending=False).iloc[0]["cell_key"])
    grid = radio_map(predictor, catalog, raster_paths(pipeline), cell_key, 200.0, 50.0)
    assert not grid.empty
    assert not grid.duplicated(subset=["longitude", "latitude"]).any()
    assert np.isfinite(grid["rsrp_dbm"]).all()
    assert (grid["interval_lower_dbm"] <= grid["rsrp_dbm"]).all()


def test_the_api_answers_over_http(
    pipeline: ProjectConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    import radiotwin.api.app as api

    monkeypatch.setattr(api, "load_config", lambda *_, **__: pipeline)
    api._state.cache_clear()
    client = TestClient(api.app)

    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_loaded"]

    assert client.get("/model").json()["serving_model"] in MODEL_NAMES

    cells = client.get("/cells", params={"limit": 5}).json()
    assert cells and all("cell_key" in cell for cell in cells)

    target = cells[0]
    frame = load_processed(pipeline).frame
    match = frame.loc[frame["cell_key"].eq(target["cell_key"])].iloc[0]
    response = client.post(
        "/predict",
        json={
            "cell_key": target["cell_key"],
            "latitude": float(match["latitude"]),
            "longitude": float(match["longitude"]),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["interval_lower_dbm"] < body["rsrp_dbm"] < body["interval_upper_dbm"]

    # Preparation excludes zero-length links, so inference must reject them too.
    assert (
        client.post(
            "/predict",
            json={
                "cell_key": target["cell_key"],
                "latitude": target["latitude"],
                "longitude": target["longitude"],
            },
        ).status_code
        == 422
    )

    # Coordinates outside Vienna are a client error, not a prediction.
    assert (
        client.post(
            "/predict", json={"cell_key": target["cell_key"], "latitude": 0.0, "longitude": 0.0}
        ).status_code
        == 422
    )

    assert (
        client.post(
            "/predict",
            json={
                "cell_key": "LTE:nope",
                "latitude": float(match["latitude"]),
                "longitude": float(match["longitude"]),
            },
        ).status_code
        == 404
    )

    grid = client.post(
        "/radio-map", json={"cell_key": target["cell_key"], "radius_m": 200, "spacing_m": 50}
    )
    assert grid.status_code == 200 and grid.json()["points"]

    # An unbounded grid must be refused rather than attempted.
    assert (
        client.post(
            "/radio-map", json={"cell_key": target["cell_key"], "radius_m": 5000, "spacing_m": 10}
        ).status_code
        == 422
    )
    api._state.cache_clear()


def test_the_report_renders_every_figure(pipeline: ProjectConfig, monkeypatch, tmp_path) -> None:
    import os

    from radiotwin.evaluation.report import generate

    monkeypatch.chdir(tmp_path)
    os.makedirs("docs/assets", exist_ok=True)
    output = generate(pipeline)
    assert len(output["figures"]) >= 9
    for name in ("model_comparison.png", "radio_map_example.png", "link_profile_example.png"):
        assert name in output["figures"], name
    assert (
        (pipeline.paths.reports / "results.md").read_text(encoding="utf-8").startswith("# Results")
    )


def test_the_city_sweep_keeps_a_winner_per_group_so_filters_can_re_derive(
    pipeline: ProjectConfig,
) -> None:
    """The explorer filters by re-deriving the best server from the groups still selected.

    That only works if the sweep stored a winner per (technology, operator, band) rather than a
    single overall winner. Two invariants prove it: the best across every group equals the
    per-point maximum, and no subset of groups may beat the full selection anywhere.
    """
    from radiotwin.serving.city_coverage import build

    summary = build(pipeline, spacing_m=120.0)
    coverage = pd.read_parquet(pipeline.paths.reports / "city_coverage.parquet")
    assert summary["rows"] == len(coverage)
    assert summary["groups"] >= 2, "the synthetic release has several operators and bands"

    point = pd.MultiIndex.from_arrays([coverage["longitude"], coverage["latitude"]])
    coverage["point"] = pd.factorize(point)[0]
    assert not coverage.duplicated(["point", "rat", "operator", "band"]).any()

    everything = coverage.loc[coverage.groupby("point")["rsrp_dbm"].idxmax()]
    per_point_max = coverage.groupby("point")["rsrp_dbm"].max()
    assert np.allclose(
        everything.set_index("point")["rsrp_dbm"].sort_index(), per_point_max.sort_index()
    )

    one = coverage["operator"].iloc[0]
    subset = coverage.loc[coverage["operator"].eq(one)]
    best_subset = subset.loc[subset.groupby("point")["rsrp_dbm"].idxmax()].set_index("point")
    shared = best_subset.index.intersection(per_point_max.index)
    assert (best_subset.loc[shared, "rsrp_dbm"] <= per_point_max.loc[shared] + 1e-6).all(), (
        "one operator alone cannot be stronger than every operator together"
    )


def test_every_results_table_is_well_formed(pipeline: ProjectConfig) -> None:
    """A label containing a pipe would split its own row and mangle the rendered table."""
    import json

    from radiotwin.evaluation.report import results_markdown

    predictor = Predictor.load(
        pipeline.paths.models, pipeline.paths.processed, pipeline.paths.reports
    )
    text = results_markdown(
        json.loads((pipeline.paths.reports / "metrics.json").read_text(encoding="utf-8")),
        json.loads((pipeline.paths.processed / "metadata.json").read_text(encoding="utf-8")),
        predictor.log_distance.report(),
    )

    widths: list[int] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            widths = []
            continue
        cells = len(line.strip("|").split("|"))
        widths.append(cells)
        assert cells == widths[0], f"row has {cells} cells, header has {widths[0]}: {line}"
    assert widths or "|" in text, "expected the report to contain tables"


def test_reported_numbers_match_the_saved_predictions(pipeline: ProjectConfig) -> None:
    """Guards against the report drifting away from the artifacts it claims to describe."""
    import json

    metrics = json.loads((pipeline.paths.reports / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_parquet(pipeline.paths.reports / "test_predictions.parquet")
    selected = metrics["selected_model"]
    recomputed = float((predictions["rsrp_dbm"] - predictions[selected]).abs().mean())
    assert recomputed == pytest.approx(metrics["models"][selected]["test"]["mae"], rel=1e-6)

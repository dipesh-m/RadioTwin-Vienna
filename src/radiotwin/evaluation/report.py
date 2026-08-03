"""Render the figures and the results tables from real evaluation output.

Every figure is drawn from `reports/metrics.json`, the processed dataset, or live model
predictions. Nothing here is illustrative.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from radiotwin.config import ProjectConfig, load_config
from radiotwin.models.tabular import FEATURE_LABELS
from radiotwin.serving.predictor import MODEL_NAMES, Predictor
from radiotwin.serving.radio_map import (
    CellCatalog,
    build_links,
    radio_map,
    raster_paths,
)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
NEUTRAL = "#b9c6d4"

RAT_COLOURS = {"LTE": BLUE, "NR": ORANGE}
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "radiotwin_blue",
    ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"],
)

MODEL_LABELS = {
    "group_median": "Group median",
    "uma_reference": "3GPP UMa",
    "log_distance": "Log-distance",
    "xgboost": "XGBoost",
    "link_profile_net": "LinkProfileNet",
}

ASPECT = 1 / np.cos(np.radians(48.2))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "figure.dpi": 130,
        }
    )


def _finish(axes: Any) -> None:
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def _save(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def coverage_map(frame: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8, 6))
    for rat, group in frame.groupby("rat", observed=True):
        sample = group.sample(min(len(group), 30000), random_state=42)
        axes.scatter(
            sample["longitude"],
            sample["latitude"],
            s=1.5,
            c=RAT_COLOURS.get(str(rat), NEUTRAL),
            alpha=0.35,
            linewidths=0,
            label=f"{rat} ({len(group):,} targets)",
        )
    axes.set_title("Where the measurements are")
    axes.set_xlabel("Longitude (degrees east)")
    axes.set_ylabel("Latitude (degrees north)")
    axes.legend(markerscale=8, loc="upper left")
    axes.set_aspect(ASPECT)
    _finish(axes)
    _save(figure, path)


def spatial_split(frame: pd.DataFrame, path: Path, tile_size_m: int, buffer_m: float) -> None:
    tiles = frame.drop_duplicates("receiver_tile")
    order = ["train", "validation", "calibration", "test"]
    figure, panels = plt.subplots(1, 4, figsize=(14, 3.9), sharex=True, sharey=True)
    for axes, name in zip(panels, order, strict=True):
        axes.scatter(tiles["longitude"], tiles["latitude"], s=4, c="#e6e5df", linewidths=0)
        subset = tiles.loc[tiles["split"].eq(name)]
        axes.scatter(subset["longitude"], subset["latitude"], s=7, c=BLUE, linewidths=0)
        rows = int(frame["split"].eq(name).sum())
        axes.set_title(f"{name}\n{len(subset)} tiles · {rows:,} targets", fontsize=10)
        axes.set_xlabel("Longitude")
        axes.set_aspect(ASPECT)
        _finish(axes)
    panels[0].set_ylabel("Latitude")
    figure.suptitle(
        f"Whole {tile_size_m} m tiles, each split buffered {buffer_m:.0f} m from every "
        "split before it",
        fontsize=12,
        color=INK,
        y=1.05,
    )
    _save(figure, path)


def rsrp_distribution(frame: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7.5, 4.5))
    bins = np.linspace(-150, -30, 90).tolist()
    for rat, group in frame.groupby("rat", observed=True):
        axes.hist(
            group["rsrp_dbm"],
            bins=bins,
            color=RAT_COLOURS.get(str(rat), NEUTRAL),
            alpha=0.68,
            label=f"{rat} (median {group['rsrp_dbm'].median():.1f} dBm)",
        )
    axes.set_title("Measured RSRP by radio technology")
    axes.set_xlabel("RSRP (dBm)")
    axes.set_ylabel("Aggregated targets")
    axes.legend()
    _finish(axes)
    _save(figure, path)


def model_comparison(metrics: dict[str, Any], path: Path) -> None:
    selected = metrics["selected_model"]
    names = list(MODEL_NAMES)
    values = np.array([metrics["models"][name]["test"]["mae"] for name in names])
    lower = np.array([metrics["models"][name]["test"]["mae_95_ci"]["lower"] for name in names])
    upper = np.array([metrics["models"][name]["test"]["mae_95_ci"]["upper"] for name in names])
    colours = [BLUE if name == selected else NEUTRAL for name in names]

    figure, axes = plt.subplots(figsize=(7.5, 4.4))
    positions = np.arange(len(names))
    axes.bar(positions, values, color=colours, width=0.62, zorder=3)
    axes.errorbar(
        positions,
        values,
        yerr=[values - lower, upper - values],
        fmt="none",
        ecolor=SECONDARY,
        elinewidth=1.4,
        capsize=5,
        zorder=4,
    )
    headroom = float(upper.max()) * 0.04
    for position, value, top in zip(positions.tolist(), values, upper, strict=True):
        axes.text(
            float(position), top + headroom, f"{value:.2f}", ha="center", color=INK, fontsize=10
        )
    axes.set_xticks(positions)
    axes.set_xticklabels([MODEL_LABELS[name] for name in names])
    axes.set_ylabel("Test MAE (dB), lower is better")
    axes.set_title("Held-out tile error, with 95% tile-bootstrap intervals")
    axes.set_ylim(0, float(upper.max()) * 1.22)
    axes.text(
        0.99,
        0.95,
        f"served: {MODEL_LABELS[selected]}",
        transform=axes.transAxes,
        ha="right",
        color=BLUE,
        fontsize=10,
    )
    _finish(axes)
    _save(figure, path)


def measured_vs_predicted(predictions: pd.DataFrame, model: str, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6.2, 5.6))
    hexbin = axes.hexbin(
        predictions["rsrp_dbm"],
        predictions[model],
        gridsize=60,
        cmap=SEQUENTIAL,
        mincnt=1,
        linewidths=0,
    )
    limits = (-145.0, -35.0)
    axes.plot(limits, limits, color=ORANGE, linewidth=1.6, label="perfect agreement")
    axes.set_xlim(limits)
    axes.set_ylim(limits)
    axes.set_xlabel("Measured RSRP (dBm)")
    axes.set_ylabel("Predicted RSRP (dBm)")
    axes.set_title(f"{MODEL_LABELS[model]} on held-out tiles (n={len(predictions):,})")
    axes.legend(loc="upper left")
    bar = figure.colorbar(hexbin, ax=axes, pad=0.02)
    bar.set_label("targets per bin", color=SECONDARY)
    bar.outline.set_visible(False)
    _finish(axes)
    _save(figure, path)


def residual_distribution(predictions: pd.DataFrame, model: str, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7.5, 4.4))
    bins = np.linspace(-40, 40, 100).tolist()
    for rat, group in predictions.groupby("rat", observed=True):
        residual = group[model] - group["rsrp_dbm"]
        axes.hist(
            residual,
            bins=bins,
            color=RAT_COLOURS.get(str(rat), NEUTRAL),
            alpha=0.68,
            label=f"{rat}: bias {residual.mean():+.2f} dB, MAE {residual.abs().mean():.2f} dB",
        )
    axes.axvline(0, color=SECONDARY, linewidth=1.2)
    axes.set_title(f"{MODEL_LABELS[model]} residuals on held-out tiles")
    axes.set_xlabel("Predicted minus measured (dB)")
    axes.set_ylabel("Targets")
    axes.legend()
    _finish(axes)
    _save(figure, path)


def error_by_distance(predictions: pd.DataFrame, model: str, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7.5, 4.4))
    edges = np.array([0, 100, 200, 350, 500, 750, 1000, 1500, 2500, 10000])
    centres = np.sqrt(edges[:-1].clip(min=50) * edges[1:])
    for rat, group in predictions.groupby("rat", observed=True):
        binned = pd.cut(group["distance_m"], edges.tolist())
        error = (group[model] - group["rsrp_dbm"]).abs().groupby(binned, observed=False).mean()
        counts = group.groupby(binned, observed=False).size()
        keep = counts.to_numpy() >= 30
        axes.plot(
            centres[keep],
            error.to_numpy()[keep],
            color=RAT_COLOURS.get(str(rat), NEUTRAL),
            linewidth=2,
            marker="o",
            markersize=5,
            label=str(rat),
        )
    axes.set_xscale("log")
    axes.set_title(f"{MODEL_LABELS[model]} error against link distance")
    axes.set_xlabel("Transmitter-receiver distance (m, log scale)")
    axes.set_ylabel("Mean absolute error (dB)")
    axes.legend()
    _finish(axes)
    _save(figure, path)


def uncertainty_calibration(
    predictions: pd.DataFrame, metrics: dict[str, Any], reports: Path, path: Path
) -> None:
    from radiotwin.evaluation.calibration import conformal_quantile

    calibration = pd.read_parquet(reports / "calibration_predictions.parquet")
    centre = predictions["link_profile_net"].to_numpy()
    sigma = np.clip(predictions["link_profile_net_sigma"].to_numpy(), 1e-3, None)
    target = predictions["rsrp_dbm"].to_numpy()
    nominal = np.linspace(0.5, 0.99, 25)
    empirical = []
    for level in nominal:
        correction = conformal_quantile(
            calibration["rsrp_dbm"].to_numpy(),
            calibration["link_profile_net"].to_numpy(),
            calibration["link_profile_net_sigma"].to_numpy(),
            float(level),
        )
        half = correction * sigma
        empirical.append(float(((target >= centre - half) & (target <= centre + half)).mean()))

    figure, axes = plt.subplots(figsize=(5.9, 5.4))
    axes.plot([0.5, 1], [0.5, 1], color=MUTED, linewidth=1.2, linestyle="--", label="ideal")
    axes.plot(nominal, empirical, color=BLUE, linewidth=2.2, label="measured on held-out tiles")
    conformal = metrics["conformal"]
    axes.scatter(
        [conformal["target_coverage"]],
        [conformal["coverage"]],
        color=ORANGE,
        s=70,
        zorder=5,
        label=f"served 90% interval: {conformal['coverage'] * 100:.1f}%",
    )
    axes.set_xlabel("Nominal coverage")
    axes.set_ylabel("Coverage on held-out tiles")
    axes.set_title("Are the prediction intervals honest?")
    axes.legend(loc="upper left")
    _finish(axes)
    _save(figure, path)


def beam_selection_figure(metrics: dict[str, Any], path: Path) -> None:
    beam = metrics.get("beam_selection", {})
    if not beam.get("applicable"):
        return
    strategies = beam["strategies"]
    names = sorted(strategies, key=lambda name: strategies[name]["top1_accuracy"])
    pretty = [
        MODEL_LABELS.get(
            name,
            "First beam"
            if name == "lowest_beam_index"
            else name.replace("always_beam_", "Always beam "),
        )
        for name in names
    ]
    accuracy = np.array([strategies[name]["top1_accuracy"] * 100 for name in names])
    loss = np.array([strategies[name]["mean_rsrp_loss_db"] for name in names])

    figure, panels = plt.subplots(1, 2, figsize=(11, 4.4))
    positions = np.arange(len(names))
    for axes, values, label, title, best in (
        (
            panels[0],
            accuracy,
            "Correct beam chosen (%)",
            "Picking the strongest SSB beam",
            int(accuracy.argmax()),
        ),
        (panels[1], loss, "Mean RSRP given up (dB)", "Cost of choosing wrong", int(loss.argmin())),
    ):
        colours = [BLUE if index == best else NEUTRAL for index in range(len(names))]
        axes.barh(positions, values, color=colours, height=0.6, zorder=3)
        for position, value in zip(positions, values, strict=True):
            axes.text(
                value + values.max() * 0.02,
                position,
                f"{value:.2f}" if values is loss else f"{value:.1f}%",
                va="center",
                color=INK,
                fontsize=10,
            )
        axes.set_yticks(positions)
        axes.set_yticklabels(pretty)
        axes.set_xlabel(label)
        axes.set_title(title)
        axes.set_xlim(0, float(values.max()) * 1.25)
        axes.grid(axis="y", visible=False)
        _finish(axes)
    figure.suptitle(
        f"5G beam selection at {beam['locations']:,} held-out locations "
        f"({beam['mean_beams_per_location']:.1f} beams visible on average)",
        fontsize=12,
        color=INK,
        y=1.04,
    )
    _save(figure, path)


def feature_importance(metrics: dict[str, Any], path: Path, top: int = 14) -> None:
    scores = metrics.get("feature_importance", [])
    if not scores:
        return
    rows = scores[:top][::-1]
    labels = [FEATURE_LABELS.get(str(row["feature"]), str(row["feature"])) for row in rows]
    values = np.array([float(row["mae_increase_db"]) for row in rows])
    environment = {
        "max_obstruction_m",
        "blocked_fraction",
        "building_intersections",
        "mean_terrain_slope",
        "max_terrain_slope",
        "line_of_sight",
        "receiver_terrain_m",
        "transmitter_terrain_m",
        "elevation_delta_m",
    }
    colours = [ORANGE if str(row["feature"]) in environment else BLUE for row in rows]

    figure, axes = plt.subplots(figsize=(7.6, 5.4))
    positions = np.arange(len(rows))
    axes.barh(positions, values, color=colours, height=0.66, zorder=3)
    for position, value in zip(positions.tolist(), values, strict=True):
        axes.text(
            value + values.max() * 0.015,
            float(position),
            f"{value:.2f}",
            va="center",
            fontsize=9,
            color=INK,
        )
    axes.set_yticks(positions)
    axes.set_yticklabels(labels)
    axes.set_xlabel("Increase in test MAE when the feature is shuffled (dB)")
    axes.set_title("What the model leans on")
    axes.set_xlim(0, float(values.max()) * 1.16)
    axes.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], color=BLUE, linewidth=8, label="link geometry and radio context"),
        plt.Line2D([], [], color=ORANGE, linewidth=8, label="terrain and buildings"),
    ]
    axes.legend(handles=handles, loc="lower right")
    _finish(axes)
    _save(figure, path)


def link_profile_example(catalog: CellCatalog, config: ProjectConfig, path: Path) -> None:
    frame = pd.read_parquet(config.paths.processed / "features.parquet")
    candidate = (
        frame.loc[frame["distance_m"].between(400, 900) & frame["blocked_fraction"].gt(0.15)]
        .sort_values("blocked_fraction", ascending=False)
        .iloc[0]
    )
    cell = catalog.get(str(candidate["cell_key"]))
    _, profiles, _ = build_links(
        cell,
        np.array([candidate["longitude"]]),
        np.array([candidate["latitude"]]),
        [int(candidate["beam_index"])],
        raster_paths(config),
        config.data.profile_points,
    )
    profile = profiles[0]
    distance = np.linspace(0, float(candidate["distance_m"]), profile.shape[1])
    terrain, building, direct = profile[0], profile[1], profile[2]

    figure, axes = plt.subplots(figsize=(9, 4.6))
    axes.fill_between(distance, 0, terrain, color="#d9d7cd", label="terrain")
    axes.fill_between(distance, terrain, terrain + building, color="#8b98a6", label="buildings")
    axes.plot(distance, direct, color=ORANGE, linewidth=2, label="direct antenna-to-receiver path")
    axes.set_title(
        f"Link profile: cell {candidate['cell_key']} at {candidate['distance_m']:.0f} m, "
        f"{candidate['band']}, measured {candidate['rsrp_dbm']:.1f} dBm"
    )
    axes.set_xlabel("Distance from transmitter (m)")
    axes.set_ylabel("Height (m above Wiener Null)")
    axes.legend(loc="upper right")
    axes.set_ylim(bottom=float(min(terrain.min(), 0)))
    _finish(axes)
    _save(figure, path)


def radio_map_example(
    predictor: Predictor, catalog: CellCatalog, config: ProjectConfig, path: Path
) -> None:
    listing = catalog.listing()
    nr = listing.loc[listing["rat"].eq("NR")].sort_values("samples", ascending=False)
    chosen = nr if not nr.empty else listing.sort_values("samples", ascending=False)
    cell_key = str(chosen.iloc[0]["cell_key"])
    grid = radio_map(
        predictor,
        catalog,
        raster_paths(config),
        cell_key,
        radius_m=float(min(catalog.reach_m(cell_key), 1200.0)),
        spacing_m=20.0,
        profile_points=config.data.profile_points,
        min_distance_m=config.data.min_distance_m,
        max_distance_m=config.data.max_distance_m,
    )
    cell = catalog.get(cell_key)

    figure, axes = plt.subplots(figsize=(7.6, 6.2))
    # Clipped to the central 96 percent so street-level structure stays visible instead of
    # being flattened by a handful of extreme values near and far from the mast.
    low, high = grid["rsrp_dbm"].quantile([0.02, 0.98])
    scatter = axes.scatter(
        grid["longitude"],
        grid["latitude"],
        c=grid["rsrp_dbm"],
        cmap=SEQUENTIAL,
        vmin=float(low),
        vmax=float(high),
        s=7,
        linewidths=0,
    )
    axes.scatter(
        [cell["tx_longitude"]],
        [cell["tx_latitude"]],
        marker="^",
        s=150,
        color=ORANGE,
        edgecolor=SURFACE,
        linewidth=1.2,
        zorder=5,
        label="transmitter",
    )
    axes.set_title(
        f"Predicted best-beam coverage, cell {cell_key} "
        f"({cell['band']}, {cell['frequency_khz'] / 1000:.0f} MHz)"
    )
    axes.set_xlabel("Longitude (degrees east)")
    axes.set_ylabel("Latitude (degrees north)")
    axes.set_aspect(ASPECT)
    axes.legend(loc="upper left")
    bar = figure.colorbar(scatter, ax=axes, pad=0.02)
    bar.set_label("Predicted RSRP (dBm)", color=SECONDARY)
    bar.outline.set_visible(False)
    _finish(axes)
    _save(figure, path)


def results_markdown(
    metrics: dict[str, Any], metadata: dict[str, Any], path_loss: pd.DataFrame | None = None
) -> str:
    selected = metrics["selected_model"]
    baseline = metrics["models"]["log_distance"]["test"]["mae"]
    counts = metadata.get("rat_counts", {})
    lines = [
        "# Results",
        "",
        f"{metadata.get('samples', 0):,} aggregated targets "
        f"({counts.get('LTE', 0):,} LTE, {counts.get('NR', 0):,} 5G NR) across "
        f"{metadata.get('cells', 0):,} cells.",
        "",
        "## Held-out tile performance",
        "",
        "| Model | Validation MAE (dB) | Test MAE (dB) | Test RMSE (dB) | Test R2 "
        "| vs log-distance |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in MODEL_NAMES:
        entry = metrics["models"][name]
        improvement = (baseline - entry["test"]["mae"]) / baseline * 100
        marker = " (served)" if name == selected else ""
        against = "reference" if name == "log_distance" else f"{improvement:+.1f}%"
        lines.append(
            f"| {MODEL_LABELS[name]}{marker} | {entry['validation']['mae']:.2f} | "
            f"{entry['test']['mae']:.2f} | {entry['test']['rmse']:.2f} | "
            f"{entry['test']['r2']:.3f} | {against} |"
        )

    comparison = metrics["comparisons"].get(f"{selected}_vs_log_distance", {})
    lines += [
        "",
        "## Paired improvement estimate",
        "",
        f"Paired tile bootstrap of {MODEL_LABELS[selected]} against the log-distance baseline: "
        f"{comparison.get('mean_improvement_db', 0):.2f} dB better, 95% CI "
        f"{comparison.get('lower', 0):.2f} to {comparison.get('upper', 0):.2f} dB, ahead in "
        f"{comparison.get('probability_better', 0) * 100:.1f}% of resamples.",
        "",
        "## Uncertainty",
        "",
        f"The 90% interval is calibrated on a split that neither early stopping nor model "
        f"selection touched. It covers {metrics['conformal']['coverage'] * 100:.1f}% of held-out "
        f"targets, mean width {metrics['conformal']['mean_width_db']:.1f} dB.",
        "",
    ]

    beam = metrics.get("beam_selection", {})
    if beam.get("applicable"):
        lines += [
            "## 5G beam selection",
            "",
            f"At {beam['locations']:,} held-out locations where more than one SSB beam is "
            f"visible ({beam['mean_beams_per_location']:.1f} on average):",
            "",
            "| Strategy | Correct beam | Mean RSRP given up (dB) |",
            "| --- | --- | --- |",
        ]
        for name, values in beam["strategies"].items():
            label = MODEL_LABELS.get(name, name.replace("_", " ").capitalize())
            lines.append(
                f"| {label} | {values['top1_accuracy'] * 100:.1f}% | "
                f"{values['mean_rsrp_loss_db']:.2f} |"
            )
        lines.append("")

    lines += [
        f"## Where the error sits, {MODEL_LABELS[selected]} on held-out tiles",
        "",
        "Distance and obstruction bins are quartiles of the validation split, so the groups do "
        "not depend on test values.",
        "",
    ]
    subgroup_titles = {
        "rat": "By radio technology",
        "operator": "By operator",
        "band": "By band",
        "distance_quartile": "By link distance (m)",
        "obstruction_quartile": "By blocked fraction of the path",
        "beam_label": "By SSB beam",
    }
    for name, title in subgroup_titles.items():
        groups = metrics["subgroups"].get(name)
        if not groups:
            continue
        lines += [
            f"### {title}",
            "",
            "| Group | Test MAE (dB) | RMSE (dB) | Targets |",
            "| --- | --- | --- | --- |",
        ]
        for key, values in sorted(groups.items()):
            lines.append(
                f"| {key} | {values['mae']:.2f} | {values['rmse']:.2f} | "
                f"{values['sample_count']:,} |"
            )
        lines.append("")

    lines += [
        "## What the city model contributes",
        "",
        "Gradient-boosted models trained on progressively richer feature sets.",
        "",
        "| Feature set | Test MAE (dB) |",
        "| --- | --- |",
    ]
    for name, values in metrics["ablations"].items():
        lines.append(f"| {name.replace('_', ' ')} | {values['test']['mae']:.2f} |")

    holes = metrics.get("coverage_holes", {})
    if holes.get("models"):
        lines += [
            "",
            "## Finding weak coverage",
            "",
            f"Treating RSRP below {holes['threshold_dbm']:.0f} dBm as weak coverage "
            f"({holes['positives']:,} targets, {holes['actual_rate'] * 100:.1f}% of the "
            f"held-out set):",
            "",
            "| Model | Precision | Recall | F1 | ROC AUC |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, values in holes["models"].items():
            lines.append(
                f"| {MODEL_LABELS.get(name, name)} | {values['precision']:.3f} | "
                f"{values['recall']:.3f} | {values['f1']:.3f} | {values['roc_auc']:.3f} |"
            )

    unseen = metrics.get("unseen_cells", {})
    if unseen.get("applicable"):
        test_cells = int(metadata.get("test_cells", 0))
        primary_unseen = int(metadata.get("test_unseen_cells", 0))
        primary_unseen_rows = int(metadata.get("test_samples_from_unseen_cells", 0))
        lines += [
            "",
            "## Transmitters the model has never seen",
            "",
            f"The primary split holds out locations: {test_cells - primary_unseen:,} of its "
            f"{test_cells:,} test cells also appear in training, while {primary_unseen_rows:,} "
            f"test targets come from {primary_unseen} unseen cells. Repartitioning by cell "
            f"instead - {unseen['held_out_cells']:,} held-out cells, "
            f"{unseen['held_out_rows']:,} targets - the tree model reaches "
            f"{unseen['xgboost']['mae']:.2f} dB MAE against "
            f"{unseen['log_distance']['mae']:.2f} dB for the log-distance baseline. This "
            "experiment holds out transmitters but not locations, so it answers 'a new cell in "
            "a surveyed area', not 'a new cell in unmapped ground'.",
        ]

    if path_loss is not None and not path_loss.empty:
        lines += [
            "",
            "## Fitted path loss",
            "",
            "Least-squares slopes of the log-distance baseline, per technology and band. A slope "
            "near -20 dB/decade is free space; steeper means the city is absorbing more.",
            "",
            "| Group | Slope (dB per decade) | Sector term (dB) |",
            "| --- | --- | --- |",
        ]
        for _, row in path_loss.iterrows():
            lines.append(
                f"| {row['group']} | {row['log10_distance_slope_db']:.1f} | "
                f"{row['sector_cosine_db']:+.2f} |"
            )

    importance = metrics.get("feature_importance", [])
    if importance:
        lines += [
            "",
            "## Most useful features",
            "",
            "| Feature | Test MAE increase when shuffled (dB) |",
            "| --- | --- |",
        ]
        for row in importance[:10]:
            lines.append(f"| {row['feature']} | {float(row['mae_increase_db']):.2f} |")
    lines.append("")
    return "\n".join(lines)


def generate(config: ProjectConfig) -> dict[str, Any]:
    _style()
    reports = config.paths.reports
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((config.paths.processed / "metadata.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(config.paths.processed / "features.parquet")
    predictions = pd.read_parquet(reports / "test_predictions.parquet")
    selected = metrics["selected_model"]
    assets = Path("docs/assets")

    coverage_map(frame, assets / "dataset_coverage.png")
    spatial_split(
        frame,
        assets / "spatial_split.png",
        config.data.split_tile_m,
        float(metadata.get("split_buffer_m", 50.0)),
    )
    rsrp_distribution(frame, assets / "rsrp_distribution.png")
    model_comparison(metrics, assets / "model_comparison.png")
    measured_vs_predicted(predictions, selected, assets / "measured_vs_predicted.png")
    residual_distribution(predictions, selected, assets / "residual_distribution.png")
    error_by_distance(predictions, selected, assets / "error_by_distance.png")
    uncertainty_calibration(predictions, metrics, reports, assets / "uncertainty_calibration.png")
    beam_selection_figure(metrics, assets / "beam_selection.png")
    feature_importance(metrics, assets / "feature_importance.png")

    predictor = Predictor.load(config.paths.models, config.paths.processed, reports)
    catalog = CellCatalog.from_processed(config.paths.processed)
    link_profile_example(catalog, config, assets / "link_profile_example.png")
    radio_map_example(predictor, catalog, config, assets / "radio_map_example.png")

    (reports / "results.md").write_text(
        results_markdown(metrics, metadata, predictor.log_distance.report()), encoding="utf-8"
    )
    return {
        "figures": sorted(path.name for path in assets.glob("*.png")),
        "results": str(reports / "results.md"),
    }


def run_report(config_path: Path | None = None) -> None:
    print(json.dumps(generate(load_config(config_path)), indent=2))

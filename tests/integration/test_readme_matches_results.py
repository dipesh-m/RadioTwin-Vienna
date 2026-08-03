"""The README quotes numbers; this checks they still match what the pipeline produced.

Skipped when the repository has not been run yet, so a fresh clone is not failed for it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

METRICS = Path("reports/metrics.json")
README = Path("README.md")

LABELS = {
    "Group median": "group_median",
    "3GPP UMa NLOS": "uma_reference",
    "Log-distance + sector": "log_distance",
    "XGBoost (served)": "xgboost",
    "LinkProfileNet": "link_profile_net",
}


@pytest.fixture(scope="module")
def metrics() -> dict:
    if not METRICS.exists():
        pytest.skip("no metrics.json; run radiotwin evaluate first")
    return json.loads(METRICS.read_text(encoding="utf-8"))


RESULTS_COLUMNS = 6


def _results_table(text: str) -> dict[str, tuple[float, float]]:
    """Parse the six-column model table into {model: (validation MAE, test MAE)}.

    The same model labels head rows in the beam table and the reproducibility table, so the
    column count is what identifies this one.
    """
    rows: dict[str, tuple[float, float]] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip().strip("*") for cell in line.strip("|").split("|")]
        if len(cells) != RESULTS_COLUMNS or cells[0] not in LABELS:
            continue
        try:
            rows[LABELS[cells[0]]] = (float(cells[1]), float(cells[2]))
        except ValueError:
            continue
    return rows


def test_every_model_row_matches_the_metrics_file(metrics: dict) -> None:
    table = _results_table(README.read_text(encoding="utf-8"))
    assert set(table) == set(metrics["models"]), (
        "README table and metrics.json list different models"
    )
    for name, (validation, test) in table.items():
        assert validation == pytest.approx(metrics["models"][name]["validation"]["mae"], abs=0.005)
        assert test == pytest.approx(metrics["models"][name]["test"]["mae"], abs=0.005)


def test_the_readme_names_the_model_that_is_actually_served(metrics: dict) -> None:
    text = README.read_text(encoding="utf-8")
    served = metrics["selected_model"]
    label = next(name for name, key in LABELS.items() if key == served)
    assert f"| {label}" in text or f"**{label}**" in text
    assert "(served)" in text


def test_headline_mae_and_coverage_match(metrics: dict) -> None:
    text = README.read_text(encoding="utf-8")
    served = metrics["models"][metrics["selected_model"]]["test"]["mae"]
    coverage = metrics["conformal"]["coverage"] * 100
    assert f"{served:.2f} dB mean absolute error" in text
    assert f"{coverage:.1f}%" in text


def test_the_model_count_in_the_prose_matches_the_metrics(metrics: dict) -> None:
    text = README.read_text(encoding="utf-8")
    words = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    expected = words[len(metrics["models"])]
    assert re.search(rf"{expected} models are compared", text), (
        f"prose should say '{expected} models are compared'"
    )


def test_every_other_number_the_readme_quotes_is_in_the_metrics_file(metrics: dict) -> None:
    """The tables were guarded; the prose and the smaller tables were not, and drifted.

    Anything the README states as a measurement has to appear here, formatted exactly as the
    README formats it. Rounding a number by hand is how 7.91 became 7.92.
    """
    text = README.read_text(encoding="utf-8")
    served = metrics["selected_model"]
    baseline = metrics["models"]["log_distance"]["test"]["mae"]
    against = metrics["comparisons"][f"{served}_vs_log_distance"]
    holes = metrics["coverage_holes"]["models"]
    unseen = metrics["unseen_cells"]
    beam = metrics["beam_selection"]
    conformal = metrics["conformal"]

    expected = [
        f"**{baseline:.2f} dB** for a calibrated log-distance",
        f"a {against['mean_improvement_db']:.2f} dB improvement",
        f"(95% CI {against['lower']:.2f} to {against['upper']:.2f} dB)",
        f"**{holes[served]['roc_auc']:.3f} ROC AUC**",
        f"precision {holes[served]['precision']:.2f} and recall {holes[served]['recall']:.2f}",
        f"manages {holes['uma_reference']['roc_auc']:.3f}",
        f"At {beam['locations']:,} held-out locations",
        f"({beam['mean_beams_per_location']:.1f} on average)",
        f"{unseen['held_out_cells']:,} held-out cells",
        f"{unseen['held_out_rows']:,}\ntargets",
        f"reaches {unseen['xgboost']['mae']:.2f} dB against {unseen['log_distance']['mae']:.2f} dB",
        f"mean width {conformal['mean_width_db']:.1f} dB",
    ]
    for line in expected:
        assert line in text, f"README should contain {line!r}"

    for label, key in (
        ("Distance and frequency only", "geometry_only"),
        ("plus sector geometry", "geometry_plus_sector"),
        ("plus terrain and buildings", "geometry_plus_city_model"),
        ("plus per-cell calibration", "plus_cell_calibration"),
    ):
        value = f"{metrics['ablations'][key]['test']['mae']:.2f} dB"
        row = _row(text, label, cells=2)
        assert value in row, f"ablation row {label!r} should quote {value}, reads {row!r}"

    for label, key in (
        ("Log-distance", "log_distance"),
        ("LinkProfileNet", "link_profile_net"),
        ("Always beam 0", "always_beam_0"),
        ("Lowest visible beam index", "lowest_beam_index"),
        ("XGBoost", "xgboost"),
    ):
        entry = beam["strategies"][key]
        row = _row(text, label, cells=3, under="### Picking the right 5G beam")
        assert f"{entry['top1_accuracy'] * 100:.1f}%" in row, f"beam row {label!r}: {row!r}"
        assert f"{entry['mean_rsrp_loss_db']:.2f} dB" in row, f"beam row {label!r}: {row!r}"


def test_the_reproducibility_table_quotes_this_runs_numbers(metrics: dict) -> None:
    """Its right-hand column is this repository's run, so it drifts with every re-run."""
    text = README.read_text(encoding="utf-8")
    for label, key in LABELS.items():
        row = _row(text, label, cells=3, under="### Verified reproduction snapshot")
        expected = f"{metrics['models'][key]['test']['mae']:.4f}"
        assert row.strip("|").split("|")[2].strip() == expected, (
            f"reproducibility row {label!r} should end in {expected}, reads {row!r}"
        )


def _row(text: str, label: str, cells: int, under: str = "") -> str:
    """The table row of that width whose first cell is exactly `label`.

    "LinkProfileNet" heads a row in three different tables, so the caller narrows the search to
    one section when the column count alone is ambiguous.
    """
    body = text
    if under:
        assert under in text, f"README has no section {under!r}"
        body = text.split(under, 1)[1].split("\n## ", 1)[0]
    for line in body.splitlines():
        if not line.startswith("|"):
            continue
        parts = [cell.strip().strip("*") for cell in line.strip("|").split("|")]
        if len(parts) == cells and parts[0] == label:
            return line
    raise AssertionError(f"no {cells}-column row labelled {label!r} under {under or 'the README'}")

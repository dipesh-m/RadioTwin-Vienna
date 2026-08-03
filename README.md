# RadioTwin Vienna

Predicts LTE and 5G NR signal strength at held-out street positions from real drive-test
measurements and Vienna's 1 m terrain and building model. For 5G it predicts each SSB beam
separately and selects the strongest beam at each position.

Data is the public [Vienna 4G/5G Drive-Test Dataset](https://doi.org/10.5281/zenodo.18322065)
from TU Wien. 167k aggregated measurements, 1,569 cells, both technologies.

On held-out map tiles the served model reaches **6.68 dB mean absolute error**, against
**8.90 dB** for a calibrated log-distance model fitted on the same data, a 2.22 dB improvement
(95% CI 1.84 to 2.61 dB). Its 90% prediction intervals cover **90.4%** of held-out targets.

![Predicted coverage for one 5G cell](docs/assets/radio_map_example.png)

```bash
pip install -e .
radiotwin download    # ~750 MB from Zenodo, checksum verified
radiotwin prepare     # about 10 seconds
radiotwin train
radiotwin evaluate
radiotwin coverage    # predict the whole city, about five minutes
radiotwin explore     # 3D coverage explorer in your browser
```

---

## The problem

Operators learn where coverage is bad by driving a van around with a scanner. That is slow and
expensive, and the van cannot be everywhere. The useful question is whether coverage at a
position can be predicted from things that are already known: where the antenna is, which way
it points, what frequency it uses, and what buildings and terrain sit between it and you.

A random row split places measurements a few metres apart on both sides of the split and
overstates performance. This project uses spatially separated evaluation instead.

## The data

| | LTE | 5G NR |
| --- | --- | --- |
| Scanner rows | 529,724 | 1,602,718 |
| Rows usable after metadata join and validation | 219,921 (41.5%) | 119,655 |
| Aggregated targets used | 124,868 | 42,329 |
| Cells | 1,546 | 24 |
| Bands | B1, B3, B7, B8, B20 | n1, n78 |

Only 7.5% of NR scanner rows carry a cell
identifier at all, because the dataset documentation states that inferred NR cell descriptors
are published **only for operator A**. Of the rows that do carry an identifier, **100% join**.
Across rows with a published identifier, the 5G join is complete.

![Measured RSRP distribution](docs/assets/rsrp_distribution.png)

5G NR also reports the **SSB beam index**, and it carries real signal. Strip out the distance
effect and mean RSRP still varies by 4.0 dB across beams, with the strongest beam depending on
where you stand relative to the sector. NR targets are therefore aggregated per cell *and per
beam* rather than collapsed.

## Method

Measurements are projected to EPSG:31287 and collapsed onto a 20 m receiver grid, taking the
median RSRP per cell (and per beam for NR). Each transmitter-receiver link is then described by:

- **Geometry**: log distance, offset from the sector azimuth, depression angle, antenna height.
- **Radio context**: carrier frequency, technology, operator, and the 3GPP band resolved from
  the channel number using the published EARFCN and NR-ARFCN ranges.
- **Environment**: a 64-point terrain and building profile sampled along the direct line,
  summarised as obstruction depth, blocked fraction, buildings crossed, terrain slope, and the
  worst first-Fresnel-zone clearance ratio.
- **Calibration**: a per-cell power offset estimated from training rows only. The dataset
  publishes antenna positions but not transmit power, and survey-driven planning tools solve
  that the same way.

![Terrain and building profile along one link](docs/assets/link_profile_example.png)

Receiver coordinates, cell identity and site identity are deliberately **not** features. With
them the model can memorise where the van drove instead of learning propagation.

Five models are compared on every run, and the one that gets served is decided on validation
data alone:

- a group median, as the "knows nothing about geometry" floor,
- **3GPP TR 38.901 urban-macro NLOS** with a single fitted power offset, as the textbook model,
- a calibrated log-distance fit with a sector term, per technology and band,
- **XGBoost** on the tabular features,
- **LinkProfileNet**, a small PyTorch model that predicts a residual over the log-distance
  baseline from the features plus a 1D convolutional branch over the raw path profile.

## Evaluation design

Splits are whole **250 m receiver tiles**, and any row within **50 m** of an earlier split is
dropped. Urban shadow fading decorrelates over roughly 20-50 m, so without that buffer a test
point one metre across a tile boundary is the same observation the model trained on.

The buffer is applied cumulatively, in split order, so test is separated from calibration and
validation as well as from train. Buffering only against train is not enough: model selection
runs on validation and the prediction intervals are fitted on calibration, so a test point a few
metres from either of those is not held out in any useful sense. It costs 28,225 rows. Afterwards
the closest approach between *any* two splits is 50.0 m, and the median test location sits 96 m
from the nearest training measurement.

There are four splits, not three. Validation drives early stopping and model selection, which
makes its residuals too small to calibrate honest prediction intervals, so **calibration** gets
its own tiles that nothing else touches.

![Spatial splits](docs/assets/spatial_split.png)

Test tiles are scored once, after the serving model has been chosen. Model differences are
bootstrapped as *paired* per-tile differences rather than by comparing two overlapping intervals
by eye.

## Results

![Model comparison](docs/assets/model_comparison.png)

| Model | Validation MAE | Test MAE | Test RMSE | R² | vs log-distance |
| --- | --- | --- | --- | --- | --- |
| Group median | 11.39 | 10.92 | 13.58 | 0.278 | −22.7% |
| 3GPP UMa NLOS | 10.63 | 10.30 | 13.14 | 0.324 | −15.7% |
| Log-distance + sector | 8.95 | 8.90 | 11.10 | 0.518 | reference |
| **XGBoost (served)** | 6.81 | **6.68** | **8.77** | **0.699** | **+24.9%** |
| LinkProfileNet | 6.89 | 7.06 | 9.28 | 0.663 | +20.7% |

### How the served model is chosen

XGBoost and LinkProfileNet are 0.08 dB apart on validation, which is smaller than the uncertainty
in the estimate. Selection therefore uses two steps on validation data only:

1. take the model with the lowest validation MAE,
2. bootstrap the paired per-tile difference against every rival, and among the models it cannot
   be shown to beat, serve the simplest one.

XGBoost leads, and its margin over the network has a 95% CI of −0.12 to +0.29 dB, ahead in 77%
of resamples. Validation cannot separate the two, so the simpler model is served. Test scores
were computed afterwards and played no part in the choice. On test the gap does open up, to
0.38 dB with a 95% CI of 0.18 to 0.58, which the selection had no way of knowing.

Gradient boosting matching a small network on 167k rows of mostly tabular features is an ordinary
outcome. Forcing the opposite would have meant selecting on the test set.

### What the city model is worth

| Features | Test MAE |
| --- | --- |
| Distance and frequency only | 8.82 dB |
| plus sector geometry | 7.91 dB |
| plus terrain and buildings | **6.73 dB** |
| plus per-cell calibration | 6.73 dB |

Terrain and buildings are worth about 1.2 dB, the single largest contribution after basic
geometry. The per-cell offset gains 0.11 dB on validation and nothing on test. That difference
sits well inside the bootstrap noise, and it is kept because selection is made on validation.

![Feature importance](docs/assets/feature_importance.png)

### Picking the right 5G beam

At 996 held-out locations where more than one SSB beam is visible (4.0 on average):

| Strategy | Correct beam | Mean RSRP given up |
| --- | --- | --- |
| Log-distance | 41.4% | 3.97 dB |
| LinkProfileNet | 43.8% | 3.47 dB |
| Always beam 0 | 43.9% | 3.63 dB |
| Lowest visible beam index | 43.9% | 3.63 dB |
| **XGBoost** | **51.0%** | **2.83 dB** |

A distance-based model does no better than guessing the first beam, because it predicts the same
value for every beam at a position and cannot discriminate between them at all. Geometry and
environment together get about half of them right and cut the power given up by 0.8 dB.

![5G beam selection](docs/assets/beam_selection.png)

### Finding weak coverage

Treating anything below −110 dBm as weak coverage (27.6% of held-out targets), the served model
reaches **0.923 ROC AUC**, precision 0.79 and recall 0.69. That is the framing that matters if
the goal is finding dead spots rather than minimising decibels. The 3GPP reference model
manages 0.843.

### Transmitters the model has never seen

The primary split holds out locations: 1,094 of its 1,104 test cells also appear in training,
while 66 test targets come from 10 unseen cells. Repartitioning by cell instead uses 341 held-out cells
and 39,052
targets. The model reaches 6.76 dB against 8.64 dB for the baseline. That experiment holds out
transmitters but not locations, so it measures a new cell in a surveyed area.

### Uncertainty

![Interval calibration](docs/assets/uncertainty_calibration.png)

The 90% interval covers 90.4% of held-out targets (90.6% LTE, 89.8% NR), mean width 29.1 dB.
The width reflects the observed uncertainty from predicting dense-city shadow fading with
geometry and raster features alone.

### Where the error sits

| | |
| --- | --- |
| ![Measured against predicted](docs/assets/measured_vs_predicted.png) | ![Residual distribution](docs/assets/residual_distribution.png) |

Error against distance is a shallow U, not the rising line you might expect. It sits near 7.8 dB
inside 350 m, falls to 4.7 dB between 1 and 2.5 km, and jumps back to 7.9 dB beyond that on the
198 targets still left out there. Close in, a few metres of position change the geometry a lot
and the antenna's own downtilt pattern dominates. Far out, the data runs thin.

The clearer signal is band coverage: 6.3 dB on B3 with 5,953 targets against 8.9 dB on B8 with
878 and 11.2 dB on n1 with 48. Obstruction behaves as it should, 5.8 dB on the clearest quartile
of paths rising to 8.1 dB on the most blocked.

![Error against distance](docs/assets/error_by_distance.png)

Per-band, per-distance, per-operator, per-beam and per-obstruction tables are in
[`reports/results.md`](reports/results.md).

## Explorer

`radiotwin explore` opens a browser app that draws the model's own view of the city, over
buildings extruded from the same 1 m raster the model reads along every link.

![Best-server map in the explorer](docs/assets/explorer_best_server.png)

That is a screenshot of the app, not a rendered figure. Every one of Vienna's surveyed 93 km² is
predicted, and each point is coloured by which operator's network is strongest there: A holds
55%, C 34%, B 11%. The islands are where the smaller networks win, which is around their own
sites, and the white columns are the transmitters serving the selection.

The coverage tab opens on the **whole surveyed area at once**: 75,958 grid points at 35 m
spacing, 93 km², every one of them the strongest of the 1,563 cells that reach it.

Predicting that on demand takes five minutes, so `radiotwin coverage` computes it ahead of time.
The sweep keeps a winner per
technology, operator and band rather than one overall winner, which is what makes the filters
real: drop operator A and the map re-derives who serves each point from the cells that remain,
rather than just hiding some of them. Colour by predicted RSRP, by serving cell, by operator, by
technology, or by the width of the prediction interval. A threshold slider isolates weak
coverage, and a histogram under the map shows the whole distribution for the current selection.

**One cell** is still there for a close look: a single cell's footprint at up to 10 m spacing,
computed on the spot, with the winning SSB beam.

Three more tabs sit beside it. A link inspector draws the terrain and building cross-section
behind any single prediction and flags the link if it reaches past anywhere that cell was
measured. A model-performance tab charts the held-out comparison with its bootstrap intervals,
beam-selection accuracy, error by subgroup and permutation importance. A data tab maps all
167k measurements and their splits. No map token is needed anywhere.

![Measurement coverage](docs/assets/dataset_coverage.png)

## Install and run

Python 3.11 to 3.13 is required. Installation and dataset download need internet access. Reserve
at least 12 GB of free disk space for the environment, the 754 MB archive, roughly 7.5 GB of raw
data after extraction, and generated features and models. The whole pipeline runs on a laptop
CPU; training LinkProfileNet takes most of the runtime.

```bash
git clone REPOSITORY_URL
cd radiotwin-vienna
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -c requirements.lock -e ".[dev]"
```

That installs the CPU build of PyTorch, which is what PyPI serves. For a CUDA build, install
torch from its own index and LinkProfileNet will use the GPU with no further change:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

| Command | What it does |
| --- | --- |
| `radiotwin download` | Fetch and verify the dataset from Zenodo, about 750 MB |
| `radiotwin prepare` | Join, aggregate, build features, split by location |
| `radiotwin train` | Fit the baselines, XGBoost and three LinkProfileNet seeds |
| `radiotwin evaluate` | Score every model on held-out tiles and pick one to serve |
| `radiotwin report` | Render the figures and `reports/results.md` |
| `radiotwin coverage` | Predict the whole surveyed area once, about five minutes |
| `radiotwin serve` | Start the prediction API on port 8000 |
| `radiotwin explore` | Open the 3D coverage explorer |

Settings live in [`configs/default.yaml`](configs/default.yaml); pass another file with
`--config`.

### Verified reproduction snapshot

The dependency lock and dataset lock define the supported environment. A clean CPU run against
that snapshot reproduced the dataset row for row and the deterministic model scores shown below:

| | fresh clone, CPU | this repository, GPU |
| --- | --- | --- |
| Aggregated targets | 167,197 | 167,197 |
| Group median | 10.9179 | 10.9179 |
| 3GPP UMa NLOS | 10.2964 | 10.2964 |
| Log-distance + sector | 8.8984 | 8.8984 |
| XGBoost (served) | 6.6803 | 6.6803 |
| LinkProfileNet | 7.1429 | 7.0550 |

XGBoost is pinned to `device="cpu"` so the trees are identical wherever they are fitted, which
is why the served number matches to four decimals. Only LinkProfileNet moves, because CUDA and
CPU kernels accumulate differently and the network is trained rather than solved. Its predicted
standard deviation scales the conformal interval, so held-out coverage lands at 89.6% on CPU
against 90.4% here.

Training the three neural seeds took 43 minutes on this laptop's CPU and about 8 on its GPU.
Everything else runs in seconds.

## API

```bash
radiotwin serve
```

```bash
curl "http://127.0.0.1:8000/cells?rat=NR&limit=3"

curl -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d '{"cell_key":"NR:29","latitude":48.2007,"longitude":16.3077}'
```

```json
{
  "cell_key": "NR:29", "rat": "NR", "operator": "A", "band": "n78",
  "beam_index": 0, "frequency_mhz": 3540.0,
  "distance_m": 1857.6, "bearing_deg": 80.7, "sector_offset_deg": 55.7,
  "line_of_sight": false, "blocked_fraction": 0.129, "max_obstruction_m": 33.3,
  "rsrp_dbm": -113.8, "interval_lower_dbm": -125.0, "interval_upper_dbm": -102.5,
  "model": "xgboost"
}
```

For 5G the strongest beam at that position is returned, along with the geometry and obstruction
the prediction was based on.

`GET /health`, `GET /model`, `GET /cells` and `POST /radio-map` are also available; the
interactive schema is at `/docs`. Grid requests are bounded, and coordinates outside Vienna are
rejected rather than extrapolated.

The API is a local research interface with no authentication or rate limiting. Keep the default
loopback host unless a separate gateway supplies production security controls.

## Tests

```bash
pytest            # unit tests plus a full pipeline run on a synthetic release
ruff check .
mypy
```

The suite builds a small synthetic release with the same structure as the real one and runs
preparation, training, evaluation, reporting and the API over it, so CI never needs the 6 GB
download. Release selection, checksum verification and archive-extraction safety are tested
against their own fixtures. The leakage guards are tested for real: tile exclusivity, the buffer
distance between every pair of splits, that changing the seed repartitions rather than reshuffles
ties, that preprocessing statistics come only from training rows, and that no aggregated row
disappears without a reason recorded in `metadata.json`.

## Layout

```
src/radiotwin/
├── cli.py       the eight commands
├── train.py     fits the baselines, the tree model and the network
├── evaluate.py  scores everything and chooses what to serve
├── data/        download, discovery, preparation, spatial splits
├── features/    3GPP band tables, link geometry, raster path profiles
├── models/      baselines, gradient boosting, feature encoding, LinkProfileNet
├── evaluation/  metrics, conformal calibration, figures and tables
├── serving/     predictor, one-cell maps, the city-wide sweep, city-model patches
├── api/         FastAPI service
└── demo/        Streamlit explorer
```

## Limitations

- The primary split is spatial, not cell-disjoint. Most test targets are unseen locations on
  known cells; a small minority come from cells absent from training. The cell-disjoint result
  above is the conservative transmitter-holdout figure.
- Cell positions, heights and azimuths are inferred estimates published with the dataset, not
  operator ground truth, and that error is inherited.
- 5G results cover one operator's 24 cells, almost entirely at 3.5 GHz.
- Path profiles are read from a raster along the direct line. This is not ray tracing: no
  reflection, no diffraction around corners, no street waveguiding.
- No temporal holdout. Passes from different days over the same 20 m cell are merged.
- Street-level scanner measurements only, so nothing here says anything about indoor coverage.

## Licence and citation

Code is MIT. The dataset and city model are CC BY 4.0 and are not redistributed here. Figures
and numerical results derived from them are adaptations and retain the upstream attribution. See
[`DATASET.md`](DATASET.md) for attribution and [`MODEL_CARD.md`](MODEL_CARD.md) for intended use.
Citation metadata is in [`CITATION.cff`](CITATION.cff).

"""Interactive coverage explorer.

Buildings and coverage are drawn from the released city model and the trained model. The canvas
under them is an unlabelled CARTO style, which needs no map token. The app is pinned to the
light theme in `.streamlit/config.toml`.

Run with: radiotwin explore
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from scipy.spatial import cKDTree

from radiotwin.config import ProjectConfig, load_config
from radiotwin.features.geometry import (
    LATITUDE_RANGE,
    LONGITUDE_RANGE,
    project_coordinates,
    unproject_coordinates,
)
from radiotwin.models.tabular import FEATURE_LABELS
from radiotwin.serving.city import building_blocks, city_patch
from radiotwin.serving.predictor import MODEL_NAMES, Predictor
from radiotwin.serving.radio_map import (
    CellCatalog,
    build_links,
    radio_map,
    raster_paths,
)

# "auto" rather than "expanded": at phone width an expanded sidebar covers the whole app.
st.set_page_config(page_title="RadioTwin Vienna", layout="wide", initial_sidebar_state="auto")

# Streamlit reserves six rems above the title and spaces the metric row for a dashboard of
# cards. This is one dense page, so tighten the vertical rhythm and rule off the header.
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.4rem; padding-bottom: 2rem; max-width: 1600px;}
      [data-testid="stMetricValue"] {font-size: 1.9rem; font-weight: 600; letter-spacing: -.02em;}
      [data-testid="stMetricLabel"] {opacity: .68; text-transform: uppercase;
        letter-spacing: .06em; font-size: .68rem;}
      [data-testid="stMetric"] {padding: 0;}
      [data-testid="stTabs"] [role="tablist"] {gap: 1.6rem; border-bottom: 1px solid
        color-mix(in srgb, currentColor 12%, transparent); margin-bottom: .4rem;}
      [data-testid="stSidebar"] h2 {font-size: .78rem; text-transform: uppercase;
        letter-spacing: .08em; opacity: .6; margin: 1.4rem 0 .2rem;}
      [data-testid="stDeckGlJsonChart"] {border-radius: 10px; overflow: hidden;}

      /* Below tablet width Streamlit stacks the five metric tiles, and the header alone fills
         the screen before any map appears. Lay them out in a grid instead. */
      @media (max-width: 640px) {
        .block-container {padding-top: 1.2rem;}
        [data-testid="stMain"] h1 {font-size: 1.6rem; margin-bottom: .2rem;}
        [data-testid="stMain"] [data-testid="stHorizontalBlock"]:first-of-type {
          display: grid; grid-template-columns: 1fr 1fr; gap: .1rem .8rem;}
        [data-testid="stMain"] [data-testid="stHorizontalBlock"]:first-of-type
          [data-testid="stColumn"] {width: auto !important; min-width: 0 !important; flex: none;}
        [data-testid="stMetricValue"] {font-size: 1.25rem;}
        [data-testid="stTabs"] [role="tablist"] {gap: .9rem; overflow-x: auto;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_LABELS = {
    "group_median": "Group median",
    "uma_reference": "3GPP UMa",
    "log_distance": "Log-distance",
    "xgboost": "XGBoost",
    "link_profile_net": "LinkProfileNet",
}

SUBGROUP_LABELS = {
    "rat": "Radio technology",
    "operator": "Operator",
    "band": "Band",
    "distance_quartile": "Link distance",
    "obstruction_quartile": "Blocked fraction",
    "beam_label": "SSB beam",
}

BUILDING_LOW = np.array([96, 106, 122])
BUILDING_HIGH = np.array([176, 188, 206])

# White, not orange: the signal ramp owns the warm end, so a warm marker sitting on a strong
# patch disappears into it. A dark outline keeps it crisp over any colour underneath.
TRANSMITTER = [255, 255, 255]
TRANSMITTER_EDGE = [26, 30, 38, 235]

# Blue for weak through green to red for strong, which is how coverage plots have been drawn in
# radio planning for decades. A reader from the field can interpret it without the legend.
SIGNAL_RAMP = np.array(
    [
        [37, 62, 141],
        [32, 122, 190],
        [40, 172, 176],
        [122, 191, 92],
        [231, 202, 62],
        [237, 140, 48],
        [201, 46, 46],
    ],
    dtype=float,
)
WEAK, STRONG = SIGNAL_RAMP[0], SIGNAL_RAMP[-1]

# Beam index is ordered, so beams get a ramp. Serving cells are not, so they get a qualitative
# set with twelve entries, which is as many as stay distinguishable side by side.
BEAM_COLOURS = [
    [205, 226, 251],
    [134, 182, 239],
    [57, 135, 229],
    [28, 92, 171],
    [16, 66, 129],
    [235, 104, 52],
    [180, 60, 30],
    [120, 40, 20],
]
# Orange is reserved for transmitters throughout, so the categorical set must not use it:
# colouring by operator put B in the mast colour and the towers vanished into B's territory.
CELL_COLOURS = [
    [42, 120, 214],
    [205, 62, 92],
    [27, 175, 122],
    [155, 93, 199],
    [214, 168, 40],
    [0, 150, 168],
    [222, 92, 148],
    [124, 138, 46],
    [120, 40, 20],
    [86, 106, 168],
    [176, 122, 70],
    [16, 66, 129],
]
# Train is the backdrop and the held-out splits are the subject, so train stays quiet.
SPLIT_COLOURS = {
    "train": [120, 132, 148],
    "validation": [42, 120, 214],
    "calibration": [27, 175, 122],
    "test": [235, 104, 52],
}

ACCENT = "#2a78d6"
MUTED_BAR = "#b9c6d4"


def _legend(entries: list[tuple[str, list[int]]]) -> str:
    """Inline colour key. Without one, a categorical map is unreadable."""
    swatches = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:.35rem;'
        f'margin-right:.9rem;white-space:nowrap">'
        f'<span style="width:.72rem;height:.72rem;border-radius:2px;'
        f'background:rgb({c[0]},{c[1]},{c[2]})"></span>{label}</span>'
        for label, c in entries
    )
    return f'<div style="font-size:.8rem;opacity:.85;line-height:1.9">{swatches}</div>'


def _colour_bar(low_label: str, high_label: str, reverse: bool = False) -> str:
    """Gradient key for the continuous scales, which a list of swatches cannot express."""
    stops = SIGNAL_RAMP[::-1] if reverse else SIGNAL_RAMP
    gradient = ",".join(f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in stops)
    return (
        '<div style="display:flex;align-items:center;gap:.5rem;font-size:.8rem;opacity:.85">'
        f"<span>{low_label}</span>"
        f'<span style="flex:0 0 190px;height:.62rem;border-radius:3px;'
        f'background:linear-gradient(90deg,{gradient})"></span>'
        f"<span>{high_label}</span></div>"
    )


# The app pins itself to the light theme in .streamlit/config.toml, so the map canvas, the split
# palette and the chart text are all fixed rather than branching on the viewer's preference.
BASE_MAP = "light_no_labels"
INK = "#26292e"


@st.cache_resource(show_spinner=False)
def _config() -> ProjectConfig:
    return load_config()


@st.cache_resource(show_spinner="Loading model")
def _predictor() -> Predictor:
    config = _config()
    return Predictor.load(config.paths.models, config.paths.processed, config.paths.reports)


@st.cache_resource(show_spinner="Reading cells")
def _catalog() -> CellCatalog:
    return CellCatalog.from_processed(_config().paths.processed)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(show_spinner=False)
def _metrics() -> dict:
    return _read(_config().paths.reports / "metrics.json")


@st.cache_data(show_spinner=False)
def _dataset_metadata() -> dict:
    return _read(_config().paths.processed / "metadata.json")


@st.cache_data(show_spinner=False)
def _measurements() -> pd.DataFrame:
    columns = [
        "rat",
        "operator",
        "band",
        "beam_index",
        "cell_key",
        "latitude",
        "longitude",
        "rsrp_dbm",
        "distance_m",
        "split",
        "receiver_tile",
    ]
    return pd.read_parquet(_config().paths.processed / "features.parquet", columns=columns)


@st.cache_data(show_spinner="Reading city model")
def _city(longitude: float, latitude: float, radius: float, spacing: float) -> pd.DataFrame:
    return city_patch(raster_paths(_config()), longitude, latitude, radius, spacing)


@st.cache_data(show_spinner="Loading the city-wide prediction")
def _coverage() -> pd.DataFrame:
    """The precomputed sweep, one row per grid point per (technology, operator, band).

    `point` collapses the coordinate pair to an integer so the filters can re-derive a best
    server with a group-by on a single int column rather than on two float columns.
    """
    frame = pd.read_parquet(_config().paths.reports / "city_coverage.parquet")
    keys = pd.MultiIndex.from_arrays([frame["longitude"], frame["latitude"]])
    frame["point"] = pd.factorize(keys)[0].astype(np.int32)
    return frame


@st.cache_data(show_spinner=False)
def _coverage_meta() -> dict:
    return _read(_config().paths.reports / "city_coverage.json")


# Masts are 6 to 58 m while the raised coverage surface reaches 157 m, so an unscaled tower is
# buried by the very thing it explains. Sevenfold clears it; the tooltip gives the true height.
MAST_EXAGGERATION = 7.0


@st.cache_data(show_spinner=False)
def _serving_masts(cell_keys: tuple[str, ...]) -> pd.DataFrame:
    """One marker per physical tower among the cells currently serving somewhere.

    Several sectors usually share a mast, so the cells are collapsed onto their transmitter
    position; otherwise three markers stack on the same pixel and read as one brighter dot.
    """
    cells = _catalog().cells
    serving = cells.loc[cells["cell_key"].isin(cell_keys)]
    if serving.empty:
        return serving
    towers = (
        serving.groupby(["tx_longitude", "tx_latitude"])
        .agg(sectors=("cell_key", "size"), height_m=("tx_height_m", "max"))
        .reset_index()
        .rename(columns={"tx_longitude": "longitude", "tx_latitude": "latitude"})
    )
    return towers.assign(
        drawn_height=(towers["height_m"] * MAST_EXAGGERATION).round().astype(int),
        tip=(
            "Transmitter, "
            + towers["height_m"].round().astype(int).astype(str)
            + " m above ground\n"
            + towers["sectors"].astype(str)
            + " serving sector"
            + np.where(towers["sectors"] > 1, "s", "")
            + " here"
        ),
    )


@st.cache_data(show_spinner="Reading buildings across the city")
def _city_buildings(spacing: float) -> pd.DataFrame:
    """Buildings over the whole surveyed area, sampled at the coverage grid's own spacing."""
    meta = _coverage_meta().get("bounds", {})
    lon = (meta["west"] + meta["east"]) / 2
    lat = (meta["south"] + meta["north"]) / 2
    west, _ = project_coordinates(np.array([meta["west"]]), np.array([lat]))
    east, _ = project_coordinates(np.array([meta["east"]]), np.array([lat]))
    _, south = project_coordinates(np.array([lon]), np.array([meta["south"]]))
    _, north = project_coordinates(np.array([lon]), np.array([meta["north"]]))
    radius = max(east[0] - west[0], north[0] - south[0]) / 2 + spacing
    return building_blocks(city_patch(raster_paths(_config()), lon, lat, radius, spacing))


@st.cache_data(show_spinner=False)
def _best_server_under(
    rats: tuple[str, ...], operators: tuple[str, ...], bands: tuple[str, ...]
) -> pd.DataFrame:
    """Re-derive the strongest cell at every point from the groups still selected.

    This is why the sweep stores a winner per group rather than one overall winner: dropping an
    operator has to change who serves each point, not just hide some of them.
    """
    frame = _coverage()
    keep = frame["rat"].isin(rats) & frame["operator"].isin(operators) & frame["band"].isin(bands)
    subset = frame.loc[keep]
    if subset.empty:
        return subset
    return subset.loc[subset.groupby("point", sort=False)["rsrp_dbm"].idxmax()].reset_index(
        drop=True
    )


@st.cache_data(show_spinner="Predicting coverage")
def _map(cell_key: str, radius: float, spacing: float) -> pd.DataFrame:
    config = _config()
    return radio_map(
        _predictor(),
        _catalog(),
        raster_paths(config),
        cell_key,
        radius,
        spacing,
        config.data.profile_points,
        config.data.min_distance_m,
        config.data.max_distance_m,
    )


def _ramp(values: np.ndarray, low: float, high: float, alpha: int = 225) -> list[list[int]]:
    scale = np.clip((values - low) / max(high - low, 1e-6), 0.0, 1.0)
    stops = np.linspace(0.0, 1.0, len(SIGNAL_RAMP))
    blend = np.column_stack([np.interp(scale, stops, SIGNAL_RAMP[:, c]) for c in range(3)])
    return np.column_stack([blend, np.full(len(values), alpha)]).astype(int).tolist()


DECK_HEIGHT_PX = 720
EQUATOR_M_PER_TILE = 156543.03392


def _disc_view(
    longitude: float, latitude: float, radius_m: float, pitch: int, bearing: float
) -> pdk.ViewState:
    """Frame the camera so the mapped disc fills the canvas.

    pdk.data_utils.compute_view rounds to whole zoom levels, which can leave the prediction
    occupying a quarter of the frame. The mapped radius is known exactly, so derive the zoom
    from it: at zoom z one pixel spans 156543 * cos(latitude) / 2**z metres.
    """
    metres_across = 2 * radius_m * 1.15
    zoom = np.log2(
        EQUATOR_M_PER_TILE * np.cos(np.radians(latitude)) * DECK_HEIGHT_PX / metres_across
    )
    # Tilting magnifies the near half of the disc, so pull back a little as the pitch rises.
    return pdk.ViewState(
        longitude=longitude,
        latitude=latitude,
        zoom=float(np.clip(zoom - 0.45 * pitch / 90.0, 9.0, 19.0)),
        pitch=pitch,
        bearing=bearing,
    )


def _fitted_view(points: pd.DataFrame, pitch: int, bearing: float) -> pdk.ViewState:
    """Frame the camera on a scatter of points whose extent is not known in metres."""
    view = pdk.data_utils.compute_view(points[["longitude", "latitude"]], view_proportion=0.95)
    view.zoom = float(view.zoom) + 0.35
    view.pitch = pitch
    view.bearing = bearing
    return view


def _sector_wedge(
    longitude: float, latitude: float, azimuth: float, radius: float, width: float = 65.0
) -> list[list[float]]:
    """Ground footprint of the sector's main lobe, for orientation."""
    centre_x, centre_y = project_coordinates(np.array([longitude]), np.array([latitude]))
    angles = np.radians(np.linspace(azimuth - width / 2, azimuth + width / 2, 24))
    x = centre_x[0] + radius * np.sin(angles)
    y = centre_y[0] + radius * np.cos(angles)
    lon, lat = unproject_coordinates(
        np.concatenate([[centre_x[0]], x]), np.concatenate([[centre_y[0]], y])
    )
    return [[float(a), float(b)] for a, b in zip(lon, lat, strict=True)]


def _require_artifacts() -> bool:
    config = _config()
    processed = ["features.parquet", "profiles.npy", "metadata.json"]
    if any(not (config.paths.processed / name).exists() for name in processed):
        st.error("No processed dataset. Run `radiotwin download` then `radiotwin prepare`.")
        return False
    models = ["preprocessor.pkl", "baselines.pkl", "xgboost.json", "link_profile_net.pt"]
    if any(not (config.paths.models / name).exists() for name in models):
        st.error("No trained model. Run `radiotwin train` and `radiotwin evaluate`.")
        return False
    reports = ["metrics.json", "model_registry.json", "city_coverage.parquet", "city_coverage.json"]
    if any(not (config.paths.reports / name).exists() for name in reports):
        st.error("No city-wide prediction. Run `radiotwin coverage`, which takes a few minutes.")
        return False
    try:
        raster_paths(config)
    except FileNotFoundError:
        st.error("No city rasters. Run `radiotwin download` before opening the explorer.")
        return False
    return True


def headline() -> None:
    # Values stay short. Streamlit truncates a metric that outgrows its column, and five of them
    # share the width with the sidebar.
    metadata = _dataset_metadata()
    metrics = _metrics()
    counts = metadata.get("rat_counts", {})
    columns = st.columns(5)
    columns[0].metric("Targets", f"{metadata.get('samples', 0) // 1000}k")
    columns[1].metric(
        "LTE / NR", f"{counts.get('LTE', 0) // 1000}k / {counts.get('NR', 0) // 1000}k"
    )
    columns[2].metric("Cells", f"{metadata.get('cells', 0):,}")
    if metrics:
        selected = metrics["selected_model"]
        baseline = metrics["models"]["log_distance"]["test"]["mae"]
        served = metrics["models"][selected]["test"]["mae"]
        columns[3].metric(
            "Held-out MAE",
            f"{served:.2f} dB",
            f"{served - baseline:.2f} dB",
            delta_color="inverse",
            help="Mean absolute error on held-out tiles, and the gap to the log-distance baseline.",
        )
        columns[4].metric(
            "90% interval",
            f"{metrics['conformal']['coverage'] * 100:.1f}%",
            help="Share of held-out targets the calibrated 90% prediction interval covers.",
        )


ALL = "All"


CITY_COLOUR_BY = [
    "Predicted RSRP",
    "Serving cell",
    "Operator",
    "Technology",
    "Prediction uncertainty",
]


def coverage_controls(listing: pd.DataFrame) -> dict:
    """Sidebar for the coverage tab. City mode filters a precomputed sweep, so it is instant."""
    coverage = _coverage()
    with st.sidebar:
        st.caption("Controls for the coverage tab.")
        mode = st.radio(
            "Show",
            ["Whole city", "One cell"],
            index=0,
            help="Whole city filters a sweep computed ahead of time, so every control is instant.",
        )
        if mode == "Whole city":
            st.header("Network")
            rats = st.multiselect(
                "Technology", sorted(coverage["rat"].unique()), sorted(coverage["rat"].unique())
            )
            pool = coverage.loc[coverage["rat"].isin(rats)] if rats else coverage
            operators = st.multiselect(
                "Operator", sorted(pool["operator"].unique()), sorted(pool["operator"].unique())
            )
            pool = pool.loc[pool["operator"].isin(operators)] if operators else pool
            bands = st.multiselect(
                "Band", sorted(pool["band"].unique()), sorted(pool["band"].unique())
            )

            st.header("View")
            colour_by = st.selectbox("Colour by", CITY_COLOUR_BY)
            raised = st.toggle("Raise signal into a surface", value=True)
            masts = st.toggle(
                "Transmitters",
                value=True,
                help="One marker per tower among the cells serving the current selection.",
            )
            buildings = st.toggle("Buildings", value=False, help="Adds 1 m city-model geometry.")
            weak_only = st.toggle(
                "Weak coverage only",
                value=False,
                help="Keep only points the model puts below the threshold.",
            )
            threshold = st.slider("Weak below (dBm)", -125, -85, -110, step=5)
            pitch = st.slider("Tilt", 0, 75, 35)
            return {
                "mode": mode,
                "rats": tuple(rats),
                "operators": tuple(operators),
                "bands": tuple(bands),
                "colour_by": colour_by,
                "raised": raised,
                "masts": masts,
                "buildings": buildings,
                "weak_only": weak_only,
                "threshold": float(threshold),
                "pitch": pitch,
            }

        st.header("Cell")
        rat = st.selectbox("Technology", [ALL, *sorted(listing["rat"].unique())])
        subset = listing if rat == ALL else listing.loc[listing["rat"].eq(rat)]
        operator = st.selectbox("Operator", [ALL, *sorted(subset["operator"].unique())])
        if operator != ALL:
            subset = subset.loc[subset["operator"].eq(operator)]
        band = st.selectbox("Band", [ALL, *sorted(subset["band"].unique())])
        if band != ALL:
            subset = subset.loc[subset["band"].eq(band)]
        subset = subset.sort_values("samples", ascending=False)
        if subset.empty:
            return {}
        labels = {
            row["cell_key"]: (
                f"{row['cell_key']} · {row['operator']} {row['band']} · "
                f"{int(row['samples'])} measurements"
            )
            for _, row in subset.iterrows()
        }
        cell_key = st.selectbox("Cell", list(labels), format_func=lambda key: labels[key])

        st.header("View")
        colour_by = st.selectbox(
            "Colour by", ["Predicted RSRP", "Winning 5G beam", "Prediction uncertainty"]
        )
        raised = st.toggle("Raise signal into a surface", value=True)
        buildings = st.toggle("Buildings", value=True)
        measured = st.toggle("Measured points", value=False)
        radius = st.slider("Radius (m)", 200, 2000, 800, step=100)
        spacing = st.select_slider("Resolution (m)", [10, 15, 20, 25, 30, 40, 50], value=15)
        pitch = st.slider("Tilt", 0, 75, 50)
    return {
        "mode": mode,
        "cell_key": cell_key,
        "colour_by": colour_by,
        "raised": raised,
        "buildings": buildings,
        "measured": measured,
        "radius": float(radius),
        "spacing": float(spacing),
        "pitch": pitch,
    }


def _city_view_state(bounds: dict, pitch: int) -> pdk.ViewState:
    """Frame the whole surveyed area, and refuse to zoom out past it.

    Without a floor on the zoom the map opens onto the rest of the planet, which this project
    has nothing to say about.
    """
    lat = (bounds["south"] + bounds["north"]) / 2
    # Fit the north-south span to the canvas height, which is the one dimension known here; the
    # width is whatever the browser gives and always has more room than this.
    span_m = (bounds["north"] - bounds["south"]) * 110_574 * 1.08
    flat = np.log2(EQUATOR_M_PER_TILE * np.cos(np.radians(lat)) * DECK_HEIGHT_PX / span_m)
    # Tilting magnifies the near half of the ground plane far more than the disc view suggests.
    # Measured against captures at 0 and 45 degrees, a little over two zoom levels per 90.
    zoom = flat - 2.1 * pitch / 90.0
    return pdk.ViewState(
        longitude=(bounds["west"] + bounds["east"]) / 2,
        latitude=lat,
        zoom=float(zoom),
        min_zoom=float(zoom) - 0.5,
        max_zoom=17.5,
        pitch=pitch,
        bearing=0.0,
    )


def city_view(options: dict) -> None:
    meta = _coverage_meta()
    grid = _best_server_under(options["rats"], options["operators"], options["bands"])
    if grid.empty:
        st.warning("Nothing is selected. Pick at least one technology, operator and band.")
        return

    spacing = float(meta.get("spacing_m", 40.0))
    shown = grid.loc[grid["rsrp_dbm"] < options["threshold"]] if options["weak_only"] else grid
    if shown.empty:
        st.warning(f"No point in the selection is predicted below {options['threshold']:.0f} dBm.")
        return
    shown = shown.copy()

    key: list[tuple[str, list[int]]] = []
    bar = ""
    if options["colour_by"] == "Serving cell":
        share = shown["cell_key"].value_counts(normalize=True) * 100
        ranked = share.index.tolist()
        order = {name: position for position, name in enumerate(ranked)}
        shown["colour"] = [
            CELL_COLOURS[order[name] % len(CELL_COLOURS)] + [225] for name in shown["cell_key"]
        ]
        key = [
            (f"{name} {share[name]:.1f}%", CELL_COLOURS[i % len(CELL_COLOURS)])
            for i, name in enumerate(ranked[:12])
        ]
        caption = f"Colour is the cell a device camps on. {len(ranked):,} cells serve somewhere."
        if len(ranked) > len(CELL_COLOURS):
            caption += " The legend names the twelve largest; past that the colours repeat."
    elif options["colour_by"] in ("Operator", "Technology"):
        column = "operator" if options["colour_by"] == "Operator" else "rat"
        names = sorted(shown[column].unique())
        order = {name: position for position, name in enumerate(names)}
        shown["colour"] = [
            CELL_COLOURS[order[name] % len(CELL_COLOURS)] + [225] for name in shown[column]
        ]
        counts = shown[column].value_counts(normalize=True) * 100
        key = [
            (f"{name} {counts[name]:.0f}%", CELL_COLOURS[i % len(CELL_COLOURS)])
            for i, name in enumerate(names)
        ]
        caption = f"Colour is the {options['colour_by'].lower()} whose cell is strongest."
    elif options["colour_by"] == "Prediction uncertainty":
        width = shown["width_db"].to_numpy()
        low, high = float(np.quantile(width, 0.02)), float(np.quantile(width, 0.98))
        shown["colour"] = _ramp(-width, -high, -low)
        bar = _colour_bar(f"{high:.0f} dB interval", f"{low:.0f} dB", reverse=True)
        caption = "Colour is the width of the 90% prediction interval; paler means more certain."
    else:
        values = shown["rsrp_dbm"].to_numpy()
        low, high = float(np.quantile(values, 0.02)), float(np.quantile(values, 0.98))
        shown["colour"] = _ramp(values, low, high)
        bar = _colour_bar(f"{low:.0f} dBm", f"{high:.0f} dBm")
        caption = "Colour is the strongest predicted RSRP from the selected network."

    # pydeck serialises the whole frame to JSON inline. Handing it every column at 25 m spacing
    # is sixty megabytes and the map never paints, so send only what the layer draws: rounded
    # coordinates, the colour, an integer height, and one preformatted tooltip string.
    floor = float(np.quantile(shown["rsrp_dbm"], 0.02))
    beam = ["no SSB beam" if int(b) < 0 else f"SSB beam {int(b)}" for b in shown["beam_index"]]
    painted = pd.DataFrame(
        {
            "longitude": shown["longitude"].round(6),
            "latitude": shown["latitude"].round(6),
            "colour": shown["colour"].to_numpy(),
            "elevation": (
                np.clip(shown["rsrp_dbm"].to_numpy() - floor, 0, None) * 2.2
                if options["raised"]
                else np.zeros(len(shown))
            )
            .round()
            .astype(int),
            "tip": (
                shown["cell_key"].astype(str)
                + "  "
                + shown["rsrp_dbm"].round(1).astype(str)
                + " dBm\n"
                + shown["rat"].astype(str)
                + " "
                + shown["operator"].astype(str)
                + " "
                + shown["band"].astype(str)
                + ", "
                + beam
                + "\n"
                + shown["distance_m"].round().astype(int).astype(str)
                + " m from the mast, interval "
                + shown["width_db"].round().astype(int).astype(str)
                + " dB wide"
            ),
        }
    )

    layers: list[pdk.Layer] = []
    if options["buildings"]:
        blocks = _city_buildings(max(spacing, 40.0))
        if not blocks.empty:
            height = blocks["height_m"].to_numpy()
            shade = np.clip(height / max(height.max(), 1.0), 0.0, 1.0)[:, None]
            blocks = blocks.assign(
                colour=(
                    (BUILDING_LOW[None, :] + (BUILDING_HIGH - BUILDING_LOW)[None, :] * shade)
                    .astype(int)
                    .tolist()
                )
            )
            layers.append(
                pdk.Layer(
                    "ColumnLayer",
                    data=blocks,
                    get_position=["longitude", "latitude"],
                    get_elevation="height_m",
                    radius=max(spacing, 40.0) * 0.42,
                    disk_resolution=4,
                    get_fill_color="colour",
                    extruded=True,
                    material=True,
                )
            )
    layers.append(
        pdk.Layer(
            "ColumnLayer",
            data=painted,
            get_position=["longitude", "latitude"],
            get_elevation="elevation",
            radius=spacing * 0.5,
            disk_resolution=4,
            get_fill_color="colour",
            extruded=options["raised"],
            material=False,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 120],
        )
    )

    # A coverage map with no transmitters on it gives the reader nothing to read it against.
    # Sectors on one mast share a position, so 679 serving cells collapse to about 140 towers.
    masts = _serving_masts(tuple(sorted(set(shown["cell_key"]))))
    if options["masts"] and not masts.empty:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=masts,
                get_position=["longitude", "latitude"],
                get_elevation="drawn_height",
                radius=spacing * 1.5,
                disk_resolution=10,
                get_fill_color=[*TRANSMITTER, 255],
                get_line_color=TRANSMITTER_EDGE,
                line_width_min_pixels=1,
                stroked=True,
                extruded=True,
                pickable=True,
            )
        )

    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=_city_view_state(meta["bounds"], options["pitch"]),
            map_style=BASE_MAP,
            tooltip={"text": "{tip}"},
        ),
        height=DECK_HEIGHT_PX,
    )

    left, right = st.columns([3, 1])
    with left:
        if key:
            st.markdown(_legend(key), unsafe_allow_html=True)
        if bar:
            st.markdown(bar, unsafe_allow_html=True)
        area = len(shown) * (spacing**2) / 1e6
        towers = (
            f" White columns are the {len(masts)} transmitters serving this selection, their "
            "height exaggerated so they read at city scale."
            if options["masts"] and not masts.empty
            else ""
        )
        st.caption(
            f"{caption} {len(shown):,} points at {spacing:.0f} m spacing, {area:.0f} km2 of the "
            f"surveyed area, predicted ahead of time so the filters cost nothing.{towers}"
        )
    weak = float((grid["rsrp_dbm"] < options["threshold"]).mean() * 100)
    right.metric("Points", f"{len(shown):,}")
    right.metric("Cells serving", f"{grid['cell_key'].nunique():,}")
    right.metric("Transmitters", f"{len(masts):,}")
    right.metric(f"Below {options['threshold']:.0f} dBm", f"{weak:.1f}%")

    st.altair_chart(
        alt.Chart(grid.sample(min(len(grid), 40000), random_state=0))
        .mark_bar(color=ACCENT, opacity=0.85)
        .encode(
            x=alt.X("rsrp_dbm:Q", bin=alt.Bin(maxbins=70), title="Predicted RSRP (dBm)"),
            y=alt.Y("count()", title="Grid points"),
            tooltip=[alt.Tooltip("count()", title="points")],
        )
        .properties(height=170),
        width="stretch",
    )
    st.caption(
        "Distribution of the strongest predicted signal across the selection. The left tail is "
        "where a network has work to do."
    )


def coverage_view(options: dict) -> None:
    """One cell at a resolution the city-wide sweep cannot afford, computed on demand."""
    catalog = _catalog()
    cell_key = options["cell_key"]
    cell = catalog.get(cell_key)
    grid = _map(cell_key, options["radius"], options["spacing"])

    if grid.empty:
        st.warning("No predictable area inside the released city model here.")
        return

    longitude, latitude = float(cell["tx_longitude"]), float(cell["tx_latitude"])
    spacing = options["spacing"]
    layers: list[pdk.Layer] = [
        pdk.Layer(
            "PolygonLayer",
            data=[
                {
                    "polygon": _sector_wedge(
                        longitude, latitude, float(cell["azimuth_deg"]), options["radius"]
                    )
                }
            ],
            get_polygon="polygon",
            get_fill_color=[235, 104, 52, 26],
            stroked=False,
        )
    ]

    if options["buildings"]:
        patch = _city(
            float(cell["tx_longitude"]),
            float(cell["tx_latitude"]),
            options["radius"],
            max(spacing / 2, 8.0),
        )
        blocks = building_blocks(patch)
        if not blocks.empty:
            height = blocks["height_m"].to_numpy()
            shade = np.clip(height / max(height.max(), 1.0), 0.0, 1.0)[:, None]
            blocks["colour"] = (
                (BUILDING_LOW[None, :] + (BUILDING_HIGH - BUILDING_LOW)[None, :] * shade)
                .astype(int)
                .tolist()
            )
            layers.append(
                pdk.Layer(
                    "ColumnLayer",
                    data=blocks,
                    get_position=["longitude", "latitude"],
                    get_elevation="height_m",
                    radius=max(spacing / 2, 8.0) * 0.62,
                    disk_resolution=4,
                    get_fill_color="colour",
                    extruded=True,
                    material=True,
                )
            )

    key: list[tuple[str, list[int]]] = []
    bar = ""
    if options["colour_by"] == "Winning 5G beam" and grid["beam_index"].nunique() > 1:
        grid["colour"] = [
            BEAM_COLOURS[int(beam) % len(BEAM_COLOURS)] + [225] for beam in grid["beam_index"]
        ]
        key = [
            (f"beam {int(b)}", BEAM_COLOURS[int(b) % len(BEAM_COLOURS)])
            for b in sorted(grid["beam_index"].unique())
        ]
        caption = "Colour is the strongest SSB beam at each point."
    elif options["colour_by"] == "Prediction uncertainty":
        width = (grid["interval_upper_dbm"] - grid["interval_lower_dbm"]).to_numpy()
        low, high = float(np.quantile(width, 0.02)), float(np.quantile(width, 0.98))
        grid["colour"] = _ramp(-width, -high, -low)
        bar = _colour_bar(f"{high:.0f} dB interval", f"{low:.0f} dB", reverse=True)
        caption = "Colour is the width of the 90% prediction interval; paler means more certain."
    else:
        values = grid["rsrp_dbm"].to_numpy()
        low, high = float(np.quantile(values, 0.02)), float(np.quantile(values, 0.98))
        grid["colour"] = _ramp(values, low, high)
        bar = _colour_bar(f"{low:.0f} dBm", f"{high:.0f} dBm")
        caption = "Colour is predicted RSRP."
        if options["colour_by"] == "Winning 5G beam":
            caption = f"This cell reports no SSB beams, so there is nothing to colour by. {caption}"

    strength = grid["rsrp_dbm"].to_numpy()
    floor = float(np.quantile(strength, 0.02))
    grid["elevation"] = (
        np.clip(strength - floor, 0, None) * 1.6 if options["raised"] else np.zeros(len(grid))
    )
    # deck.gl interpolates the raw value into the tooltip, so a float64 arrives as
    # "-97.34982681274414 dBm". Format them here instead.
    grid["hover_rsrp"] = grid["rsrp_dbm"].map("{:.1f}".format)
    grid["hover_range"] = grid["distance_m"].map("{:,.0f}".format)
    grid["hover_interval"] = [
        f"{low:.0f} to {high:.0f}"
        for low, high in zip(grid["interval_lower_dbm"], grid["interval_upper_dbm"], strict=True)
    ]
    grid["hover_beam"] = [
        "no SSB beam" if int(b) < 0 else f"SSB beam {int(b)}" for b in grid["beam_index"]
    ]
    grid["hover_cell"] = grid.get("cell_key", cell_key)
    layers.append(
        pdk.Layer(
            "ColumnLayer",
            data=grid,
            get_position=["longitude", "latitude"],
            get_elevation="elevation",
            radius=spacing * 0.5,
            disk_resolution=4,
            get_fill_color="colour",
            extruded=options["raised"],
            material=False,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 120],
        )
    )

    if options["measured"]:
        points = _measurements()
        points = points.loc[points["cell_key"].eq(cell_key)]
        # This cell was driven across the whole city. Unclipped, the drive tracks sprawl over
        # streets nowhere near the mapped area and read as noise rather than as ground truth.
        if not points.empty:
            px, py = project_coordinates(points["longitude"], points["latitude"])
            centre_x, centre_y = project_coordinates(np.array([longitude]), np.array([latitude]))
            inside = np.hypot(px - centre_x[0], py - centre_y[0]) <= options["radius"]
            points = points.loc[inside]
        if not points.empty:
            # Raised, the prediction surface stands metres off the ground and buries anything
            # drawn at zero. Snap each measurement onto the surface so it stays visible.
            grid_xy = np.column_stack(project_coordinates(grid["longitude"], grid["latitude"]))
            nearest = cKDTree(grid_xy).query(np.column_stack([px[inside], py[inside]]))[1]
            points = points.assign(
                surface_m=grid["elevation"].to_numpy()[nearest] + max(spacing * 0.2, 3.0)
            )
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=points,
                    get_position=["longitude", "latitude", "surface_m"],
                    get_fill_color=[255, 255, 255, 235],
                    get_line_color=[18, 22, 34, 230],
                    line_width_min_pixels=1,
                    stroked=True,
                    get_radius=max(spacing * 0.3, 4.0),
                    pickable=False,
                )
            )

    # Antenna height is exaggerated so the mast reads at a glance, but capped against the mapped
    # radius: at 200 m an unscaled 4x mast fills the whole scene.
    exaggeration = min(4.0, max(1.0, options["radius"] / 200.0))
    layers.append(
        pdk.Layer(
            "ColumnLayer",
            data=pd.DataFrame(
                [
                    {
                        "longitude": longitude,
                        "latitude": latitude,
                        "drawn_height": float(cell["tx_height_m"]) * exaggeration,
                    }
                ]
            ),
            get_position=["longitude", "latitude"],
            get_elevation="drawn_height",
            radius=min(max(spacing * 1.1, 8.0), options["radius"] * 0.03),
            disk_resolution=12,
            get_fill_color=[*TRANSMITTER, 255],
            get_line_color=TRANSMITTER_EDGE,
            line_width_min_pixels=1,
            stroked=True,
            extruded=True,
        )
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=_disc_view(
                float(grid["longitude"].mean()),
                float(grid["latitude"].mean()),
                options["radius"],
                options["pitch"],
                float(cell["azimuth_deg"]) - 180.0,
            ),
            map_style=BASE_MAP,
            tooltip={
                "text": "{hover_cell}  {hover_rsrp} dBm\n"
                "90% interval {hover_interval} dBm\n"
                "{hover_beam}, {hover_range} m from the mast"
            },
        ),
        height=DECK_HEIGHT_PX,
    )

    left, right = st.columns([3, 1])
    with left:
        if key:
            st.markdown(_legend(key), unsafe_allow_html=True)
        if bar:
            st.markdown(bar, unsafe_allow_html=True)
        st.caption(
            f"{caption} Grey blocks are real buildings from the 1 m city model, the white column "
            "is the transmitter, and the shaded wedge is the sector's pointing direction."
        )
    right.metric("Points predicted", f"{len(grid):,}")
    right.metric("Beams", f"{grid['beam_index'].nunique()}")
    right.metric("Range", f"{grid['rsrp_dbm'].min():.0f} to {grid['rsrp_dbm'].max():.0f} dBm")


def link_inspector() -> None:
    catalog = _catalog()
    predictor = _predictor()
    config = _config()
    listing = catalog.listing().sort_values("samples", ascending=False)

    left, right = st.columns([1, 2])
    with left:
        cell_key = st.selectbox("Cell", listing["cell_key"].tolist(), key="link_cell")
        cell = catalog.get(cell_key)
        latitude = st.number_input(
            "Receiver latitude",
            value=float(cell["tx_latitude"]) + 0.004,
            min_value=LATITUDE_RANGE[0],
            max_value=LATITUDE_RANGE[1],
            step=0.001,
            format="%.6f",
        )
        longitude = st.number_input(
            "Receiver longitude",
            value=float(cell["tx_longitude"]) + 0.004,
            min_value=LONGITUDE_RANGE[0],
            max_value=LONGITUDE_RANGE[1],
            step=0.001,
            format="%.6f",
        )

    beams = catalog.beams.get(cell_key, [-1])
    frame, profiles, valid = build_links(
        cell,
        np.array([longitude]),
        np.array([latitude]),
        beams,
        raster_paths(config),
        config.data.profile_points,
    )
    valid &= (
        frame["distance_m"]
        .between(config.data.min_distance_m, config.data.max_distance_m)
        .to_numpy()
    )
    if not valid.any():
        st.warning("That position is outside the city model or the model's training range.")
        return
    frame = frame.loc[valid].reset_index(drop=True)
    predictions = predictor.serve(frame, profiles[valid])
    best = int(predictions["rsrp_dbm"].idxmax())
    row = frame.iloc[best]

    # Nothing stops a receiver being dropped kilometres past anywhere this cell was ever
    # measured. The model will still answer, and the answer will be optimistic nonsense, so
    # say when the link is outside the range the fit was built on.
    reach = catalog.reach_m(cell_key)
    stretched = float(row["distance_m"]) > 1.5 * reach

    with left:
        st.metric("Predicted RSRP", f"{predictions['rsrp_dbm'].iloc[best]:.1f} dBm")
        st.caption(
            f"90% interval {predictions['interval_lower_dbm'].iloc[best]:.1f} to "
            f"{predictions['interval_upper_dbm'].iloc[best]:.1f} dBm"
        )
        if stretched:
            st.warning(
                f"This link is {row['distance_m'] / 1000:.1f} km, and {cell_key} was never "
                f"measured beyond {reach / 1000:.1f} km. The model is extrapolating and the "
                "number should not be trusted."
            )
        st.dataframe(
            pd.DataFrame(
                {
                    "quantity": [
                        "distance",
                        "bearing",
                        "sector offset",
                        "line of sight",
                        "blocked fraction",
                        "worst Fresnel clearance",
                        "beam",
                    ],
                    "value": [
                        f"{row['distance_m']:.0f} m",
                        f"{row['bearing_deg']:.0f}°",
                        f"{row['azimuth_diff_deg']:+.0f}°",
                        "yes" if row["line_of_sight"] else "no",
                        f"{row['blocked_fraction'] * 100:.0f}%",
                        f"{row['min_fresnel_ratio']:.2f}",
                        "n/a" if int(row["beam_index"]) < 0 else f"SSB {int(row['beam_index'])}",
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    profile = profiles[valid][best]
    section = pd.DataFrame(
        {
            "distance_m": np.linspace(0, float(row["distance_m"]), profile.shape[1]),
            "terrain": profile[0],
            "surface": profile[0] + profile[1],
            "direct path": profile[2],
        }
    )
    # Vienna sits about 160 m above the datum, so a chart anchored at zero squeezes the whole
    # section into the top of the frame. Fit the axis to the section instead.
    heights = section[["terrain", "surface", "direct path"]].to_numpy()
    margin = max((heights.max() - heights.min()) * 0.08, 2.0)
    floor = float(heights.min() - margin)
    scale = alt.Scale(domain=[floor, float(heights.max() + margin)], nice=False)
    axis_x = alt.X("distance_m:Q", title="Distance from transmitter (m)")
    axis_y = alt.Y("terrain:Q", title="Height (m above Wiener Null)", scale=scale)

    # Ground and buildings read as solid mass, the way the report figure draws them. Three thin
    # lines leave the reader working out which side of which the path runs.
    ground = (
        alt.Chart(section.assign(floor=floor))
        .mark_area(color="#c9c4b4", opacity=0.85)
        .encode(x=axis_x, y=alt.Y("floor:Q", scale=scale, title=""), y2="terrain:Q")
    )
    built = (
        alt.Chart(section)
        .mark_area(color="#7d8b9c", opacity=0.9)
        .encode(x=axis_x, y=axis_y, y2="surface:Q")
    )
    beam_line = (
        alt.Chart(section)
        .mark_line(color="#eb6834", strokeWidth=2.4)
        .encode(
            x=axis_x,
            y=alt.Y("direct path:Q", scale=scale, title=""),
            tooltip=[
                alt.Tooltip("distance_m:Q", title="distance (m)", format=".0f"),
                alt.Tooltip("terrain:Q", title="ground (m)", format=".0f"),
                alt.Tooltip("surface:Q", title="rooftop (m)", format=".0f"),
                alt.Tooltip("direct path:Q", title="direct path (m)", format=".0f"),
            ],
        )
    )
    with right:
        st.altair_chart((ground + built + beam_line).properties(height=430), width="stretch")
        st.markdown(
            _legend(
                [
                    ("terrain", [201, 196, 180]),
                    ("buildings", [125, 139, 156]),
                    ("direct path", [235, 104, 52]),
                ]
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Ground, building tops and the straight line from antenna to receiver. Where the "
            "grey rises through the orange line, the path is obstructed."
        )


def _bars(
    frame: pd.DataFrame, value: str, label: str, axis_title: str, fmt: str = ".2f"
) -> alt.LayerChart:
    """Horizontal bars in the order given, each labelled, highlighted where `mark` is true.

    The x scale carries headroom so the value text has somewhere to sit, the label axis is given
    room so names are not truncated to an ellipsis, and the height is per row rather than fixed
    so two groups and twelve groups both come out readable. The text layer is built separately
    from the bars: sharing the conditional colour encoding renders it invisible.
    """
    axis_y = alt.Y(
        f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=11)
    )
    scale_x = alt.Scale(domain=[0, float(frame[value].max()) * 1.16])
    bars = (
        alt.Chart(frame)
        .mark_bar(height=alt.RelativeBandSize(0.6), cornerRadiusEnd=2)
        .encode(
            y=axis_y,
            x=alt.X(f"{value}:Q", title=axis_title, scale=scale_x),
            color=alt.condition(
                alt.datum.mark, alt.value(ACCENT), alt.value(MUTED_BAR), legend=None
            ),
            tooltip=[alt.Tooltip(f"{label}:N", title=""), alt.Tooltip(f"{value}:Q", format=fmt)],
        )
    )
    text = (
        alt.Chart(frame)
        .mark_text(align="left", dx=6, fontSize=11, color=INK)
        .encode(
            y=axis_y,
            x=alt.X(f"{value}:Q", scale=scale_x, title=axis_title),
            text=alt.Text(f"{value}:Q", format=fmt),
        )
    )
    return (bars + text).properties(height=alt.Step(30))


def _model_comparison(metrics: dict) -> alt.LayerChart:
    served = metrics["selected_model"]
    frame = pd.DataFrame(
        [
            {
                "Model": MODEL_LABELS[name],
                "Test MAE (dB)": metrics["models"][name]["test"]["mae"],
                "lower": metrics["models"][name]["test"]["mae_95_ci"]["lower"],
                "upper": metrics["models"][name]["test"]["mae_95_ci"]["upper"],
                "Validation MAE (dB)": metrics["models"][name]["validation"]["mae"],
                "mark": name == served,
            }
            for name in MODEL_NAMES
        ]
    )
    base = alt.Chart(frame).encode(y=alt.Y("Model:N", sort=None, title=None))
    bars = base.mark_bar(height=alt.RelativeBandSize(0.6)).encode(
        x=alt.X("Test MAE (dB):Q", title="Test MAE (dB), lower is better"),
        color=alt.condition(alt.datum.mark, alt.value(ACCENT), alt.value(MUTED_BAR), legend=None),
        tooltip=[
            alt.Tooltip("Model:N", title=""),
            alt.Tooltip("Validation MAE (dB):Q", format=".2f"),
            alt.Tooltip("Test MAE (dB):Q", format=".2f"),
            alt.Tooltip("lower:Q", title="95% CI low", format=".2f"),
            alt.Tooltip("upper:Q", title="95% CI high", format=".2f"),
        ],
    )
    whisker = base.mark_rule(strokeWidth=1.6, color=INK, opacity=0.65).encode(
        x="lower:Q", x2="upper:Q"
    )
    caps = base.mark_tick(thickness=1.6, size=9, color=INK, opacity=0.65).encode(x="upper:Q")
    text = base.mark_text(align="left", dx=7, fontSize=11, color=INK).encode(
        x="upper:Q", text=alt.Text("Test MAE (dB):Q", format=".2f")
    )
    return (bars + whisker + caps + text).properties(height=alt.Step(34))


def performance() -> None:
    metrics = _metrics()
    if not metrics:
        st.info("Run `radiotwin evaluate` to populate this page.")
        return

    st.altair_chart(_model_comparison(metrics), width="stretch")
    leader = metrics.get("selection", {}).get("validation_leader", "")
    tied = metrics.get("selection", {}).get("statistically_tied_with_leader", [])
    st.caption(
        f"Held-out tile error with 95% tile-bootstrap intervals. Chosen on validation only: "
        f"lowest MAE was {MODEL_LABELS.get(leader, leader)}, and among the "
        f"{len(tied)} models inside bootstrap noise of it the simplest is served."
    )

    beam = metrics.get("beam_selection", {})
    if beam.get("applicable"):
        st.subheader("Picking the right 5G beam")
        st.caption(
            f"{beam['locations']:,} held-out locations, {beam['mean_beams_per_location']:.1f} "
            "SSB beams visible on average."
        )
        strategies = sorted(beam["strategies"].items(), key=lambda item: -item[1]["top1_accuracy"])
        best_loss = min(v["mean_rsrp_loss_db"] for _, v in strategies)
        frame = pd.DataFrame(
            [
                {
                    "Strategy": MODEL_LABELS.get(name, name.replace("_", " ").capitalize()),
                    "Correct beam (%)": values["top1_accuracy"] * 100,
                    "RSRP given up (dB)": values["mean_rsrp_loss_db"],
                    "mark": values["top1_accuracy"] == strategies[0][1]["top1_accuracy"],
                    "mark_loss": values["mean_rsrp_loss_db"] == best_loss,
                }
                for name, values in strategies
            ]
        )
        left, right = st.columns(2)
        left.altair_chart(
            _bars(frame, "Correct beam (%)", "Strategy", "Correct beam (%)", ".1f"),
            width="stretch",
        )
        right.altair_chart(
            _bars(
                frame.assign(mark=frame["mark_loss"]),
                "RSRP given up (dB)",
                "Strategy",
                "Mean RSRP given up (dB), lower is better",
            ),
            width="stretch",
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Error by group")
        group = st.selectbox(
            "Break down by",
            list(metrics["subgroups"]),
            format_func=lambda key: SUBGROUP_LABELS.get(key, key),
        )
        # Worst first: the point of a breakdown is to find where the model struggles.
        rows = sorted(metrics["subgroups"][group].items(), key=lambda item: -item[1]["mae"])
        frame = pd.DataFrame(
            [
                {
                    "Group": key,
                    "MAE (dB)": value["mae"],
                    "Targets": value["sample_count"],
                    "mark": index == 0,
                }
                for index, (key, value) in enumerate(rows)
            ]
        )
        st.altair_chart(
            _bars(frame, "MAE (dB)", "Group", "MAE (dB), worst group highlighted"),
            width="stretch",
        )
        st.caption(f"{len(frame)} groups, {int(frame['Targets'].sum()):,} held-out targets.")
    with right:
        st.subheader("What the model leans on")
        importance = metrics.get("feature_importance", [])[:12]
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
            "min_fresnel_ratio",
            "fresnel_blocked_fraction",
            "weighted_obstruction_m",
        }
        frame = pd.DataFrame(
            [
                {
                    "Feature": FEATURE_LABELS.get(str(row["feature"]), str(row["feature"])),
                    "MAE cost (dB)": float(row["mae_increase_db"]),
                    "mark": str(row["feature"]) in environment,
                }
                for row in importance
            ]
        )
        st.altair_chart(
            _bars(frame, "MAE cost (dB)", "Feature", "Test MAE added when shuffled (dB)"),
            width="stretch",
        )
        st.caption("Highlighted bars are terrain and building features.")


def data_and_splits() -> None:
    frame = _measurements()
    left, right = st.columns([1, 4])
    with left:
        rats = st.multiselect(
            "Technology", sorted(frame["rat"].unique()), sorted(frame["rat"].unique())
        )
        operators = st.multiselect(
            "Operator", sorted(frame["operator"].unique()), sorted(frame["operator"].unique())
        )
        splits = st.multiselect(
            "Split", ["train", "validation", "calibration", "test"], ["train", "test"]
        )
        colour_by = st.radio("Colour by", ["split", "measured RSRP"])
    subset = frame.loc[
        frame["rat"].isin(rats) & frame["operator"].isin(operators) & frame["split"].isin(splits)
    ]
    if subset.empty:
        st.warning("No measurements match those filters.")
        return
    subset = subset.sample(min(len(subset), 60000), random_state=42).copy()

    key: list[tuple[str, list[int]]] = []
    if colour_by == "split":
        subset["colour"] = subset["split"].map(
            {name: [*rgb, 215] for name, rgb in SPLIT_COLOURS.items()}
        )
        present = [name for name in SPLIT_COLOURS if name in set(subset["split"])]
        key = [
            (f"{name} ({int(subset['split'].eq(name).sum()):,})", SPLIT_COLOURS[name])
            for name in present
        ]
    else:
        low, high = subset["rsrp_dbm"].quantile([0.02, 0.98])
        subset["colour"] = _ramp(subset["rsrp_dbm"].to_numpy(), float(low), float(high))
        key = [(f"{low:.0f} dBm", WEAK.tolist()), (f"{high:.0f} dBm", STRONG.tolist())]

    with right:
        st.pydeck_chart(
            pdk.Deck(
                layers=[
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=subset,
                        get_position=["longitude", "latitude"],
                        get_fill_color="colour",
                        get_radius=14,
                        pickable=True,
                    )
                ],
                initial_view_state=_fitted_view(subset, pitch=0, bearing=0.0),
                map_style=BASE_MAP,
                tooltip={"text": "{rat} {band}\n{rsrp_dbm} dBm\n{split}"},
            ),
            height=660,
        )
        st.markdown(_legend(key), unsafe_allow_html=True)
        st.caption(
            f"{len(subset):,} of {len(frame):,} targets. Splits are whole "
            f"{_dataset_metadata().get('split_tile_m', 250)} m tiles; held-out points also sit "
            f"at least {_dataset_metadata().get('split_buffer_m', 50):.0f} m from any earlier "
            "split."
        )


def main() -> None:
    st.title("RadioTwin Vienna")
    if not _require_artifacts():
        return
    headline()
    listing = _catalog().listing()
    options = coverage_controls(listing)
    tabs = st.tabs(["Coverage", "Link inspector", "Model performance", "Data and splits"])
    with tabs[0]:
        if not options:
            st.warning("No cells match that combination.")
        elif options["mode"] == "Whole city":
            city_view(options)
        else:
            coverage_view(options)
    with tabs[1]:
        link_inspector()
    with tabs[2]:
        performance()
    with tabs[3]:
        data_and_splits()


main()

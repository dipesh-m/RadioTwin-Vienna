"""Turn the released scanner tables into a modelling dataset.

LTE targets are median CRS RSRP per (cell, 20 m receiver cell); NR targets add the SSB beam to
that key. Keeping the beam is deliberate: the scanner sees several beams at the same spot with
materially different power, and collapsing them discards what beam management depends on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from radiotwin.config import ProjectConfig
from radiotwin.data.load import ReleaseFiles, discover_release, read_parquet
from radiotwin.data.splits import (
    DEFAULT_BUFFER_M,
    assign_spatial_splits,
    split_diagnostics,
    write_split_lock,
)
from radiotwin.features.bands import UNKNOWN_BAND
from radiotwin.features.geometry import VIENNA_CRS, add_band, add_geometry_features
from radiotwin.features.rasters import PROFILE_CHANNELS, RasterPaths, extract_profiles

RSRP_MIN_DBM = -160.0
RSRP_MAX_DBM = -20.0

LTE_KEY = "cell_id"
LTE_SITE = "enb_id"
NR_KEY = "cell_id_dummy"
NR_SITE = "gnb_id_dummy"

NO_BEAM = -1


@dataclass
class RatResult:
    frame: pd.DataFrame
    audit: dict[str, object]


def _cell_metadata(cells: pd.DataFrame, key: str, site: str) -> pd.DataFrame:
    descriptors = ["longitude", "latitude", "height_m", "azimuth_deg", site]
    conflicts = cells.groupby(key, dropna=True)[descriptors].nunique(dropna=False).max(axis=1)
    if (conflicts > 1).any():
        offenders = conflicts[conflicts > 1].index.tolist()[:5]
        raise ValueError(f"Conflicting transmitter metadata for {key}: {offenders}")
    metadata = cells.drop_duplicates(key, keep="first")[[key, *descriptors]]
    return metadata.rename(
        columns={
            "longitude": "tx_longitude",
            "latitude": "tx_latitude",
            "height_m": "tx_height_m",
            site: "site_key",
        }
    )


def _prepare_rat(
    measurements: pd.DataFrame,
    cells: pd.DataFrame,
    rat: str,
    config: ProjectConfig,
) -> RatResult:
    key, site = (LTE_KEY, LTE_SITE) if rat == "LTE" else (NR_KEY, NR_SITE)
    total = len(measurements)
    rejected: dict[str, int] = {}

    def drop(frame: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
        rejected[reason] = int((~mask).sum())
        return frame.loc[mask]

    frame = measurements
    frame = drop(frame, frame["latitude"].notna() & frame["longitude"].notna(), "missing_position")
    frame = drop(
        frame,
        frame["latitude"].between(-90, 90) & frame["longitude"].between(-180, 180),
        "position_out_of_range",
    )
    frame = drop(frame, frame["rsrp_dbm"].notna(), "missing_rsrp")
    frame = drop(frame, frame["rsrp_dbm"].between(RSRP_MIN_DBM, RSRP_MAX_DBM), "rsrp_out_of_range")
    frame = drop(frame, frame["frequency_khz"].gt(0), "invalid_frequency")

    # Cell descriptors are only published for a subset of the network. Measurements without a
    # documented identifier are counted, never guessed at from the nearest site.
    identified = frame[key].notna()
    rejected["no_documented_cell_identifier"] = int((~identified).sum())
    frame = frame.loc[identified].copy()

    metadata = _cell_metadata(cells, key, site)
    joined = frame.merge(metadata, on=key, how="left", validate="many_to_one")
    matched = joined["tx_longitude"].notna()
    matched_rows = int(matched.sum())
    rejected["cell_identifier_without_metadata"] = int((~matched).sum())
    joined = joined.loc[matched].copy()

    required = ["tx_longitude", "tx_latitude", "tx_height_m", "azimuth_deg"]
    complete = np.isfinite(joined[required].to_numpy(dtype=float)).all(axis=1)
    rejected["incomplete_transmitter_metadata"] = int((~complete).sum())
    joined = joined.loc[complete].copy()

    joined["rat"] = rat
    joined["cell_key"] = rat + ":" + joined[key].astype("Int64").astype(str)
    joined["site_key"] = rat + ":" + joined["site_key"].astype("Int64").astype(str)
    joined["beam_index"] = (
        joined["beam_index"].astype(int)
        if "beam_index" in joined
        else pd.Series(NO_BEAM, index=joined.index)
    )
    joined = add_band(joined, rat)
    band_known = joined["band"].ne(UNKNOWN_BAND)
    rejected["unrecognised_band"] = int((~band_known).sum())
    joined = joined.loc[band_known].copy()

    joined = add_geometry_features(joined)
    within = joined["distance_m"].between(config.data.min_distance_m, config.data.max_distance_m)
    rejected["distance_out_of_range"] = int((~within).sum())
    joined = joined.loc[within].copy()

    audit: dict[str, object] = {
        "source_rows": total,
        "rows_with_documented_identifier": int(identified.sum()),
        "rows_joined_to_metadata": matched_rows,
        "usable_rate_all_rows": float(len(joined) / total) if total else 0.0,
        "usable_rate_identified_rows": float(len(joined) / max(int(identified.sum()), 1)),
        "usable_rows": len(joined),
        "unique_cells_observed": int(measurements[key].nunique()),
        "unique_cells_used": int(joined["cell_key"].nunique()),
        "unique_sites_used": int(joined["site_key"].nunique()),
        "operators": joined["operator"].value_counts().to_dict(),
        "bands": joined["band"].value_counts().to_dict(),
        "rejected": rejected,
        "rsrp_dbm": {
            "min": float(joined["rsrp_dbm"].min()) if len(joined) else None,
            "median": float(joined["rsrp_dbm"].median()) if len(joined) else None,
            "max": float(joined["rsrp_dbm"].max()) if len(joined) else None,
        },
    }
    if rat == "NR" and len(joined):
        audit["beams"] = joined["beam_index"].value_counts().sort_index().to_dict()
    return RatResult(frame=joined, audit=audit)


def _aggregate(frame: pd.DataFrame, grid_m: int) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["rx_grid_x"] = np.floor(prepared["rx_x"] / grid_m).astype(np.int64)
    prepared["rx_grid_y"] = np.floor(prepared["rx_y"] / grid_m).astype(np.int64)
    group = [
        "rat",
        "operator",
        "cell_key",
        "site_key",
        "band",
        "channel_number",
        "frequency_khz",
        "beam_index",
        "rx_grid_x",
        "rx_grid_y",
    ]
    return (
        prepared.groupby(group, observed=True, dropna=False)
        .agg(
            rsrp_dbm=("rsrp_dbm", "median"),
            observation_count=("rsrp_dbm", "size"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            tx_latitude=("tx_latitude", "first"),
            tx_longitude=("tx_longitude", "first"),
            tx_height_m=("tx_height_m", "first"),
            azimuth_deg=("azimuth_deg", "first"),
        )
        .reset_index()
    )


def _read_release(files: ReleaseFiles) -> dict[str, pd.DataFrame]:
    return {
        "scanner_lte": read_parquet(files.scanner_lte),
        "scanner_nr": read_parquet(files.scanner_nr),
        "cells_lte": read_parquet(files.cells_lte),
        "cells_nr": read_parquet(files.cells_nr),
    }


def prepare(config: ProjectConfig) -> dict[str, object]:
    files = discover_release(config.paths.raw)
    tables = _read_release(files)

    lte = _prepare_rat(tables["scanner_lte"], tables["cells_lte"], "LTE", config)
    nr = _prepare_rat(tables["scanner_nr"], tables["cells_nr"], "NR", config)

    grid = config.data.receiver_grid_m
    lte_aggregated = _aggregate(lte.frame, grid)
    nr_aggregated = _aggregate(nr.frame, grid)

    combined = pd.concat([lte_aggregated, nr_aggregated], ignore_index=True)
    combined = add_geometry_features(combined)
    combined["beam_label"] = np.where(
        combined["beam_index"].eq(NO_BEAM), "none", combined["beam_index"].astype(str)
    )

    profiles, summaries, valid = extract_profiles(
        combined,
        RasterPaths(building=files.building, terrain=files.terrain),
        config.data.profile_points,
    )
    outside = int((~valid).sum())
    combined = pd.concat([combined.reset_index(drop=True), summaries], axis=1)
    combined = combined.loc[valid].reset_index(drop=True)
    profiles = profiles[valid]

    # Splitting drops rows inside the training buffer, so carry the row position through and
    # use it to keep the profile stack aligned with the surviving frame.
    combined["_position"] = np.arange(len(combined))
    combined = assign_spatial_splits(combined, config.data.split_tile_m, config.data.seed)
    profiles = profiles[combined["_position"].to_numpy()]
    buffered = int(len(valid.nonzero()[0]) - len(combined))
    combined = combined.drop(columns="_position").reset_index(drop=True)

    config.paths.processed.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(config.paths.processed / "features.parquet", index=False)
    np.save(config.paths.processed / "profiles.npy", profiles)
    write_split_lock(
        combined,
        config.paths.processed / "split.lock.json",
        config.data.split_tile_m,
        config.data.seed,
    )

    metadata: dict[str, object] = {
        "crs": VIENNA_CRS,
        "receiver_grid_m": grid,
        "split_tile_m": config.data.split_tile_m,
        "split_buffer_m": DEFAULT_BUFFER_M,
        "profile_points": config.data.profile_points,
        "profile_channels": list(PROFILE_CHANNELS),
        "samples": len(combined),
        "samples_dropped_outside_raster": outside,
        "samples_dropped_in_training_buffer": buffered,
        "aggregated_before_raster_filter": {"LTE": len(lte_aggregated), "NR": len(nr_aggregated)},
        "rat_counts": combined["rat"].value_counts().to_dict(),
        "band_counts": combined["band"].value_counts().to_dict(),
        "operator_counts": combined["operator"].value_counts().to_dict(),
        "split_counts": combined["split"].value_counts().to_dict(),
        "receiver_tiles": int(combined["receiver_tile"].nunique()),
        "split_diagnostics": split_diagnostics(combined),
        # Tiles isolate locations, not transmitters: most sites are seen from many tiles, so
        # this records how much genuinely unseen-transmitter signal the test split carries.
        "test_samples_from_unseen_sites": int(
            (
                ~combined.loc[combined["split"].eq("test"), "site_key"].isin(
                    set(combined.loc[combined["split"].eq("train"), "site_key"])
                )
            ).sum()
        ),
        "test_cells": int(combined.loc[combined["split"].eq("test"), "cell_key"].nunique()),
        "test_unseen_cells": int(
            combined.loc[
                combined["split"].eq("test")
                & ~combined["cell_key"].isin(
                    set(combined.loc[combined["split"].eq("train"), "cell_key"])
                ),
                "cell_key",
            ].nunique()
        ),
        "test_samples_from_unseen_cells": int(
            (
                combined["split"].eq("test")
                & ~combined["cell_key"].isin(
                    set(combined.loc[combined["split"].eq("train"), "cell_key"])
                )
            ).sum()
        ),
        "cells": int(combined["cell_key"].nunique()),
        "sites": int(combined["site_key"].nunique()),
        "lte": lte.audit,
        "nr": nr.audit,
    }
    (config.paths.processed / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    return metadata


def run_prepare(config_path: Path | None = None) -> None:
    from radiotwin.config import load_config

    metadata = prepare(load_config(config_path))
    summary = {
        "samples": metadata["samples"],
        "rat_counts": metadata["rat_counts"],
        "split_counts": metadata["split_counts"],
        "cells": metadata["cells"],
    }
    print(json.dumps(summary, indent=2))

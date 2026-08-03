from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


@dataclass(frozen=True)
class ReleaseFiles:
    root: Path
    scanner_lte: Path
    scanner_nr: Path
    cells_lte: Path
    cells_nr: Path
    building: Path
    terrain: Path


def _columns(path: Path) -> set[str]:
    return set(pq.read_schema(path).names)


def discover_release(raw: Path) -> ReleaseFiles:
    """Locate the tables we use by their schema rather than by hard-coded filenames.

    Only the scanner and cell tables are required; the handset tables are not read (see
    DATASET.md for the measured reason) so a release without them still works.
    """
    parquet_files = sorted(raw.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {raw}")
    classified: dict[str, Path] = {}
    for path in parquet_files:
        columns = _columns(path)
        parent = path.parent.name.lower()
        is_nr = "cell_id_dummy" in columns
        if "scanner" in parent and "measurement_id" in columns:
            classified["scanner_nr" if is_nr else "scanner_lte"] = path
        elif "estimated_cell" in parent and "azimuth_deg" in columns:
            classified["cells_nr" if is_nr else "cells_lte"] = path
    missing = {"scanner_lte", "scanner_nr", "cells_lte", "cells_nr"} - classified.keys()
    if missing:
        raise FileNotFoundError(
            f"Release is missing {sorted(missing)} under {raw}. Run 'radiotwin download'."
        )
    root = Path(classified["scanner_lte"]).parents[1]
    city = root / "vienna_city_model"
    building = city / "bkm_complete_31287.tif"
    terrain = city / "glm_complete_31287.tif"
    if not building.exists() or not terrain.exists():
        raise FileNotFoundError(
            f"City-model GeoTIFFs missing from {city}. Run 'radiotwin download'."
        )
    return ReleaseFiles(root=root, building=building, terrain=terrain, **classified)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)

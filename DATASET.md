# Dataset

## Source

**The Vienna 4G/5G Drive-Test Dataset**, created by Wilfried Wiedner at TU Wien, with project
lead Philipp Svoboda and contributors Mariam Mussbah and Lukas Eller.

- Concept DOI: [10.5281/zenodo.18322065](https://doi.org/10.5281/zenodo.18322065)
- Pinned v1.0.5 DOI: [10.5281/zenodo.21372657](https://doi.org/10.5281/zenodo.21372657)
- Licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- Related preprint: [arXiv:2603.02638](https://arxiv.org/abs/2603.02638)

The exact release used for a given run is pinned in `data/dataset.lock.json`, written by
`radiotwin download`. That file records the Zenodo record id, archive name, published size,
checksum and publication date, and the checksum is verified before extraction.

The city model inside the release is derived from open data published by
Stadtvermessung Wien / Open Government Data Wien, also under CC BY 4.0.

## What is used

| Path in the release | Used for |
| --- | --- |
| `scanner/scanner_data_lte.parquet` | LTE CRS RSRP measurements, the LTE target |
| `scanner/scanner_data_5g.parquet` | 5G NR SSB RSRP measurements per beam, the NR target |
| `estimated_cell_info/cell_info_final_lte.parquet` | LTE transmitter position, height, azimuth |
| `estimated_cell_info/cell_info_final_5g.parquet` | 5G NR transmitter position, height, azimuth |
| `vienna_city_model/glm_complete_31287.tif` | Terrain elevation, 1 m, EPSG:31287 |
| `vienna_city_model/bkm_complete_31287.tif` | Building structure height, 1 m, EPSG:31287 |

The `phone/` tables are not used, and the reason is measured rather than assumed. They are not
small: 596,543 LTE handset rows naming 2,948 distinct cells across all three operators, 47.3% of
them joining to a documented cell. But they do not measure the same quantity as the scanner.
Take the 2,360 cells both tables report and compare their per-cell median RSRP: the handset reads
+1.34 dB higher on average, with a **standard deviation of 9.94 dB**. Its overall spread is
narrower too, 10.8 dB against the scanner's 15.8 dB, because a phone mostly reports the cell it
is camped on, which is by construction a strong one.

Handset readings carry antenna, body-loss and chipset effects the model has no feature for, and
they are biased towards strong serving cells. Pooling them would inject a per-cell offset of
roughly 10 dB that nothing in the feature set could explain.

## Joins

Measurements are matched to transmitters only on the identifiers the release documents:
`cell_id` for LTE and `cell_id_dummy` for 5G NR. Nothing is matched to the nearest site, and no
cell position is inferred.

Coverage differs sharply between the two technologies, and the reason matters:

- **LTE**: about 42% of scanner rows carry a `cell_id` that appears in the cell table. The rest
  are cells that were detected but never characterised.
- **5G NR**: the release states that inferred NR cell descriptors exist **only for operator A**.
  About 7.5% of all NR rows carry a `cell_id_dummy`, but **every one of those rows joins**. The
  right denominator is rows that carry an identifier at all, not rows in the file.

Both figures, and the count rejected by each validation rule, are written to
`data/processed/metadata.json` by `radiotwin prepare`. For LTE, 223,178 identifiers match cell
metadata; 3,247 rows then fail transmitter-completeness checks and 10 fail the link-distance
range, leaving 219,921 usable rows.

## Preparation

1. Reject rows with missing or out-of-range coordinates, missing RSRP, RSRP outside
   [-160, -20] dBm, a non-positive carrier frequency, no documented cell identifier, incomplete
   transmitter metadata, an unrecognised 3GPP channel number, or a link shorter than 5 m or
   longer than 30 km. Every rejection is counted by reason.
2. Resolve the 3GPP band from the channel number using the published EARFCN and NR-ARFCN
   ranges, rather than rounding the carrier frequency.
3. Project to EPSG:31287 and aggregate repeated observations onto a 20 m receiver grid, taking
   the median RSRP. LTE aggregates per cell; 5G NR aggregates per cell **and SSB beam**, because
   the scanner reports several beams at the same spot with materially different power.
4. Sample a 64-point terrain and building profile along each transmitter-receiver link and
   derive obstruction, Fresnel-clearance and slope summaries.
5. Split by whole 250 m receiver tiles into train, validation, calibration and test, then drop
   any row within 50 m of a split assigned before it. Applying the buffer cumulatively separates
   test from calibration and validation, not only from train.

## Attribution

> Vienna 4G/5G Drive-Test Dataset, TU Wien. Licensed under CC BY 4.0.
> City model derived from data published by Stadtvermessung Wien / Open Government Data Wien,
> licensed under CC BY 4.0.

The tracked figures under `docs/assets/` and numerical summaries under `reports/` are adaptations
of these sources. The project aggregates measurements, derives link features, trains models, and
renders new visualisations. Reuse must retain the upstream credits, licence link, and an
indication that the material was transformed.

The dataset is not redistributed in this repository. `radiotwin download` fetches it from
Zenodo, and `data/raw/` is not tracked by Git.

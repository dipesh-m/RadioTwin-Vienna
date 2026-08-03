# Data directory

Nothing here is tracked by Git except this file and `dataset.lock.json`.

```
data/
├── dataset.lock.json   the pinned Zenodo release (record id, checksum, size, date)
├── raw/                downloaded archive and extracted release, about 7.5 GB
└── processed/          features.parquet, profiles.npy, metadata.json, split.lock.json
```

Populate it with:

```bash
radiotwin download   # fetch and verify the release from Zenodo
radiotwin prepare    # join, aggregate, build features, split by location
```

`radiotwin download` verifies the published checksum before extracting and refuses archive
entries that would write outside the target directory. If `dataset.lock.json` already exists it
is reused, so a run is reproducible; delete it to resolve the newest release instead.

The network transfer is 754 MB. Extraction and XZ decompression require about 7.5 GB for the raw
directory, plus temporary free space while each raster is expanded.

See [`../DATASET.md`](../DATASET.md) for licence and attribution.

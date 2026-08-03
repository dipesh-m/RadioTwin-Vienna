"""Map 3GPP channel numbers (EARFCN / NR-ARFCN) to operating bands.

The scanner tables report a channel number per detection. Carrier frequency alone is a
poor grouping key because neighbouring carriers of the same band land in different bins,
so we resolve the actual band from the documented 3GPP downlink ranges instead.
"""

from __future__ import annotations

import pandas as pd

# 3GPP TS 36.101 table 5.7.3-1, downlink EARFCN ranges for the bands present in Vienna.
LTE_BANDS: tuple[tuple[str, int, int], ...] = (
    ("B1", 0, 599),
    ("B3", 1200, 1949),
    ("B7", 2750, 3449),
    ("B8", 3450, 3799),
    ("B20", 6150, 6449),
)

# 3GPP TS 38.104 table 5.4.2.3-1, downlink NR-ARFCN ranges for the bands present in Vienna.
NR_BANDS: tuple[tuple[str, int, int], ...] = (
    ("n1", 422000, 434000),
    ("n78", 620000, 653333),
)

UNKNOWN_BAND = "unknown"


def band_from_channel(channel: pd.Series, rat: str) -> pd.Series:
    """Return the 3GPP band label for each channel number."""
    table = LTE_BANDS if rat == "LTE" else NR_BANDS
    numbers = pd.to_numeric(channel, errors="coerce")
    labels = pd.Series(UNKNOWN_BAND, index=channel.index, dtype=object)
    for name, low, high in table:
        labels = labels.mask(numbers.between(low, high), name)
    return labels

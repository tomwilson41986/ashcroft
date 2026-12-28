"""The US_Data block (us/blocks_usdata.py) behind the us/feature_cache.py interface: a thin adapter, no new logic.

The ten ud_ columns, their join and their valid window are us/blocks_usdata.py's (its docstring). The starter table
carries the same keys and the same normalised name, so the adapter only hands it over and keys the result.
"""

from __future__ import annotations

import pandas as pd

from us import blocks_usdata as B

PREFIX = "ud_"
COLUMNS = list(B.COLS)
SOURCES = ("usdata",)
KEYS = ["market_id", "selection_id"]


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    f = B.features(ctx["sources"]["usdata"], starters, date_col="meeting_date", name_col="horse_norm")
    return pd.concat([starters[KEYS].reset_index(drop=True), f[COLUMNS].reset_index(drop=True).astype(float)], axis=1)

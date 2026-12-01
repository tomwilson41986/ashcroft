"""The sire's stud fee in the season the horse was conceived (2yo model).

The owner's ask (1 Dec 2026): "read stud fees from the year each horse would have been conceived; use that as a
feature". A two-year-old foaled in year F was covered in F - 1; its sire's fee that season is what the breeder
paid for the mating, set long before the foal races. Fees come from juvenile/sources/stud_fees.py (the owner's
Blandford workbook and stallion roster), looked up by the sire's name key and covering year; failing the exact
year, the nearest within two (flagged approximate), and never a fee year at or after the race's season.

    sf_known       1 when a fee was found
    sf_approx      1 when it is a neighbouring year's
    sf_ln_fee      log pounds of the conception fee
    sf_fee_z       sf_ln_fee against the field's
    sf_fee_rank    its rank in the race by fee (1 the dearest) as a share of those with one
    sf_fee_trend   log of the covering-year fee over the fee two seasons earlier (a sire on the up or the way down)

The sale price against the fee is juv_sales's js_price_vs_fee (it reads this block's lookup).

Card readings: nothing here reads a result. Juvenile rows only.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from juvenile.common import is_juvenile
from juvenile.sources.sale_lots import dam_key as name_key
from juvenile.sources.stud_fees import fee_for
from model.blocks.race_relative_wide import _z_gap
from model.race_shape import race_key

log = logging.getLogger(__name__)

FEATURES = ["sf_known", "sf_approx", "sf_ln_fee", "sf_fee_z", "sf_fee_rank", "sf_fee_trend"]
POST_RACE: set[str] = set()
READS_RESULTS = False
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "stallion"]
JUV_AGE = 2
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FEES_PATH = os.environ.get("JUVENILE_STUD_FEES", os.path.join(_ROOT, "data", "juvenile", "stud_fees.parquet"))
TEST_REACH = {"JUV_AGE": 3, "FEES_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_studfees_synthetic.csv")}


@lru_cache(maxsize=2)
def _fees(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        log.warning("juv_studfee: no fee table at %s; every reading missing", path)
        return None
    t = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
    t["cover_year"] = pd.to_numeric(t["cover_year"], errors="coerce")
    t["fee_gbp"] = pd.to_numeric(t["fee_gbp"], errors="coerce")
    return t.dropna(subset=["cover_year", "fee_gbp"])


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    n = len(df)
    cols = {c: np.full(n, np.nan) for c in FEATURES}
    t = _fees(FEES_PATH)
    if t is not None and juv.any():
        year = pd.to_datetime(df["race_date"], errors="coerce").dt.year.to_numpy(float)
        age = pd.to_numeric(df["horse_age"], errors="coerce").to_numpy(float)
        cover = year - age - 1.0
        sire = df["stallion"].map(name_key).to_numpy(dtype=object)
        now = fee_for(t, sire, cover, year)
        before = fee_for(t, sire, cover - 2.0, year)
        fee = now["fee_gbp"].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ln = np.where(fee > 0, np.log(fee), np.nan)
            prev = before["fee_gbp"].to_numpy(float)
            cols["sf_fee_trend"] = np.where((fee > 0) & (prev > 0), np.log(fee / prev), np.nan)
        cols["sf_known"] = np.where(np.isfinite(ln), 1.0, 0.0)
        cols["sf_approx"] = now["approx"].to_numpy(float)
        cols["sf_ln_fee"] = ln
        rk = race_key(df).to_numpy()
        s = pd.Series(np.where(juv, ln, np.nan), index=df.index)
        cols["sf_fee_z"], _ = _z_gap(s, rk)
        rank = s.groupby(rk).rank(ascending=False, method="average")
        have = s.notna().groupby(rk).transform("sum")
        cols["sf_fee_rank"] = (rank / have.where(have > 0)).to_numpy(float)
    new = pd.DataFrame({k: np.where(juv, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

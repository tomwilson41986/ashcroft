"""Homebreds and horses that never sold: what each two-year-old is worth, sold or not (2yo model).

The owner's ask (1 Dec 2026): "consider how we value homebreds, particularly if they didn't go through a sale
prior to racing". From the sale lots public before the race (juvenile/match.py), a runner either sold, was offered
and bought back, or never went through a ring (a homebred kept, or a private purchase). Every runner gets an
estimated yearling value (juvenile/value.py: a regression on earlier years' sold yearlings from its conception
fee, its sire's and its dam's earlier prices), so a homebred is priced on the same scale as a horse that sold.

    jv_homebred        1 when no lot of the horse was public before the race
    jv_bought_back     1 when it was offered but never sold
    jv_est_value       its estimated yearling value (log pounds)
    jv_est_value_z     jv_est_value against the field's
    jv_value_gap       its latest sale price less the estimate (log): a buyer who paid up, or a bargain
    jv_price_vs_fee    its latest sale price less its conception fee (log): what the ring made of the mating
    jv_dam_sell_rate   the share of its dam's earlier runners that went through a ring (commercial breeder high,
                       owner-breeder low)
    jv_hb_trainer_lbsc the trainer's earlier homebred two-year-olds' race-centred pounds beaten, shrunk to 0

Card readings except jv_hb_trainer_lbsc, which reads earlier days' results only. Juvenile rows only.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from juvenile.common import codes, is_juvenile, outcomes
from juvenile.sources.sale_lots import dam_key as name_key
from juvenile.sources.stud_fees import fee_for
from model.blocks import juv_sales
from model.blocks.race_relative_wide import _z_gap
from model.race_shape import asof_decayed_mean, day_index, race_key
from model.shrinkage import shrunk_mean

log = logging.getLogger(__name__)

FEATURES = ["jv_homebred", "jv_bought_back", "jv_est_value", "jv_est_value_z", "jv_value_gap", "jv_price_vs_fee",
            "jv_dam_sell_rate", "jv_hb_trainer_lbsc"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "dam", "stallion", "trainer",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB"]
JUV_AGE = 2
HALFLIFE = 730.0
K_TRAINER = 20.0
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_DATA = os.path.join(_ROOT, "data", "juvenile")
VALUE_PATH = os.environ.get("JUVENILE_VALUE", os.path.join(_DATA, "value.parquet"))
LOTS_PATH = os.environ.get("JUVENILE_LOTS", os.path.join(_DATA, "sale_lots.parquet"))
FEES_PATH = os.environ.get("JUVENILE_STUD_FEES", os.path.join(_DATA, "stud_fees.parquet"))
_FIX = os.path.join(_ROOT, "tests", "fixtures")
TEST_REACH = {"JUV_AGE": 3, "VALUE_PATH": os.path.join(_FIX, "juvenile_value_synthetic.csv"),
              "LOTS_PATH": os.path.join(_FIX, "juvenile_lots_synthetic.csv"),
              "FEES_PATH": os.path.join(_FIX, "juvenile_studfees_synthetic.csv")}


@lru_cache(maxsize=4)
def _table(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        log.warning("juv_value: nothing at %s; its readings missing", path)
        return None
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    n = len(df)
    cols = {c: np.full(n, np.nan) for c in FEATURES}
    lots = juv_sales._lots(LOTS_PATH)
    rec = juv_sales._per_row(df, juv, lots)
    known = pd.to_numeric(rec["known"], errors="coerce").to_numpy(float) == 1
    sold = np.nan_to_num(pd.to_numeric(rec["sold"], errors="coerce").to_numpy(float)) == 1
    price = pd.to_numeric(rec["ln_price"], errors="coerce").to_numpy(float)
    if lots is not None:
        cols["jv_homebred"] = np.where(known, 0.0, 1.0)
        cols["jv_bought_back"] = np.where(known & ~sold, 1.0, 0.0)

    year = pd.to_datetime(df["race_date"], errors="coerce").dt.year.to_numpy(float)
    foaled = year - pd.to_numeric(df["horse_age"], errors="coerce").to_numpy(float)
    dam, sire = df["dam"].map(name_key).to_numpy(object), df["stallion"].map(name_key).to_numpy(object)
    v = _table(VALUE_PATH)
    if v is not None:
        q = pd.DataFrame({"dam_key": dam, "sire_key": sire, "foaled": foaled, "i": np.arange(n)})
        m = q.merge(v.drop_duplicates(["dam_key", "sire_key", "foaled"]), on=["dam_key", "sire_key", "foaled"],
                    how="inner")
        est, rate = np.full(n, np.nan), np.full(n, np.nan)
        est[m["i"].to_numpy()] = m["est_ln_value"].to_numpy(float)
        rate[m["i"].to_numpy()] = m["dam_sell_rate"].to_numpy(float)
        cols["jv_est_value"], cols["jv_dam_sell_rate"] = est, rate
        cols["jv_est_value_z"], _ = _z_gap(pd.Series(np.where(juv, est, np.nan), index=df.index), race_key(df).to_numpy())
        cols["jv_value_gap"] = price - est
    fees = _table(FEES_PATH)
    if fees is not None:
        f = fee_for(fees, sire, foaled - 1.0, year)["fee_gbp"].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            cols["jv_price_vs_fee"] = price - np.where(f > 0, np.log(f), np.nan)

    # the trainer's earlier homebreds: their race-centred pounds beaten, over earlier days
    if lots is not None:
        day = day_index(df)
        hb = juv & ~known
        tr = codes(df["trainer"])
        m_, n_ = asof_decayed_mean(np.where(hb, tr, -1), day, outcomes(df)["lbsc"], np.where(juv, tr, -1), day,
                                   HALFLIFE)
        cols["jv_hb_trainer_lbsc"] = shrunk_mean(np.nan_to_num(m_) * n_, n_, 0.0, K_TRAINER)

    new = pd.DataFrame({k: np.where(juv, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

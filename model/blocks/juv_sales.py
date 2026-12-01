"""What a two-year-old fetched in the sale ring, who sold it and who bought it (2yo model).

The owner's ask (30 Nov 2026): "Sales prices - use our database of sales prices and match these to horses.
Also vendor, sale sold at. Days since sale." The lots come from the Blandford sales store
(juvenile/sources/sale_lots.py: every lot out of each runner's dam), matched to the runner by dam, sire and
foaling year (juvenile/match.py, ambiguous clashes dropped). A lot enters a race only once public: from the
month after its sale (juvenile/calendar.py; a sale whose month is unverified waits to the next year).

    js_known         1 when the horse went through a ring before the race
    js_sold          1 when one of those lots sold
    js_ln_price      log pounds of its latest sale
    js_ln_yearling   log pounds of its yearling sale
    js_ln_breeze     log pounds of its breeze-up (2yo) sale
    js_pinhook       log of its breeze-up price over its foal or yearling price (a pinhook's multiple)
    js_rna_last      1 when its latest offering failed to sell
    js_n_offers      how many times it was offered
    js_stage         its latest lot's kind: 0 foal, 1 yearling, 2 breeze-up, 3 horses in training
    js_days_since    days from its latest sale's month end to the race (a lower bound on the true days)
    js_price_z       js_ln_price against the priced runners in its race
    js_price_rank    its price rank in the race (1 the dearest) as a share of those priced
    js_vendor_lbsc / js_vendor_ae   the vendor's earlier graduates' 2yo runs: pounds beaten centred, A/E vs SP
    js_buyer_lbsc    the buyer's earlier 2yo runners' pounds beaten centred
    js_trainer_gap   js_ln_price less the mean price of the trainer's earlier 2yo runners

The price readings are card-safe (the sale was before the race). The vendor and buyer readings use earlier
days' results only. Juvenile rows only.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from juvenile.common import codes, is_juvenile, outcomes
from juvenile.match import STAGE, match
from model.blocks.race_relative_wide import _z_gap
from model.race_shape import asof_decayed_mean, day_index, race_key
from model.shrinkage import shrunk_mean

log = logging.getLogger(__name__)

FEATURES = ["js_known", "js_sold", "js_ln_price", "js_ln_yearling", "js_ln_breeze", "js_pinhook", "js_rna_last",
            "js_n_offers", "js_stage", "js_days_since", "js_price_z", "js_price_rank", "js_vendor_lbsc",
            "js_vendor_ae", "js_buyer_lbsc", "js_trainer_gap"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "dam", "stallion", "trainer",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB"]
JUV_AGE = 2
HALFLIFE = 730.0
K_PARTY = 20.0
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOTS_PATH = os.environ.get("JUVENILE_LOTS", os.path.join(_ROOT, "data", "juvenile", "sale_lots.parquet"))
# Fabricated lots for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "LOTS_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_lots_synthetic.csv")}


@lru_cache(maxsize=2)
def _lots(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        log.warning("juv_sales: no lots at %s; every reading missing", path)
        return None
    t = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
    for c in ("year", "foaled", "price", "price_gbp"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t


def party(name) -> str:
    """'Tally-Ho Stud, Ireland' -> 'tallyhostud': the name before any comma, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").split(",")[0].lower())


def _per_row(df: pd.DataFrame, juv: np.ndarray, lots: pd.DataFrame) -> pd.DataFrame:
    """One summary per juvenile row of its public lots."""
    idx = df.index[juv]
    out = pd.DataFrame(index=df.index, columns=["known", "sold", "ln_price", "ln_yearling", "ln_breeze", "pinhook",
                                                "rna_last", "n_offers", "stage", "days_since", "vendor", "buyer"],
                       dtype=object)
    if lots is None or not len(idx):
        return out
    m, _ = match(df.loc[idx], lots)
    if m.empty:
        return out
    m["stage"] = m["type"].map(STAGE).astype(float)
    m = m.sort_values(["row", "available_from", "stage"])
    sold = (m["status"] == "sold") & (m["price_gbp"] > 0)
    m["ln"] = np.where(sold, np.log(m["price_gbp"].where(sold, 1.0)), np.nan)
    g = m.groupby("row", sort=False)
    last = g.tail(1).set_index("row")
    last_sold = m[sold].groupby("row").tail(1).set_index("row")
    yearling = m[sold & (m["type"].isin(["foal", "yearling"]))].groupby("row")["ln"].max()
    breeze = m[sold & (m["type"] == "2yo")].groupby("row")["ln"].last()
    race_date = pd.to_datetime(df["race_date"], errors="coerce")
    out.loc[last.index, "known"] = 1.0
    out.loc[last.index, "sold"] = g["status"].apply(lambda s: float((s == "sold").any()))
    out.loc[last_sold.index, "ln_price"] = last_sold["ln"]
    out.loc[yearling.index, "ln_yearling"] = yearling
    out.loc[breeze.index, "ln_breeze"] = breeze
    out.loc[last.index, "rna_last"] = last["status"].isin(["rna", "unsold"]).astype(float)
    out.loc[last.index, "n_offers"] = g.size().astype(float)
    out.loc[last.index, "stage"] = last["stage"]
    out.loc[last.index, "days_since"] = (race_date.loc[last.index] - last["sale_end"]).dt.days.astype(float)
    out.loc[last.index, "vendor"] = last["vendor"].map(party)
    out.loc[last_sold.index, "buyer"] = last_sold["buyer"].map(party)
    out["pinhook"] = pd.to_numeric(out["ln_breeze"], errors="coerce") - pd.to_numeric(out["ln_yearling"], errors="coerce")
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    rec = _per_row(df, juv, _lots(LOTS_PATH))
    f = lambda c: pd.to_numeric(rec[c], errors="coerce").to_numpy(dtype=float)   # noqa: E731
    cols = {"js_known": f("known"), "js_ln_price": f("ln_price"), "js_ln_yearling": f("ln_yearling"),
            "js_ln_breeze": f("ln_breeze"), "js_pinhook": f("pinhook"), "js_rna_last": f("rna_last"),
            "js_n_offers": f("n_offers"), "js_stage": f("stage"), "js_days_since": f("days_since")}
    cols["js_sold"] = np.where(np.isfinite(cols["js_known"]), np.nan_to_num(f("sold")), np.nan)

    rk = race_key(df).to_numpy()
    price = pd.Series(cols["js_ln_price"], index=df.index)
    cols["js_price_z"], _ = _z_gap(price, rk)
    rank = price.groupby(rk).rank(ascending=False, method="average")
    priced = price.notna().groupby(rk).transform("sum")
    cols["js_price_rank"] = (rank / priced.where(priced > 0)).to_numpy(dtype=float)

    day = day_index(df)
    o = outcomes(df)

    def record(key, value):
        k = np.where(juv, key, -1)
        m, n = asof_decayed_mean(k, day, value, k, day, HALFLIFE)
        return shrunk_mean(np.nan_to_num(m) * n, n, 0.0, K_PARTY)

    vendor = codes(rec["vendor"].fillna("").to_numpy())
    buyer = codes(rec["buyer"].fillna("").to_numpy())
    cols["js_vendor_lbsc"] = np.where(vendor >= 0, record(vendor, o["lbsc"]), np.nan)
    cols["js_vendor_ae"] = np.where(vendor >= 0, record(vendor, o["ae"]), np.nan)
    cols["js_buyer_lbsc"] = np.where(buyer >= 0, record(buyer, o["lbsc"]), np.nan)
    trainer = np.where(juv, codes(df["trainer"]), -1)
    tm, tn = asof_decayed_mean(trainer, day, cols["js_ln_price"], trainer, day, HALFLIFE)
    cols["js_trainer_gap"] = np.where(tn > 0, cols["js_ln_price"] - tm, np.nan)

    new = pd.DataFrame({k: np.where(juv, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

"""What a two-year-old showed at the breeze-up: its times and strides against its sale's breezers, and how earlier
breezers from its sire, its consignor and its sale have run (2yo model).

The owner's ask (2 Dec 2026): "Also use Breeze Up sales data in the features". The breezes come from the owner's
breeze benchmark sheet (juvenile/sources/breeze.py: cleaned, keyed by dam, sire and foaling year, and dated by the
sale's calendar month through the sales store). A breeze enters a race only once public (`public_from`, the first
day of the month after its sale); a horse breezed at two sales reads the latest public one.

Times are seconds, DIFF figures the horse's less its sale's median that year (negative = quicker); strides metres.
Percentiles are within the sale and year (1 = the quickest time, the longest stride, the dearest price; the price
is read only within a sale because the sheet keeps each sale's own currency).

  the breeze
    bz_known                1 when the horse breezed (a public breeze before the race)
    bz_overall_d            overall time less the sale's median
    bz_f1_d / bz_f2_d       the first and second timed furlongs less the sale's median
    bz_best_f_d             the quicker of the two
    bz_go_d                 the gallop-out less the sale's median
    bz_sl1f / bz_slgo       stride length over the furlong and the gallop-out (m)
    bz_sl1f_d / bz_slgo_d   those less the sale's median
    bz_time_pct             the overall time's percentile in its sale (1 the quickest)
    bz_f1_pct               the furlong time's percentile
    bz_sl_pct               the furlong stride's percentile (1 the longest)
    bz_price_pct            the breeze-up price's percentile in its sale (1 the dearest)
    bz_time_vs_price        bz_time_pct less bz_price_pct (quick but cheap is positive)
    bz_days_since           days from the breeze becoming public to the race
  how earlier breezers ran (two-year-old runs on days before the race, half-life two years, shrunk; lbsc first,
  the owner's rule of 18 Nov 2026)
    bz_sire_time_d          the sire's breezers' mean overall DIFF at earlier sales (how his stock breeze)
    bz_consignor_lbsc       the consignor's breezers' pounds beaten (race-centred)
    bz_code_lbsc            the breeze-up sale's breezers' pounds beaten
    bz_band_lbsc            breezers in the same time-percentile fifth: how that band has run
  in the race
    bz_vs_field             bz_overall_d less the race's mean among its breezers
    bz_share_field          the share of the race's runners that breezed

Juvenile rows only.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_juvenile, level_mean, outcomes
from juvenile.sources.sale_lots import dam_key
from model.race_shape import asof_decayed_mean, day_index, race_key

log = logging.getLogger(__name__)

FEATURES = ["bz_known", "bz_overall_d", "bz_f1_d", "bz_f2_d", "bz_best_f_d", "bz_go_d", "bz_sl1f", "bz_slgo",
            "bz_sl1f_d", "bz_slgo_d", "bz_time_pct", "bz_f1_pct", "bz_sl_pct", "bz_price_pct", "bz_time_vs_price",
            "bz_days_since", "bz_sire_time_d", "bz_consignor_lbsc", "bz_code_lbsc", "bz_band_lbsc",
            "bz_vs_field", "bz_share_field"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "dam", "stallion", "dist_furlongs",
         "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB"]
JUV_AGE = 2
K = 20.0
HALFLIFE = 730.0
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BREEZE_PATH = os.environ.get("JUVENILE_BREEZE", os.path.join(_ROOT, "data", "juvenile", "breeze.parquet"))
# Fabricated breezes for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "BREEZE_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_breeze_synthetic.csv")}
VALUES = ["overall_d", "f1_d", "f2_d", "go_d", "sl1f", "slgo", "sl1f_d", "slgo_d", "overall_pct", "f1_pct",
          "sl1f_pct", "price_local_pct", "code", "consignor", "public_from", "sire_key", "year"]


@lru_cache(maxsize=2)
def _breezes(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        log.warning("juv_breeze: no breezes at %s; every reading missing", path)
        return None
    t = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
    t["public_from"] = pd.to_datetime(t["public_from"], errors="coerce")
    t["foaled"] = pd.to_numeric(t["foaled"], errors="coerce")
    return t.dropna(subset=["public_from", "foaled"])


def _per_row(df: pd.DataFrame, juv: np.ndarray, br: pd.DataFrame | None) -> pd.DataFrame:
    """Each juvenile row's latest breeze public before its race (dam, foaling year and, where both name one, sire)."""
    out = pd.DataFrame(index=df.index, columns=VALUES, dtype=object)
    if br is None or not juv.any():
        return out
    rd = pd.to_datetime(df["race_date"], errors="coerce")
    q = pd.DataFrame({"row": df.index[juv], "dam_key": df.loc[juv, "dam"].map(dam_key).to_numpy(),
                      "sire_r": df.loc[juv, "stallion"].map(dam_key).to_numpy(),
                      "foaled": (rd[juv].dt.year - pd.to_numeric(df.loc[juv, "horse_age"], errors="coerce")).to_numpy(
                          dtype=float),
                      "race_date": rd[juv].to_numpy()})
    q = q[q["dam_key"] != ""]
    m = q.merge(br, on=["dam_key", "foaled"], how="inner")
    m = m[((m["sire_key"].fillna("") == "") | (m["sire_r"] == "") | (m["sire_key"] == m["sire_r"]))
          & (m["public_from"] <= m["race_date"])]
    if m.empty:
        return out
    m = m.sort_values(["row", "public_from", "code"], kind="mergesort")
    last = m.groupby("row", sort=False).tail(1).set_index("row")
    for c in VALUES:
        out.loc[last.index, c] = last[c]
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    rec = _per_row(df, juv, _breezes(BREEZE_PATH))
    f = lambda c: pd.to_numeric(rec[c], errors="coerce").to_numpy(dtype=float)   # noqa: E731
    t = lambda c: rec[c].fillna("").astype(str).to_numpy()                       # noqa: E731
    known = rec["public_from"].notna().to_numpy()
    cols: dict[str, np.ndarray] = {"bz_known": np.where(juv, known.astype(float), np.nan)}
    for src, dst in (("overall_d", "bz_overall_d"), ("f1_d", "bz_f1_d"), ("f2_d", "bz_f2_d"), ("go_d", "bz_go_d"),
                     ("sl1f", "bz_sl1f"), ("slgo", "bz_slgo"), ("sl1f_d", "bz_sl1f_d"), ("slgo_d", "bz_slgo_d"),
                     ("overall_pct", "bz_time_pct"), ("f1_pct", "bz_f1_pct"), ("sl1f_pct", "bz_sl_pct"),
                     ("price_local_pct", "bz_price_pct")):
        cols[dst] = f(src)
    cols["bz_best_f_d"] = np.fmin(cols["bz_f1_d"], cols["bz_f2_d"])
    cols["bz_time_vs_price"] = cols["bz_time_pct"] - cols["bz_price_pct"]
    rd = pd.to_datetime(df["race_date"], errors="coerce")
    cols["bz_days_since"] = (rd - pd.to_datetime(rec["public_from"], errors="coerce")).dt.days.to_numpy(dtype=float)

    day = day_index(df)
    o = outcomes(df)
    has = juv & known
    zero = np.zeros(len(df), dtype=np.int64)

    # the sire's breezers' times at earlier sales: the sheet's own rows, each public from its date (card-safe)
    sire = codes(df["stallion"].map(dam_key))
    br = _breezes(BREEZE_PATH)
    cols["bz_sire_time_d"] = np.full(len(df), np.nan)
    if br is not None and len(br):
        h = br.dropna(subset=["overall_d"])
        sk = pd.Series(df["stallion"].map(dam_key).to_numpy())
        # history rows: breezes on their public day; queries: the race day. One shared code space for the sires.
        allk = pd.Index(pd.unique(pd.concat([h["sire_key"].fillna(""), sk], ignore_index=True)))
        hk = allk.get_indexer(h["sire_key"].fillna(""))
        qk = np.where(juv & (sk.to_numpy() != ""), allk.get_indexer(sk), -1)
        base = pd.Timestamp("1990-01-01")
        hd = ((h["public_from"] - base).dt.days).to_numpy(dtype=np.int64)
        qd = ((rd - base).dt.days).fillna(-1).to_numpy(dtype=np.int64)
        m_, _ = asof_decayed_mean(np.where(h["sire_key"].fillna("").to_numpy() != "", hk, -1), hd,
                                  h["overall_d"].to_numpy(float), qk, qd)
        cols["bz_sire_time_d"] = m_

    def record(key):
        k = np.where(has, key, -1)
        prior = level_mean(zero, has, o["lbsc"], day, np.where(has, 0, -1), HALFLIFE)
        v, _ = cell_mean(key, has, o["lbsc"], day, k, prior, K, HALFLIFE)
        return v

    cols["bz_consignor_lbsc"] = record(codes(t("consignor")))
    cols["bz_code_lbsc"] = record(codes(t("code")))
    band = np.where(np.isfinite(cols["bz_time_pct"]), np.minimum(np.floor(cols["bz_time_pct"] * 5), 4), np.nan)
    cols["bz_band_lbsc"] = record(codes(np.where(np.isfinite(band), band.astype(str), "")))

    race = pd.factorize(race_key(df))[0]
    od = np.where(has, cols["bz_overall_d"], np.nan)
    cols["bz_vs_field"] = od - pd.Series(od).groupby(race).transform("mean").to_numpy()
    cols["bz_share_field"] = pd.Series(np.where(juv, known.astype(float), np.nan)).groupby(race).transform(
        "mean").to_numpy()

    keep = {c: has for c in FEATURES}
    keep["bz_known"] = keep["bz_share_field"] = keep["bz_sire_time_d"] = juv
    new = pd.DataFrame({c: np.where(keep[c], np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES},
                       index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

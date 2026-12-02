"""The breeze-up juvenile rating: one figure for how well a two-year-old breezed, against its own sale's breezers
(2yo model).

The owner's ask (2 Dec 2026): "create a composite breeze-up juvenile rating". The breezes are the owner's breeze
benchmark sheet (juvenile/sources/breeze.py), each public from the month after its sale. Five readings, each as a
PERCENTILE within the breeze's own sale and year (so a quick or slow sale day reads fairly, and the sheet's own
currency or timing conventions cancel), blended with weights fixed before any test (not fitted, so the rating
cannot learn the outcome it is later judged on):

    0.30  overall time against the sale's median          (lower is quicker)
    0.25  the quicker of the two timed furlongs            (lower is quicker)
    0.20  furlong stride length                            (longer is better)
    0.15  gallop-out time against the sale's median        (lower is quicker)
    0.10  gallop-out stride length                         (longer is better)

A reading the sheet does not carry for that horse is left out and the rest renormalise; below half the weight
there is no rating (a breeze with only a stride figure is not a breeze rating).

    bzr_rating     the blend, 0-100 (100 = the best breeze at its sale that year on every reading)
    bzr_cover      the share of the weight it rests on
    bzr_vs_field   bzr_rating less the race's mean among its breezers
    bzr_pct        its rank among the race's breezers (1 = the best breeze in the race)
    bzr_sire       the mean rating of the sire's breezers at earlier sales (how his stock breeze)
    bzr_consignor  the mean rating of the consignor's breezers at earlier sales (how its draft breezes)
    bzr_band_lbsc  how earlier breezers in the same fifth of the rating have run at two (race-centred pounds
                   beaten, the owner's rule of 18 Nov 2026), shrunk to all breezers

Juvenile rows with a public breeze only (bzr_sire also on any juvenile whose sire has breezers on record).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_juvenile, level_mean, outcomes
from juvenile.sources.sale_lots import dam_key
from model.blocks import juv_breeze as _bz
from model.race_shape import asof_decayed_mean, day_index, race_key

FEATURES = ["bzr_rating", "bzr_cover", "bzr_vs_field", "bzr_pct", "bzr_sire", "bzr_consignor", "bzr_band_lbsc"]
POST_RACE: set[str] = set()
READS = list(_bz.READS)
JUV_AGE = 2
K = 20.0
HALFLIFE = 730.0
MIN_COVER = 0.5
# (reading, weight, True where a HIGHER raw value is better)
WEIGHTS = (("overall_d", 0.30, False), ("best_f_d", 0.25, False), ("sl1f", 0.20, True), ("go_d", 0.15, False),
           ("slgo", 0.10, True))
BREEZE_PATH = _bz.BREEZE_PATH
TEST_REACH = {"JUV_AGE": 3, "BREEZE_PATH": _bz.TEST_REACH["BREEZE_PATH"]}
_BASE = pd.Timestamp("1990-01-01")


def rate_table(br: pd.DataFrame) -> pd.DataFrame:
    """The sheet with each breeze's rating and cover: percentiles within (sale code, year), fixed-weight blend."""
    t = br.copy()
    t["best_f_d"] = np.fmin(pd.to_numeric(t["f1_d"], errors="coerce"), pd.to_numeric(t["f2_d"], errors="coerce"))
    num = np.zeros(len(t))
    wsum = np.zeros(len(t))
    for col, w, higher in WEIGHTS:
        x = pd.to_numeric(t[col], errors="coerce")
        p = x.groupby([t["code"], t["year"]]).rank(pct=True, ascending=higher, method="average").to_numpy()
        # a sale whose reading has one value carries no ranking information
        n = x.notna().groupby([t["code"], t["year"]]).transform("sum").to_numpy()
        ok = np.isfinite(p) & (n > 1)
        num += np.where(ok, w * p, 0.0)
        wsum += np.where(ok, w, 0.0)
    total = sum(w for _, w, _ in WEIGHTS)
    with np.errstate(invalid="ignore", divide="ignore"):
        t["bzr"] = np.where(wsum / total >= MIN_COVER, np.round(100.0 * num / wsum, 10), np.nan)
    t["bzr_cover"] = wsum / total
    return t


def _latest(df: pd.DataFrame, juv: np.ndarray, t: pd.DataFrame) -> pd.DataFrame:
    """Each juvenile row's latest breeze public before its race (juv_breeze's own matching rule)."""
    out = pd.DataFrame(index=df.index, columns=["bzr", "bzr_cover", "consignor", "public_from"], dtype=object)
    rd = pd.to_datetime(df["race_date"], errors="coerce")
    q = pd.DataFrame({"row": df.index[juv], "dam_key": df.loc[juv, "dam"].map(dam_key).to_numpy(),
                      "sire_r": df.loc[juv, "stallion"].map(dam_key).to_numpy(),
                      "foaled": (rd[juv].dt.year - pd.to_numeric(df.loc[juv, "horse_age"], errors="coerce")).to_numpy(
                          dtype=float),
                      "race_date": rd[juv].to_numpy()})
    q = q[q["dam_key"] != ""]
    m = q.merge(t, on=["dam_key", "foaled"], how="inner")
    m = m[((m["sire_key"].fillna("") == "") | (m["sire_r"] == "") | (m["sire_key"] == m["sire_r"]))
          & (m["public_from"] <= m["race_date"])]
    if m.empty:
        return out
    m = m.sort_values(["row", "public_from", "code"], kind="mergesort")
    last = m.groupby("row", sort=False).tail(1).set_index("row")
    for c in out.columns:
        out.loc[last.index, c] = last[c]
    return out


def _history_mean(t: pd.DataFrame, hist_key: str, q_keys: np.ndarray, q_days: np.ndarray) -> np.ndarray:
    """The mean rating of the sheet's breezes sharing a key, public strictly before each query day (card-safe)."""
    h = t.dropna(subset=["bzr"])
    hk_txt = h[hist_key].fillna("").astype(str)
    allk = pd.Index(pd.unique(pd.concat([hk_txt, pd.Series(q_keys)], ignore_index=True)))
    hk = np.where(hk_txt.to_numpy() != "", allk.get_indexer(hk_txt), -1)
    qk = np.where(q_keys != "", allk.get_indexer(q_keys), -1)
    hd = (h["public_from"] - _BASE).dt.days.to_numpy(dtype=np.int64)
    m, _ = asof_decayed_mean(hk, hd, h["bzr"].to_numpy(float), qk, q_days)
    return m


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    br = _bz._breezes(BREEZE_PATH)
    n_rows = len(df)
    cols = {c: np.full(n_rows, np.nan) for c in FEATURES}
    if br is None or not len(br):
        new = pd.DataFrame(cols, index=df.index)
        return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)
    t = rate_table(br)
    rec = _latest(df, juv, t)
    rating = pd.to_numeric(rec["bzr"], errors="coerce").to_numpy(float)
    has = juv & np.isfinite(rating)
    cols["bzr_rating"] = rating
    cols["bzr_cover"] = pd.to_numeric(rec["bzr_cover"], errors="coerce").to_numpy(float)

    race = pd.factorize(race_key(df))[0]
    r = np.where(has, rating, np.nan)
    cols["bzr_vs_field"] = r - pd.Series(r).groupby(race).transform("mean").to_numpy()
    cols["bzr_pct"] = pd.Series(r).groupby(race).rank(ascending=False, pct=True).to_numpy()

    rd = pd.to_datetime(df["race_date"], errors="coerce")
    qd = (rd - _BASE).dt.days.fillna(-1).to_numpy(dtype=np.int64)
    sire = df["stallion"].map(dam_key).fillna("").astype(str).to_numpy()
    cols["bzr_sire"] = _history_mean(t, "sire_key", np.where(juv, sire, ""), qd)
    cons = rec["consignor"].fillna("").astype(str).to_numpy()
    cols["bzr_consignor"] = _history_mean(t, "consignor", np.where(has, cons, ""), qd)

    day = day_index(df)
    o = outcomes(df)
    band = np.where(np.isfinite(r), np.minimum(np.floor(r / 20.0), 4), np.nan)
    bk = codes(np.where(np.isfinite(band), band.astype(str), ""))
    zero = np.zeros(n_rows, dtype=np.int64)
    prior = level_mean(zero, has, o["lbsc"], day, np.where(has, 0, -1), HALFLIFE)
    cols["bzr_band_lbsc"], _ = cell_mean(bk, has, o["lbsc"], day, np.where(has, bk, -1), prior, K, HALFLIFE)

    keep = {c: has for c in FEATURES}
    keep["bzr_sire"] = juv
    new = pd.DataFrame({c: np.where(keep[c], np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES},
                       index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

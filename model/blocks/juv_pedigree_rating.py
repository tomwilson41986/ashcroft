"""The pedigree juvenile rating: one figure for how well a horse is bred to run as a two-year-old (2yo model).

The owner's ask (1 Dec 2026): "create a composite pedigree juvenile rating". Seven pedigree records of two-year-old
runs on earlier days only, each shrunk toward the average two-year-old (a sire or dam with few juveniles reads near
average; a dam's record is her other foals only, never the horse), are standardised across the day's two-year-old
runners and blended with weights fixed before any test (not fitted, so the rating cannot learn the outcome it is
later judged on):

    0.30  the sire's two-year-olds, race-centred pounds beaten (the primary outcome, owner's rule of 18 Nov 2026)
    0.20  the dam's other foals at two, pounds beaten
    0.15  the sire's two-year-olds first time out, pounds beaten (bred to be ready)
    0.10  the sire's two-year-olds' step between consecutive runs, pounds (bred to improve)
    0.10  the damsire's two-year-olds, pounds beaten
    0.10  the sire's two-year-olds, normalised finishing position (a second measure beside the pounds)
    0.05  the sire's two-year-olds, won less the Betfair SP's chance (A/E: does the market underrate his stock)

    pjr_rating     the blend, in standard deviations of the day's two-year-old runners (0 = average)
    pjr_recent     the same with the sire's records on a 120-day half-life (his juveniles this season)
    pjr_fto        a debut blend: sire 0.5, dam 0.3, damsire 0.2, each first time out, pounds beaten, standardised
    pjr_pct        its percentile among the day's two-year-old runners (1 = best bred)
    pjr_vs_field   pjr_rating less the mean of the race's other runners
    pjr_lbs        the pounds-beaten components alone, in pounds (sire 0.5, dam 1/3, damsire 1/6)
    pjr_n_sire     the sire's effective two-year-old runs behind it
    pjr_n_dam      the dam's other foals' effective runs at two

Card readings of earlier days' results. Juvenile rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, outcomes
from juvenile.sources.sale_lots import dam_key
from model.blocks.juv_pedigree import _excl
from model.blocks.juv_trainer_imp import _horse_history
from model.freshness_features import _Days
from model.race_shape import day_index, race_key
from model.shrinkage import shrunk_mean

FEATURES = ["pjr_rating", "pjr_recent", "pjr_fto", "pjr_pct", "pjr_vs_field", "pjr_lbs", "pjr_n_sire", "pjr_n_dam"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "stallion", "dam",
         "dam_stallion", "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "LB",
         "official_rating"]
JUV_AGE = 2
DEBUT_RUNS = 0
K = 30.0
K_DAM = 5.0
HALFLIFE = 730.0
RECENT_HALFLIFE = 120.0
WEIGHTS = {"sire_lbsc": 0.30, "dam_lbsc": 0.20, "sire_fto": 0.15, "sire_step": 0.10, "ds_lbsc": 0.10,
           "sire_nfp": 0.10, "sire_ae": 0.05}
FTO_WEIGHTS = {"sire_fto": 0.5, "dam_fto": 0.3, "ds_fto": 0.2}
LBS_WEIGHTS = {"sire_lbsc": 0.5, "dam_lbsc": 1 / 3, "ds_lbsc": 1 / 6}
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4}


def _components(df, juv, deb, day, o, step, sire_halflife):
    zero = np.zeros(len(df), dtype=np.int64)
    zq = np.where(juv, 0, -1)

    def pop(hist, v):
        return level_mean(zero, hist, v, day, zq, HALFLIFE)

    sire_name = df["stallion"].map(dam_key)
    s = codes(sire_name)
    sq = np.where(juv, s, -1)
    ds = codes(df["dam_stallion"].map(dam_key))
    dsq = np.where(juv, ds, -1)
    dam_name = df["dam"].map(dam_key)
    d, dh = codes(dam_name), codes(dam_name, df["horse_name"])
    c, n = {}, {}
    c["sire_lbsc"], n["sire"] = cell_mean(s, juv, o["lbsc"], day, sq, pop(juv, o["lbsc"]), K, sire_halflife)
    c["sire_fto"], _ = cell_mean(s, deb, o["lbsc"], day, sq, pop(deb, o["lbsc"]), K, sire_halflife)
    c["sire_step"], _ = cell_mean(s, juv, step, day, sq, pop(juv, step), K, sire_halflife)
    c["sire_nfp"], _ = cell_mean(s, juv, o["nfp"], day, sq, pop(juv, o["nfp"]), K, sire_halflife)
    c["sire_ae"], _ = cell_mean(s, juv, o["ae"], day, sq, pop(juv, o["ae"]), K, sire_halflife)
    c["ds_lbsc"], _ = cell_mean(ds, juv, o["lbsc"], day, dsq, pop(juv, o["lbsc"]), K, HALFLIFE)
    c["ds_fto"], _ = cell_mean(ds, deb, o["lbsc"], day, dsq, pop(deb, o["lbsc"]), K, HALFLIFE)
    m, n["dam"] = _excl(d, dh, juv, o["lbsc"], day, HALFLIFE)
    c["dam_lbsc"] = shrunk_mean(np.nan_to_num(m) * n["dam"], n["dam"], pop(juv, o["lbsc"]), K_DAM)
    m, nf = _excl(d, dh, deb, o["lbsc"], day, HALFLIFE)
    c["dam_fto"] = shrunk_mean(np.nan_to_num(m) * nf, nf, pop(deb, o["lbsc"]), K_DAM)
    return c, n


def _blend(c: dict, weights: dict, juv: np.ndarray, day: np.ndarray, horse: np.ndarray) -> np.ndarray:
    """Standardise each component across the day's two-year-old runners (one value a horse a day), then blend.
    A component with no reading (no prior yet) counts as average."""
    key = pd.DataFrame({"day": day})
    out = np.zeros(len(day))
    for name, w in weights.items():
        v = pd.Series(np.where(juv, c[name], np.nan))
        one = pd.DataFrame({"day": day, "h": horse, "v": v}).dropna().drop_duplicates(["day", "h"])
        stats = one.groupby("day")["v"].agg(["mean", "std"])
        mu = key["day"].map(stats["mean"]).to_numpy(float)
        sd = key["day"].map(stats["std"]).to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            # a spread under 1e-9 is no spread: identical values give 0 or 1e-16 by summation order
            z = np.where(sd > 1e-9, (v.to_numpy(float) - mu) / sd, 0.0)
        out = out + w * np.nan_to_num(z)
    # rounded: the day's mean and spread are sums whose last bit follows the row order, which would flip the
    # ranks of tied ratings (tests/test_feature_blocks.py row-order test); any real difference is far larger
    return np.where(juv, np.round(out, 10), np.nan)


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    o = outcomes(df)
    horse = codes(df["horse_name"])
    H = _Days(horse, day)
    b, p1, _, _, _ = _horse_history(H, o["lbsc"])
    step = np.where(juv, H.to_rows(b - p1), np.nan)                 # post-race: history only

    c, n = _components(df, juv, deb, day, o, step, HALFLIFE)
    rating = _blend(c, WEIGHTS, juv, day, horse)
    cr, _ = _components(df, juv, deb, day, o, step, RECENT_HALFLIFE)
    recent = _blend(cr, WEIGHTS, juv, day, horse)
    fto = _blend(c, FTO_WEIGHTS, juv, day, horse)
    lbs = sum(w * np.asarray(c[k], dtype=float) for k, w in LBS_WEIGHTS.items())

    one = pd.DataFrame({"day": day, "h": horse, "r": rating}).dropna().drop_duplicates(["day", "h"])
    one["pct"] = one.groupby("day")["r"].rank(pct=True)
    pct = pd.DataFrame({"day": day, "h": horse}).merge(one[["day", "h", "pct"]], on=["day", "h"], how="left")["pct"]

    rk = race_key(df).to_numpy()
    sr = pd.Series(rating)
    tot = sr.groupby(rk).transform("sum").to_numpy()
    cnt = sr.notna().groupby(rk).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        others = np.where(cnt > 1, (tot - np.nan_to_num(rating)) / (cnt - np.isfinite(rating)), np.nan)
    cols = {"pjr_rating": rating, "pjr_recent": recent, "pjr_fto": fto, "pjr_pct": pct.to_numpy(float),
            "pjr_vs_field": rating - others, "pjr_lbs": lbs, "pjr_n_sire": n["sire"], "pjr_n_dam": n["dam"]}
    new = pd.DataFrame({k: np.where(juv, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

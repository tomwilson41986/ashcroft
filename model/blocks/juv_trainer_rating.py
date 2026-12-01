"""The trainer juvenile rating: one figure for how good a yard is with two-year-olds (2yo model).

The owner's ask (1 Dec 2026): "create a composite 'trainer juvenile rating' - how good the trainer is with 2yos".
Five records of the yard's two-year-olds on earlier days only, each shrunk toward the average yard with the weight
of K runs (a yard with few juveniles reads near average), are standardised across the yards with a two-year-old
runner that day and blended with weights fixed before any test (not fitted, so the rating cannot learn the outcome
it is later judged on):

    0.35  race-centred pounds beaten, every two-year-old run (the primary outcome, owner's rule of 18 Nov 2026)
    0.20  won less the Betfair SP's chance (A/E: does the yard beat the market with juveniles)
    0.15  pounds beaten first time out (are they ready to run)
    0.15  the step between consecutive runs in pounds beaten (do they improve)
    0.15  normalised finishing position (a second measure of placing, beside the pounds)

    tjr_rating     the blend, in standard deviations of yards (0 = the average yard with juveniles that day)
    tjr_recent     the same on a half-life of 120 days (the yard's juveniles this season)
    tjr_pct        its percentile among the yards with a two-year-old runner that day (1 = best)
    tjr_vs_field   tjr_rating less the mean of the other runners' yards in the race
    tjr_lbs        the pounds-beaten component alone, in pounds (the rating's anchor in racing units)
    tjr_n          the effective two-year-old runs behind it

Card readings of earlier days' results. Juvenile rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_debut, is_juvenile, outcomes
from model.freshness_features import _Days
from model.race_shape import day_index, race_key

FEATURES = ["tjr_rating", "tjr_recent", "tjr_pct", "tjr_vs_field", "tjr_lbs", "tjr_n"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "trainer",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "LB", "official_rating"]
JUV_AGE = 2
DEBUT_RUNS = 0
K = 20.0
HALFLIFE = 730.0
RECENT_HALFLIFE = 120.0
WEIGHTS = {"lbsc": 0.35, "ae": 0.20, "fto": 0.15, "step": 0.15, "nfp": 0.15}
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4}


def _components(df, juv, deb, day, o, halflife):
    tr = codes(df["trainer"])
    tq = np.where(juv, tr, -1)
    H = _Days(codes(df["horse_name"]), day)
    b = H.per_block(o["lbsc"])
    step = H.to_rows(b - np.where(H.prev >= 0, b[np.clip(H.prev, 0, None)], np.nan))
    c = {}
    c["lbsc"], n = cell_mean(tr, juv, o["lbsc"], day, tq, 0.0, K, halflife)
    c["ae"], _ = cell_mean(tr, juv, o["ae"], day, tq, 0.0, K, halflife)
    c["fto"], _ = cell_mean(tr, deb, o["lbsc"], day, tq, 0.0, K, halflife)
    c["step"], _ = cell_mean(tr, juv, step, day, tq, 0.0, K, halflife)
    c["nfp"], _ = cell_mean(tr, juv, o["nfp"], day, tq, 0.5, K, halflife)
    return c, n, tr


def _blend(c: dict, juv: np.ndarray, day: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Standardise each component across the day's yards (one value a yard a day), then the fixed blend."""
    key = pd.DataFrame({"day": day, "tr": tr})
    out = np.zeros(len(day))
    for name, w in WEIGHTS.items():
        v = pd.Series(np.where(juv, c[name], np.nan))
        yard = pd.DataFrame({"day": day, "tr": tr, "v": v}).dropna().drop_duplicates(["day", "tr"])
        stats = yard.groupby("day")["v"].agg(["mean", "std"])
        mu = key["day"].map(stats["mean"]).to_numpy(float)
        sd = key["day"].map(stats["std"]).to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(sd > 0, (v.to_numpy(float) - mu) / sd, 0.0)
        out = out + w * np.nan_to_num(z)
    return np.where(juv, out, np.nan)


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    o = outcomes(df)
    c, n, tr = _components(df, juv, deb, day, o, HALFLIFE)
    rating = _blend(c, juv, day, tr)
    cr, _, _ = _components(df, juv, deb, day, o, RECENT_HALFLIFE)
    recent = _blend(cr, juv, day, tr)

    yard = pd.DataFrame({"day": day, "tr": tr, "r": rating}).dropna().drop_duplicates(["day", "tr"])
    yard["pct"] = yard.groupby("day")["r"].rank(pct=True)
    pct = pd.DataFrame({"day": day, "tr": tr}).merge(yard[["day", "tr", "pct"]], on=["day", "tr"], how="left")["pct"]

    rk = race_key(df).to_numpy()
    s = pd.Series(rating)
    tot = s.groupby(rk).transform("sum").to_numpy()
    cnt = s.notna().groupby(rk).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        others = np.where(cnt > 1, (tot - np.nan_to_num(rating)) / (cnt - np.isfinite(rating)), np.nan)
    cols = {"tjr_rating": rating, "tjr_recent": recent, "tjr_pct": pct.to_numpy(float),
            "tjr_vs_field": rating - others, "tjr_lbs": c["lbsc"], "tjr_n": n}
    new = pd.DataFrame({k: np.where(juv, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

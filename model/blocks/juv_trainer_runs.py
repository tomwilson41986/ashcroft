"""A yard's two-year-olds by run number: first time out, second, third, fourth, fifth and later (2yo model).

The owner's ask (1 Dec 2026): "Trainer records FTO, 2ndTO, 3rdTO, etc - all metrics including normalised finpos,
normalised lengths beaten, ratings improvement". Over the yard's two-year-old runs on earlier days only (half-life
two years), at each run number k = 1..5 (5 = fifth and later):

    tn_k{k}_lbsc   race-centred pounds beaten (the primary outcome), shrunk to all yards' level at that k
    tn_k{k}_nfp    normalised finishing position (1 won, 0 last)
    tn_k{k}_perf   the rating-scale performance figure (official rating less pounds beaten; missing unrated)
    tn_k{k}_ae     won less the Betfair SP's chance (actual vs expected)
    tn_k{k}_win    won
    tn_now_*       the same five at this horse's own run number today (one column whatever k)
    tn_dperf_k{k}  the yard's runners' performance figure at run k less their own at run k-1 (ratings improvement)
    tn_orc_now     the yard's runners' official-rating change at this run number (the handicapper's move)
    tn_orc_self    this horse's own rating change since its previous rated run (a card fact)
    tn_k1_n, tn_now_n   the effective runs behind the first-time-out and the own-run-number readings

Juvenile rows only (horse_age == JUV_AGE), from the yard's juvenile history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_juvenile, level_mean, num, outcomes, run_no
from model.freshness_features import _Days
from model.race_shape import day_index

KS = (1, 2, 3, 4, 5)
METRICS = ("lbsc", "nfp", "perf", "ae", "win")
FEATURES = ([f"tn_k{k}_{m}" for k in KS for m in METRICS] + [f"tn_now_{m}" for m in METRICS]
            + [f"tn_dperf_k{k}" for k in KS[1:]] + ["tn_orc_now", "tn_orc_self", "tn_k1_n", "tn_now_n"])
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "trainer", "official_rating",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "LB", "median_or"]
JUV_AGE = 2
RUN_DIV = 1
K = 20.0
HALFLIFE = 730.0
TEST_REACH = {"JUV_AGE": 3, "RUN_DIV": 2}


def _horse_steps(df: pd.DataFrame, day: np.ndarray, perf: np.ndarray, rating: np.ndarray):
    """Per row: the horse's performance figure less its previous run's, and its rating less its previous rated
    run's (earlier days only; the latter is known before the race)."""
    H = _Days(codes(df["horse_name"]), day)
    p = H.per_block(perf)
    prev_p = np.where(H.prev >= 0, p[np.clip(H.prev, 0, None)], np.nan)
    r = H.per_block(rating)
    # the last earlier block with a rating
    has = np.isfinite(r)
    last = H.last_before(has)
    prev_r = np.where(last >= 0, r[np.clip(last, 0, None)], np.nan)
    return H.to_rows(p - prev_p), H.to_rows(r - prev_r)


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    day = day_index(df)
    o = outcomes(df)
    vals = {"lbsc": o["lbsc"], "nfp": o["nfp"], "perf": o["perf"], "ae": o["ae"], "win": o["won"]}
    k = run_no(df, div=RUN_DIV)
    tr = codes(df["trainer"])
    tq = np.where(juv, tr, -1)
    allq = np.where(juv, 0, -1)
    rating = num(df, "official_rating")
    rating = np.where(rating > 0, rating, np.nan)
    dperf, orc = _horse_steps(df, day, o["perf"], rating)

    cols = {}
    for kk in KS:
        hist = juv & (k == kk)
        for m in METRICS:
            prior = level_mean(np.zeros(len(df), dtype=np.int64), hist, vals[m], day, allq, HALFLIFE)
            cols[f"tn_k{kk}_{m}"], n = cell_mean(tr, hist, vals[m], day, tq, prior, K, HALFLIFE)
            if kk == 1 and m == "lbsc":
                cols["tn_k1_n"] = n
        if kk > 1:
            prior = level_mean(np.zeros(len(df), dtype=np.int64), hist, dperf, day, allq, HALFLIFE)
            cols[f"tn_dperf_k{kk}"], _ = cell_mean(tr, hist, dperf, day, tq, prior, K, HALFLIFE)

    # the same at this horse's own run number: the trainer x k cell, shrunk to all yards at that k
    kc = codes(df["trainer"], k)
    kq = np.where(juv, kc, -1)
    allk = np.where(juv & np.isfinite(k), np.nan_to_num(k).astype(np.int64), -1)
    for m in METRICS:
        prior = level_mean(np.where(np.isfinite(k), np.nan_to_num(k).astype(np.int64), -1), juv, vals[m], day,
                           allk, HALFLIFE)
        cols[f"tn_now_{m}"], n = cell_mean(kc, juv, vals[m], day, kq, prior, K, HALFLIFE)
        if m == "lbsc":
            cols["tn_now_n"] = n
    cols["tn_orc_now"], _ = cell_mean(kc, juv, orc, day, kq, 0.0, K, HALFLIFE)
    cols["tn_orc_self"] = orc

    new = pd.DataFrame({c: np.where(juv, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

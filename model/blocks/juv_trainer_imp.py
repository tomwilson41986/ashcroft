"""How a yard's two-year-olds improve between runs, split by sire and family, by training cycle, and where the
horse is in its own form cycle (2yo model).

The owner's ask (1 Dec 2026): "Improvement - trainer improvement between runs, trainer improvement by sire, trainer
improvement by dam, training cycles, form cycles". A step is a horse's run against its own previous run (pounds
beaten race-centred, normalised finishing position, performance figure); positive = better. Over two-year-old
steps on earlier days only (half-life two years), shrunk toward the level above with the weight of K steps:

    tim_next_dlbsc / tim_next_dnfp / tim_next_dperf
                         the yard's step into this run number (e.g. its second-time-out jump), shrunk to all yards
    tim_sire_dlbsc       the yard with this sire's two-year-olds
    tim_dam_dlbsc        the yard with this dam's produce
    tim_sireonly_dlbsc   the sire's two-year-olds, all yards
    tim_gap_dlbsc        the yard's step when it brings a two-year-old back in this band of days (training cycle:
                         14 or fewer, 15-28, 29-60, more than 60)
  the horse's form cycle (its own earlier runs; card-safe)
    tim_trend3_lbsc      its last run less its run three back, halved (slope over three runs), pounds
    tim_trend3_perf      the same on the performance figure
    tim_best_vs_last     its best pounds-beaten figure so far less its last
    tim_runs_since_best  runs since that best
    tim_peak_k           the run number at which the yard's two-year-olds run best (pounds beaten, earlier days)
    tim_to_peak          that run number less today's

Juvenile rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_juvenile, level_mean, num, outcomes, run_no
from juvenile.sources.sale_lots import dam_key
from model.freshness_features import _Days
from model.race_shape import day_index

FEATURES = ["tim_next_dlbsc", "tim_next_dnfp", "tim_next_dperf", "tim_sire_dlbsc", "tim_dam_dlbsc",
            "tim_sireonly_dlbsc", "tim_gap_dlbsc", "tim_trend3_lbsc", "tim_trend3_perf", "tim_best_vs_last",
            "tim_runs_since_best", "tim_peak_k", "tim_to_peak"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "trainer", "stallion", "dam",
         "days_since_lr", "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "LB",
         "official_rating"]
JUV_AGE = 2
RUN_DIV = 1
K = 15.0
HALFLIFE = 730.0
TEST_REACH = {"JUV_AGE": 3, "RUN_DIV": 2}


def _horse_history(H: _Days, v: np.ndarray):
    """Per block: the value of the previous block, the one three back, and the best and blocks-since-best over
    earlier blocks (the block itself never counts)."""
    b = H.per_block(v)
    idx = np.arange(len(b))
    prev1 = np.where(H.pos >= 1, b[np.clip(idx - 1, 0, None)], np.nan)
    prev3 = np.where(H.pos >= 3, b[np.clip(idx - 3, 0, None)], np.nan)
    best = np.full(len(b), np.nan)
    since = np.full(len(b), np.nan)
    cur_best, cur_at, key = np.nan, -1, None
    for i in range(len(b)):
        if H.key[i] != key:
            key, cur_best, cur_at = H.key[i], np.nan, -1
        if cur_at >= 0:
            best[i] = cur_best
            since[i] = H.pos[i] - cur_at
        if np.isfinite(b[i]) and (not np.isfinite(cur_best) or b[i] > cur_best):
            cur_best, cur_at = b[i], H.pos[i]
    return b, prev1, prev3, best, since


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    day = day_index(df)
    o = outcomes(df)
    H = _Days(codes(df["horse_name"]), day)
    steps = {}
    for m in ("lbsc", "nfp", "perf"):
        b, p1, p3, best, since = _horse_history(H, o[m])
        steps[m] = H.to_rows(b - p1)                     # post-race: this run's step, history only
        if m == "lbsc":
            trend_l = H.to_rows((p1 - p3) / 2.0)          # card-safe: earlier runs only
            best_vs_last = H.to_rows(best - p1)
            runs_since = H.to_rows(since)
        if m == "perf":
            trend_p = H.to_rows((p1 - p3) / 2.0)

    k = run_no(df, div=RUN_DIV)
    kk = np.where(np.isfinite(k), np.nan_to_num(k).astype(np.int64), -1)
    kq = np.where(juv, kk, -1)
    tk = codes(df["trainer"], k)
    tkq = np.where(juv, tk, -1)
    cols = {}
    for m, name in (("lbsc", "tim_next_dlbsc"), ("nfp", "tim_next_dnfp"), ("perf", "tim_next_dperf")):
        prior = level_mean(kk, juv, steps[m], day, kq, HALFLIFE)
        cols[name], _ = cell_mean(tk, juv, steps[m], day, tkq, prior, K, HALFLIFE)

    tr = codes(df["trainer"])
    t_step, _ = cell_mean(tr, juv, steps["lbsc"], day, np.where(juv, tr, -1), 0.0, K, HALFLIFE)
    sire = df["stallion"].map(dam_key)
    for key, name, prior in ((codes(df["trainer"], sire), "tim_sire_dlbsc", t_step),
                             (codes(df["trainer"], df["dam"].map(dam_key)), "tim_dam_dlbsc", t_step),
                             (codes(sire), "tim_sireonly_dlbsc", 0.0)):
        cols[name], _ = cell_mean(key, juv, steps["lbsc"], day, np.where(juv, key, -1), prior, K, HALFLIFE)
    gap = num(df, "days_since_lr")
    band = np.select([gap <= 14, gap <= 28, gap <= 60, gap > 60], ["a", "b", "c", "d"], default="")
    tb = codes(df["trainer"], band)
    cols["tim_gap_dlbsc"], _ = cell_mean(tb, juv, steps["lbsc"], day, np.where(juv, tb, -1), t_step, K, HALFLIFE)

    cols["tim_trend3_lbsc"], cols["tim_trend3_perf"] = trend_l, trend_p
    cols["tim_best_vs_last"], cols["tim_runs_since_best"] = best_vs_last, runs_since

    # the run number at which the yard's two-year-olds run best (shrunk to all yards at each run number)
    tq = np.where(juv, tr, -1)
    by_k = []
    for r in (1, 2, 3, 4, 5):
        hist = juv & (k == r)
        prior = level_mean(np.zeros(len(df), dtype=np.int64), hist, o["lbsc"], day, np.where(juv, 0, -1), HALFLIFE)
        v, _ = cell_mean(tr, hist, o["lbsc"], day, tq, prior, K, HALFLIFE)
        by_k.append(v)
    m = np.vstack(by_k)
    ok = np.isfinite(m).any(axis=0)
    peak = np.where(ok, np.nanargmax(np.where(np.isfinite(m), m, -np.inf), axis=0) + 1.0, np.nan)
    cols["tim_peak_k"] = peak
    cols["tim_to_peak"] = peak - k

    new = pd.DataFrame({c: np.where(juv, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

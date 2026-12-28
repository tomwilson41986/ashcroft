"""The market-rating block (rt_): each past Betfair price restated for the strength of the field it was set in.

US review of 24 Dec 2026 (reports/us_model_tourney_review_1224.md). M0 reads a horse's past prices raw (h_last_lp,
h_mean3_lp, ... : the log of its share of the market). A 20% chance against five weak rivals and a 20% chance against
five strong ones look the same to it. This block carries one rating a horse, on the log-chance scale:

    performance in a race = log p - mean(log p of the field) + mean(prior rating of the field)

both means weighted by how much is known of each runner (w / (w + K0)), so a race's own level comes from the rivals
already rated. A horse's rating is the weighted mean of its past performances: each new run multiplies the weight of
the older ones by TAU, and all of it halves every HALF days. K0 runs of prior at 0 stand behind it. log p is floored at
-CAP: past that the BSP is mostly noise. A horse with no run held has rating 0 and weight 0 (rt_weight says so).

  rt_rating   the rating (TAU 0.6, half-life 120 days)
  rt_weight   the weight of the runs behind it (0 for an unrated horse)
  rt_c        rt_rating less the mean of the race's listed runners
  rt_lse      rt_rating less log(sum(exp(rating))) over the race: the log chance the ratings alone give
  rt_gap_top  the race's highest rating less this one (0 for the top-rated)
  rt_spread   the sd of the ratings in the race
  rt_fast     a short-memory rating (TAU 0.35, half-life 60 days)
  rt_slow     a long-memory rating (TAU 0.92, half-life 730 days)
  rt_result   as rt_rating, with the result added to the performance: + (won - p)
  rt_track_ae the horse's sum of (won - p) at today's track over (its runs there + TRACK_K)

POINT IN TIME. ctx["history"] is walked a day at a time: every row of day X is given its values before any price or
result of day X is read, so a row reads only days strictly before its own. The constants were chosen on races of
Jan-Sep 2025 and are fixed here. A name unseen for more than NEW_HORSE_DAYS starts again (au/features.py's rule).
Market memory only: it improves the forecast of the BSP and says nothing the BSP does not already hold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "rt_"
COLUMNS = ["rt_rating", "rt_weight", "rt_c", "rt_lse", "rt_gap_top", "rt_spread", "rt_fast", "rt_slow", "rt_result",
           "rt_track_ae"]
SOURCES: tuple = ()
KEYS = ["market_id", "selection_id"]

K0 = 0.1
CAP = 4.0
TRACK_K = 5.0
NEW_HORSE_DAYS = 1500
#: name -> (TAU, half-life in days, weight of won - p in the performance)
RATINGS = {"rt_rating": (0.6, 120.0, 0.0), "rt_fast": (0.35, 60.0, 0.0), "rt_slow": (0.92, 730.0, 0.0),
           "rt_result": (0.6, 120.0, 1.0)}


def _day(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s).to_numpy().astype("datetime64[D]").astype(np.int64)


def _runs(h: pd.DataFrame) -> pd.DataFrame:
    """The history rows that are runs: a BSP above 1, a 0/1 result, and p the BSP's share of its market."""
    bsp = pd.to_numeric(h["bsp"], errors="coerce").to_numpy(float)
    won = pd.to_numeric(h["won"], errors="coerce").to_numpy(float)
    ok = (bsp > 1) & np.isin(won, [0.0, 1.0])
    r = pd.DataFrame({"day": _day(h["meeting_date"]), "market_id": h["market_id"].to_numpy(),
                      "selection_id": h["selection_id"].to_numpy(), "horse": h["horse_norm"].to_numpy(),
                      "track": h["track"].to_numpy(), "won": won, "inv": 1.0 / np.where(ok, bsp, np.nan)})[ok]
    r["p"] = r["inv"] / r.groupby("market_id")["inv"].transform("sum")
    return r.sort_values(["day", "market_id", "selection_id"], kind="mergesort").reset_index(drop=True)


def _walk(day, horse, runs_day, runs_horse, market, lp, res, n_horses, tau, half, residuals: bool = False):
    """(rating, weight) for each asked row (sorted by day), then each day's runs folded in after it is priced. With
    ``residuals``, also each run's (rating taken into it, its weight, performance less that rating)."""
    S, W, last = np.zeros(n_horses), np.zeros(n_horses), np.full(n_horses, -10**9)
    rate, weight = np.zeros(len(day)), np.zeros(len(day))
    r_in, r_w, r_up = (np.zeros(len(runs_day)) for _ in range(3))
    decay = np.log(2.0) / half

    def state(h, t):
        gap = t - last[h]
        d = np.where(gap > NEW_HORSE_DAYS, 0.0, np.exp(-decay * np.minimum(gap, NEW_HORSE_DAYS + 1)))
        return S[h] * d, W[h] * d

    for t in np.union1d(day, runs_day):
        a, b = np.searchsorted(day, [t, t + 1])
        if b > a:
            s, w = state(horse[a:b], t)
            rate[a:b], weight[a:b] = s / (w + K0), w
        a, b = np.searchsorted(runs_day, [t, t + 1])
        if b > a:
            h = runs_horse[a:b]
            s, w = state(h, t)
            m = np.unique(market[a:b], return_inverse=True)[1]
            c = w / (w + K0) + 1e-3
            x, r, k = lp[a:b], s / (w + K0), np.bincount(m, c)
            level = (np.bincount(m, c * r) - np.bincount(m, c * x)) / k
            r_in[a:b], r_w[a:b], r_up[a:b] = r, w, x + level[m] - r
            S[h], W[h], last[h] = s * tau + x + level[m] + res[a:b], w * tau + 1.0, t
    return (rate, weight, (r_in, r_w, r_up)) if residuals else (rate, weight)


def _track_ae(day, horse, track, runs: pd.DataFrame) -> np.ndarray:
    """Sum of (won - p) at the track over earlier days / (runs there + TRACK_K)."""
    e = runs.assign(ae=runs["won"] - runs["p"]).groupby(["horse", "track", "day"], as_index=False).agg(
        ae=("ae", "sum"), n=("ae", "size")).sort_values("day", kind="mergesort")
    g = e.groupby(["horse", "track"])
    e["ae"], e["n"] = g["ae"].cumsum(), g["n"].cumsum()
    left = pd.DataFrame({"i": np.arange(len(day)), "horse": horse, "track": track, "at": day - 1})
    for c in ("horse", "track"):
        left[c], e[c] = left[c].astype(object), e[c].astype(object)
    m = pd.merge_asof(left.sort_values("at", kind="mergesort"), e.rename(columns={"day": "at"}), on="at",
                      by=["horse", "track"], direction="backward").sort_values("i")
    return m["ae"].fillna(0.0).to_numpy() / (m["n"].fillna(0.0).to_numpy() + TRACK_K)


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    s = starters.reset_index(drop=True)
    runs = _runs(ctx["history"])
    codes = pd.factorize(np.concatenate([s["horse_norm"].to_numpy(dtype=object), runs["horse"].to_numpy(dtype=object)]))[0]
    d = _day(s["meeting_date"])
    order = np.argsort(d, kind="mergesort")
    lp = np.maximum(np.log(runs["p"].to_numpy()), -CAP)
    surprise = (runs["won"] - runs["p"]).to_numpy()
    out = s[KEYS].copy()
    for name, (tau, half, res) in RATINGS.items():
        r, w = _walk(d[order], codes[:len(s)][order], runs["day"].to_numpy(), codes[len(s):],
                     runs["market_id"].to_numpy(), lp, res * surprise, int(codes.max()) + 1, tau, half)
        col = np.empty(len(s))
        col[order] = r
        out[name] = col
        if name == "rt_rating":
            wt = np.empty(len(s))
            wt[order] = w
            out["rt_weight"] = wt
    g = out["rt_rating"].groupby(s["market_id"])
    top = g.transform("max")
    out["rt_c"] = out["rt_rating"] - g.transform("mean")
    out["rt_lse"] = out["rt_rating"] - top - np.log(np.exp(out["rt_rating"] - top).groupby(s["market_id"]).transform("sum"))
    out["rt_gap_top"] = top - out["rt_rating"]
    out["rt_spread"] = g.transform("std")
    out["rt_track_ae"] = _track_ae(d, s["horse_norm"].to_numpy(), s["track"].to_numpy(), runs)
    return out[KEYS + COLUMNS].astype({c: float for c in COLUMNS})

"""A place model judged against the place SP (test 7 of reports/greyhound_approach_review_1224/critique.md section 4;
ledger greyhound-place-residual-1224). Read-only: S3 in, files out; nothing reaches Betfair, nothing live changes.

The live place lay reads the WIN residual (research/greyhound/sp_offset.py) at the place SP: no model has ever been
trained on being placed from the place market's own price. Three arms on the same races, those whose whole place market
(a place SP and a result on every runner) paid exactly two places:

1. ``sp``: the place SP, each race's chances summing to two;
2. ``win_slope``: the place SP plus the win residual at one fitted slope (the recipe as it stands: sp_offset.fit on every
   wholly priced race, card-safe features less residual_strategies.DROP_FEATURES);
3. ``place``: the place SP plus a residual trained on placed or not, two-place races only, the same features, seeds,
   parameters, early-stopping days and stopping rule.

**The likelihood.** A runner's place chance is q_i = sigmoid(b_i + f_i + c), b_i the place SP's log-odds, f_i the trees,
c the one number a race that makes its chances sum to two. The loss is the placed-or-not log-loss summed over the race,
-sum y log q + (1 - y) log(1 - q): the registered metric itself. Why this one:
- with no trees the model IS the place SP (the conditional Bernoulli alternative, P(pair) proportional to w_i w_j, has
  marginals that are not the price it starts from until each race is inverted);
- because the chances and the outcomes both sum to two, c is the race's own maximum-likelihood constant, so the
  gradient is q - y exactly (dc drops out: sum(q - y) = 0) and the loss is convex in the scores;
- it is a proper score of each runner's place chance: its minimum over chances summing to two is the true chances. It
  is a composite likelihood (the two placed dogs are not independent), which does not move that minimum.

**Point in time.** The trees are fitted on days before the fold's early-stopping days and those days are before the
fold (sp_offset's split, one split for both residuals). What the reading fits (the slope; for the beside-the-rule rows
the discount exponent and the finish slope) is fitted on out-of-sample scores before the fold only: the first fold's
early-stopping days, then every earlier fold's test days.

**The stop rule, fixed before the count was seen.** A fold is scored only with at least ``MIN_FIT_RACES`` two-place
races to fit on, ``MIN_ES_RACES`` to stop on and ``MIN_TEST_RACES`` to test on; fewer than ``MIN_FOLDS`` such folds is
"not enough data" and there is no reading.

**The rule.** Passed only if arm 3's place log-loss a race beats arm 2's with the 90% lower bound (days drawn with
replacement, 10,000 draws, seed 0) above 0, pooled over the scored folds. Everything else is beside the rule.

    python -m research.greyhound.place_residual --count --out out/study
    python -m research.greyhound.place_residual --fold 2024-01-01:2024-12-31 --half 1 --out out/arms
    python -m research.greyhound.place_residual --read out/arms --out out/study
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_batch as rb
from research.greyhound import residual_strategies as rs
from research.greyhound import sp_offset as so

log = logging.getLogger(__name__)

TAG = "greyhound-place-residual-1224"
FOLDS = rb.FOLDS                                       # 2024, 2025, Jan-May 2026, Jun-Sep 2026
SEEDS = rb.SEEDS                                       # 1..20
HALVES = {1: SEEDS[:10], 2: SEEDS[10:]}                # a fold's seeds in two jobs: the runner's 330 minutes a job
PLACES = 2
#: the stop rule: 50,000 races is about one year of racing (51,751 races tested in 2024, 48,829 in 2025: the notes of
#: run 50047390916), 5,000 about five weeks
MIN_FIT_RACES, MIN_ES_RACES, MIN_TEST_RACES, MIN_FOLDS = 50_000, 5_000, 5_000, 2
MIN_AGREE = 0.95                                       # placed (Betfair) = first two home (GBGB); under it, a bad join
PLACEBO_SEEDS, DEAL_SEED = 3, 11                       # the first fold refitted on features dealt within the race
ARMS = ("sp", "win_slope", "place")
BESIDE = ("bsp_discount", "win_discount", "place_dealt")
OUT_COLS = ("day", "race_id", "dog_id", "trap", "won", "position", "bsp", "bsp_p_norm", "place_bsp", "placed")


# --------------------------------------------------------------------------------------------------------------------
# Chances that sum to two, and the residual on them
# --------------------------------------------------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _group(race) -> tuple[np.ndarray, np.ndarray]:
    """(first row of each race, its size) for rows grouped by race."""
    from greyhound.model import _starts
    race = np.asarray(race)
    starts = _starts(race)
    if len(np.unique(race[starts])) != len(starts):
        raise ValueError("rows are not grouped by race")
    return starts, np.diff(np.r_[starts, len(race)])


def to_two(z, starts, sizes, c0=None, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """(q, c): sigmoid(z + c) with one c a race so that each race's chances sum to two. Newton from ``c0`` inside a
    bracket that always holds the root (every chance at or under, at or over, 2 / n)."""
    z = np.asarray(z, float)
    if (sizes <= PLACES).any():
        raise ValueError("a two-place race needs three or more runners")
    mid = np.log(PLACES / (sizes - PLACES))
    lo, hi = mid - np.maximum.reduceat(z, starts), mid - np.minimum.reduceat(z, starts)
    c = np.clip(np.zeros(len(starts)) if c0 is None else c0, lo, hi)
    for _ in range(200):
        q = _sigmoid(z + np.repeat(c, sizes))
        gap = np.add.reduceat(q, starts) - PLACES
        far = np.abs(gap) >= tol
        if not far.any():
            return q, c
        lo, hi = np.where(gap < 0, c, lo), np.where(gap > 0, c, hi)
        step = c - gap / np.maximum(np.add.reduceat(q * (1 - q), starts), 1e-300)
        step = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        c = np.where(far, step, c)                     # a race already there stays: the rest are still moving
    raise ValueError(f"{int(far.sum())} races whose chances do not come to two")


def place_base(place_bsp, starts, sizes) -> np.ndarray:
    """The place SP's log-odds, moved by one constant a race so that the chances sum to two: arm 1, and where arms 2
    and 3 start."""
    p = np.clip(1.0 / np.asarray(place_bsp, float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    return z + np.repeat(to_two(z, starts, sizes)[1], sizes)


def place_loss(q, y, starts) -> np.ndarray:
    """Each race's placed-or-not log-loss, summed over its runners."""
    q = np.clip(np.asarray(q, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return -np.add.reduceat(y * np.log(q) + (1 - y) * np.log(1 - q), starts)


def place_objective(race, placed):
    """(fobj, feval) for LightGBM: gradient q - y, hessian q (1 - q) (its diagonal, as the win softmax's), and the
    race's place log-loss for early stopping."""
    starts, sizes = _group(race)
    y = np.asarray(placed, float)
    if not np.allclose(np.add.reduceat(y, starts), PLACES):
        raise ValueError("a race that did not pay exactly two places")
    state = {"c": None, "eval": None}                  # the last round's constants: the next round starts there

    def fobj(score, data):
        q, state["c"] = to_two(score, starts, sizes, state["c"], tol=1e-7)
        return q - y, np.maximum(q * (1 - q), 1e-6)

    def feval(score, data):
        q, state["eval"] = to_two(score, starts, sizes, state["eval"], tol=1e-7)
        return "place_logloss", float(place_loss(q, y, starts).mean()), False
    return fobj, feval


def fit_place(Xtr, y_tr, race_tr, base_tr, Xes, y_es, race_es, base_es, params):
    """sp_offset.fit with the place likelihood: the same trees, rounds and stopping rule."""
    import lightgbm as lgb
    fobj, _ = place_objective(race_tr, y_tr)
    _, feval = place_objective(race_es, y_es)
    dtr = lgb.Dataset(Xtr, y_tr, init_score=base_tr, free_raw_data=False)
    des = lgb.Dataset(Xes, y_es, init_score=base_es, reference=dtr)
    return lgb.train(dict(params, objective=fobj, metric="None"), dtr, so.ROUNDS, valid_sets=[des], feval=feval,
                     callbacks=[lgb.early_stopping(so.EARLY, verbose=False)])


# --------------------------------------------------------------------------------------------------------------------
# The frame: the place market beside each run, what is kept, what is dropped
# --------------------------------------------------------------------------------------------------------------------

def two_place_flags(r: pd.DataFrame) -> pd.Series:
    """residual_batch.place_flags (a whole place market that paid exactly two), each result 0 or 1, three or more
    runners."""
    two = rb.place_flags(r).two_place
    clean = r.placed.isin([0, 1]).groupby(r.race_id).transform("all")
    return two & clean & (r.groupby("race_id").race_id.transform("size") > PLACES)


def attach_place(m: pd.DataFrame, prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """``m`` (wholly priced races) with the place SP, the place result and ``two``; and the counts of the join."""
    from greyhound.data import canonical_track
    key = ["race_date", "race_time", "track", "trap"]
    pl = prices[prices.market == "place"]
    pl = pl.assign(track=canonical_track(pl.track.astype(str)))        # the join's key (join_prices)
    out = rs.join_prices(m, prices)
    if len(out) != len(m) or not np.array_equal(out.race_id.to_numpy(), m.race_id.to_numpy()):
        raise ValueError("the price join changed the rows")
    out["two"] = two_place_flags(out).to_numpy()
    t = out[out.two]
    agree = float((t.placed == (t.position <= PLACES)).mean()) if len(t) and "position" in t else None
    return out, {"price_rows": int(len(prices)), "place_price_rows": int(len(pl)),
                 "place_price_rows_no_trap": int(pl.trap.isna().sum()),
                 "place_price_duplicate_keys": int(pl.dropna(subset=["trap"]).duplicated(key).sum()),
                 "placed_agrees_with_first_two_home": None if agree is None else round(agree, 5)}


def count_years(m: pd.DataFrame) -> list[dict]:
    """Place prices by year: the wholly win-priced races, those with a whole place market, those that paid two."""
    g = m.assign(year=m.day.str[:4], priced=m.place_bsp > 1).groupby("race_id", sort=False).agg(
        year=("year", "first"), whole=("priced", "all"), two=("two", "all"))
    book = (1.0 / m.place_bsp[m.two]).groupby(m.race_id[m.two]).sum()
    g["book"] = book.reindex(g.index)
    rows = []
    for y, t in g.groupby("year"):
        rows.append({"year": y, "races": int(len(t)), "whole_place_market": int(t.whole.sum()),
                     "two_place": int(t.two.sum()), "two_place_share": round(float(t.two.mean()), 4),
                     "place_book_median": round(float(t.book.median()), 4) if t.two.any() else None})
    return rows


def split_days(day: np.ndarray, test_from: str, test_to: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """sp_offset.run_fold's split on the wholly priced rows: fit, early-stopping (the last tenth of the days before
    the fold) and test masks, and the day the early stopping starts."""
    before = day < test_from
    test = (day >= test_from) & (day <= test_to)
    days = np.unique(day[before])
    if not len(days):
        return before, before, test, ""
    cut = days[int(len(days) * 0.9)]
    return before & (day < cut), before & (day >= cut), test, str(cut)


def count_folds(m: pd.DataFrame, folds=FOLDS) -> list[dict]:
    """The stop rule on each fold: its two-place races to fit, to stop and to test on."""
    day, two, race = m.day.to_numpy(), m.two.to_numpy(bool), m.race_id.to_numpy()
    out = []
    for lo, hi in folds:
        tr, es, te, cut = split_days(day, lo, hi)
        n = lambda mask: int(len(pd.unique(race[mask & two])))
        f = {"test": [lo, hi], "es_from": cut, "fit_races": n(tr), "es_races": n(es), "test_races": n(te)}
        f["enough"] = bool(f["fit_races"] >= MIN_FIT_RACES and f["es_races"] >= MIN_ES_RACES
                           and f["test_races"] >= MIN_TEST_RACES)
        out.append(f)
    return out


def load(want_features: bool = True) -> tuple[np.ndarray | None, pd.DataFrame, dict]:
    """The cache's wholly priced, untouched races (the batch's rows) with their place market, the feature matrix, and
    the data report."""
    from greyhound import fastloop as fl
    from sources.common import Store
    store = Store()
    df, meta = fl.load_cache(store)
    feats = rb.base_features(df, meta)
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, _ = so.study_rows(df, True)                  # flagged on every row, as the batch, so the rows are the batch's
    held = (df.day <= FOLDS[-1][1]).to_numpy()         # nothing after the last fold is read
    priced = df.bsp_p_norm.notna().to_numpy()
    twin = held & priced & ~keep
    keep = keep & held
    data = {"cache": {k: meta.get(k) for k in ("hash", "last_day")}, "features": len(feats),
            "rows_in": int(len(df)), "races_in": int(df.race_id.nunique()),
            "dropped_after_the_last_fold_rows": int((~held).sum()),
            "dropped_not_wholly_win_priced_rows": int((held & ~priced).sum()),
            "dropped_twin_touched_rows": int(twin.sum()),
            "dropped_twin_touched_races": int(df.race_id[twin].nunique()),
            "duplicate_race_dog_rows": int(df.duplicated(["race_id", "dog_id"]).sum())}
    d = df[keep]
    del df
    gc.collect()
    m = d[[c for c in rb.KEEP_COLS if c in d.columns]].reset_index(drop=True)
    A = d[feats].to_numpy(np.float32, na_value=np.nan) if want_features else None
    del d
    gc.collect()
    if (np.diff(pd.factorize(m.race_id)[0]) < 0).any():
        raise ValueError("rows are not grouped by race")
    prices = rs.load_all_prices(store, f"{m.day.min()[:4]}-{m.day.max()[:4]}")
    m, joined = attach_place(m, prices)
    whole = (m.place_bsp > 1).to_numpy()               # join_prices keeps a place price only for a whole market
    two = m.two.to_numpy(bool)
    data.update(joined)
    data.update({"wholly_priced_rows": int(len(m)), "dropped_no_whole_place_market_rows": int((~whole).sum()),
                 "dropped_not_two_places_paid_rows": int((whole & ~two).sum()), "rows_out": int(two.sum()),
                 "races_out": int(m.race_id[two].nunique()),
                 "nulls_rows_out": {c: int(m.loc[two, c].isna().sum()) for c in
                                    ("place_bsp", "placed", "bsp", "won", "position") if c in m},
                 "date_min": str(m.day[two].min()) if two.any() else None,
                 "date_max": str(m.day[two].max()) if two.any() else None,
                 "years": count_years(m), "folds": count_folds(m)})
    a = data["placed_agrees_with_first_two_home"]
    if a is not None and a < MIN_AGREE:
        raise SystemExit(f"no reading: the place result agrees with the first two home on only {a:.3f} of runners")
    return A, m, data


# --------------------------------------------------------------------------------------------------------------------
# One fold: the two residuals, and the placebo on the first
# --------------------------------------------------------------------------------------------------------------------

def _centre(v, race) -> np.ndarray:
    return np.asarray(v, float) - pd.Series(np.asarray(v, float)).groupby(np.asarray(race)).transform("mean").to_numpy()


def _mean_score(models, X) -> np.ndarray:
    return np.mean([b.predict(X, num_iteration=b.best_iteration, raw_score=True) for b in models], axis=0)


def run_fold(A: np.ndarray, m: pd.DataFrame, test_from: str, test_to: str, seeds=SEEDS, params: dict | None = None,
             placebo_seeds: int = 0) -> tuple[pd.DataFrame, dict]:
    """Both residuals fitted before the fold and scored on its two-place races. Returns the early-stopping (``part``
    es) and test rows of the two-place races with ``s_win``, ``s_place`` (and ``s_dealt``), each centred on its race,
    and the notes. The win residual is sp_offset's recipe on every wholly priced race (residual_batch's current arm)."""
    day, two = m.day.to_numpy(), m.two.to_numpy(bool)
    tr, es, te, cut = split_days(day, test_from, test_to)
    race = pd.factorize(m.race_id)[0]
    if (np.diff(race) < 0).any():
        raise ValueError("rows are not grouped by race")
    params = params or so.PARAMS
    out_i = np.flatnonzero((es | te) & two)
    Xout = A[out_i]
    notes = {"test": [test_from, test_to], "es_from": cut, "seeds": [int(s) for s in seeds],
             "fit_from": str(day[tr].min()), "fit_to": str(day[tr].max())}

    won = m.won.to_numpy(float)
    base = np.log(np.clip(m.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    i, j = np.flatnonzero(tr), np.flatnonzero(es)
    Xtr, Xes = A[i], A[j]
    win = [so.fit(Xtr, won[i], race[i], base[i], Xes, won[j], race[j], base[j], params=dict(params, seed=int(s)))
           for s in seeds]
    f_win = _mean_score(win, Xout)
    notes["win"] = {"fit_rows": int(len(i)), "rounds_by_seed": [int(b.best_iteration or 0) for b in win]}
    del Xtr, Xes, win
    gc.collect()

    k = np.flatnonzero(two)                            # the place market is read on two-place races only
    starts, sizes = _group(race[k])
    pbase = np.full(len(m), np.nan)
    pbase[k] = place_base(m.place_bsp.to_numpy(float)[k], starts, sizes)
    y = m.placed.to_numpy(float)
    i, j = np.flatnonzero(tr & two), np.flatnonzero(es & two)
    Xtr, Xes = A[i], A[j]
    fits = lambda Xa, Xb, sds: [fit_place(Xa, y[i], race[i], pbase[i], Xb, y[j], race[j], pbase[j],
                                         dict(params, seed=int(s))) for s in sds]
    place = fits(Xtr, Xes, seeds)
    f_place = _mean_score(place, Xout)
    notes["place"] = {"fit_rows": int(len(i)), "rounds_by_seed": [int(b.best_iteration or 0) for b in place]}
    del place
    f_dealt = np.full(len(out_i), np.nan)
    if placebo_seeds:                                  # a fit race's rows dealt among its runners: nothing to learn
        rng = np.random.default_rng(DEAL_SEED)
        dealt = fits(Xtr[so._deal_within(race[i], rng)], Xes[so._deal_within(race[j], rng)], seeds[:placebo_seeds])
        f_dealt = _mean_score(dealt, Xout)
        notes["placebo"] = {"rounds_by_seed": [int(b.best_iteration or 0) for b in dealt]}
    del Xtr, Xes
    gc.collect()

    r = race[out_i]
    out = m.iloc[out_i][[c for c in OUT_COLS if c in m.columns]].reset_index(drop=True)
    out = out.assign(fold=test_from, part=np.where(te[out_i], "test", "es"), s_win=_centre(f_win, r),
                     s_place=_centre(f_place, r), s_dealt=_centre(f_dealt, r) if placebo_seeds else f_dealt)
    return out, notes


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def fit_slope(base, s, y, starts, sizes, bound: float = 20.0) -> float:
    """The one slope a that minimises the place log-loss of base + a s (convex in a: the root of sum s (q - y))."""
    from scipy.optimize import brentq
    s, y = np.asarray(s, float), np.asarray(y, float)
    g = lambda a: float((s * (to_two(base + a * s, starts, sizes)[0] - y)).sum())
    if not np.any(s):
        return 0.0
    if g(-bound) >= 0:
        return -bound
    if g(bound) <= 0:
        return bound
    return float(brentq(g, -bound, bound, xtol=1e-6))


def discount_top2(p, lam: float, starts, sizes) -> np.ndarray:
    """Each runner's chance of the first two when second place is drawn with p^lam (lam 1 is Harville)."""
    p = np.asarray(p, float)
    w = np.clip(p, 1e-12, 1.0) ** lam
    r = p / np.maximum(np.repeat(np.add.reduceat(w, starts), sizes) - w, 1e-12)
    return np.clip(p + w * (np.repeat(np.add.reduceat(r, starts), sizes) - r), 0.0, 1.0)


def fit_discount(p, y, starts, sizes) -> float:
    from scipy.optimize import minimize_scalar
    f = lambda lam: float(place_loss(discount_top2(p, lam, starts, sizes), y, starts).mean())
    return float(minimize_scalar(f, bounds=(0.2, 1.5), method="bounded", options={"xatol": 1e-4}).x)


def _finish(r: pd.DataFrame) -> np.ndarray:
    """The race-centred normalised finishing position (parity.py nfpz, higher is better, less its race's mean), NaN for
    a race that lacks one. Lengths beaten are not in the feature cache, so the finish is the fullest outcome here."""
    g = r.position.astype(float).groupby(r.race_id)
    n, whole = g.transform("size").to_numpy(float), r.position.notna().groupby(r.race_id).transform("all")
    z = (n + 1 - 2 * r.position.astype(float)) / (3 * np.sqrt((n + 1) / (3 * (n - 1))) * (n - 1))
    return _centre(z.where(whole), r.race_id)


def _logit(q):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return np.log(q / (1 - q))


def concordance(q, position, starts, sizes) -> np.ndarray:
    """Each race's share of runner pairs with known, different finishing positions that ``q`` orders rightly (a tie
    counts half); NaN with no such pair."""
    n, w = len(starts), int(sizes.max())
    slot = np.arange(len(q)) - np.repeat(starts, sizes)
    Q, P = np.full((n, w), np.nan), np.full((n, w), np.nan)
    rows = np.repeat(np.arange(n), sizes)
    Q[rows, slot], P[rows, slot] = q, np.asarray(position, float)
    good, pairs = np.zeros(n), np.zeros(n)
    for a in range(w):
        for b in range(a + 1, w):
            d = P[:, b] - P[:, a]                      # above 0: a finished ahead of b
            ok = np.isfinite(d) & (d != 0)
            e = np.sign(Q[:, a] - Q[:, b]) * np.sign(d)
            good += np.where(ok, 0.5 * (1 + np.where(ok, e, 0.0)), 0.0)
            pairs += ok
    return np.where(pairs > 0, good / np.maximum(pairs, 1), np.nan)


def calibration_rows(runners: pd.DataFrame, fold: str) -> pd.DataFrame:
    """Every out-of-sample score before ``fold``: the first scored fold's early-stopping rows, then every earlier
    fold's test rows (no race twice)."""
    folds = sorted(runners.fold.unique())
    first = (runners.fold == folds[0]) & (runners.part == "es")
    earlier = (runners.fold < fold) & (runners.part == "test")
    c = runners[first | earlier]
    if len(c) and c.day.max() >= fold:
        raise ValueError("a calibration row on or after the fold")
    if (c.drop_duplicates(["race_id", "fold", "part"]).groupby("race_id").size() > 1).any():
        raise ValueError("a calibration race twice")
    return c


def score_fold(cal: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One fold's race table: each arm's place log-loss, concordance and finish error, everything fitted on ``cal``."""
    def parts(r):
        starts, sizes = _group(pd.factorize(r.race_id)[0])
        base = place_base(r.place_bsp.to_numpy(float), starts, sizes)
        return starts, sizes, base
    cs, cn, cb = parts(cal)
    slope = fit_slope(cb, cal.s_win, cal.placed, cs, cn)
    lam = fit_discount(cal.bsp_p_norm.to_numpy(float), cal.placed.to_numpy(float), cs, cn)
    x, fin = _centre(cb, cal.race_id), _finish(cal)
    ok = np.isfinite(fin)
    k = float((x[ok] * fin[ok]).sum() / (x[ok] ** 2).sum()) if ok.any() else None

    ts, tn, tb = parts(test)
    p = test.bsp_p_norm.to_numpy(float)
    pw = p * np.exp(test.s_win.to_numpy(float))
    pw = pw / np.repeat(np.add.reduceat(pw, ts), tn)
    two = lambda z: to_two(z, ts, tn)[0]
    q = {"sp": two(tb), "win_slope": two(tb + slope * test.s_win.to_numpy(float)),
         "place": two(tb + test.s_place.to_numpy(float)), "bsp_discount": discount_top2(p, lam, ts, tn),
         "win_discount": discount_top2(pw, lam, ts, tn)}
    if test.s_dealt.notna().all():
        q["place_dealt"] = two(tb + test.s_dealt.to_numpy(float))
    y, ft = test.placed.to_numpy(float), _finish(test)
    t = pd.DataFrame({"race_id": test.race_id.to_numpy()[ts], "day": test.day.to_numpy()[ts],
                      "fold": test.fold.to_numpy()[ts]})
    for a, v in q.items():
        t[f"loss:{a}"] = place_loss(v, y, ts)
        if a in ARMS:
            t[f"conc:{a}"] = concordance(v, test.position, ts, tn)
            t[f"ferr:{a}"] = np.nan if k is None else \
                np.add.reduceat((ft - k * _centre(_logit(v), test.race_id)) ** 2, ts) / tn
    return t, {"slope": round(slope, 4), "discount": round(lam, 4), "finish_slope": None if k is None else round(k, 4),
               "calibration_races": int(cal.race_id.nunique()), "calibration_from": str(cal.day.min()),
               "calibration_to": str(cal.day.max()), "test_races": int(len(t))}


#: (name, better, worse): the paired differences, each a gain a race where above 0
LOSS_PAIRS = (("place_less_win_slope", "place", "win_slope"), ("win_slope_over_sp", "win_slope", "sp"),
              ("place_over_sp", "place", "sp"), ("dealt_over_sp", "place_dealt", "sp"),
              ("bsp_discount_over_sp", "bsp_discount", "sp"), ("win_discount_over_sp", "win_discount", "sp"))
PRIMARY = "place_less_win_slope"


def paired(t: pd.DataFrame, n_boot: int = rb.N_BOOT, seed: int = rb.BOOT_SEED) -> dict:
    """Every paired difference a race, one set of day draws for all."""
    stats = {f"place_logloss:{n}": t[f"loss:{b}"] - t[f"loss:{a}"] for n, a, b in LOSS_PAIRS if f"loss:{a}" in t}
    for n, a, b in LOSS_PAIRS[:3]:
        stats[f"concordance:{n}"] = t[f"conc:{a}"] - t[f"conc:{b}"]
        stats[f"finish_mse:{n}"] = t[f"ferr:{b}"] - t[f"ferr:{a}"]
    S = pd.DataFrame(stats)
    day = t.day.to_numpy()
    num, den = S.fillna(0.0).groupby(day).sum(), S.notna().groupby(day).sum()
    draws = rb.day_bootstrap(num.to_numpy(float), den.to_numpy(float), n_boot, seed)
    out = {"races": int(len(t)), "days": int(len(num)),
           "place_logloss_a_race": {a: round(float(t[f"loss:{a}"].mean()), 6) for a in ARMS + BESIDE
                                    if f"loss:{a}" in t and t[f"loss:{a}"].notna().all()}, "paired": {}}
    for i, n in enumerate(S.columns):
        races = int(den.iloc[:, i].sum())
        out["paired"][n] = {"races": races, "value": round(float(num.iloc[:, i].sum() / races), 6) if races else None,
                            "90%": rb.interval(draws[:, i])}
    return out


def verdict(pooled: dict) -> dict:
    """The registered rule: arm 3 beats arm 2 with the 90% lower bound above 0."""
    x = pooled["paired"][f"place_logloss:{PRIMARY}"]
    lo = x["90%"][0]
    return {"passed": bool(lo is not None and lo > 0), "value": x["value"], "90%": x["90%"]}


def place_lays(runners: pd.DataFrame, comm: float, n_trials: int) -> dict:
    """Beside the rule: the bottom 10% of each residual laid at the place SP (cut from the fold's early-stopping days):
    the return on liability and the A/E."""
    out = {}
    for arm, s in (("win_slope", "s_win"), ("place", "s_place")):
        parts = []
        for _, f in runners.groupby("fold"):
            cut = f.loc[f.part == "es", s].quantile(0.10)
            parts.append(f[(f.part == "test") & (f[s] <= cut)])
        p = pd.concat(parts, ignore_index=True).assign(two_place=True)
        r = rb.lay_readings(p, comm, n_trials)["place"]
        r["ae"] = round(float(p.placed.sum() / (1.0 / p.place_bsp).sum()), 4) if len(p) else None
        out[arm] = r
    return out


def assemble(runners: pd.DataFrame, comm: float, n_trials: int, n_boot: int = rb.N_BOOT) -> dict:
    """``runners``: every scored fold's rows (``run_fold``). The race tables fold by fold, the pooled reading, the
    verdict and what is beside it."""
    tables, fitted = [], {}
    for f in sorted(runners.fold.unique()):
        t, fitted[f] = score_fold(calibration_rows(runners, f), runners[(runners.fold == f) & (runners.part == "test")])
        tables.append(t)
    pooled = pd.concat(tables, ignore_index=True)
    dealt = [t for t in tables if "loss:place_dealt" in t]
    res = {"fitted_before_each_fold": fitted, "pooled": paired(pooled.drop(columns="loss:place_dealt", errors="ignore"),
                                                               n_boot),
           "by_fold": {t.fold.iloc[0]: paired(t, n_boot) for t in tables},
           "placebo": paired(dealt[0], n_boot)["paired"]["place_logloss:dealt_over_sp"] if dealt else None,
           "place_lays": place_lays(runners, comm, n_trials), "n_trials": int(n_trials), "commission": comm}
    res["verdict"] = verdict(res["pooled"])
    res["status"] = "passed" if res["verdict"]["passed"] else "failed"
    return res


# --------------------------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------------------------

RULE = {"rule": "passed only if the place residual's place log-loss a race beats the place SP plus the win residual at a "
                "fitted slope, 90% lower bound above 0, pooled over the scored folds",
        "stop": f"a fold needs {MIN_FIT_RACES:,} two-place races to fit, {MIN_ES_RACES:,} to stop, {MIN_TEST_RACES:,} to "
                f"test; fewer than {MIN_FOLDS} such folds: not enough data"}


def data_markdown(d: dict) -> list[str]:
    md = ["### The data", "", f"Cache {d['cache']}, {d['features']} features. Rows in {d['rows_in']:,} "
          f"({d['races_in']:,} races); dropped: after the last fold {d['dropped_after_the_last_fold_rows']:,}, no whole win "
          f"market {d['dropped_not_wholly_win_priced_rows']:,}, twin-touched "
          f"{d['dropped_twin_touched_rows']:,}, no whole place market {d['dropped_no_whole_place_market_rows']:,}, not "
          f"exactly two places paid (or a result not 0 or 1, or under three runners) "
          f"{d['dropped_not_two_places_paid_rows']:,}. Rows out {d['rows_out']:,} ({d['races_out']:,} races), "
          f"{d['date_min']} to {d['date_max']}. Duplicate race and dog rows {d['duplicate_race_dog_rows']:,}; duplicate place "
          f"price keys {d['place_price_duplicate_keys']:,} (the last kept); place price rows with no trap "
          f"{d['place_price_rows_no_trap']:,}. Nulls in the rows out: {d['nulls_rows_out']}. The place result agrees with "
          f"the first two home on {d['placed_agrees_with_first_two_home']} of runners.", "",
          "| Year | Wholly win-priced races | Whole place market | Paid two places | Share | Median place book |",
          "|---|---|---|---|---|---|"]
    md += [f"| {y['year']} | {y['races']:,} | {y['whole_place_market']:,} | {y['two_place']:,} | {y['two_place_share']} | "
           f"{y['place_book_median']} |" for y in d["years"]]
    md += ["", "| Fold | Early stopping from | Fit races | Stopping races | Test races | Enough |", "|---|---|---|---|---|---|"]
    md += [f"| {f['test'][0]} to {f['test'][1]} | {f['es_from']} | {f['fit_races']:,} | {f['es_races']:,} | "
           f"{f['test_races']:,} | {f['enough']} |" for f in d["folds"]]
    return md


def markdown(res: dict) -> str:
    md = [f"## A place model against the place SP ({TAG})", "", f"**{res['status']}.** Rule: {RULE['rule']}. Stop: "
          f"{RULE['stop']}.", ""]
    if "pooled" in res:
        p, name = res["pooled"], {"place_logloss": "place log-loss", "concordance": "pair concordance (finish order)",
                                  "finish_mse": "race-centred normalised finish, squared error"}
        md += [f"{p['races']:,} two-place races on {p['days']:,} days. Place log-loss a race: "
               + ", ".join(f"{a} {v}" for a, v in p["place_logloss_a_race"].items()) + ".", "",
               "Paired gains a race, 90% by day (above 0: the first named is better). The rule reads the first row only.", "",
               "| Measure | Pair | Races | Gain | 90% |", "|---|---|---|---|---|"]
        for k, x in p["paired"].items():
            m, pair = k.split(":")
            md.append(f"| {name[m]} | {pair} | {x['races']:,} | {x['value']} | {x['90%']} |")
        md += ["", "| Fold | Place less win slope | 90% | Win slope over SP | 90% | Place over SP | 90% | Slope | Discount |",
               "|---|---|---|---|---|---|---|---|---|"]
        for f, r in res["by_fold"].items():
            x = [r["paired"][f"place_logloss:{n}"] for n, _, _ in LOSS_PAIRS[:3]]
            c = res["fitted_before_each_fold"][f]
            md.append(f"| {f} | " + " | ".join(f"{v['value']} | {v['90%']}" for v in x)
                      + f" | {c['slope']} | {c['discount']} |")
        z = res["placebo"]
        if z:
            md += ["", f"Placebo (the first fold's fit features dealt within each race, {PLACEBO_SEEDS} seeds): over the place "
                   f"SP {z['value']} {z['90%']}; a gain near the place residual's own on that fold would point to a fault (a small "
                   "one of either sign is the chance direction of a fit to noise)."]
        md += ["", "Beside the rule, the bottom 10% of each residual laid at the place SP (paper, risk 1, commission "
               f"{res['commission']}, deflated at {res['n_trials']:,} trials):", "",
               "| Arm | Lays | A/E | Return on liability % | 90% | DSR |", "|---|---|---|---|---|---|"]
        md += [f"| {a} | {r.get('bets')} | {r.get('ae')} | {r.get('roi_%')} | {r.get('roi_90%')} | {r.get('dsr')} |"
               for a, r in res["place_lays"].items()]
        md.append("")
    md += data_markdown(res["data"])
    return "\n".join(md)


def write(res: dict, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


# --------------------------------------------------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------------------------------------------------

def enough(data: dict) -> bool:
    return sum(f["enough"] for f in data["folds"]) >= MIN_FOLDS


def count(out: Path) -> int:
    _, _, data = load(want_features=False)
    go = enough(data)
    return write({"tag": TAG, "rule": RULE, "enough": go, "data": data,
                  "status": "enough data, no fit read yet" if go else "not enough data"}, out)


def fit_fold(fold: tuple[str, str], half: int, out: Path) -> int:
    if tuple(fold) not in FOLDS:
        raise SystemExit(f"--fold: one of the registered folds {FOLDS}")
    seeds = HALVES[half]
    A, m, data = load()
    mine = next(f for f in data["folds"] if tuple(f["test"]) == tuple(fold))
    notes = {"tag": TAG, "fold": list(fold), "half": half, "data": data, "enough": mine["enough"] and enough(data),
             "seeds": [int(s) for s in seeds]}
    out.mkdir(parents=True, exist_ok=True)
    if notes["enough"]:
        first = next(f["test"][0] for f in data["folds"] if f["enough"])
        dealt = PLACEBO_SEEDS if fold[0] == first and half == 1 else 0
        r, notes["fit"] = run_fold(A, m, *fold, seeds=seeds, placebo_seeds=dealt)
        r.to_parquet(out / f"runners_{fold[0]}_{half}.parquet", index=False)
    log.info("%s", {k: v for k, v in notes.items() if k != "data"})
    (out / f"notes_{fold[0]}_{half}.json").write_text(json.dumps(notes, indent=1, default=str))
    return 0


def join_halves(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """One fold's two halves (ten seeds each, the same rows) as the mean of its 20 seeds; the placebo is in the
    first half alone."""
    same = [c for c in a.columns if c not in ("s_win", "s_place", "s_dealt")]
    if not a[same].equals(b[same]):
        raise SystemExit(f"no reading: the halves of {a.fold.iloc[0]} hold different rows")
    return a.assign(s_win=(a.s_win + b.s_win) / 2, s_place=(a.s_place + b.s_place) / 2)


def read(folder: Path, out: Path, n_boot: int = rb.N_BOOT) -> int:
    from greyhound.costs import commission
    from research.greyhound.trial_count import greyhound_trials
    notes = {(n["fold"][0], n["half"]): n for n in (json.loads(p.read_text()) for p in sorted(folder.rglob("notes_*.json")))}
    missing = sorted({(f[0], h) for f in FOLDS for h in HALVES} - set(notes))
    if missing:
        raise SystemExit(f"no reading: fits missing {missing}")
    same = ("cache", "features", "rows_out", "races_out", "years", "folds")
    if len({json.dumps([n["data"][k] for k in same], sort_keys=True) for n in notes.values()}) != 1:
        raise SystemExit("no reading: the fits read different data")
    if any(n["seeds"] != list(HALVES[h]) for (_, h), n in notes.items()):
        raise SystemExit("no reading: not the registered seeds")
    data = next(iter(notes.values()))["data"]
    res = {"tag": TAG, "rule": RULE, "data": data, "n_boot": n_boot, "seed": rb.BOOT_SEED}
    if not enough(data):
        return write({**res, "status": "not enough data"}, out)
    parts = {tuple(p.stem.split("_")[1:]): p for p in sorted(folder.rglob("runners_*.parquet"))}
    want = {(f, str(h)) for (f, h), n in notes.items() if n["enough"]}
    if set(parts) != want:
        raise SystemExit(f"no reading: runner files {sorted(parts)}, scored folds {sorted(want)}")
    runners = pd.concat([join_halves(*(pd.read_parquet(parts[(f, str(h))]) for h in HALVES))
                         for f in sorted({f for f, _ in want})], ignore_index=True)
    res.update(assemble(runners, commission(), greyhound_trials(), n_boot))
    res["fits"] = {f"{f} half {h}": n.get("fit") for (f, h), n in sorted(notes.items())}
    return write(res, out)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", action="store_true", help="count the place prices by year and fold; no fit")
    ap.add_argument("--fold", help="lo:hi (YYYY-MM-DD): fit both residuals before one registered fold and score it")
    ap.add_argument("--half", type=int, choices=sorted(HALVES), help="which ten of the 20 seeds --fold fits")
    ap.add_argument("--read", help="the folder holding every fold's files: the paired reading")
    ap.add_argument("--out", default="out/place_residual")
    a = ap.parse_args(argv)
    if a.count:
        return count(Path(a.out))
    if a.read:
        return read(Path(a.read), Path(a.out))
    if not a.fold or not a.half:
        raise SystemExit("--count, --fold with --half, or --read")
    return fit_fold(rb.parse_folds(a.fold)[0], a.half, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())

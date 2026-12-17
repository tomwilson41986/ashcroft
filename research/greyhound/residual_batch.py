"""One registered batch on the live residual's recipe (ledger greyhound-residual-batch-1217): the current recipe against
each arm, on the same folds, the same rows and the same seeds, paired race by race.

The live residual (research/greyhound/sp_offset.py, frozen in sp_offset_forward.py; laid by greyhound/sp_lay.py) is a
winner-only race softmax (LightGBM, ``init_score`` the BSP's log chance) on the card-safe features of the fast-loop
cache, less ``gp_bsp_ae_car`` and ``gp_bsp_mkt_car`` (research/greyhound/residual_strategies.py DROP_FEATURES), on
the wholly priced races less the twin-touched ones, the mean of 20 seeds; the bottom 10% of each race's centred
residual (the cut read off the fit's early-stopping days) is laid. research/greyhound/sp_lay_review.py scores it.

The arms (each against ``current``, the recipe as it stands):

- ``top2``: the Plackett-Luce top-2 likelihood (greyhound/model.py ``race_objective`` with the dog placed second,
  weight ``W2`` = 1: the exact top-2 likelihood), early-stopped on the same top-2 loss; the place outcome trains the
  residual too. Same features, rows, seeds and parameters.
- ``pit``: the current recipe with the point-in-time tables of the metrics database as inputs (greyhound/pit, the 39
  built nightly by greyhound-pit.yml less ``ids``, a key table, and ``weather``, no 2026 source: 37 tables, the Irish
  form ``irish`` among them), each table's card-unsafe columns and the weigh-in (``lf_wt_``) left out, a table built
  by other engine code than the cache refused (greyhound/fastloop.py ``_stale_tables``).
- **Not built**: the trainer of the day (``DROPPED``). No point-in-time trainer covers the fit years or the 2024 and
  2025 folds: GreyhoundAPI's per-run trainer is the CURRENT trainer before about Oct 2025 (the trainer check, ledger
  amendment 2026-11-17T16:20Z, run 44099051150), GBGB's own is the trainer at the time only on days read within
  core.FRESH_DAYS of racing (greyhound/pit/connections.py: "a backfilled day adds nothing"), and the gbgb_dogs
  snapshots start 14 Nov 2026. Any build would be an approximation, so the arm is left out of the registration.

The reading (``read``), each arm paired with ``current`` race by race, 90% intervals from a bootstrap over race days
(10,000 draws, seed 0, one set of draws for every statistic):

1. the winner's log-loss gain a race over the BSP (the BSP's loss less the model's), arm less current;
2. the place log-loss gain a race over Harville-from-the-BSP, on races whose whole place market pays 2 places (the
   price files' place result): -sum over runners of y log q + (1 - y) log(1 - q), q each runner's Harville chance
   of the first two from the race's softmax; arm less current;
3. the lay_bottom10 picks' A/E, win (winners over the sum of 1/BSP) and place (placed over the sum of 1/place SP,
   2-place races), each arm and arm less current;
4. beside the rule: the lay_bottom10 win and place lays' return on liability at the SP (netted by race, commission
   off a race's gain) with the deflated Sharpe of the daily return at every greyhound trial counted
   (research/greyhound/trial_count.py).

The rule, per arm: keep only if the win gain is not worse (the 90% lower bound of arm less current above
``WIN_TOL`` = -0.00005) AND the place gain's 90% lower bound (arm less current) is above zero.

    python -m research.greyhound.residual_batch --arm current --folds 2024-01-01:2024-12-31 --out out/arms
    python -m research.greyhound.residual_batch --read out/arms --out out/study

Read-only: S3 in, files out; nothing reaches Betfair, nothing live changes.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_strategies as rs
from research.greyhound import sp_offset as so

log = logging.getLogger(__name__)

TAG = "greyhound-residual-batch-1217"
ARMS = ("current", "top2", "pit")
#: the arms the batch named that are not built, and why (left out of the registration)
DROPPED = {
    "trainer_day": ("no leak-free trainer of the day covers the history: GreyhoundAPI's per-run trainer is the current "
                    "trainer before about Oct 2025 (ledger amendment 2026-11-17T16:20Z, run 44099051150), GBGB's is the "
                    "trainer at the time only on days read within 4 days of racing (greyhound/pit/core.py FRESH_DAYS; "
                    "connections.py: a backfilled day adds nothing), the gbgb_dogs snapshots start 14 Nov 2026; the fit "
                    "years 2020-2023 and the 2024 and 2025 folds would carry the current trainer"),
}
#: sp_offset's three folds and Jun-Sep 2026 (sp-lay-review-jun-sep), each fitted on everything before it
FOLDS = tuple(tuple(f) for f in so.FOLDS) + (("2026-06-01", "2026-09-30"),)
SEEDS = tuple(rs.SEEDS)                                # 1..20, as the review
W2 = 1.0                                               # the second stage's weight: the full top-2 likelihood
#: the 39 nightly tables (greyhound/pit TABLES less ON_DEMAND) less ids (a key) and weather (no 2026 source)
PIT_TABLES = ("ability", "trouble", "connections", "market", "breeding", "life", "figs", "form", "draw", "bend",
              "xtime", "dyad", "cycle", "trials", "ext", "fitness", "fear", "clock", "optics", "litter", "readers",
              "followed", "salience", "line", "cells", "improve", "debut", "lastrace", "pedigree", "league", "speed",
              "irish", "draw2", "bend2", "trials2", "ability2", "seq")
PIT_DROP = ("lf_wt_",)                                 # the day's weigh-in: card-unsafe (pit_forward.json)
WIN_TOL = -0.00005
N_BOOT, BOOT_SEED, LEVEL = 10_000, 0, 0.90
LAY_RULE = rs.LAY_CUT                                  # lay_bottom10
KEEP_COLS = ("day", "race_id", "dog_id", "race_date", "race_time", "track", "trap", "won", "position", "bsp",
             "bsp_p_norm")


# --------------------------------------------------------------------------------------------------------------------
# The top-2 likelihood
# --------------------------------------------------------------------------------------------------------------------

def second_of(position) -> np.ndarray:
    """1 for the dog placed second (fastloop's pl2 target), else 0."""
    return (np.asarray(position, float) == 2).astype(float)


def top2_race_nll(score, race, won, second, w2: float = W2) -> np.ndarray:
    """Each race's top-2 negative log-likelihood under the softmax of ``score`` (rows grouped by race): the winner's
    -log chance (shared over a dead heat, as race_objective's target) plus ``w2`` x the second's -log chance among
    the dogs left. 0 for a race with no winner; the second stage only where a second is recorded."""
    from greyhound.model import _race_softmax, _starts
    score, won, second = np.asarray(score, float), np.asarray(won, float), np.asarray(second, float)
    starts = _starts(np.asarray(race))
    sizes = np.diff(np.r_[starts, len(score)])
    nwin = np.add.reduceat(won, starts)
    y = won / np.repeat(np.maximum(nwin, 1), sizes)
    p = _race_softmax(score, starts)
    l1 = -np.add.reduceat(np.where(y > 0, y * np.log(np.clip(p, 1e-300, 1.0)), 0.0), starts)
    p2 = _race_softmax(np.where(won > 0, -1e9, score), starts)
    ok = (nwin > 0) & (np.add.reduceat(second, starts) > 0)
    l2 = -np.add.reduceat(np.where((second > 0) & (won == 0), second * np.log(np.clip(p2, 1e-300, 1.0)), 0.0), starts)
    return np.where(nwin > 0, l1, 0.0) + w2 * np.where(ok, l2, 0.0)


def top2_objective(race, won, second, w2: float = W2):
    """(fobj, feval) for LightGBM: greyhound/model.py race_objective's exploded logit (the gradient and hessian), and
    the top-2 loss a race with a winner (early stopping reads the loss the trees fit)."""
    from greyhound.model import _starts, race_objective
    race, won, second = np.asarray(race), np.asarray(won, float), np.asarray(second, float)
    fobj, _ = race_objective(race, won, second, w2=w2)
    n = max(int((np.add.reduceat(won, _starts(race)) > 0).sum()), 1)

    def feval(score, data):
        return "top2_nll", float(top2_race_nll(score, race, won, second, w2).sum() / n), False
    return fobj, feval


# --------------------------------------------------------------------------------------------------------------------
# One fold, one arm
# --------------------------------------------------------------------------------------------------------------------

def fit_one(objective: str, Xtr, won_tr, race_tr, base_tr, sec_tr, Xes, won_es, race_es, base_es, sec_es, params):
    """One seed's fit: ``win`` is sp_offset.fit unchanged (the current recipe); ``top2`` the same trees and stopping
    rule on the top-2 likelihood."""
    if objective == "win":
        return so.fit(Xtr, won_tr, race_tr, base_tr, Xes, won_es, race_es, base_es, params=params)
    if objective != "top2":
        raise ValueError(f"unknown objective {objective!r}")
    import lightgbm as lgb
    fobj, _ = top2_objective(race_tr, won_tr, sec_tr)
    _, feval = top2_objective(race_es, won_es, sec_es)
    dtr = lgb.Dataset(Xtr, won_tr, init_score=base_tr, free_raw_data=False)
    des = lgb.Dataset(Xes, won_es, init_score=base_es, reference=dtr)
    return lgb.train(dict(params, objective=fobj, metric="None"), dtr, so.ROUNDS, valid_sets=[des], feval=feval,
                     callbacks=[lgb.early_stopping(so.EARLY, verbose=False)])


def run_fold(A: np.ndarray, m: pd.DataFrame, test_from: str, test_to: str, objective: str = "win",
             seeds: tuple[int, ...] = SEEDS, params: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """sp_offset.run_fold's fit and test on a prebuilt matrix ``A`` (rows of ``m``: day, race_id, won, position,
    bsp_p_norm, grouped by race in time order): fit before ``test_from`` (its last tenth of days for early
    stopping), one fit a seed, the residual their mean. Returns the test runners (``m``'s columns with ``z``, the
    model's race logit, and ``s``, the residual centred on its race) and the fold's notes (the cuts from the
    early-stopping days, the rounds by seed)."""
    day = m.day.to_numpy()
    fit_i = np.flatnonzero(day < test_from)
    te_i = np.flatnonzero((day >= test_from) & (day <= test_to))
    if not len(fit_i) or not len(te_i):
        return m.iloc[0:0].assign(z=np.nan, s=np.nan), {"note": "no data found: no fit or test rows",
                                                          "test": [test_from, test_to]}
    days = np.unique(day[fit_i])
    cut = days[int(len(days) * 0.9)]
    tr_i, es_i = fit_i[day[fit_i] < cut], fit_i[day[fit_i] >= cut]
    won = m.won.to_numpy(float)
    sec = second_of(m.position) if "position" in m else np.zeros(len(m))
    race = pd.factorize(m.race_id)[0]
    if (np.diff(race) < 0).any():
        raise ValueError("rows are not grouped by race")
    base = np.log(np.clip(m.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    Xtr, Xes, Xte = A[tr_i], A[es_i], A[te_i]
    models = [fit_one(objective, Xtr, won[tr_i], race[tr_i], base[tr_i], sec[tr_i], Xes, won[es_i], race[es_i],
                      base[es_i], sec[es_i], dict(params or so.PARAMS, seed=int(sd))) for sd in seeds]
    del Xtr
    f_te = np.mean([b.predict(Xte, num_iteration=b.best_iteration, raw_score=True) for b in models], axis=0)
    f_es = np.mean([b.predict(Xes, num_iteration=b.best_iteration, raw_score=True) for b in models], axis=0)
    centre = lambda v, r: v - pd.Series(v).groupby(r).transform("mean").to_numpy()
    s_es = centre(f_es, race[es_i])
    cuts = {name: float(np.quantile(s_es, q)) for name, side, q in so.STAGE2 if side == "lay"}
    out = m.iloc[te_i].reset_index(drop=True).assign(z=base[te_i] + f_te, s=centre(f_te, race[te_i]),
                                                     fold=test_from)
    notes = {"test": [test_from, test_to], "objective": objective, "fit_rows": int(len(fit_i)),
             "fit_from": str(day[fit_i].min()), "es_from": str(cut), "test_rows": int(len(te_i)),
             "test_races": int(out.race_id.nunique()), "seeds": [int(x) for x in seeds],
             "rounds_by_seed": [int(b.best_iteration or 0) for b in models], "cuts": cuts}
    return out, notes


# --------------------------------------------------------------------------------------------------------------------
# The features
# --------------------------------------------------------------------------------------------------------------------

def base_features(df: pd.DataFrame, meta: dict) -> list[str]:
    """The current recipe's features (sp_lay_review's): card-safe, in the cache, never a label, less DROP_FEATURES."""
    from greyhound import fastloop as fl
    return [f for f in fl.feature_set(meta, "card_safe") if f in df.columns and f not in fl.LABELS
            and f not in rs.DROP_FEATURES]


def attach_pit(d: pd.DataFrame, tables=PIT_TABLES, meta: dict | None = None, store=None, load=None) -> tuple[list[str], dict]:
    """The point-in-time tables joined onto ``d`` by race and dog (float32, in place). A column the frame already
    holds is not overwritten (noted); each table's card-unsafe columns, the cache's card-unsafe prefixes and
    ``PIT_DROP`` are left out. ``load(name)`` gives a table (default: greyhound/pit load from the store)."""
    from greyhound import fastloop as fl
    from greyhound import pit
    unsafe = fl._table_card_unsafe([f"pit_{t}" for t in tables])
    bar = tuple((meta or {}).get("card_unsafe_prefixes", ())) + PIT_DROP
    load = load or (lambda name: pit.load(name, store))
    cols, notes = [], {"tables": {}, "collisions": [], "card_unsafe_left_out": []}
    for t in tables:
        mod = pit.module(t)
        tab = load(t)
        if tab is None:
            raise SystemExit(f"no data found: no stored table {t} (greyhound-pit.yml)")
        named = list(getattr(mod, "COLUMNS", {}) or [])
        have = [c for c in (named or [c for c in tab.columns if c.startswith(mod.PREFIX)]) if c in tab.columns]
        keep = []
        for c in have:
            if c in unsafe or c.startswith(bar):
                notes["card_unsafe_left_out"].append(c)
            elif c in d.columns:
                notes["collisions"].append(c)
            elif c in fl.LABELS:
                raise ValueError(f"table {t}: a result or price column {c}")
            else:
                keep.append(c)
        j = d[pit.KEY].merge(tab[pit.KEY + keep].drop_duplicates(pit.KEY), on=pit.KEY, how="left")
        for c in keep:
            d[c] = pd.to_numeric(j[c], errors="coerce").to_numpy(np.float32)
        notes["tables"][t] = {"columns": len(keep), "missing_named": sorted(set(named) - set(tab.columns)),
                              "rows_matched": round(float(j[keep[0]].notna().mean()), 4) if keep else None}
        cols += keep
        del tab, j
        gc.collect()
    return cols, notes


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def _softmax(z, race) -> np.ndarray:
    z = pd.Series(np.asarray(z, float))
    e = np.exp(z - z.groupby(race).transform("max"))
    return (e / e.groupby(race).transform("sum")).to_numpy()


def harville_top2(p, race) -> np.ndarray:
    """Each runner's Harville chance of finishing first or second from its race's win chances ``p``:
    p_i + sum over j != i of p_j p_i / (1 - p_j)."""
    p = np.clip(np.asarray(p, float), 0.0, 1.0 - 1e-12)
    o = p / (1.0 - p)
    s = pd.Series(o).groupby(np.asarray(race)).transform("sum").to_numpy()
    return np.clip(p + p * (s - o), 0.0, 1.0)


def race_scores(r: pd.DataFrame) -> pd.DataFrame:
    """One arm's runners (``z``, ``won``, ``bsp_p_norm``, ``placed``, ``two_place``) to a race table: the winner's
    log-loss under the BSP and under the model, and on 2-place races the place log-loss under Harville from each."""
    race = r.race_id.to_numpy()
    won = r.won.to_numpy(float)
    pb = _softmax(np.log(np.clip(r.bsp_p_norm.to_numpy(float), 1e-9, 1.0)), race)
    pm = _softmax(r.z.to_numpy(float), race)
    lw = lambda p: np.where(won > 0, -np.log(np.clip(p, 1e-12, 1.0)), 0.0)
    y = r.placed.to_numpy(float)
    two = r.two_place.to_numpy(bool)

    def lp(p):
        q = np.clip(harville_top2(p, race), 1e-12, 1 - 1e-12)
        return np.where(two, -(y * np.log(q) + (1 - y) * np.log(1 - q)), 0.0)
    t = pd.DataFrame({"race_id": race, "day": r.day.to_numpy(), "fold": r.fold.to_numpy(), "two": two,
                      "wb": lw(pb), "wm": lw(pm), "pb": lp(pb), "pm": lp(pm)})
    g = t.groupby("race_id", sort=False).agg(day=("day", "first"), fold=("fold", "first"), two=("two", "all"),
                                              wb=("wb", "sum"), wm=("wm", "sum"), pb=("pb", "sum"), pm=("pm", "sum"))
    g["win_gain"] = g.wb - g.wm
    g["place_gain"] = np.where(g.two, g.pb - g.pm, np.nan)
    return g.reset_index()


def place_flags(r: pd.DataFrame) -> pd.DataFrame:
    """``two_place``: the race's whole place market (a place SP and result on every runner) paid exactly 2."""
    ok = r.placed.notna() & (r.place_bsp > 1)
    whole = ok.groupby(r.race_id).transform("all")
    paid = r.placed.fillna(0).groupby(r.race_id).transform("sum")
    return r.assign(two_place=(whole & (paid == 2)).to_numpy())


def picks(r: pd.DataFrame, cuts: dict) -> pd.DataFrame:
    """The lay_bottom10 picks of one arm: each fold's own cut (``cuts``: fold -> the lay cuts)."""
    c = r.fold.map(lambda f: cuts[f][LAY_RULE]).to_numpy(float)
    return r[r.s.to_numpy(float) <= c]


def day_bootstrap(num: np.ndarray, den: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                  chunk: int = 250) -> np.ndarray:
    """Ratios sum(num) / sum(den) over days drawn with replacement (rows of ``num``/``den`` are days, columns are
    statistics; every statistic on the same draws). Returns (n_boot, statistics)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    g = len(num)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, num.shape[1]))
    for a in range(0, n_boot, chunk):
        b = min(chunk, n_boot - a)
        idx = rng.integers(0, g, size=(b, g))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:a + b] = num[idx].sum(1) / den[idx].sum(1)
    return out


def interval(draws, level: float = LEVEL) -> list:
    v = np.asarray(draws, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [None, None]
    a = (1 - level) / 2
    return [round(float(np.quantile(v, a)), 6), round(float(np.quantile(v, 1 - a)), 6)]


def paired_reading(races: dict, picked: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED, days=None) -> dict:
    """``races``: arm -> race_scores (the same races in every arm); ``picked``: arm -> its lay picks (day, won, bsp,
    placed, place_bsp, two_place). Every statistic of every arm on one set of day draws; each arm less current."""
    cur = races["current"].set_index("race_id")
    for a, t in races.items():
        if set(t.race_id) != set(cur.index):
            raise ValueError(f"arm {a}: not the races of current")
    all_days = sorted(set(cur.day)) if days is None else sorted(days)
    idx = pd.Index(all_days, name="day")
    cols_n, cols_d, names = [], [], []

    def add(name, num: pd.Series, den: pd.Series):
        names.append(name)
        cols_n.append(num.groupby(level=0).sum().reindex(idx, fill_value=0.0).to_numpy(float))
        cols_d.append(den.groupby(level=0).sum().reindex(idx, fill_value=0.0).to_numpy(float))

    for a, t in races.items():
        t = t.set_index("day")
        add(f"win_gain:{a}", t.win_gain, pd.Series(1.0, index=t.index))
        two = t[t.two]
        add(f"place_gain:{a}", two.place_gain, pd.Series(1.0, index=two.index))
        p = picked[a].set_index("day")
        w = p[p.bsp > 1]
        add(f"ae_win:{a}", w.won.astype(float), 1.0 / w.bsp)
        pl = p[p.two_place & (p.place_bsp > 1)]
        add(f"ae_place:{a}", pl.placed.astype(float), 1.0 / pl.place_bsp)
    N, D = np.column_stack(cols_n), np.column_stack(cols_d)
    keep = D.sum(1) > 0
    N, D = N[keep], D[keep]
    draws = day_bootstrap(N, D, n_boot, seed)
    point = dict(zip(names, (N.sum(0) / np.where(D.sum(0) > 0, D.sum(0), np.nan)).tolist()))
    col = {n: i for i, n in enumerate(names)}
    r6 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 6)
    out = {"days": int(keep.sum()), "races": int(len(cur)), "two_place_races": int(cur.two.sum()), "arms": {}}
    for a in races:
        arm = {}
        for s in ("win_gain", "place_gain", "ae_win", "ae_place"):
            k = f"{s}:{a}"
            arm[s] = {"value": r6(point[k]), "90%": interval(draws[:, col[k]])}
            if a != "current":
                c = f"{s}:current"
                arm[s]["less_current"] = {"value": r6(point[k] - point[c]),
                                          "90%": interval(draws[:, col[k]] - draws[:, col[c]])}
        arm["lays"] = {"win": int(len(picked[a][picked[a].bsp > 1])),
                       "place": int(len(picked[a][picked[a].two_place & (picked[a].place_bsp > 1)]))}
        out["arms"][a] = arm
    return out


def verdict(arm: dict, tol: float = WIN_TOL) -> dict:
    """The registered rule on one arm's paired reading."""
    w = (arm["win_gain"].get("less_current") or {}).get("90%", [None])[0]
    p = (arm["place_gain"].get("less_current") or {}).get("90%", [None])[0]
    win_ok = w is not None and w > tol
    place_ok = p is not None and p > 0
    return {"win_not_worse": bool(win_ok), "win_lower_90": w, "win_tolerance": tol, "place_better": bool(place_ok),
            "place_lower_90": p, "keep": bool(win_ok and place_ok)}


def lay_readings(picked: pd.DataFrame, comm: float, n_trials: int) -> dict:
    """The lay_bottom10 win and place lays (a lay risking 1 at the SP, netted by race and market, commission off a
    race's gain): return, 90% by day, t and the deflated Sharpe of the daily return (sp_harness.read)."""
    from research.greyhound.sp_harness import read
    out = {}
    for market, price, outcome, rows in (("win", "bsp", "won", picked[picked.bsp > 1]),
                                         ("place", "place_bsp", "placed",
                                          picked[picked.two_place & (picked.place_bsp > 1)])):
        if not len(rows):
            out[market] = {"bets": 0, "note": "no data found"}
            continue
        risk, gross = rs.hold("lay", rows[price], rows[outcome], np.ones(len(rows)))
        pr = rs.per_race(rows.day, rows.race_id, risk, gross, comm)
        r = read(pr, n_trials)
        out[market] = {k: r.get(k) for k in ("bets", "days", "roi_%", "roi_90%", "t", "dsr", "dsr_passed", "n_trials")}
    return out


def assemble(runners: dict, cuts: dict, prices: pd.DataFrame, comm: float, n_trials: int,
             n_boot: int = N_BOOT) -> dict:
    """``runners``: arm -> its test runners over every fold; ``cuts``: arm -> fold -> lay cuts. The price join (the
    place SP and result, research/greyhound/residual_strategies.join_prices), the race tables, the paired reading
    pooled and by fold, the verdicts and the lays."""
    key = ["race_id", "dog_id"]
    base = runners["current"]
    for a, r in runners.items():
        if len(r) != len(base) or not r[key].sort_values(key).reset_index(drop=True).equals(
                base[key].sort_values(key).reset_index(drop=True)):
            raise ValueError(f"arm {a}: not the runners of current")
    joined = place_flags(rs.join_prices(base, prices))[key + ["place_bsp", "placed", "two_place"]]
    races, picked = {}, {}
    for a, r in runners.items():
        r = r.merge(joined, on=key, how="left")
        r["two_place"] = r.two_place.fillna(False).astype(bool)
        races[a] = race_scores(r)
        picked[a] = picks(r, cuts[a])
    pooled = paired_reading(races, picked, n_boot)
    folds = {}
    for f in sorted(set(races["current"].fold)):
        fr = {a: t[t.fold == f] for a, t in races.items()}
        fp = {a: p[p.fold == f] for a, p in picked.items()}
        folds[f] = paired_reading(fr, fp, n_boot)
    res = {"tag": TAG, "arms": list(runners), "dropped": DROPPED, "rule": {"win_tolerance": WIN_TOL,
           "place": "90% lower bound of arm less current above 0"}, "n_boot": n_boot, "seed": BOOT_SEED,
           "n_trials": int(n_trials), "commission": comm,
           "coverage": {"runners": int(len(base)), "races": pooled["races"], "two_place_races": pooled["two_place_races"],
                        "days": pooled["days"]},
           "pooled": pooled, "by_fold": folds,
           "verdicts": {a: verdict(pooled["arms"][a]) for a in runners if a != "current"},
           "lays": {a: lay_readings(picked[a], comm, n_trials) for a in runners}}
    return res


def markdown(res: dict) -> str:
    c = res["coverage"]
    md = [f"## The residual batch ({res['tag']})", "",
          f"{c['runners']:,} runners of {c['races']:,} races on {c['days']} days ({c['two_place_races']:,} with a whole "
          f"2-place market); every arm on the same races and seeds, paired with current; 90% from {res['n_boot']:,} "
          f"day draws (seed {res['seed']}). Gains a race over the BSP (win) and over Harville from the BSP (place).", "",
          "| Arm | Win gain | 90% | Less current | 90% | Place gain | 90% | Less current | 90% | Keep |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a, x in res["pooled"]["arms"].items():
        w, p = x["win_gain"], x["place_gain"]
        lw, lp = w.get("less_current", {}), p.get("less_current", {})
        v = res["verdicts"].get(a, {})
        md.append(f"| {a} | {w['value']} | {w['90%']} | {lw.get('value', '')} | {lw.get('90%', '')} | {p['value']} | "
                  f"{p['90%']} | {lp.get('value', '')} | {lp.get('90%', '')} | {v.get('keep', '')} |")
    md += ["", "### The lay_bottom10 picks: A/E against 1/SP, and the lays at the SP", "",
           "| Arm | Win A/E | 90% | Less current | Place A/E | 90% | Less current | Win lay % | 90% | DSR | "
           "Place lay % | 90% | DSR |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, x in res["pooled"]["arms"].items():
        aw, ap = x["ae_win"], x["ae_place"]
        lw, lp = res["lays"][a]["win"], res["lays"][a]["place"]
        md.append(f"| {a} | {aw['value']} | {aw['90%']} | {(aw.get('less_current') or {}).get('value', '')} | "
                  f"{ap['value']} | {ap['90%']} | {(ap.get('less_current') or {}).get('value', '')} | "
                  f"{lw.get('roi_%')} | {lw.get('roi_90%')} | {lw.get('dsr')} | {lp.get('roi_%')} | {lp.get('roi_90%')} | "
                  f"{lp.get('dsr')} |")
    md += ["", "### By fold (arm less current)", "", "| Fold | Arm | Win | 90% | Place | 90% |", "|---|---|---|---|---|---|"]
    for f, r in res["by_fold"].items():
        for a, x in r["arms"].items():
            if a == "current":
                continue
            lw, lp = x["win_gain"]["less_current"], x["place_gain"]["less_current"]
            md.append(f"| {f} | {a} | {lw['value']} | {lw['90%']} | {lp['value']} | {lp['90%']} |")
    md += ["", f"Deflated Sharpe at {res['n_trials']:,} greyhound trials; commission {res['commission']}.",
           f"Verdicts: {json.dumps(res['verdicts'])}", "", "Not built: " +
           "; ".join(f"{k}: {v}" for k, v in res["dropped"].items())]
    return "\n".join(md)


# --------------------------------------------------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------------------------------------------------

def parse_folds(text: str) -> tuple:
    out = tuple(tuple(x.strip().split(":")) for x in text.split(",") if x.strip())
    for f in out:
        if len(f) != 2 or not all(len(v) == 10 for v in f):
            raise SystemExit(f"--folds: lo:hi as YYYY-MM-DD, got {f}")
    return out or FOLDS


def fit_arm(arm: str, folds, seeds, out: Path) -> int:
    from greyhound import fastloop as fl
    from sources.common import Store
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; built: {ARMS} (not built: {sorted(DROPPED)})")
    store = Store()
    df, meta = fl.load_cache(store)
    feats = base_features(df, meta)
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    d = df[keep]
    del df
    gc.collect()
    notes = {"arm": arm, "cache": {k: meta.get(k) for k in ("hash", "last_day")}, "touched_races_left_out": dropped,
             "base_features": len(feats)}
    if arm == "pit":
        stale = fl._stale_tables([f"pit_{t}" for t in PIT_TABLES])
        if stale:
            raise SystemExit(f"no reading: tables built by other engine code than the cache: {stale}")
        cols, pn = attach_pit(d, PIT_TABLES, meta, store)
        feats = feats + cols
        notes["pit"] = pn
    log.info("%s: %d rows, %d features", arm, len(d), len(feats))
    A = d[feats].to_numpy(np.float32, na_value=np.nan)
    m = d[[c for c in KEEP_COLS if c in d.columns]].reset_index(drop=True)
    del d
    gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    objective = "top2" if arm == "top2" else "win"
    notes.update({"objective": objective, "w2": W2 if objective == "top2" else None, "features": len(feats),
                  "folds": []})
    for lo, hi in folds:
        r, fn = run_fold(A, m, lo, hi, objective, seeds)
        log.info("%s fold %s..%s: %s", arm, lo, hi, {k: v for k, v in fn.items() if k != "seeds"})
        r.to_parquet(out / f"runners_{arm}_{lo}.parquet", index=False)
        notes["folds"].append(fn)
    (out / f"notes_{arm}_{'_'.join(f[0] for f in folds)}.json").write_text(json.dumps(notes, indent=1, default=str))
    return 0


def read_dir(folder: Path) -> tuple[dict, dict, list]:
    """Every arm's runners and cuts from the fit jobs' files under ``folder`` (any depth)."""
    runners, cuts, notes = {a: [] for a in ARMS}, {a: {} for a in ARMS}, []
    for p in sorted(folder.rglob("notes_*.json")):
        n = json.loads(p.read_text())
        notes.append(n)
        for f in n["folds"]:
            if "cuts" in f:
                cuts[n["arm"]][f["test"][0]] = f["cuts"]
    for p in sorted(folder.rglob("runners_*.parquet")):
        arm = p.stem.split("_")[1]
        runners[arm].append(pd.read_parquet(p))
    return runners, cuts, notes


def read(folder: Path, out: Path, folds=FOLDS, n_boot: int = N_BOOT) -> int:
    from greyhound.costs import commission
    from research.greyhound.sp_lay_review import load_prices
    from research.greyhound.trial_count import greyhound_trials
    from sources.common import Store
    runners, cuts, notes = read_dir(folder)
    want = {f[0] for f in folds}
    missing = {a: sorted(want - {r.fold.iloc[0] for r in runners[a] if len(r)}) for a in ARMS}
    missing = {a: v for a, v in missing.items() if v}
    if missing:
        raise SystemExit(f"no reading: folds missing {missing}")
    hashes = {n["cache"]["hash"] for n in notes}
    if len(hashes) != 1:
        raise SystemExit(f"no reading: the arms read different caches {sorted(map(str, hashes))}")
    runners = {a: pd.concat(v, ignore_index=True) for a, v in runners.items()}
    prices = load_prices(Store(), "2024-2026")
    res = assemble(runners, cuts, prices, commission(), greyhound_trials(), n_boot)
    res["folds"] = [list(f) for f in folds]
    res["fits"] = notes
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=ARMS, help="fit one arm on --folds and write its test runners")
    ap.add_argument("--read", help="the folder holding every arm's fit files: the paired reading")
    ap.add_argument("--folds", default="", help="lo:hi,... (YYYY-MM-DD); default sp_offset.FOLDS and Jun-Sep 2026")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--out", default="out/residual_batch")
    a = ap.parse_args(argv)
    folds = parse_folds(a.folds)
    if a.read:
        return read(Path(a.read), Path(a.out), FOLDS)
    if not a.arm:
        raise SystemExit("--arm or --read")
    return fit_arm(a.arm, folds, tuple(range(1, a.seeds + 1)), Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())

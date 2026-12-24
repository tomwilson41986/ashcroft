"""Our own past misses as columns for the main model, and the memory read fairly beside them (24 Dec 2026).

A miss is log(BSP / our price) less its race's mean, our price being exp/wf_history.py's: every runner from July 2021, each half-year priced by trees
fitted on what came before it. A race of day d reads misses to day d - 2, what the 03:00 run holds. The columns, missing where nothing is known:
    ms_own ms_riv ms_jky      model/miss_memory.py's terms with its own constants: the horse's misses, its rivals' misses since, the jockey's
    ms_trn ms_sire            the trainer's and the sire's, the jockey's way (120 days, shrunk by 30 runs)
    ms_mem                    the shift the served memory would give: 0.81 own + 0.77 riv + 0.77 jky
    ms_rivw                   how much ms_riv rests on, 0 to 1 (its weight over its weight + 3)
    ms_l1 ms_l2 ms_l3         the last three misses known, as they were
    ms_n ms_days              how many are held (460 days back at most), days since the last
Above zero: the market had the horse longer than we did. The trainer and the sire enter with coefficient 0, so the misses are adjusted for their field as
the served memory adjusts them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from model import miss_memory as mm
from research.lab import pool
from research.lab.core import ROOT, say

TERMS = ("own", "riv", "jky", "trn", "sire")
NAMES = ["ms_" + c for c in (*TERMS, "mem", "rivw", "l1", "l2", "l3", "n", "days")]


def memory(m: pd.DataFrame, people: pd.DataFrame, lag=2) -> pool.Memory:
    """pool.Memory on m (lab.meta, or whole races of it) and its people (core.Lab.people), the trainer and the sire beside the served terms."""
    served = json.loads((ROOT / "data/models/miss_memory.json").read_text())["coef"]
    M = pool.Memory(m.assign(jockey=people["jockey"].to_numpy()), lag=lag, coef={t: served.get(t, 0.0) for t in TERMS})
    for t, c in (("trn", "trainer"), ("sire", "stallion")):
        nm = people[c].iloc[M.at]
        M.book.key[t] = (pd.factorize(nm)[0].astype(np.int64), nm.ne("").to_numpy(), mm.TAU, mm.K_CONN)
    return M


def _race_mean(M, x):
    return (np.bincount(M.g, x) / np.bincount(M.g))[M.g]


def _miss(M, u):
    """The miss of each of M's rows; NaN through a race not wholly priced."""
    x = M.lb[M.at] + u[M.at]
    return x - _race_mean(M, x)


def columns(M, u) -> dict:
    """{name: float32 over u's rows}: every row's columns from the misses of the log shares u (NaN where there is no price)."""
    b, miss = M.book, _miss(M, u)
    seen = np.isfinite(miss).astype(float)
    X, shift = b.solve(miss, M.coef)
    rests = b.terms(seen, seen, tuple(M.coef))                   # each term's weight over its weight + K: 0 when it knows nothing
    known = seen[b.j] > 0
    i, j = b.i[known], b.j[known]                                # run i, its earlier runs j with a miss known, the latest first
    held = np.bincount(i, minlength=b.n)
    ago = np.arange(len(i)) - (np.cumsum(held) - held)[i]
    last, days = np.full((b.n, 3), np.nan), np.full(b.n, np.nan)
    last[i[ago < 3], ago[ago < 3]] = miss[j[ago < 3]]
    days[i[ago == 0]] = (b.day[i] - b.day[j])[ago == 0]
    served = [k for k, t in enumerate(M.coef) if M.coef[t] != 0]
    got = np.column_stack([np.where(rests > 0, X, np.nan), np.where(rests[:, served].any(1), shift, np.nan), rests[:, list(M.coef).index("riv")], last, held, days])
    out = {}
    for name, c in zip(NAMES, got.T, strict=True):
        out[name] = np.full(len(u), np.nan, np.float32)
        out[name][M.at] = c
    return out


def describe(lab, C, u) -> None:
    """How much of each column is known by year, and its correlation inside the race with the miss of the price it was made from, on the scored rows."""
    year, s = lab.meta["race_date"].str[:4].to_numpy(), lab.fold >= 0
    miss = lab.centre(np.log(lab.meta["bfsp"].to_numpy(float)) + u)
    say("   our own misses: share known by year; correlation inside the race with that race's own miss, scored rows (above zero: the same again)")
    for n, c in C.items():
        x = lab.centre(np.nan_to_num(c.astype(float)))
        k = s & np.isfinite(miss) & np.isfinite(c)
        r = np.corrcoef(x[k], miss[k])[0, 1] if k.sum() > 2 and x[k].std() > 0 else np.nan
        say(f"     {n:8s} " + " ".join(f"{y} {np.isfinite(c[year == y]).mean():.2f}" for y in np.unique(year)) + f"   {r:+.3f}")


def refitted(M, u, fold, terms=TERMS, rounds=4) -> tuple:
    """(the price with the memory of its own misses, {fold: coefficients}): miss_memory.refit's least squares, on the folds before each only. The first
    fold is corrected by the fit on itself and is there for the curve's first fit alone, as pool_smooth's is: never scored."""
    b, miss, f = M.book, _miss(M, u), np.asarray(fold)[M.at]
    ks, fits, shift = np.unique(f[f >= 0]), {}, np.zeros(len(u))
    for k in ks[1:]:
        keep, coef = (f >= 0) & (f < k) & np.isfinite(miss), dict.fromkeys(terms, 0.6)
        for _ in range(rounds):
            X = b.solve(miss, coef)[0]
            Z = np.column_stack([c - _race_mean(M, c) for c in X.T])
            coef = dict(zip(terms, map(float, np.linalg.lstsq(Z[keep], miss[keep], rcond=None)[0])))
        s = b.solve(miss, coef)[1]
        now = (f == k) | (k == ks[1]) & (f == ks[0])
        fits[int(k)], shift[M.at[now]] = coef, (s - _race_mean(M, s))[now]
    return pool.soft(u - shift, M.s), fits


def read(lab, arms: dict, control: dict, base=None) -> dict:
    """pool.read's lines for prices (log shares over the lab's rows) on the folds after the first: as they are, then each with its curve redrawn on the
    earlier folds. Only races every arm has priced."""
    from research.lab import score
    ok = (lab.fold >= 0) & np.all([np.isfinite(u) for u in arms.values()], 0)
    ok &= (np.bincount(lab.race, ~ok, lab.R) == 0)[lab.race]
    rows = np.flatnonzero(ok)
    fold, race, lb = lab.fold[rows], lab.race[rows], np.log(lab.meta["bfsp"].to_numpy(float)[rows])
    late, first = fold > fold.min(), np.unique(fold)[1]
    R, out = score.Races(lab, rows[late]), {}
    for how, f in (("as they are", lambda u: lab.race_softmax(u, rows)), ("curve matched", lambda u: pool.curve(lab.race_softmax(u, rows), lb, race, fold, first=first))):
        say(f"--- {how}: {int(late.sum()):,} runners of folds {', '.join(map(str, np.unique(fold)[1:]))} ({int((lab.fold >= 0).sum()) - len(rows):,} scored runners in races some arm "
            "has not priced)")
        out[how] = pool.read(R, {n: f(u[rows])[late] for n, u in arms.items()}, control, cuts=how == "curve matched", base=base, say=say)
    return out


def against(lab, tag, mine, other, theirs, hist, people) -> dict:
    """tag's price, which holds our misses in its columns, against the other's with the memory outside. The other's memory knows wf_history's misses
    before the first fold, as the columns do; the memory refitted on tag's own price starts empty."""
    say(f"\n(the report above puts the served memory on {tag} as on every price, which counts a miss twice: what follows is the reading)")
    M, warm = memory(lab.meta, people), np.where(lab.fold >= 0, theirs, np.where(lab.meta["race_date"].to_numpy(str) < first_day(lab), hist, np.nan))
    served, refit = f"{other} + served memory", f"{other} + memory refitted"
    arms = {other: theirs, served: M.on(warm), tag: mine}
    for n, u, at in ((other, warm, refit), (tag, mine, f"{tag} + memory refitted")):
        arms[at], fits = refitted(M, u, lab.fold)
        say(f"the memory refitted on {n}, by fold: " + "; ".join(f"{k}: " + ", ".join(f"{t} {v:.2f}" for t, v in c.items()) for k, c in fits.items()))
    out = read(lab, arms, {served: other, refit: served, tag: served, f"{tag} + memory refitted": refit}, base=other)
    say(f"{tag} with nothing on top against the memory refitted outside")
    return out | {"outside": read(lab, {k: arms[k] for k in (refit, tag)}, {tag: refit})["curve matched"]}


def first_day(lab) -> str:
    """The first day of the first scored fold (rows run by date)."""
    return str(lab.meta["race_date"].to_numpy()[lab.fold == 0][0])

"""The sum by cell: a ridge of every feature whose weights belong to the race's code, a handicap or not, and how many runs we hold on the horse.

Cells: code (flat, all-weather, hurdle, chase, bumper) x handicap x runs held (mr_n, the market readings behind the horse, cut at 0.5, 1.5, 3.5, 8).
The handicap flag is read off the words of the race type's levels (names.json's cats, the vocabulary build.py coded race_type_cat with): the results
table's "Non-Handicap" is not one, as model/feature_fixes.says_handicap reads it under the 1224 repairs.

The pooled ridge first, then each cell's ridge towards it (linear._fit's form): b_cell = b0 + (G + pull)^-1 (c - G b0), on linear.frame's columns
(training spread 1), so the pull is in rows. The pooled penalty and the one pull every cell gets are chosen once, on the last six months of fold 0's
training rows, and held for the other folds. The look's pull of 100 was set on 118 columns; on 1,318 (real development rows of before the scored
folds, products of the 118) 100 read 0.5221, 1,000 to 3,000 0.5074 and the pooled fit 0.5350: the pull must grow with the columns.

Cross-fitted: the training rows in 10 time blocks of whole days, each scored by the fit without it and without the block on either side (a
neighbour's features hold this block's prices); the scored rows by the fit on every training row.

Memory: a cell's normal equations are made, solved and dropped before the next cell's, in double; only the pooled ones are kept by block. So the
peak is the frame (fold 4: 625,121 rows of 1,460 columns and the spare ones, single: 4.0 GB) and about twenty-five p x p matrices (0.45 GB) beside
the mapped matrix (3.9 GB, given back when asked for), not 45 x 10 of them, at the price of a second pass over the rows."""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from scipy.linalg import cholesky
from scipy.linalg.lapack import dtrtri

from research.lab import linear as ln

CODES = ("flat", "aw", "hurdle", "chase", "nhflat")
RUNS, STAGES, BLOCKS = "mr_n", (0.5, 1.5, 3.5, 8), 10
PULLS = (100.0, 300.0, 1e3, 3e3, 1e4, 3e4)


# --- the cells
def handicap(lab) -> np.ndarray:
    levels = lab.info["cats"].get("race_type_cat")
    if not levels:
        raise ValueError("no data found: the race type's levels are not in names.json")
    text = pd.Series(levels, dtype=str).str.lower().str.replace(r"non.handicap", " ", regex=True)
    yes, c = text.str.contains("handicap|nursery").to_numpy(), np.nan_to_num(lab.col("race_type_cat"), nan=-1).astype(int)
    if c.max() >= len(yes):
        raise ValueError("a race type's code outside its levels")
    return (c >= 0) & yes[c]


def cells(lab) -> np.ndarray:
    """A cell a runner of the lab: code * 10 + handicap * 5 + stage (no reading counts as no run held)."""
    code = lab.meta["code"].map({c: i for i, c in enumerate(CODES)}).fillna(0).to_numpy(int)
    return code * 10 + handicap(lab) * 5 + np.digitize(np.nan_to_num(lab.col(RUNS)), STAGES)


def label(c) -> str:
    return f"{CODES[c // 10]} {'hcap' if c % 10 >= 5 else 'not'} {('0', '1', '2-3', '4-7', '8+')[c % 5]}"


# --- the solves
def _gram(Z, y, ix):
    p = Z.shape[1]
    A, c = np.zeros((p, p)), np.zeros(p)
    for s in range(0, len(ix), ln.CHUNK):
        i = ix[s:s + ln.CHUNK]
        X = Z[i].astype(np.float64)
        A += X.T @ X
        c += X.T @ y[i]
    return A, c


def _dot(Z, ix, B):
    B = np.asarray(B, np.float32)
    return np.concatenate([Z[ix[s:s + ln.CHUNK]] @ B for s in range(0, len(ix), ln.CHUNK)] or [np.zeros((0, *B.shape[1:]), np.float32)]).astype(float)


def _own(A, pull) -> float:
    """How many directions of the columns the cell's own rows set: the trace of (A + pull)^-1 A."""
    return len(A) - pull * float((dtrtri(cholesky(A + pull * np.eye(len(A)), lower=True), lower=1)[0] ** 2).sum())


def blocks(day, n=BLOCKS) -> np.ndarray:
    """n time blocks of about as many rows, a day never in two."""
    k = np.unique(day, return_inverse=True)[1]
    c = np.bincount(k)
    return np.minimum((np.cumsum(c) - c / 2) * n // len(day), n - 1).astype(int)[k]


def cross(Z, y, cell, block, lam, pull, near=1, own=None, keep=None):
    """(the pooled score, the cells') of every row of Z. block: a training row's time block, -1 a row to score. A training row is scored by the fit
    without its block and the `near` blocks on either side (-1: by its own fit), the others by the fit on every training row. pull inf: the pooled
    fit. own: a dict given each cell's (training rows, directions its own rows set). keep: a dict given the weights the rows to score get, by cell, and the
    pooled ones ("pooled") for a cell without a training row."""
    bs = np.unique(block[block >= 0])
    ix = {b: np.flatnonzero(block == b) for b in (*bs, -1)}
    P = {b: _gram(Z, y, ix[b]) for b in bs}
    A, c = sum(g[0] for g in P.values()), sum(g[1] for g in P.values())
    b0, u, out = {}, np.zeros(len(Z)), {t: [b for b in bs if t >= 0 and abs(b - t) <= near] for t in ix}
    for t, off in out.items():
        n = sum(len(ix[b]) for b in bs if b not in off)
        if not n:
            raise ValueError(f"no training rows are left for block {t}")
        b0[t] = ln.solve(A - sum(P[b][0] for b in off), c - sum(P[b][1] for b in off), lam * n)
        u[ix[t]] = _dot(Z, ix[t], b0[t])
    del P, A
    if keep is not None:
        keep["pooled"] = b0[-1]
    v = u.copy()
    if not np.isfinite(pull):
        return u, v
    for g in np.unique(cell):
        at = {t: i[cell[i] == g] for t, i in ix.items()}
        by = {b: _gram(Z, y, at[b]) for b in bs if len(at[b])}
        if not by:
            continue
        A, c = sum(x[0] for x in by.values()), sum(x[1] for x in by.values())
        for t, i in at.items():
            off = [b for b in out[t] if b in by]
            if len(i) and len(off) < len(by):
                M = A - sum(by[b][0] for b in off) if off else A
                v[i] += _dot(Z, i, ln.solve(M, c - sum(by[b][1] for b in off) - M @ b0[t], pull))
        if keep is not None:
            keep[int(g)] = b0[-1] + ln.solve(A, c - A @ b0[-1], pull)
        if own is not None:
            own[int(g)] = (sum(len(at[b]) for b in bs), _own(A, pull))
        del by, A
    return u, v


def choose(Z, y, cell, race, ly, fit, held, lams=ln.LAMS, pulls=PULLS, start=None) -> tuple:
    """(pooled penalty, a share of the rows; pull) with the least error on the rows `held`, fitted on the rows `fit`: the pooled first, then the
    pull with it. inf is no correction by cell. start: what the scores are added to when read."""
    o, who = 0.0 if start is None else start[held], cell[held]
    A, c = _gram(Z, y, fit)
    B = np.stack([ln.solve(A, c, lam * len(fit)) for lam in lams], 1)
    del A
    U = _dot(Z, held, B)
    e = [ln.error(o + u, race[held], ly[held]).mean() for u in U.T]
    j = int(np.argmin(e))
    V = np.repeat(U[:, j:j + 1], len(pulls), 1)
    for g in np.unique(who):
        i, k = fit[cell[fit] == g], who == g
        if len(i):
            A, c = _gram(Z, y, i)
            V[k] += _dot(Z, held[k], np.stack([ln.solve(A, c - A @ B[:, j], q) for q in pulls], 1))
    e2 = [ln.error(o + v, race[held], ly[held]).mean() for v in V.T]
    ln.say("  pooled ridge, held-out error by penalty", " ".join(f"{a:g}:{x:.5f}" for a, x in zip(lams, e)))
    ln.say("  by cell, by the pull to the pooled   ", " ".join(f"{a:g}:{x:.5f}" for a, x in zip(pulls, e2)))
    return lams[j], (pulls[int(np.argmin(e2))] if min(e2) < e[j] else np.inf)


# --- the trees' start and columns
def best_rival(s, race) -> np.ndarray:
    """s less the best of the race's other runners (NaN alone in the race)."""
    r = np.unique(race, return_inverse=True)[1]
    o = np.lexsort((-s, r))
    first = np.flatnonzero(np.r_[True, r[o][1:] != r[o][:-1]])
    size = np.diff(np.r_[first, len(o)])
    top, lead = s[o[first]][r], np.zeros(len(s), bool)
    lead[o[first]] = True
    second = np.where(size > 1, s[o[np.minimum(first + 1, len(o) - 1)]], np.nan)[r]
    return s - np.where(lead, second, np.where(size[r] > 1, top, np.nan))


def three(s, race) -> dict:
    r = np.unique(race, return_inverse=True)[1]
    return {"sum": s, "sum_share": ln.logshare(s, r) + np.log(np.bincount(r)[r]), "sum_gap": best_rival(s, r)}


def _day(lab, rows):
    return np.asarray(lab.meta["race_date"].to_numpy(), dtype="datetime64[D]").astype(np.int64)[rows]


def _settle(lab, d) -> tuple:
    """The two settings from the last six months of the training rows of d, fold 0's."""
    lab.cell_settings = choose(d.Z, d.y, cells(lab)[d.rows], d.race, d.ly, np.arange(d.n_fit), np.arange(d.n_fit, d.n_tr))
    ln.say(f"  chosen once, for every fold: pooled penalty {lab.cell_settings[0]:g} of the rows, pull {lab.cell_settings[1]:g} rows")
    return lab.cell_settings


def sum_columns(lab, k, rows, n_train, keep=None) -> dict:
    """rt.fit's extra: the sum by cell as the trees' start and as three columns. keep(frame, {cell: weights}): the fit the scored rows get."""
    if not hasattr(lab, "cell_settings") and k != 0:
        _settle(lab, ln.frame(lab, *lab.folds()[0][1:]))
        gc.collect()
    d = ln.frame(lab, rows[:n_train], rows[n_train:])
    if not np.array_equal(d.rows, rows):
        raise ValueError("the sum's rows are not the trees'")
    lam, pull = getattr(lab, "cell_settings", None) or _settle(lab, d)
    cell, own, weights = cells(lab)[rows], {}, None if keep is None else {}
    b = np.r_[blocks(_day(lab, rows[:n_train])), np.full(len(rows) - n_train, -1)]
    u, s = cross(d.Z, d.y, cell, b, lam, pull, own=own, keep=weights)
    if keep:
        keep(d, weights)
    tell(u, s, d.race, d.ly, cell, b, own, d.Z.shape[1])
    return {"start": s, **three(s, d.race)}


def tell(u, s, race, ly, cell, block, own, p):
    """The error of the cross-fitted training scores beside the scored rows' (much better in training is a leak), and what each cell's own fit does."""
    e0, e, t = ln.error(u, race, ly), ln.error(s, race, ly), block >= 0
    for nm, x in (("pooled ridge", e0), ("sum by cell", e)):
        ln.say(f"  {nm:12s} error {x[t].mean():.5f} on the training rows cross-fitted, {x[~t].mean():.5f} on the scored; by time block "
               + " ".join(f"{x[block == b].mean():.4f}" for b in np.unique(block[t])))
    near = e[block == block.max()].mean()
    if near < 0.95 * e[~t].mean():
        ln.say(f"  READ THIS: the last training block's error is {1 - near / e[~t].mean():.1%} under the scored rows': a leak, or an easier season")
    ln.say("  cell: training rows, directions its own rows set (the own fit's weight: their share of the columns); on the scored rows the spread of its "
           "shift and the error less the pooled fit's")
    for g, (n, w) in sorted(own.items()):
        i = (cell == g) & ~t
        ln.say(f"    {label(g):16s} {n:8,} {w:7.1f} ({w / p:.3f})"
               + (f"  {(s - u)[i].std():.3f}  {(e - e0)[i].mean():+.4f} on {i.sum():,}" if i.any() else "  none scored"))
    q = [w * n for n, w in own.values()]
    if q:
        ln.say(f"  the own fits' weight, by rows: {sum(q) / p / sum(n for n, _ in own.values()):.3f}")


# --- the last mile: what is left over by a price
COUNTRY = ("IRE", "GB", "FR", "USA", "GER", "other")


def birth(lab) -> np.ndarray:
    """The country in the horse's name ("Autocrat (IRE)"), an index into COUNTRY; a name without one is British."""
    c = lab.meta["horse_name"].astype(str).str.extract(r"\(([A-Za-z]{2,3})\)\s*$")[0].str.upper().fillna("GB")
    return c.map({x: i for i, x in enumerate(COUNTRY)}).fillna(len(COUNTRY) - 1).to_numpy(int)


def birth_columns(lab, rows, spread, few=2) -> np.ndarray:
    """1 for a horse of a country in a code with `few` runs held or fewer, less its race's mean, over its spread on the rows `spread`: country x
    code, those that occur there."""
    code = lab.meta["code"].map({c: i for i, c in enumerate(CODES)}).fillna(0).to_numpy(int)
    k = np.where(np.nan_to_num(lab.col(RUNS)) <= few, code * len(COUNTRY) + birth(lab), -1)
    out = []
    for j in range(len(CODES) * len(COUNTRY)):
        x = lab.centre(k == j)
        if (sd := np.sqrt(np.mean(x[spread] ** 2))) > 0:
            out.append(np.clip(x[rows] / sd, -ln.CLIP, ln.CLIP).astype(np.float32))
    return np.stack(out, 1) if out else np.zeros((len(rows), 0), np.float32)


def wrong_horses(race, seed=7) -> np.ndarray:
    """An index that gives each runner another's row of its race, by chance (rows race by race)."""
    r = np.unique(race, return_inverse=True)[1]
    out = np.empty(len(r), int)
    out[np.argsort(r, kind="stable")] = np.lexsort((np.random.default_rng(seed).random(len(r)), r))
    return out

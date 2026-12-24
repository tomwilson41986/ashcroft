"""The served recipe's LightGBM members on the lab's matrix, one rule a tag, a fold a job (24 Dec 2026).

Settings of the served members (research/next/iter139.json through evaluate_oos.py): model/bfsp_model.DEFAULT_PARAMS with extra_trees and 500 rows a leaf,
rows from 2021-01-01, category codes of the fold's own training rows, and the three dropped families left out by the matrix. Halved for tonight: learning
rate 0.04 for 0.02, 6,000 rounds for 12,000 (race_xent 8,000 for 16,000). One thing is not as served: evaluate_oos keeps the last 60 training days back to stop
on; here the rounds are fixed beforehand, so those days are in the fit. Against cx2 that is a small help; between these members it is the same for all.

    logit   the main member: Huber on the logit of the runner's share of the BSP book
    rel     ideas race_rel: squared error on the log share with the race's mean taken off the RESIDUAL, so no split is spent on a race's level
    rx      race_xent: the race's cross-entropy to the BSP book
split=True (own_half): one booster on handicaps and one on the rest, each pricing its own races.

The scored fold's error is printed every 1,000 rounds to be read, never to choose by. LAB_FOLD: that fold only, prices in out/lab/<tag>_f<k>.csv
(research/lab/collect.py puts the folds together). LAB_MINUTES (300): a fit that would pass it stops there and says it is not the rule.
"""
from __future__ import annotations

import gc
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from model.bfsp_model import DEFAULT_PARAMS
from research.lab.core import KEY, out_dir, say

PARAMS = {**DEFAULT_PARAMS, "learning_rate": 0.04, "min_child_samples": 500, "extra_trees": True, "seed": 42}
ROUNDS, EVERY, T0 = {"logit": 6000, "rel": 6000, "rx": 8000}, 1000, time.time()


class ByRace:
    """Rows whose races lie together: a race's sum is one reduceat."""

    def __init__(self, race):
        self.st = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
        self.size = np.diff(np.r_[self.st, len(race)])
        if len(np.unique(race)) != len(self.st):
            raise ValueError("a race's runners do not lie together")

    def spread(self, x):
        return np.repeat(x, self.size)

    def less_mean(self, x):
        return x - self.spread(np.add.reduceat(x, self.st) / self.size)

    def share(self, s):
        e = np.exp(s - self.spread(np.maximum.reduceat(s, self.st)))
        return e / self.spread(np.add.reduceat(e, self.st))


def race_rel(y, by):
    """Half the squared race-centred residual: gradient r less its race's mean, hessian 1 (the diagonal is 1 - 1/n; 1 bounds it)."""
    one = np.ones(len(y))
    return lambda f, ds=None: (by.less_mean(f - y), one)


def race_xent(p, by):
    """model/bfsp_model.race_xent_objective (the score a log price) on rows already race by race."""
    def go(f, ds=None):
        q = by.share(-np.asarray(f, float))
        return p - q, np.maximum(q * (1 - q), 1e-6)
    return go


def recipe(kind, y, by) -> tuple:
    """(label, LightGBM's objective, the score a log share up to the race's constant)."""
    p = np.exp(y)
    if kind == "logit":
        q = np.clip(p, 1e-6, 1 - 1e-6)                          # model/bfsp_model.build_target and invert_target
        return np.log(q / (1 - q)), "huber", lambda s: -np.logaddexp(0, -s)
    if kind == "rel":
        return y, race_rel(y, by), lambda s: s
    if kind == "rx":
        return p, race_xent(p, by), lambda s: -s
    raise ValueError(f"no member {kind!r}")


def memory() -> str:
    """This process's own memory now and at its height so far, the mapped matrix not counted where Linux says."""
    try:
        s = dict(line.split(":", 1) for line in open("/proc/self/status"))
        return f"{int(s['RssAnon'].split()[0]) / 1e6:.1f} GB held (height {int(s['VmHWM'].split()[0]) / 1e6:.1f}, the mapped matrix in it)"
    except (OSError, KeyError):
        return "memory not known"


def handicap(lab) -> np.ndarray:
    """Runners in handicaps: the race type says Handicap or Nursery and not Non-Handicap (the text is in the matrix's category levels)."""
    levels = lab.info["cats"]["race_type_cat"]
    yes = np.array([("Handicap" in t or "Nursery" in t) and "Non-Handicap" not in t for t in levels] + [False])   # the last: a level not seen, code -1
    if not yes.any() or yes.all():
        raise ValueError(f"the race types do not name handicaps: {levels[:5]}")
    h = yes[lab.col("race_type_cat").astype(int)]
    share = (np.bincount(lab.race, h, lab.R) / np.bincount(lab.race, minlength=lab.R))[lab.race]
    if (mixed := np.unique(lab.race[(share > 0) & (share < 1)])).size:
        say(f"   {len(mixed)} races hold both handicap and other rows: the majority decides")
    return share > 0.5


def fit(lab, kind, tr, te, names, k, rounds, until) -> np.ndarray:
    """One booster on rows tr of fold k; the log share (its race's constant off) of rows te."""
    if np.isin(te, tr).any() or not lab.meta["race_date"].iloc[tr].max() < lab.meta["race_date"].iloc[te].min():
        raise ValueError(f"fold {k}: a scored row, or a day not before it, is in the fit")
    if not np.isfinite(lab.y[tr]).all():
        raise ValueError("a training row has no BSP")
    label, objective, back = recipe(kind, lab.y[tr], ByRace(lab.race[tr]))
    t = time.time()
    # binned from one single-precision copy, which LightGBM lets go once it has read it
    ds = lgb.Dataset(lab.X(tr, names, fold=k), label=label, params=PARAMS, free_raw_data=True).construct()
    gc.collect()
    Xt, lb = lab.X(te, names, fold=k), np.log(lab.meta["bfsp"].to_numpy(float)[te])
    q, R = np.exp(lab.y[te]), len(np.unique(lab.race[te]))
    say(f"fold {k}, {kind}: {len(tr):,} training rows to {lab.meta['race_date'].iloc[tr].max()}, {len(te):,} scored from {lab.meta['race_date'].iloc[te].min()}, "
        f"{len(names):,} features, {rounds:,} rounds at {PARAMS['learning_rate']}; binned in {time.time() - t:.0f}s, {memory()}")
    s, at, t = np.zeros(len(te)), 0, time.time()

    def watch(env):
        nonlocal s, at
        i, late = env.iteration + 1, time.time() > until
        if i == 200:
            pace = (time.time() - t) / i
            say(f"   {pace:.3f}s a round: {pace * rounds / 60:.0f} minutes for the {rounds:,}, {(until - time.time()) / 60:.0f} left; {memory()}")
        if i % EVERY == 0 or i == rounds or late:
            s, at = s + env.model.predict(Xt, start_iteration=at, num_iteration=i - at, raw_score=True), i
            u = lab.race_softmax(back(s), te)
            say(f"   {i:6,} rounds, {(time.time() - t) / 60:5.1f} min: error {np.abs(u + lb).mean():.5f}  cross-entropy {1e3 * (q * (lab.y[te] - u)).sum() / R:.2f}")
        if late and i < rounds:
            say(f"   NOT THE RULE: stopped by the clock at {i:,} of {rounds:,} rounds")
            raise lgb.callback.EarlyStopException(env.iteration, [])

    lgb.train({**PARAMS, "metric": "None", "objective": objective}, ds, num_boost_round=rounds, callbacks=[watch])
    if at == 0:
        raise RuntimeError("no round was read")
    return lab.race_softmax(back(s), te)


def save(lab, name, u) -> None:
    ok = np.flatnonzero(np.isfinite(u))
    lab.meta.iloc[ok][KEY].assign(predicted_bfsp=np.exp(-u[ok])).to_csv(out_dir() / f"{name}.csv", index=False)
    say(f"{name}: {len(ok):,} prices saved")


def run(lab, tag, kind, groups_out=(), split=False, rounds=None) -> np.ndarray:
    """One tag over the folds (LAB_FOLD: one of them), its prices saved and read."""
    want, minutes = os.environ.get("LAB_FOLD", "").strip(), float(os.environ.get("LAB_MINUTES") or 300)
    todo = [f for f in lab.folds() if want in ("", str(f[0]))]
    if not todo:
        raise ValueError(f"no fold {want!r}")
    names, rounds, u = lab.names_of(groups_out=groups_out), rounds or ROUNDS[kind], np.full(lab.n, np.nan)
    parts = [("handicaps", h := handicap(lab)), ("the rest", ~h)] if split else [("", np.ones(lab.n, bool))]
    jobs = [(k, w, tr[m[tr]], te[m[te]]) for k, tr, te in todo for w, m in parts]
    for i, (k, w, tr, te) in enumerate(jobs):
        # what is left of the clock, shared by the rows still to be fitted
        left = T0 + 60 * minutes - time.time()
        if w:
            say(f"{w}: {len(tr):,} of the fold's training rows")
        u[te] = fit(lab, kind, tr, te, names, k, rounds, time.time() + left * len(tr) / sum(len(j[2]) for j in jobs[i:]))
        gc.collect()
    name = f"{tag}_f{want}" if want else tag
    save(lab, name, u)                                           # before anything else can go wrong
    lab.report(name, u, against=("gate_fxhm", "cx2", "stn2"))
    return u

"""LightGBM on the loss the owner reads: the miss of the log share AFTER the race is normalised (24 Dec 2026).

The served main member's Huber loss is read runner by runner, so its trees must also learn how strong the field is. Here a race's scores are
normalised first: v = u less the race's log-sum, less the log share of the BSP book. Loss, summed over runners: pseudo-Huber(v, d), nearly
the absolute error past d, plus kl x the race's cross-entropy to the BSP. Pilot (118 features, 110,000 rows): -0.0073 (-0.0086 to -0.0061) with
kl 10 against the runner-by-runner Huber, cross-entropy better too; kl 2 took more off the error by stretching the curve.

fit() is one arm over the folds: the settings and rounds fixed beforehand, the error by rounds printed to be read, never to choose by. Its extra
columns may hold one named "start": no column but the score the trees begin from, added inside the losses by hand and to the forecast.
"""
from __future__ import annotations

import gc
import time

import numpy as np

from research.lab import linear as ln

PARAMS = dict(metric="None", num_leaves=127, min_child_samples=500, extra_trees=True, feature_fraction=0.3, bagging_fraction=0.5, bagging_freq=1,
              lambda_l1=0.1, lambda_l2=0.1, verbose=-1, seed=42, deterministic=True, force_col_wise=True)
RATE, ROUNDS, BINS = 0.06, 3000, 63


class RaceLoss:
    """Gradient and hessian in the raw score u of rows whose races lie together."""

    def __init__(self, race, ly, d=0.3, kl=10.0, absolute=1.0):
        self.st = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
        self.r = np.repeat(np.arange(len(self.st)), np.diff(np.r_[self.st, len(race)]))
        if len(np.unique(race)) != len(self.st):
            raise ValueError("a race's runners do not lie together")
        self.ly, self.q, self.d, self.kl, self.a = ly, np.exp(ly), d, kl, absolute

    def parts(self, u):
        m = np.maximum.reduceat(u, self.st)[self.r]
        e = np.exp(u - m)
        z = np.add.reduceat(e, self.st)[self.r]
        return e / z, u - m - np.log(z) - self.ly

    def value(self, u) -> float:
        p, v = self.parts(np.asarray(u, float))
        return float((self.a * self.d * (np.sqrt(1 + (v / self.d) ** 2) - 1) - self.kl * self.q * v).sum())

    def __call__(self, u, _=None):
        p, v = self.parts(np.asarray(u, float))
        c = np.sqrt(1 + (v / self.d) ** 2)
        a = self.a * v / self.d / c
        return a - p * np.add.reduceat(a, self.st)[self.r] + self.kl * (p - self.q), self.a / self.d / c + self.kl * p * (1 - p)


class RelLoss(RaceLoss):
    """Squared error with the race's mean taken off the residual, not off the label: the trees never spend a split on the race's level."""

    def _miss(self, u):
        r = np.asarray(u, float) - self.ly
        return r - (np.add.reduceat(r, self.st) / np.bincount(self.r))[self.r]

    def value(self, u) -> float:
        return float((self._miss(u) ** 2).sum() / 2)

    def __call__(self, u, _=None):
        return self._miss(u), np.ones(len(self.ly))


def fit(lab, tag, kl=10.0, d=0.3, absolute=1.0, loss=RaceLoss, groups_out=(), extra=None, folds=range(5), params=None, rate=RATE,
        rounds=ROUNDS, bins=BINS, minutes=285.0, report=True, stretch=True, whole=False, keep=None):
    """kl None: the control, the runner-by-runner Huber on the same rows. absolute 0: the race's cross-entropy alone. loss: RaceLoss or RelLoss.
    extra(lab, k, rows, n_train) -> {name: column over those rows}, cross-fitted on the training rows. Returns [(rows, u), ...].
    stretch: fewer rounds at a higher rate when the clock is short; without it the rounds and rate stay and the clock only stops them;
    whole: a fit the clock would cut is an error instead. keep(k, booster, the names of its columns): the fit itself, for a price that has to be made again later."""
    import lightgbm as lgb
    clock, parts, names = ln.Clock(minutes), [], lab.names_of(groups_out=groups_out) if groups_out else lab.names
    ly, race, P = np.asarray(lab.y, float), lab.race, {**PARAMS, **(params or {})}
    if kl is None:
        P["objective"] = "huber"
    todo = [f for f in lab.folds() if f[0] in tuple(folds)]
    for i, (k, tr, te) in enumerate(todo):
        tr = tr[np.isfinite(ly[tr])]
        more = extra(lab, k, np.r_[tr, te], len(tr)) if extra else {}
        s = np.asarray(more.pop("start", np.zeros(len(tr) + len(te))), float)
        s, st = s[:len(tr)], s[len(tr):]
        X, Xt = lab.X(tr, names, fold=k), lab.X(te, names, fold=k)
        if more:
            # in single precision before they are joined: one double column makes the whole copy double (6.5 GB beside X's 3.3)
            X = np.column_stack([X] + [c[:len(tr)].astype(np.float32) for c in more.values()])
            Xt = np.column_stack([Xt] + [c[len(tr):].astype(np.float32) for c in more.values()])
        ds = lgb.Dataset(X, label=ly[tr] - s if kl is None else ly[tr], params={**ln.DATA, "max_bin": bins}, free_raw_data=True).construct()
        del X
        gc.collect()
        L = None if kl is None else loss(race[tr], ly[tr], d, kl, absolute)
        p = {**P, "objective": P.get("objective") if L is None else lambda u, _, L=L, s=s: L(u + s)}
        t = time.time()
        lgb.train({**p, "learning_rate": rate}, ds, num_boost_round=20)
        pace = (time.time() - t) / 20
        fits = int(60 * clock.share(len(todo) - i, overhead=6.0) / pace)
        n, lr = (rounds, rate) if fits >= rounds or not stretch else (fits, min(rate * rounds / fits, 0.12))
        ln.say(f"fold {k}: {len(tr):,} training rows, {len(names) + len(more):,} columns, {pace:.3f} s a round: {n:,} rounds at rate {lr:.3f}, {pace * n / 60:.0f} minutes")
        b = lgb.train({**p, "learning_rate": lr}, ds, num_boost_round=n, callbacks=[ln._stop_at(clock.end - 60 * clock.after)])
        if b.current_iteration() < n:
            late = time.time() > clock.end - 60 * clock.after
            ln.say(f"    {'NOT THE RULE: the clock stopped the fit' if late else 'no split left: the fit ended'} at {b.current_iteration():,} of {n:,} rounds")
            if late and whole:
                raise TimeoutError(f"{tag}: the clock cut a fit that has to be whole")
        if keep:
            keep(k, b, [*names, *more])
        u = b.predict(Xt, raw_score=True)
        ln.curve(b, Xt, st, race[te], ly[te])
        if more:
            g = b.feature_importance("gain")
            ln.say("    share of the gain of the added columns:", ", ".join(f"{c} {x / g.sum():.3f}" for c, x in zip(more, g[-len(more):])))
        parts.append((te, st + u))
        del ds, b, Xt, p, L
        gc.collect()
    if report:
        ln.report(lab, tag, parts)
    return parts


def ridge_columns(lab, k, rows, n_train, keep=None) -> dict:
    """The ridge of research/lab/linear.py on every feature: each training quarter scored by the fit without it, the scored rows by the whole fit.
    keep(frame, weights by pool x column): the whole fit, for a price that has to be made again later."""
    d = ln.frame(lab, rows[:n_train], rows[n_train:])
    if not np.array_equal(d.rows, rows):
        raise ValueError("the ridge's rows are not the trees'")
    g = ln.gram(d)
    ch = ln.select(d, g)
    B = ln.final(d, g, ch)[0]
    s = np.r_[ln.without(d, g, ch), ln.predict(d, B, d.n_tr)]
    if keep:
        keep(d, B)
    ln.say(f"  ridge: error {ln.error(s[:n_train], d.race[:n_train], d.ly[:n_train]).mean():.5f} on the quarters left out, "
           f"{ln.error(s[n_train:], d.race[n_train:], d.ly[n_train:]).mean():.5f} scored")
    return {"ridge": s}

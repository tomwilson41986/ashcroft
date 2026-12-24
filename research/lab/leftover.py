"""What an out-of-sample price of ours leaves over, as ONE weighted sum of features (24 Dec 2026): last_ridge without the cells, which carried 3 to 7% of
its weight, so that serving it is one product. Fitted on the price's own past misses only.

    P  a price with the miss memory (own, rivals, jockey; two days old)
    c  P with its curve redrawn (P, P z, P z^2, a ridge of 50 rows): the control
    u  c + X w,  X every column less its race's mean over the training spread, w a ridge on what c leaves; its penalty from the last third of the days

Rows before the folds may teach it too, on an older price of ours (stage2.earlier) and that price's own misses.
"""
from __future__ import annotations

import numpy as np

from research.lab import linear as ln, pool

FEW = 5000                                  # rows a fold needs behind it
LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)


def gram(Z, y, ix):
    A, b = np.zeros((Z.shape[1],) * 2), np.zeros(Z.shape[1])
    for s in range(0, len(ix), 16384):
        q = Z[ix[s:s + 16384]].astype(np.float64)
        A += q.T @ q
        b += q.T @ y[ix[s:s + 16384]]
    return A, b


def dot(Z, ix, w):
    return np.concatenate([Z[ix[s:s + 65536]] @ w.astype(np.float32) for s in range(0, len(ix), 65536)]) if len(ix) else np.zeros((0,) + w.shape[1:])


class Rows:
    """The rows (lab order), their label (the fold, -1 before the folds), race arithmetic, and the standardised columns by name of block."""

    def __init__(self, lab, rows, label):
        before = lab.folds()[0][1]
        before = before[lab.race[before] % 4 == 0]                      # the columns' centre and spread: features of a quarter of the races before the folds
        d = ln.frame(lab, before, rows)
        if not np.array_equal(d.rows[d.n_tr:], rows):
            raise ValueError("the rows are not in the lab's order")
        self.Z, self.groups, self.cols = d.Z[d.n_tr:], np.asarray(d.groups), list(d.cols)
        self.rows, self.label, self.race, self.ly = rows, label, d.race[d.n_tr:], d.ly[d.n_tr:]
        self.s = pool.starts(self.race)
        self.y = pool.centre(self.ly, self.s)

    def curve(self, p):
        z = pool.position(p)
        C = pool.centre(np.column_stack([p, p * z, p * z * z]), self.s)
        return C / C.std(0)


def walk(R: Rows, u, columns, old=True, placebo=None, name="") -> tuple:
    """(the control, the price with the sum, the last fold's weights), log shares over R's rows, NaN where unscored. columns: a mask over R.groups;
    old: the rows before the folds teach too; placebo: another runner of the race whose columns each runner is given."""
    p = pool.soft(u, R.s)
    base, C = pool.centre(p, R.s), R.curve(p)
    Z = R.Z if columns.all() else R.Z[:, columns]
    if placebo is not None:
        Z = Z[placebo]
    ctl, out, w = np.full(len(p), np.nan), np.full(len(p), np.nan), None
    for k in np.unique(R.label[R.label >= 0]):
        tr, te = np.flatnonzero((R.label < k) & ((R.label >= 0) | old)), np.flatnonzero(R.label == k)
        if len(tr) < FEW:
            continue
        A, b = gram(C, R.y - base, tr)
        c = base + C @ ln.solve(A, b, 50.0)
        first = R.s[np.searchsorted(R.s, tr[int(len(tr) * 2 / 3)])]                       # whole races, by date
        a, h = tr[tr < first], tr[tr >= first]
        G, g = gram(Z, R.y - c, a)
        W = np.stack([ln.solve(G, g, lam * len(a)) for lam in LAMS], 1)
        e = [ln.error(c[h] + x, R.race[h], R.ly[h]).mean() for x in dot(Z, h, W).T]
        lam = LAMS[int(np.argmin(e))]
        G2, g2 = gram(Z, R.y - c, h)
        w = ln.solve(G + G2, g + g2, lam * len(tr))
        ctl[te], out[te] = c[te], c[te] + dot(Z, te, w)
        ln.say(f"  {name}, fold {k}: {len(tr):,} rows teach it, penalty {lam:g} (held-out {e[-1]:.5f} -> {min(e):.5f}); scored "
               f"{ln.error(ctl[te], R.race[te], R.ly[te]).mean():.5f} -> {ln.error(out[te], R.race[te], R.ly[te]).mean():.5f}")
    ok = np.isfinite(out)
    s = pool.starts(R.race[ok])
    ctl[ok], out[ok] = pool.soft(ctl[ok], s), pool.soft(out[ok], s)
    return ctl, out, w


def money(R, arms: dict, base: str, say=ln.say):
    """The owner's rule at morning averages (score.Money), every arm less `base` as staked and at its turnover."""
    from research.lab import score
    m = score.Money(R)
    got = score._all_bets(m.d, R.G, arms)
    got = {a: x for a, x in got.items() if x is not None}
    for a, x in got.items():
        say(m.line(a, x)[1])
    for a, x in got.items():
        if a != base:
            z = m.less(x, got[base])
            say(f"  {a} less {base}: GBP a day {score._iv(z['a_day'], '+.2f')} as staked, {score._iv(z['a_day_equal_stakes'], '+.2f')} at its turnover")
    return got

"""What an out-of-sample price of ours leaves over, as ONE weighted sum of features (24 Dec 2026): last_ridge without the cells, which carried 3 to 7% of
its weight, so that serving it is one product. Fitted on the price's own past misses only.

    P  a price with the miss memory (own, rivals, jockey; two days old)
    c  P with its curve redrawn (P, P z, P z^2, a ridge of 50 rows): the control
    u  c + X w,  X every column less its race's mean over the training spread, w a ridge on what c leaves; its penalty from the last third of the days

Rows before the folds may teach it too, on an older price of ours (stage2.earlier) and that price's own misses.
walk() reads it fold by fold; fit() is its one rule, used once more on every development row by next/leftover_export.py, whose form() is what serving
would hold: text enough to make each runner's number again (number()).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
        self.Z, self.groups, self.cols, self.how = d.Z[d.n_tr:], np.asarray(d.groups), list(d.cols), np.array(d.how)
        self.rows, self.label, self.race, self.ly = rows, label, d.race[d.n_tr:], d.ly[d.n_tr:]
        self.s = pool.starts(self.race)
        self.y = pool.centre(self.ly, self.s)

    def curve(self, p):
        C = terms(p, self.s)
        return C / C.std(0)


def terms(p, s) -> np.ndarray:
    """The curve's three terms, race-centred. A price made later divides them by the spread they had when the curve was fitted, not by its own."""
    z = pool.position(p)
    return pool.centre(np.column_stack([p, p * z, p * z * z]), s)


def fit(R: Rows, base, C, Z, tr) -> tuple:
    """(the curve's weights, the sum's, its penalty, the held-out error by penalty), learnt on the rows tr of R alone. base: the centred log share."""
    A, b = gram(C, R.y - base, tr)
    bend = ln.solve(A, b, 50.0)
    c = base + C @ bend
    first = R.s[np.searchsorted(R.s, tr[int(len(tr) * 2 / 3)])]                           # whole races, by date
    a, h = tr[tr < first], tr[tr >= first]
    G, g = gram(Z, R.y - c, a)
    W = np.stack([ln.solve(G, g, lam * len(a)) for lam in LAMS], 1)
    e = [float(ln.error(c[h] + x, R.race[h], R.ly[h]).mean()) for x in dot(Z, h, W).T]
    lam = LAMS[int(np.argmin(e))]
    G2, g2 = gram(Z, R.y - c, h)
    return bend, ln.solve(G + G2, g + g2, lam * len(tr)), lam, e


def walk(R: Rows, u, columns, old=True, placebo=None, name="", teach=None) -> tuple:
    """(the control, the price with the sum, the last fold's weights), log shares over R's rows, NaN where unscored. columns: a mask over R.groups;
    old: the rows before the folds teach too (teach: a mask, only those of them); placebo: another runner of the race whose columns each is given."""
    p = pool.soft(u, R.s)
    base, C = pool.centre(p, R.s), R.curve(p)
    Z = R.Z if columns.all() else R.Z[:, columns]
    if placebo is not None:
        Z = Z[placebo]
    ctl, out, w = np.full(len(p), np.nan), np.full(len(p), np.nan), None
    for k in np.unique(R.label[R.label >= 0]):
        tr, te = np.flatnonzero((R.label < k) & ((R.label >= 0) | (old if teach is None else teach))), np.flatnonzero(R.label == k)
        if len(tr) < FEW:
            continue
        bend, w, lam, e = fit(R, base, C, Z, tr)
        c = base + C @ bend
        ctl[te], out[te] = c[te], c[te] + dot(Z, te, w)
        ln.say(f"  {name}, fold {k}: {len(tr):,} rows teach it, penalty {lam:g} (held-out {e[-1]:.5f} -> {min(e):.5f}); scored "
               f"{ln.error(ctl[te], R.race[te], R.ly[te]).mean():.5f} -> {ln.error(out[te], R.race[te], R.ly[te]).mean():.5f}")
    ok = np.isfinite(out)
    s = pool.starts(R.race[ok])
    ctl[ok], out[ok] = pool.soft(ctl[ok], s), pool.soft(out[ok], s)
    return ctl, out, w


def form(R: Rows, columns, w) -> pd.DataFrame:
    """The sum as serving would hold it, a line a column: its name, its block, where it is winsorised (blank: as it is), its spread, its weight."""
    return pd.DataFrame({"column": np.asarray(R.cols)[columns], "block": R.groups[columns], "low": R.how[columns, 0], "high": R.how[columns, 1],
                         "spread": R.how[columns, 2], "weight": w})


def number(lab, rows, f: pd.DataFrame) -> np.ndarray:
    """Each runner's number from form() alone: every column winsorised, less its race's mean over the runners that have it, over its spread, held to +-10,
    missing 0; times its weight, summed, race-centred. A name with "=" is a category at that level, "missing:<block>" counts the block's missing features."""
    out, g = np.zeros(len(rows)), np.unique(lab.race[rows], return_inverse=True)[1]
    col = lambda n: np.where(np.isfinite(x := lab.col(n)[rows].astype(np.float64)), x, np.nan)  # noqa: E731
    for c in f.itertuples(index=False):
        if c.column.startswith("missing:"):
            x = np.sum([np.isnan(col(n)) for n in lab.names_of(c.block)], axis=0, dtype=float)
        elif "=" in c.column:
            x = col(c.column.split("=")[0])
            x = np.where(np.isnan(x), np.nan, x == float(c.column.split("=")[1]))
        else:
            x = col(c.column)
            x = np.clip(x, c.low, c.high) if np.isfinite(c.low) else x
        out += c.weight * np.nan_to_num(np.clip(ln.centre(x, g, g.max() + 1) / c.spread, -ln.CLIP, ln.CLIP))
    return ln.centre(out, g, g.max() + 1)


def registered(tag, **frozen):
    """One read: refuses the live days before the test is in the ledger, after its result, and when what it registered is not what is asked."""
    from desk import trials
    of = [x for x in trials.parse(trials.LEDGER.read_text())[0] if x.get("tag") == tag]
    if not any(x.get("kind") == "preregistration" for x in of) or any(x.get("kind") == "result" for x in of):
        raise PermissionError(f"{tag}: {'read already' if of else 'not registered'}; the live days stay shut")
    said = [x for x in of if x["kind"] == "preregistration"][-1]
    if any(said.get(k) != v for k, v in frozen.items()):
        raise PermissionError(f"{tag}: registered with {({k: said.get(k) for k in frozen})}, asked with {frozen}; the live days stay shut")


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

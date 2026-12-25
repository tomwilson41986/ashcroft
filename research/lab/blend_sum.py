"""The market blend's features' part as ONE weighted sum (25 Dec 2026), in place of stage2.py's trees.

    lq = race log-softmax( two-weight logit of the morning price and ours + X w )

X is leftover.Rows' standardised columns (each less its race's mean, over the training spread, missing 0); w is fitted by the race cross-entropy to the BSP
book, Newton steps with a ridge, from the two weights. The sum reads no market price, so the 03:00 job can hold it: one number a runner, fixed for the day.
walk() is stage2.walk's calendar (weights, penalty and sum from earlier months only). The penalty is the one with the least cross-entropy over every pair of
months held out so far, not the last pair's alone: two months tell 0.01 from 0.1 by chance (the attack on lab-stage2-sum-1225). The frozen sum takes the same.
A column that repeats the price level cannot take weight from the two prices, which are held while the sum is fitted: the size of a gain is no leak test.
"""
from __future__ import annotations

import numpy as np

from model import race_book as rb
from research.lab import linear as ln, pool

LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)          # of the number of races
STEPS, CHUNK = 3, 1500                            # Newton steps; races a chunk


def curvature(Z, ix, u, q, race) -> tuple:
    """(H, G) of the race cross-entropy at the logit u of the rows ix, whole races together: H = sum over races of X'(diag p - p p')X, G = X'(p - q)."""
    s = pool.starts(race)
    ends, H, G = np.r_[s, len(ix)], np.zeros((Z.shape[1],) * 2), np.zeros(Z.shape[1])
    p = np.exp(pool.soft(u, s))
    for a in range(0, len(s), CHUNK):
        i, j = ends[a], ends[min(a + CHUNK, len(s))]
        z, pj = Z[ix[i:j]], p[i:j].astype(np.float32)[:, None]
        r = np.repeat(np.arange(min(CHUNK, len(s) - a)), np.diff(ends[a:a + CHUNK + 1]))
        G += z.T.astype(np.float64) @ (p[i:j] - q[i:j])
        z = (z - np.add.reduceat(z * pj, s[a:a + CHUNK] - i, axis=0)[r]) * np.sqrt(pj)
        H += (z.T @ z).astype(np.float64)
    return H, G


def fit(Z, ix, off, q, race, lam, steps=STEPS, first=None) -> np.ndarray:
    """The sum's weights on the rows ix from the offset off. first: curvature() at the offset, when it is known already."""
    w, L = np.zeros(Z.shape[1]), lam * len(pool.starts(race))
    for k in range(steps):
        H, G = first if first is not None and k == 0 else curvature(Z, ix, off + Z[ix] @ w.astype(np.float32), q, race)
        w = w - ln.solve(H, G + L * w, L)
    return w


def ce(u, q, race) -> float:
    s = pool.starts(race)
    return -float((q * pool.soft(u, s)).sum()) / len(s) * 1000


def tried(Z, a, oa, b, ob, q, race) -> np.ndarray:
    """The cross-entropy on the later rows b, summed over their races, of each penalty's first Newton step on the rows a."""
    H, G = curvature(Z, a, oa, q[a], race[a])
    n, m = len(pool.starts(race[a])), len(pool.starts(race[b]))
    return np.array([m * ce(ob + Z[b] @ (-ln.solve(H, G, lam * n)).astype(np.float32), q[b], race[b]) for lam in LAMS])


def two_weights(w, price, ix):
    """The closing model's two weights on the rows ix of stage2.frame's w, and a function giving its logit."""
    inp = rb.closing_inputs(w.assign(morning_vol=0.0), model_col=price)
    race, bsp = w["race"].to_numpy(), w["bsp"].to_numpy()
    c = rb.fit_closing_model(inp.iloc[ix], bsp[ix], rb.race_codes(race[ix]))
    return c, lambda i: c.design(inp.iloc[i]) @ c.beta


def walk(w, price, Z, take, name, first="2025-04", every=3) -> tuple:
    """(the two-weight logit, the sum, the book) over w's rows, NaN and 0 before the first scored month, and the frozen form: (the two weights' model, the sum's
    weights, its penalty) on every row of `take`. take: the rows that may teach."""
    q, race = rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"])), w["race"].to_numpy()
    mo, months = w["month"].to_numpy(), sorted(w["month"].unique())
    u, f, book, used, held = np.full(len(w), np.nan), np.zeros(len(w)), np.full(len(w), np.nan), {}, 0.0
    late = [m for m in months if m >= first]
    for m in [*late[::every], None]:                                       # None: the months after the last, the frozen form
        k = len(months) if m is None else months.index(m)
        a = np.flatnonzero(take & (mo < months[k - 2]))
        b = np.flatnonzero(take & (mo >= months[k - 2]) & ((mo < m) if m else True))
        _, lin = two_weights(w, price, a)
        held = held + tried(Z, a, lin(a), b, lin(b), q, race)
        lam = used[m or "frozen"] = LAMS[int(np.argmin(held))]
        tr = np.r_[a, b]
        c, lin = two_weights(w, price, tr)
        v = fit(Z, tr, lin(tr), q[tr], race[tr], lam)
        if m:
            te = np.flatnonzero(np.isin(mo, late[late.index(m):late.index(m) + every]))
            u[te], book[te], f[te] = lin(te), c.book, Z[te] @ v.astype(np.float32)
    ln.say(f"{name}: penalty by quarter {used}; the held-out cross-entropy by penalty, all of them together, above the least: "
           + ", ".join(f"{lam:g} {x:.1f}" for lam, x in zip(LAMS, held - held.min())))
    return u, f, book, (c, v, lam)

"""One smooth pool of the members in place of the rank gate, and the curve every arm is read against (24 Dec 2026).

A member is a log share a runner (minus the log price less its race's log-sum). The pool is
    u = race softmax of the sum over the members k of w_k(z) x member_k,   z = where the price stands (position)
with weights that are quadratics in z, fitted on earlier folds only by the mean of sqrt(e^2 + 0.05^2), e = log(price / BSP)
after the race softmax, and a small pull towards equal weights. Three forms, all of them read:
    free   w_k(z) a quadratic, any sign
    pos    the same quadratics written on Bernstein polynomials with coefficients at or above zero: no member is ever subtracted
    flat   one weight a member, any sign, and one curve on the members' mean
The control is `curve`: the same quadratic on ONE price (u x a quadratic in z), so an arm is read against a price with the
same freedom to redraw its curve: a redrawn curve lowers the error and earns nothing (residual-money-check-1224).

Rows run race by race (a race's runners together), as the lab's do. Fold 0 has no earlier fold: its weights are fitted on
fold 0 itself, it is there for the layers above to be fitted on (the memory, the last mile) and is never scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

LO, HI, SMOOTH, RIDGE = -3.0, 2.0, 0.05, 1e-4
FORMS = ("free", "pos", "flat")


def starts(race) -> np.ndarray:
    """The first row of each race; the rows must run race by race."""
    race = np.asarray(race)
    s = np.r_[0, np.flatnonzero(race[1:] != race[:-1]) + 1]
    if len(np.unique(race[s])) != len(s):
        raise ValueError("a race's runners are not together")
    return s


def _each(s, n):
    return np.repeat(np.arange(len(s)), np.diff(np.r_[s, n]))


def soft(u, s) -> np.ndarray:
    """u less its race's log-sum."""
    g = _each(s, len(u))
    m = np.maximum.reduceat(u, s)
    return u - (m + np.log(np.add.reduceat(np.exp(u - m[g]), s)))[g]


def centre(x, s) -> np.ndarray:
    g = _each(s, len(x))
    m = np.add.reduceat(x, s, axis=0) / np.diff(np.r_[s, len(x)]).reshape((-1,) + (1,) * (x.ndim - 1))
    return x - m[g]


def position(u) -> np.ndarray:
    """Where a log share stands, in units of its spread: 0 near 14.9, 2 near 1.6, -3 near 400."""
    return np.clip((u + 2.7) / 1.1, LO, HI)


def bernstein(z) -> np.ndarray:
    t = (z - LO) / (HI - LO)
    return np.column_stack([(1 - t) ** 2, 2 * t * (1 - t), t ** 2])


class Pool:
    """fit(members, lb, s): members (runners x k) log shares, lb the log BSP, s the races' first rows. predict(members, s)."""

    def __init__(self, form="free", ridge=RIDGE):
        if form not in FORMS:
            raise ValueError(f"no form {form!r} ({', '.join(FORMS)})")
        self.form, self.ridge = form, ridge

    def design(self, L, s):
        L = np.asarray(L, float).reshape(len(L), -1)
        if not np.isfinite(L).all():
            raise ValueError("a member has no price for some runner: fall back to the gate")
        m = soft(L.mean(1), s)
        z = position(m)
        if self.form == "flat":
            return np.column_stack([L, m * z, m * z * z])
        return (L[:, :, None] * bernstein(z)[:, None, :]).reshape(len(L), -1)

    def fit(self, L, lb, s):
        X, k = self.design(L, s), np.asarray(L).reshape(len(L), -1).shape[1]
        n, g = len(X), _each(s, len(X))
        w0 = np.r_[np.full(k, 1 / k), 0, 0] if self.form == "flat" else np.full(3 * k, 1 / k)

        def loss(w):
            v = X @ w
            m = np.maximum.reduceat(v, s)
            p = np.exp(v - m[g])
            t = np.add.reduceat(p, s)
            e = v - (m + np.log(t))[g] + lb                    # log share + log BSP: minus the log error of the price
            r = np.sqrt(e * e + SMOOTH ** 2)
            d = e / r / n
            return r.mean() + self.ridge * ((w - w0) ** 2).sum(), \
                X.T @ (d - p / t[g] * np.add.reduceat(d, s)[g]) + 2 * self.ridge * (w - w0)
        bounds = [(0, None)] * len(w0) if self.form == "pos" else None
        self.w = minimize(loss, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500}).x
        return self

    def predict(self, L, s):
        return soft(self.design(L, s) @ self.w, s)

    def weights(self, z=(-1.5, 0.0, 1.5)) -> np.ndarray:
        """k x len(z): each member's weight at those positions (flat: the one weight; its curve is not shown)."""
        if self.form == "flat":
            return np.repeat(self.w[:-2, None], len(z), 1)
        return self.w.reshape(-1, 3) @ bernstein(np.asarray(z, float)).T


def pool_smooth(L, lb, race, fold, form="free", ridge=RIDGE, first=1) -> tuple:
    """(log share, {fold: Pool}): the pool walked forward; rows of folds under `first` are priced by the fit on themselves."""
    L, fold = np.asarray(L, float).reshape(len(L), -1), np.asarray(fold)
    out, fits = np.empty(len(L)), {}
    for k in np.unique(fold[fold >= first]):
        tr, te = fold < k, fold == k
        fits[int(k)] = p = Pool(form, ridge).fit(L[tr], lb[tr], starts(race[tr]))
        out[te] = p.predict(L[te], starts(race[te]))
        if k == first:                                     # fitted on just these rows: never scored
            out[tr] = p.predict(L[tr], starts(race[tr]))
    return out, fits


def curve(u, lb, race, fold, first=1) -> np.ndarray:
    """One price with its curve redrawn by the pool's own freedom on earlier folds: the control."""
    return pool_smooth(u, lb, race, fold, "free", first=first)[0]


class Memory:
    """The miss memory (model/miss_memory.py) on any price of ours: the frozen coefficients, a miss used from `lag` days on
    (2: what the 03:00 run holds; 1: as the module's own backtest reads). `coef` says which terms were read: the jockey's needs names in
    m["jockey"], and what is served has it."""

    def __init__(self, m: pd.DataFrame, lag=2, coef=None):
        import json
        from pathlib import Path

        from model import miss_memory as mm
        if coef is None:
            coef = json.loads((Path(__file__).resolve().parents[2] / "data/models/miss_memory.json").read_text())["coef"]
        rides = "jockey" in m and m["jockey"].map(mm.name_key).ne("").any()          # a column of blanks is no jockey: the term would be 0 in silence
        self.coef = {t: float(v) for t, v in coef.items() if t != "jky" or rides}

        class Book(mm._Book):
            def links(self):                               # the last thing the book builds: the runs too fresh go first
                old = self.day[self.i] - self.day[self.j] >= lag
                late = np.bincount(self.i, ~old, self.n).astype(int)[self.i][old]
                self.i, self.j, self.ago = self.i[old], self.j[old], self.ago[old] - late
                self.w = self.w[old] / mm.LAM ** late
                day, self.day = self.day, self.day - (lag - 1)
                t0, self.t0 = self.t0, self.t0 - (lag - 1)  # the span's end moves back; the weights' ages do not
                super().links()
                self.day, self.t0 = day, t0

            def key_mean(self, term, v, seen):
                key, known, tau, k = self.key[term]
                o = np.lexsort((self.day, key))
                ks, d = key[o] * 100_000 + self.day[o], np.exp((self.day - self.t0) / tau) * seen
                c1, c0 = np.r_[0, np.cumsum((v * d)[o])], np.r_[0, np.cumsum(d[o])]
                a = np.searchsorted(ks, key * 100_000)
                b = np.searchsorted(ks, key * 100_000 + self.day - (lag - 1))
                e = np.exp(-(self.day - self.t0) / tau)
                return np.where(known, (c1[b] - c1[a]) * e / ((c0[b] - c0[a]) * e + k), 0.0)

        code = m["code"].astype(str)
        blank = np.full(len(m), "")
        past = pd.DataFrame({"date": m["race_date"].to_numpy(), "race": m["race"].to_numpy(), "horse": m["horse_name"].to_numpy(), "track": m["track"].to_numpy(),
                             "race_type": code.map(mm._CODE_TYPE).fillna("").to_numpy(), "code": code.to_numpy(), "dist": m["dist"].to_numpy(), "price": 2.0,
                             "jockey": m["jockey"].to_numpy() if "jockey" in m else blank, "trainer": blank, "bsp": m["bfsp"].to_numpy(float)})
        p = mm._clean(past, True, None).sort_values(["date", "race", "_h"], kind="stable")
        self.at, self.book, self.lb = p.index.to_numpy(), Book(p), np.log(past["bsp"].to_numpy())
        self.g, self.s = pd.factorize(p["race"])[0], starts(m["race"].to_numpy())
        self.shift = np.zeros(len(m))

    def on(self, u) -> np.ndarray:
        """The price with the memory of its own misses, a log share."""
        mean = lambda x: (np.bincount(self.g, x) / np.bincount(self.g))[self.g]  # noqa: E731
        miss = self.lb[self.at] + u[self.at]
        s = self.book.solve(miss - mean(miss), self.coef)[1]
        self.shift = np.zeros(len(u))
        self.shift[self.at] = s - mean(s)
        return soft(u - self.shift, self.s)


def beside_bsp(won, lq, shift, s) -> tuple:
    """(weight, standard error) of a shift beside the log BSP share in a conditional logit of the winner: a weight resolved above
    zero says the shift knows the result better than the BSP does, which a price made before the race should not."""
    g, won = _each(s, len(won)), np.asarray(won, float)
    X, w = np.column_stack([lq, centre(np.asarray(shift, float), s)]), np.array([1.0, 0.0])
    one = np.add.reduceat(won, s)
    for _ in range(30):
        p = np.exp(soft(X @ w, s))
        xb = np.add.reduceat(X * p[:, None], s)
        H = (X * (p * one[g])[:, None]).T @ X - (xb * one[:, None]).T @ xb
        step = np.linalg.solve(H, X.T @ (won - p * one[g]))
        w = w + step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[1]), float(np.sqrt(np.linalg.inv(H)[1, 1]))


def _iv(t, f="+.4f") -> str:
    return f"{t[0]:{f}} ({t[1]:{f}} to {t[2]:{f}})"


def read(R, arms: dict, control: dict, show=None, cuts=True, base=None, say=print) -> dict:
    """Print each arm's level and its paired difference (90% race intervals: research/lab/score.Races) from its control.
    R: score.Races on the scored rows. arms: {name: log share on R's rows}; control: {name: the arm it is read against, or None}.
    base: the price an arm's shift is measured from, for the winner beside the BSP; its shift from its control is read as well (a curve
    alone is above zero: the BSP's own favourites and outsiders, no leak). show: the arms printed (default all)."""
    S, out = {k: R.stats(u) for k, u in arms.items()}, {}
    s, bsp, code = starts(R.g), np.exp(R.lb), R.m["code"].to_numpy()
    for k in show or arms:
        u = arms[k]
        lv = out[k] = R.level(S[k])
        text = f"  {k:34s} error {lv['error']:.4f}  CE {lv['ce']:6.2f}  Brier skill {lv['brier_skill']:.4f}  concordance {lv['concordance']:.4f}"
        c = control.get(k)
        if c:
            d = lv["less"] = R.paired(S[k], S[c])
            text += f"\n     less {c}: error {_iv(d['error'])}  CE {_iv(d['ce'], '+.2f')}  Brier skill {_iv(d['brier_skill'])}  concordance {_iv(d['concordance'])}"
        for o in dict.fromkeys(x for x in (base, c) if base and x and x != k):
            w, se = lv.setdefault("winner", {})[o] = beside_bsp(R.won, R.lq, u - arms[o], s)
            text += f"\n     the winner beside the BSP: weight on its shift from {o} {w:+.3f} (se {se:.3f}{', ABOVE ZERO' if w > 1.645 * se else ''})"
        say(text)
        if c and cuts:
            def row(ks):
                got = []
                for name, q in ks:
                    if q.any():
                        e, x = R.within(S[k], S[c], q)
                        lv.setdefault("cuts", {})[name] = (e, x)
                        got.append(f"{name} {e[0]:+.4f}{'*' if e[1] * e[2] > 0 else ' '} {x[0]:+.2f}{'*' if x[1] * x[2] > 0 else ' '}")
                say("       " + " | ".join(got))
            row([(f"fold {f}", R.fold == f) for f in np.unique(R.fold)])
            row([(c_, code == c_) for c_ in ("flat", "aw", "hurdle", "chase", "nhflat")])
            row([(f"{a}-{b}" if b < 1e6 else f"{a}+", (bsp >= a) & (bsp < b)) for a, b in ((1, 4), (4, 8), (8, 16), (16, 40), (40, 1e9))])
    return out

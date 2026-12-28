"""The last mile: what a whole price still gets wrong, corrected by a ridge on every feature and by small trees (24 Dec 2026).

P is a price of ours as a log share (the pool or the gate, the miss memory on it), y the BSP's. What is left is the
race-centred y - P. Both corrections are fitted on earlier folds' out-of-sample prices only.
    Ridge   every feature as its rank among the training rows (0 to 1 less a half; missing at 0, with a flag where 2% to 98% are
            missing), race-centred, to unit spread, and P, P^2, P^3 hardly penalised. The Gram matrix is added up by chunks of
            whole races, so a memory-mapped matrix of 1,460 columns is never held.
    Trees   LightGBM by absolute error, 15 leaves, 300 a leaf, 400 rounds, on where the price stands in its race (`shape`) and
            the features named; on `shape` alone it is the control, a redrawn curve with the same trees.
`read(rows, names)` gives rows x names float32 (research/lab/core.Lab.X, or any other reader); rows are whole races in order.
"""
from __future__ import annotations

import numpy as np

from research.lab.pool import _each, centre, soft, starts

FREE = 100.0                    # the price's own terms carry this much less penalty than a feature


def _ranks(x, knots):
    """(points, mid-ranks, share missing) of a training column: a fixed map from value to rank."""
    v = np.sort(x[np.isfinite(x)])
    if not len(v):
        return np.zeros(1), np.zeros(1), 1.0
    p = np.unique(v)
    if len(p) > knots:
        p = np.unique(v[np.linspace(0, len(v) - 1, knots).astype(int)])
    r = (np.searchsorted(v, p, "left") + np.searchsorted(v, p, "right")) / (2 * len(v)) - 0.5
    return p.astype(float), r, 1 - len(v) / len(x)


def powers(P) -> np.ndarray:
    z = (P + 2.7) / 1.1
    return np.column_stack([z, z * z, z ** 3 / 10])


class Ridge:
    def __init__(self, read, names, lam=10_000.0, knots=512, flags=(0.02, 0.98), chunk=30_000, block=48):
        self.read, self.names, self.lam, self.knots, self.flags, self.chunk, self.block = read, list(names), lam, knots, flags, chunk, block

    def _maps(self, rows):
        self.maps = []
        for i in range(0, len(self.names), self.block):
            X = self.read(rows, self.names[i:i + self.block])
            self.maps += [_ranks(X[:, j], self.knots) for j in range(X.shape[1])]
        self.flag = [j for j, m in enumerate(self.maps) if self.flags[0] < m[2] < self.flags[1]]

    def _design(self, rows, P, s):
        """The race-centred design of whole races (float32): the price's three terms, the ranks, the flags."""
        X, k = self.read(rows, self.names) if self.names else np.empty((len(rows), 0), np.float32), len(self.names)
        Z = np.empty((len(rows), 3 + k + len(self.flag)), np.float32, order="F")
        Z[:, :3] = powers(P)
        for i, j in enumerate(self.flag):
            Z[:, 3 + k + i] = ~np.isfinite(X[:, j])
        for j, (p, r, _) in enumerate(self.maps):
            x = X[:, j]
            Z[:, 3 + j] = np.where(np.isfinite(x), np.interp(x, p, r), 0.0)
        g, n = _each(s, len(rows)), np.diff(np.r_[s, len(rows)])
        for j in range(Z.shape[1]):
            c = Z[:, j].astype(float)
            Z[:, j] = c - (np.add.reduceat(c, s) / n)[g]
        return Z

    def _chunks(self, race):
        s = starts(race)
        cut = np.unique(np.r_[0, s[np.searchsorted(s, np.arange(self.chunk, len(race), self.chunk), "right") - 1], len(race)])
        for a, b in zip(cut[:-1], cut[1:]):
            yield a, b, s[(s >= a) & (s < b)] - a

    def gram(self, rows, P, y, race):
        """Adds up X'X and X'(y - P) over the rows; solve() may then be called at any penalty."""
        self._maps(rows)
        k = 3 + len(self.names) + len(self.flag)
        self.G, self.b, self.n = np.zeros((k, k)), np.zeros(k), len(rows)
        for a, b, s in self._chunks(race):
            Z = self._design(rows[a:b], P[a:b], s)
            self.G += (Z.T @ Z).astype(float)
            self.b += Z.T.astype(float) @ centre((y - P)[a:b], s)
        return self

    def solve(self, lam=None):
        sd = np.sqrt(np.diag(self.G) / self.n)
        ok, lam = sd > 1e-4, self.lam if lam is None else lam
        pen = np.full(len(sd), float(lam))
        pen[:3] /= FREE
        self.w = np.zeros(len(sd))
        S = self.G[np.ix_(ok, ok)] / np.outer(sd[ok], sd[ok])
        self.w[ok] = np.linalg.solve(S + np.diag(pen[ok]), self.b[ok] / sd[ok]) / sd[ok]
        return self

    def fit(self, rows, P, y, race):
        return self.gram(rows, P, y, race).solve()

    def correction(self, rows, P, race) -> np.ndarray:
        out = np.empty(len(rows))
        for a, b, s in self._chunks(race):
            out[a:b] = self._design(rows[a:b], P[a:b], s) @ self.w
        return out


def shape(P, race) -> np.ndarray:
    """Where the price stands in its race: itself, rank, rank over field, field, the best three, the gap, entropy, spread, the last."""
    s = starts(race)
    n = np.diff(np.r_[s, len(P)])
    g = _each(s, len(P))
    o = np.lexsort((-P, g))
    rk = np.empty(len(P))
    rk[o] = np.arange(len(P)) - s[g]
    top = [np.where(n > k, P[o][np.minimum(s + k, len(P) - 1)], np.nan)[g] for k in range(3)]
    m = np.add.reduceat(P, s) / n
    return np.column_stack([P, rk, rk / n[g], n[g], top[0], P - top[0], top[1], top[2], -np.add.reduceat(np.exp(P) * P, s)[g],
                            np.sqrt(np.add.reduceat((P - m[g]) ** 2, s) / np.maximum(n - 1, 1))[g], np.minimum.reduceat(P, s)[g]])


class Trees:
    PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, lambda_l2=20.0, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, verbosity=-1)

    def __init__(self, read=None, names=(), rounds=400, seeds=(7, 42), threads=1):
        self.read, self.names, self.rounds, self.seeds, self.threads = read, list(names), rounds, seeds, threads

    def _x(self, rows, P, race):
        S = shape(P, race).astype(np.float32)
        return np.column_stack([S, self.read(rows, self.names)]) if self.names else S

    def fit(self, rows, P, lb, race):
        import lightgbm as lgb
        d = lgb.Dataset(self._x(rows, P, race), label=-(lb + P), free_raw_data=False)      # what P lacks of minus the log BSP
        self.b = [lgb.train({**self.PARAMS, "seed": k, "num_threads": self.threads}, d, self.rounds) for k in self.seeds]
        return self

    def correction(self, rows, P, race) -> np.ndarray:
        """runners x seeds; their mean is the price served."""
        X = self._x(rows, P, race)
        return np.column_stack([b.predict(X, num_threads=self.threads) for b in self.b])


def choose_penalty(read, names, rows, P, y, lb, race, date, grid=(1e3, 3e3, 1e4, 3e4, 1e5, 3e5), share=0.6) -> tuple:
    """(penalty, {penalty: error}): fitted on the first `share` of the days given, read on the rest. Give it fold 0: no scored row is read."""
    days = np.unique(date)
    a = date < days[int(share * len(days))]
    r, err = Ridge(read, names).gram(rows[a], P[a], y[a], race[a]), {}
    for lam in grid:
        u = soft(P[~a] + r.solve(lam).correction(rows[~a], P[~a], race[~a]), starts(race[~a]))
        err[lam] = float(np.abs(u + lb[~a]).mean())
    return min(err, key=err.get), err


def walk(read, names, P, y, lb, race, fold, date, rows=None, first=1, lam=None, tree_names=None, placebo=None, seeds=(7, 42), threads=1,
         say=print) -> dict:
    """The arms walked forward by fold on the offset P: {name: log share}, rows of folds under `first` left at P.
    ridge curve and curve: the ridge on the price's own terms and the trees on its shape alone (the controls); ridge; trees; mean of
    the two corrections; both: the trees' curve with half of what the features add in the ridge and half of what they add in the trees
    (the ridge's cubic is a poorer curve than the trees', and the plain mean inherits half of it); each tree seed alone.
    rows: each runner's row in the reader's matrix. `placebo`: a reader that deals the same columns to other horses of the race (`dealt`)."""
    at = np.arange(len(P)) if rows is None else np.asarray(rows)
    if lam is None:
        z = fold < first
        lam, err = choose_penalty(read, names, at[z], P[z], y[z], lb[z], race[z], date[z])
        say(f"  the ridge's penalty {lam:,.0f}, chosen inside fold 0 (its first 60% of days fitted, the rest read): " + " ".join(f"{k:,.0f} {v:.5f}" for k, v in err.items()))
    out, use = {}, names if tree_names is None else tree_names
    for k in np.unique(fold[fold >= first]):
        tr, te = np.flatnonzero(fold < k), np.flatnonzero(fold == k)

        def put(name, c):
            out.setdefault(name, P.copy())[te] = soft(P[te] + c, starts(race[te]))
        fit = lambda m, t: m.fit(at[tr], P[tr], t[tr], race[tr]).correction(at[te], P[te], race[te])  # noqa: E731
        rc, tc = fit(Ridge(read, [], lam), y), fit(Trees(None, (), seeds=seeds, threads=threads), lb).mean(1)
        put("ridge curve", rc)
        put("curve", tc)
        for tag, rd in (("", read), ("placebo ", placebo)):
            if rd is None:
                continue
            a, b = fit(Ridge(rd, names, lam), y), fit(Trees(rd, use, seeds=seeds, threads=threads), lb)
            put(tag + "ridge", a)
            put(tag + "trees", b.mean(1))
            put(tag + "mean", (a + b.mean(1)) / 2)
            put(tag + "both", (tc + a - rc + b.mean(1)) / 2)
            if not tag:
                for i, sd in enumerate(seeds):
                    put(f"trees seed {sd}", b[:, i])
        say(f"  fold {k}: {len(tr):,} rows fitted, {len(te):,} priced")
    return out


def dealt(race, seed=0) -> np.ndarray:
    """For each row, another row of the same race at random: read(dealt[rows], names) is the placebo's reader."""
    s = starts(race)
    return np.lexsort((np.random.default_rng(seed).random(len(race)), _each(s, len(race))))

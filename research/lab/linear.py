"""Linear models of the log share of the BSP book on ALL the lab's features, and the parts the tree arms share.

frame()    one fold's matrix: every feature winsorised at the training 0.5% and 99.5% points, less its race's mean, over
           its training spread; missing = the race mean (0), with each group's count of missing values a column of its
           own; category codes as one column a level. A feature that is constant within every race carries nothing here.
gram()     X'X and X'y once, by pool (flat, all-weather, jumps) and quarter back from the last training day, so that any
           penalty, recency weight, pool split or quarter left out is a solve and not another pass over the rows.
select()   half-life, pooled penalty, then each pool's penalty TOWARDS the pooled fit, on the last six months of training.
final()    the chosen fit on every training row; without() the same for each quarter with that quarter left out.
grow()     LightGBM within a time budget; staged() holds the last quarter out for the rounds, then refits on everything
           (a later fold takes the earlier one's rounds).

Only training rows set a number used on a test row. A race's mean is over its own runners' card features."""
from __future__ import annotations

import gc
import os
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

POOL = {"flat": 0, "aw": 1, "hurdle": 2, "chase": 2, "nhflat": 2}
POOLS = ("flat", "aw", "jumps")
QUARTER, HOLD = 91.3125, 2                      # days a block; the newest HOLD blocks choose the penalties
LAMS = (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)          # a share of the (weighted) training rows
POOL_LAMS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, np.inf)       # inf = the pooled fit itself
HALF_LIVES = (None, 2.0)                        # years
CLIP, CHUNK, MIN_SEEN = 10.0, 16384, 500
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


# --- the race
def centre(x, race, m):
    ok = np.isfinite(x)
    s, k = np.bincount(race, np.where(ok, x, 0.0), m), np.bincount(race, ok, m)
    return np.where(ok, x - (s / np.maximum(k, 1))[race], np.nan)


def logshare(u, race):
    """u less its race's log-sum. Race codes of any size and order, u finite."""
    _, r = np.unique(race, return_inverse=True)
    m = r.max() + 1
    top = np.full(m, -np.inf)
    np.maximum.at(top, r, u)
    v = u - top[r]
    return v - np.log(np.bincount(r, np.exp(v), m))[r]


def error(u, race, ly):
    return np.abs(logshare(np.asarray(u, float), race) - ly)


def _rank(x, race, m):
    """Rank within the race over the runners with a value, ties averaged, on (-0.5, 0.5)."""
    ok = np.isfinite(x)
    out, i = np.full(len(x), np.nan), np.flatnonzero(ok)
    if not len(i):
        return out
    o = i[np.lexsort((x[i], race[i]))]
    r, v, pos = race[o], x[o], np.arange(len(o))
    new = np.r_[True, r[1:] != r[:-1]]
    first = np.maximum.accumulate(np.where(new, pos, 0))
    tie = np.cumsum(new | np.r_[True, v[1:] != v[:-1]]) - 1
    at = np.bincount(tie, pos - first) / np.bincount(tie)
    out[o] = (at[tie] + 0.5) / np.bincount(r, minlength=m)[r] - 0.5
    return out


# --- the matrix
class Frame:
    """Z (rows x cols, float32, training rows first and in date order), cols, y (race-centred), ly (log share)."""

    def pool_rows(self, g, lo=0, hi=None):
        return lo + np.flatnonzero(self.pool[lo:hi] == g)


def frame(lab, train, test, hinge=(), context=False) -> Frame:
    """hinge: features also given as their rank in the race and three hinges (training 20, 50 and 80% points).
    context: features constant within every race are kept too, over the training spread (for trees only).
    d.groups: the block each column came from ('engine' for the engine's). d.how: each column's (low, high, spread): what it is winsorised at (nan: a level
    or a count, left as it is) and divided by."""
    meta, race = lab.meta, lab.meta["race"].to_numpy().astype(np.int64)
    race = np.unique(race, return_inverse=True)[1]
    m, train, test = race.max() + 1, np.sort(np.asarray(train)), np.sort(np.asarray(test))
    ly = np.asarray(lab.y, float)
    train = train[np.isfinite(ly[train])]
    d = Frame()
    d.rows, d.n_tr = np.r_[train, test], len(train)
    hinge, groups = set(hinge), {}
    cap = len(lab.names) + 4 * len(hinge) + 128
    d.Z, d.cols, d.groups, d.how, buf, at = np.empty((len(d.rows), cap), np.float32), [], [], [], [], 0
    cut = (np.nan, np.nan)

    def flush():
        nonlocal at, buf
        if not buf:
            return
        if at + len(buf) > d.Z.shape[1]:
            raise RuntimeError(f"{at + len(buf)} columns, room for {d.Z.shape[1]}")
        d.Z[:, at:at + len(buf)] = np.stack(buf, axis=1)
        at, buf = at + len(buf), []

    def add(label, x):
        """One column, race-centred over its training spread; nothing when it does not vary within a race."""
        z = centre(x, race, m)
        t, raw = z[train], x[train]
        t = t[np.isfinite(t)]
        sd = np.sqrt(np.mean(t * t)) if len(t) else 0.0
        if len(t) < min(MIN_SEEN, len(train) // 20) or not sd > 1e-7 * (1.0 + np.nanmax(np.abs(raw))):
            return False
        buf.append(np.nan_to_num(np.clip(z[d.rows] / sd, -CLIP, CLIP)).astype(np.float32))
        d.cols.append(label)
        d.groups.append(g)
        d.how.append((*cut, float(sd)))
        if len(buf) == 64:
            flush()
        return True

    for nm in lab.names:
        x = np.asarray(lab.col(nm), np.float64).copy()
        x[~np.isfinite(x)] = np.nan
        miss, g = np.isnan(x), lab.group(nm)
        if miss.any():
            groups[g] = groups.get(g, 0) + miss.astype(np.float32)
        t = x[train]
        t = t[np.isfinite(t)]
        if not len(t):
            continue
        if nm.endswith("_cat"):
            v, k = np.unique(t, return_counts=True)
            for lev in v[np.argsort(-k)][:12]:
                if np.mean(t == lev) >= 0.003:
                    add(f"{nm}={lev:g}", np.where(miss, np.nan, x == lev))
            continue
        lo, a, b, c, hi = np.quantile(t, (0.005, 0.2, 0.5, 0.8, 0.995))
        if hi > lo:                             # a rare flag has no room between its points: left as it is
            x, cut = np.clip(x, lo, hi), (float(lo), float(hi))
        if not add(nm, x) and context and t.std() > 0:
            buf.append(np.nan_to_num(np.clip((x[d.rows] - t.mean()) / t.std(), -CLIP, CLIP)).astype(np.float32))
            d.cols.append(f"race:{nm}")
            d.groups.append(g)
            d.how.append((*cut, float(t.std())))
        if nm in hinge:
            add(f"{nm}|rank", _rank(x, race, m))
            for k in np.unique((a, b, c)):
                if lo < k < hi:
                    add(f"{nm}|>{k:.4g}", np.maximum(x - k, 0.0))
        cut = (np.nan, np.nan)
    for g, k in groups.items():
        add(f"missing:{g}", np.asarray(k, float))
    flush()
    flat, n = d.Z.reshape(-1), len(d.rows)      # the spare columns closed up in place: one solid block, no second copy
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        flat[s * at:e * at] = d.Z[s:e, :at].copy().reshape(-1)
    d.Z = flat[:n * at].reshape(n, at)
    d.race, d.ly = race[d.rows], ly[d.rows]
    d.y = centre(ly, race, m)[d.rows]
    d.pool = meta["code"].map(POOL).fillna(0).to_numpy().astype(int)[d.rows]
    day = (np.asarray(meta["race_date"].to_numpy(), dtype="datetime64[D]")).astype(np.int64)[d.rows]
    d.block = np.where(np.arange(len(day)) < d.n_tr, ((day[:d.n_tr].max() - day) // QUARTER).astype(int), -1)
    d.n_fit = int((d.block >= HOLD).sum())      # training rows before the last six months: rows are in date order
    if d.n_fit < 100:
        raise RuntimeError("no training rows before the last six months")
    say(f"frame: {d.n_tr:,} training rows, {len(test):,} to score, {len(d.cols):,} columns of {len(lab.names):,} features")
    return d


# --- the normal equations
class Gram:
    pass


def gram(d, w=None) -> Gram:
    """w: a weight a training row (the reweighted fits)."""
    g, p, nb = Gram(), d.Z.shape[1], int(d.block.max()) + 1
    g.G, g.c, g.n = np.zeros((3, nb, p, p), np.float32), np.zeros((3, nb, p)), np.zeros((3, nb))
    for k in range(3):
        for b in range(nb):
            ix, A = np.flatnonzero((d.pool == k) & (d.block == b)), np.zeros((p, p))
            for s in range(0, len(ix), CHUNK):
                i = ix[s:s + CHUNK]
                X, t = d.Z[i].astype(np.float64), d.y[i]
                if w is not None:
                    r = np.sqrt(w[i])
                    X, t = X * r[:, None], t * r
                A += X.T @ X
                g.c[k, b] += X.T @ t
            g.G[k, b], g.n[k, b] = A, len(ix) if w is None else w[ix].sum()
    return g


def _decay(nb, start, half):
    age = (np.arange(nb) - start + 0.5) * QUARTER / 365.25
    return np.where(np.arange(nb) >= start, 1.0 if half is None else 0.5 ** (age / half), 0.0)


def _sum(g, w):
    """The pools' weighted sums over the blocks: A (3, p, p), c (3, p), n (3)."""
    p = g.c.shape[2]
    A = np.zeros((3, p, p))
    for k in range(3):
        for b in np.flatnonzero(w):
            A[k] += w[b] * g.G[k, b]
    return A, np.einsum("b,kbp->kp", w, g.c), g.n @ w


def solve(A, c, pen):
    M = A.copy()
    M[np.diag_indices(len(M))] += pen
    return cho_solve(cho_factor(M, lower=True, overwrite_a=True, check_finite=False), c, check_finite=False)


def shut(d, groups_out):
    """The penalty's factor a column: 1, and so large for a column of the blocks left out that its weight is nothing."""
    return np.where(np.isin(d.groups, groups_out), 1e9, 1.0)


def _fit(A, c, n, lam, pool_lam, f=1.0):
    """Coefficients (3 pools x columns): the pooled ridge, then each pool's ridge towards it. f: shut()."""
    b0 = solve(A.sum(0), c.sum(0), lam * n.sum() * f)
    return np.stack([b0 if not np.isfinite(pool_lam[k]) or n[k] < 1 else
                     b0 + solve(A[k], c[k] - A[k] @ b0, pool_lam[k] * n[k] * f) for k in range(3)]), b0


def predict(d, B, lo=0, hi=None):
    hi = len(d.Z) if hi is None else hi
    out = np.zeros(hi - lo)
    for s in range(lo, hi, 4 * CHUNK):
        e = min(s + 4 * CHUNK, hi)
        out[s - lo:e - lo] = np.einsum("ij,ij->i", d.Z[s:e] @ B.T.astype(np.float32), np.eye(3, dtype=np.float32)[d.pool[s:e]])
    return out


def select(d, g, f=1.0) -> dict:
    """The half-life and pooled penalty with the least error on the last six months of training, then each pool's."""
    lo, hi = d.n_fit, d.n_tr
    race, ly, pool, Zv = d.race[lo:hi], d.ly[lo:hi], d.pool[lo:hi], d.Z[lo:hi]
    best = None
    for half in HALF_LIVES:
        A, c, n = _sum(g, _decay(g.G.shape[1], HOLD, half))
        P, C, errs = A.sum(0), c.sum(0), []
        for lam in LAMS:
            b0 = solve(P, C, lam * n.sum() * f)
            errs.append(error(Zv @ b0.astype(np.float32), race, ly).mean())
            if best is None or errs[-1] < best["err"]:
                best = dict(err=errs[-1], half=half, lam=lam, b0=b0, A=A, c=c, n=n)
        say(f"  half-life {half}: held-out error by penalty", " ".join(f"{e:.5f}" for e in errs))
    A, c, n, b0 = (best.pop(k) for k in ("A", "c", "n", "b0"))
    best["pool"] = []
    for k in range(3):
        at, errs = np.flatnonzero(pool == k), []
        if not len(at) or n[k] < 1:
            best["pool"].append(np.inf)
            continue
        q = Zv[at]
        for lam in POOL_LAMS:
            b = b0 if not np.isfinite(lam) else b0 + solve(A[k], c[k] - A[k] @ b0, lam * n[k] * f)
            errs.append(error(q @ b.astype(np.float32), race[at], ly[at]).mean())
        best["pool"].append(POOL_LAMS[int(np.argmin(errs))])
        say(f"  {POOLS[k]:5s} by penalty towards the pooled fit", " ".join(f"{e:.5f}" for e in errs))
    B, _ = _fit(A, c, n, best["lam"], best["pool"], f)
    best["err_pool"] = float(error(predict(d, B, lo, hi), race, ly).mean())
    best["B_fit"], best["b0_fit"] = B, b0
    say(f"  chosen: half-life {best['half']}, penalty {best['lam']:g}, pools {best['pool']}; held-out error "
        f"{best['err']:.5f} pooled, {best['err_pool']:.5f} by pool")
    return best


def final(d, g, ch, f=1.0):
    """(B, b0) on every training row at the chosen settings."""
    return _fit(*_sum(g, _decay(g.G.shape[1], 0, ch["half"])), ch["lam"], ch["pool"], f)


def without(d, g, ch):
    """The training rows' forecasts, each quarter's from the fit without that quarter: honest starts for the trees."""
    w = _decay(g.G.shape[1], 0, ch["half"])
    A, c, n = _sum(g, w)
    out = np.zeros(d.n_tr)
    for b in np.unique(d.block[:d.n_tr]):
        B, _ = _fit(A - w[b] * g.G[:, b], c - w[b] * g.c[:, b], n - w[b] * g.n[:, b], ch["lam"], ch["pool"])
        ix = np.flatnonzero(d.block == b)
        out[ix] = predict(d, B, ix[0], ix[-1] + 1)
    return out


def absolute(d, ch, B, steps=3, floor=0.1):
    """The same fit under the absolute error, by reweighting: weight 1 / max(|miss|, floor), mean 1."""
    for _ in range(steps):
        r = np.abs(predict(d, B, 0, d.n_tr) - d.y[:d.n_tr])
        w = np.ones(len(d.Z))
        w[:d.n_tr] = 1.0 / np.maximum(r, floor)
        w[:d.n_tr] /= w[:d.n_tr].mean()
        B, _ = final(d, gram(d, w), ch)
    return B


def heaviest(d, b, n=25):
    o = np.argsort(-np.abs(b))[:n]
    say("  heaviest:", ", ".join(f"{d.cols[i]} {b[i]:+.3f}" for i in o))


def fill(lab, parts):
    """Scores by test rows [(rows, u), ...] -> (a score a runner over every row, NaN off them; the rows)."""
    u = np.full(len(lab.meta), np.nan)
    for r, v in parts:
        u[r] = v
    return u, np.flatnonzero(np.isfinite(u))


def report(lab, tag, parts, note=""):
    if not parts:
        return say(f"{tag}: nothing to report")
    u, rows = fill(lab, parts)
    say(f"{tag}: {len(rows):,} runners {note}")
    return lab.report(tag, u, rows=rows, against=("gate_fxhm", "cx2"))


# --- the trees
class Clock:
    """Minutes a fit may take: what is left of the job, less what the rest needs, over the fits still to come."""

    def __init__(self, minutes=180.0, after=15.0):
        minutes = float(os.environ.get("LAB_MINUTES", minutes))
        self.end, self.after = T0 + 60 * minutes, min(after, minutes / 10)

    def share(self, fits, overhead=2.0):
        left = ((self.end - time.time()) / 60 - self.after) / max(fits, 1)
        return max(0.05, left - min(overhead, left / 4))


#: The served main member (research/next/iter139.json fx.. _stn on model/bfsp_model.DEFAULT_PARAMS); its rate and rounds
#: are set by grow().
SERVED = dict(objective="huber", metric="None", num_leaves=127, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
              min_child_samples=500, extra_trees=True, lambda_l1=0.1, lambda_l2=0.1, verbose=-1, seed=42,
              deterministic=True, force_col_wise=True)
DATA = dict(feature_pre_filter=False, verbose=-1, force_col_wise=True, deterministic=True, seed=42)


def _stop_at(when):
    import lightgbm as lgb

    def cb(env):
        if time.time() > when:
            raise lgb.callback.EarlyStopException(env.iteration, [])
    cb.order = 99
    return cb


def grow(params, ds, minutes, travel, rates, valid=None, rounds=None, rate=None):
    """A booster in about `minutes`: 25 rounds time the machine, then the learning rate is `travel` (rate x rounds) over
    the rounds that fit, kept within `rates`. valid: stop when it has not improved for 200 rounds."""
    import lightgbm as lgb
    if rounds is None:
        t = time.time()
        lgb.train({**params, "learning_rate": rates[0]}, ds, num_boost_round=25)
        pace = max((time.time() - t) / 25, 1e-4)
        fit = max(30, int(60 * minutes / pace))
        rate = float(np.clip(travel / fit, *rates))
        rounds = min(fit, int(np.ceil(travel / rate)))
        say(f"    {pace:.3f} s a round: {rounds:,} rounds at rate {rate:.3f}")
    cbs, seen = [_stop_at(time.time() + 75 * minutes)], {}
    if valid is not None:
        cbs += [lgb.record_evaluation(seen), lgb.early_stopping(200, verbose=False)]
    b = lgb.train({**params, "learning_rate": rate}, ds, num_boost_round=rounds, callbacks=cbs,
                  valid_sets=None if valid is None else [valid])
    best = b.current_iteration()
    if valid is not None:                       # the best round seen, also when the clock ended the fit
        held = np.asarray(seen["valid_0"]["l1"])
        best = int(held.argmin()) + 1
        say(f"    best at {best:,} of {len(held):,}, held-out error {held[best - 1]:.5f}; at the last {held[-1]:.5f}")
    return b, best, rate


def curve(b, X, start, race, ly, sign=1.0, n=None):
    """The scored rows' error as the trees are added: to read whether more rounds would pay, never to choose by."""
    n = n or b.current_iteration()
    pts = [0] + sorted({max(1, n * q // 8) for q in (1, 2, 4, 6, 8)})
    err = [error(sign * (start + (b.predict(X, num_iteration=k) if k else 0.0)), race, ly).mean() for k in pts]
    say("    error by rounds:", " ".join(f"{k}:{e:.5f}" for k, e in zip(pts, err)))


def staged(arms, get, y, n_tr, hold, clock, fits, travel, rates, data=None, free=None, known=None):
    """Every arm on one fold. Without `known`: rounds chosen with the training rows `hold` (a mask over them, the newest)
    held out, then a refit on all of them at that count. known: {name: (rounds, rate)} an EARLIER fold chose; nothing is
    held out. arms: {name: params}. get(lo, hi): the matrix of those training rows, let go once binned; free(): called
    when none is needed again. fits: how many are still to come, this fold's counted. Returns ({name: booster}, known)."""
    import lightgbm as lgb
    data, out = {**DATA, **(data or {})}, {}
    if known is None:
        known, m = {}, int(np.argmax(hold))     # rows are in date order: the held-out rows are the tail
        ds = lgb.Dataset(get(0, m), label=y[:m], params=data).construct()
        dv = lgb.Dataset(get(m, n_tr), label=y[m:n_tr], reference=ds, params=data).construct()
        for nm, p in arms.items():
            say(f"  {nm}: rounds on {m:,} rows, {n_tr - m:,} held out")
            _, *known[nm] = grow({**p, "metric": "l1"}, ds, clock.share(fits), travel, rates, valid=dv)
            fits -= 1
        del ds, dv
        gc.collect()
    ds = lgb.Dataset(get(0, n_tr), label=y[:n_tr], params=data).construct()
    if free:
        free()
    gc.collect()
    for nm, p in arms.items():
        out[nm], _, _ = grow(p, ds, clock.share(fits), travel, rates, rounds=known[nm][0], rate=known[nm][1])
        fits -= 1
        say(f"  {nm}: fitted on {n_tr:,} rows, {out[nm].current_iteration():,} rounds at rate {known[nm][1]:.3f}")
    return out, known

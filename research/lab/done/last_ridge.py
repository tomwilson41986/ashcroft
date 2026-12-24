"""last_ridge: the sum by cell on what an out-of-sample price of ours leaves over, fitted on the folds before each.

ON names the price (LAST_ON sets it): 'pool' = cx2 and rx16 pooled by price (weights at or above zero, earlier folds only) with the miss memory two
days old; or a base of core.BASES; or a price file (KEY and predicted_bfsp), such as the sequence layer's. Read it on the price it would sit on.

Idea: a price of trees still leaves a sum by code, handicap and runs held (-0.0023 beyond its own curve on 118 features, 70 of them picked on these
folds: expect less). Columns: every feature, and the horse's country of birth x code for horses with two runs held or fewer, less the race's mean.
Three arms a fold, each fitted on the earlier folds' out-of-sample misses, penalties chosen on the last third of those days:
    curve       the price's own curve redrawn by cell (three terms), no feature: the control
    last_ridge  the control and the ridge by cell of every column on what it leaves
    placebo     the same, each runner given another's columns in its race: must add nothing

PASS: last_ridge less curve below zero by at least 0.0007 with the 90% race interval below zero, as they stand (folds 1 to 4) and after the same
walk-forward curve on both (folds 2 to 4), cross-entropy, Brier skill and concordance not resolved worse, the placebo less the curve not resolved
below zero, and the winner beside the BSP giving the shift no weight resolved above zero. Under 0.0007 it is dropped."""
import os

import numpy as np
import pandas as pd

from research.lab import cells, core, linear as ln, pool, score

ON = os.environ.get("LAST_ON", "pool")
LAMS, PULLS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0), (3e3, 1e4, 3e4, 1e5)          # what is left over is mostly noise: far stiffer than a price's
CURVE = 50.0, 2000.0                                                              # the control's: rows, on its three terms


def given(lab, on) -> np.ndarray:
    """The price's log share on every runner of the folds, NaN elsewhere."""
    if on in core.BASES:
        return lab.base(on)
    if on != "pool":
        return lab._from_frame(pd.read_csv(on, dtype={"race_time": str}), on)      # "2.30" must not become 2.3
    a, b = lab.base("cx2"), lab.base("fxhm_rx16_stn")
    ok = np.isfinite(a) & np.isfinite(b)
    r = np.flatnonzero(ok & (np.bincount(lab.race, (lab.fold >= 0) & ~ok, lab.R) == 0)[lab.race])
    m = lab.meta.iloc[r].reset_index(drop=True)
    u = np.full(lab.n, np.nan)
    two = pool.pool_smooth(np.column_stack([a[r], b[r]]), np.log(m["bfsp"].to_numpy(float)), lab.race[r], lab.fold[r], "pos")[0]
    u[r] = pool.Memory(m, lag=2).on(two)
    return u


def run(lab, on=None):
    u = given(lab, on or ON)
    whole = np.bincount(lab.race, (lab.fold >= 0) & ~np.isfinite(u), lab.R) == 0
    rows = np.flatnonzero((lab.fold >= 0) & np.isfinite(u) & whole[lab.race])
    ln.say(f"on {on or ON}: {len(rows):,} of {int((lab.fold >= 0).sum()):,} scored runners priced in whole races")
    # the columns' centre and spread come from a quarter of the races before the folds (features only)
    before = lab.folds()[0][1]
    before = before[lab.race[before] % 4 == 0]
    d = ln.frame(lab, before, rows)
    fold, race, ly, cell = lab.fold[rows], d.race[d.n_tr:], d.ly[d.n_tr:], cells.cells(lab)[rows]
    Z = np.column_stack([d.Z[d.n_tr:], cells.birth_columns(lab, rows, before)])
    ln.say(f"{Z.shape[1]:,} columns, {Z.shape[1] - d.Z.shape[1]} of them countries of birth")
    d.Z = None
    s = pool.starts(race)
    p, y = pool.soft(u[rows], s), pool.centre(ly, s)
    z = pool.position(p)
    C = pool.centre(np.column_stack([p, p * z, p * z * z]), s)
    C = (C / C.std(0)).astype(np.float32)
    dealt = Z[cells.wrong_horses(race)]
    out = {k: np.full(len(rows), np.nan) for k in ("curve", "last_ridge", "placebo")}
    for k in np.unique(fold)[1:]:
        tr, te = np.flatnonzero(fold < k), np.flatnonzero(fold == k)
        i, b = np.r_[tr, te], np.r_[np.zeros(len(tr), int), np.full(len(te), -1)]
        base = pool.centre(p, s)[i]
        c = base + cells.cross(C[i], y[i] - base, cell[i], b, CURVE[0] / len(tr), CURVE[1], near=-1)[1]
        third = pool.starts(race)[int(len(pool.starts(race[tr])) * 2 / 3)]                 # rows run by date: the last third of the races
        ln.say(f"fold {k}: {len(tr):,} rows of the folds before it; penalties on the last {len(tr) - third:,} of them")
        lam, pull = cells.choose(Z[tr], y[tr] - c[:len(tr)], cell[tr], race[tr], ly[tr], np.arange(third), np.arange(third, len(tr)), LAMS, PULLS,
                                 start=c[:len(tr)])
        out["curve"][te] = c[len(tr):]
        for nm, X in (("last_ridge", Z), ("placebo", dealt)):
            own = {}
            x = cells.cross(X[i], y[i] - c, cell[i], b, lam, pull, near=-1, own=own)[1][len(tr):]
            out[nm][te] = c[len(tr):] + x
            weight = sum(n * w for n, w in own.values()) / max(sum(n for n, _ in own.values()), 1) / X.shape[1]
            was, now = (ln.error(v, race[te], ly[te]).mean() for v in (c[len(tr):], out[nm][te]))
            ln.say(f"  {nm}: penalty {lam:g}, pull {pull:g}; spread of its shift {x.std():.4f}; the cells' own weight, by rows {weight:.3f}; "
                   f"error {was:.5f} -> {now:.5f}")
    late = np.flatnonzero(fold > fold.min())
    R = score.Races(lab, rows[late])
    arms = {"the price": R.soft(p[late])} | {k: R.soft(v[late]) for k, v in out.items()}
    against = {"curve": "the price", "last_ridge": "curve", "placebo": "curve"}
    ln.say(f"folds {', '.join(str(f) for f in np.unique(fold)[1:])}, {len(late):,} runners, as they stand")
    got = pool.read(R, arms, against, base="the price", say=ln.say)
    if len(np.unique(R.fold)) > 1:
        # the first fold here has no earlier one: its curve is its own, so it is left out of the matched reading
        q = np.flatnonzero(R.fold > R.fold.min())
        Q = score.Races(lab, rows[late][q])
        ln.say(f"the same with each curve redrawn on the folds before, {len(q):,} runners")
        curved = {k: Q.soft(pool.curve(v, R.lb, R.g, R.fold, first=np.unique(R.fold)[1])[q]) for k, v in arms.items()}
        got = got | {"matched": pool.read(Q, curved, against, say=ln.say)}
    m = lab.meta.iloc[rows[late]]
    m[core.KEY].assign(predicted_bfsp=np.exp(-arms["last_ridge"])).to_csv(core.out_dir() / "last_ridge.csv", index=False)
    return got


core.main(run)

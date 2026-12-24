"""leftover_newer: which columns does the sum on the live price need? (lab-last-ridge-gate-1224 passed: one weighted sum of every feature on the served gate
with the miss memory, GBP+42.49 a day at morning averages with the older teaching rows.)

Columns: the nine newer blocks alone (what is not computed at 03:00 today, 124 engine columns read), those and the residual member's 118, and every one again.
Each with and without October 2023 to December 2024 as teaching rows. Serving the first is one product of about 116 numbers on the price already served.

PASS: money less the live price above zero as staked and at equal turnover, error less its curve below zero, 90% race intervals, and not resolved worse than
every column with the older rows at equal turnover.
"""
# needs: db
import json

import numpy as np

from research.lab import build, core, leftover as lo, pool, score, stage2 as s2


def run(lab):
    te, who = np.flatnonzero(lab.fold >= 0), lab.people()["jockey"].to_numpy()
    old = s2.earlier(lab, 43713746163, "research-iter124b", "oos_stack_b.csv")
    rows = np.flatnonzero((lab.fold >= 0) | (np.isfinite(old) & (lab.meta["race_date"] < "2024-12-28").to_numpy()))
    m = lab.meta.iloc[rows].reset_index(drop=True).assign(jockey=who[rows])
    z = old.copy()
    z[te] = lab.base("gate_fxhm")[te]
    P = pool.Memory(m, lag=2).on(z[rows])
    R = lo.Rows(lab, rows, np.where(lab.fold[rows] >= 0, lab.fold[rows], -1))
    want = set(json.loads((core.ROOT / "data/models/residual_member/residual_member_meta.json").read_text())["features"])
    new = np.isin(R.groups, build.NEWER)
    sets = {"newer": new, "newer+118": new | np.isin(R.cols, list(want)), "all": np.ones(len(new), bool)}
    core.say(f"{len(rows):,} rows; columns " + ", ".join(f"{k} {v.sum():,}" for k, v in sets.items()))
    rng = np.random.default_rng(7)
    o1, o2 = np.lexsort((np.arange(len(rows)), R.race)), np.lexsort((rng.random(len(rows)), R.race))
    deal = np.empty(len(rows), int)
    deal[o1] = o2
    arms, control = {"live price": pool.soft(P, R.s)}, {"live price": None}
    for nm, cols in sets.items():
        for use_old in (False, True):
            t = f"{nm}{'+old' if use_old else ''}"
            c, arms[t], w = lo.walk(R, P, cols, use_old, name=t)
            arms.setdefault("curve+old" if use_old else "curve", c)
            control[t], control["curve+old" if use_old else "curve"] = "curve+old" if use_old else "curve", "live price"
            by = np.asarray(R.cols)[cols]
            core.say(f"   {t}: heaviest on the last fold " + ", ".join(f"{by[i]} {w[i]:+.4f}" for i in np.argsort(-np.abs(w))[:25]))
    arms["placebo"], control["placebo"] = lo.walk(R, P, sets["all"], True, deal, "placebo")[1], "curve+old"
    late = np.flatnonzero(R.label >= 1)
    Q = score.Races(lab, rows[late])
    now = {a: Q.soft(u[late]) for a, u in arms.items()}
    core.say(f"\nfolds 1 to 4, {len(late):,} runners")
    pool.read(Q, now, control, base="live price", say=core.say)
    for a, b in (("newer+old", "all+old"), ("newer+118+old", "all+old"), ("newer+old", "newer"), ("newer+old", "live price")):
        d = Q.paired(Q.stats(now[a]), Q.stats(now[b]))
        core.say(f"  {a} less {b}: error {pool._iv(d['error'], '+.5f')}, CE {pool._iv(d['ce'], '+.2f')}, Brier skill {pool._iv(d['brier_skill'], '+.5f')}")
    core.say("\nMONEY, the 3% bar, GBP250 to win, at the morning average price")
    lo.money(Q, {a: now[a] for a in ("live price", "curve+old", "newer", "newer+old", "newer+118")}, "live price", core.say)
    lo.money(Q, {a: now[a] for a in ("all+old", "newer+old", "newer+118+old", "all", "placebo")}, "all+old", core.say)
    out = lab.meta.iloc[rows[late]][core.KEY].copy()
    for a, u in now.items():
        out[a.replace(" ", "_")] = np.round(np.exp(-u), 4)
    out.to_csv(core.out_dir() / "leftover_newer.csv", index=False)


core.main(run)

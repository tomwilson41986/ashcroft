"""leftover: the plain sum on what our price leaves (research/lab/leftover.py), on the price live from 26 December and on tonight's two-member pool.

lab-last-ridge-1224 passed on the pool with every feature: -0.0035 beyond the curve and the most money of the night. Asked here:
    1  gate, served columns   the served gate with the full miss memory (jockey too) and the features it already computes at 03:00: needs no new model, no new block
    2  gate, all              with the nine newer blocks (composite, class_move, the seven)
    3  the same two taught also by October 2023 to December 2024 (an older price of ours and its own misses): its gain grew with its rows
    4  pool, all, with and without those older rows
No cells: one vector of weights. The placebo deals each race's columns among its runners.

PASS, each arm: less its own curve below zero by at least 0.0007 with the 90% race interval below zero, cross-entropy, Brier skill and concordance not
resolved worse, the placebo not below its curve; the older rows help when an arm with them less the arm without is below zero with its interval.
"""
# needs: db
import numpy as np

from research.lab import build, core, leftover as lo, linear as ln, pool, score, stage2 as s2


def run(lab):
    te, who = np.flatnonzero(lab.fold >= 0), lab.people()["jockey"].to_numpy()
    lb = np.log(lab.meta["bfsp"].to_numpy(float))
    two = pool.pool_smooth(np.column_stack([lab.base("cx2")[te], lab.base("fxhm_rx16_stn")[te]]), lb[te], lab.race[te], lab.fold[te], "pos")[0]
    old = s2.earlier(lab, 43713746163, "research-iter124b", "oos_stack_b.csv")
    rows = np.flatnonzero((lab.fold >= 0) | (np.isfinite(old) & (lab.meta["race_date"] < "2024-12-28").to_numpy()))
    m, P = lab.meta.iloc[rows].reset_index(drop=True).assign(jockey=who[rows]), {}
    M = pool.Memory(m, lag=2)
    core.say(f"the memory reads {', '.join(M.coef)}")
    for k, u in (("gate", lab.base("gate_fxhm")[te]), ("pool", two)):
        z = old.copy()
        z[te] = u
        P[k] = M.on(z[rows])
    R = lo.Rows(lab, rows, np.where(lab.fold[rows] >= 0, lab.fold[rows], -1))
    served, every = ~np.isin(R.groups, build.NEWER), np.ones(len(R.groups), bool)
    core.say(f"{len(rows):,} rows, {(R.label < 0).sum():,} of them before the folds; {every.sum():,} columns, {served.sum():,} of them of the served blocks")
    rng = np.random.default_rng(7)
    o1, o2 = np.lexsort((np.arange(len(rows)), R.race)), np.lexsort((rng.random(len(rows)), R.race))
    deal = np.empty(len(rows), int)
    deal[o1] = o2
    arms, control = {}, {}
    for k in P:
        arms[k], control[k] = pool.soft(P[k], R.s), None if k == "gate" else "gate"
        for nm, cols, use_old in (("served", served, False), ("served+old", served, True), ("all", every, False), ("all+old", every, True)):
            if k == "pool" and nm.startswith("served"):
                continue
            c, u, _ = lo.walk(R, P[k], cols, use_old, name=f"{k} {nm}")
            arms[f"{k} curve{'+old' if use_old else ''}"], arms[f"{k} {nm}"] = c, u
            control[f"{k} curve{'+old' if use_old else ''}"], control[f"{k} {nm}"] = k, f"{k} curve{'+old' if use_old else ''}"
    arms["gate placebo"], control["gate placebo"] = lo.walk(R, P["gate"], every, False, deal, "gate placebo")[1], "gate curve"
    late = np.flatnonzero(R.label >= 1)
    Q = score.Races(lab, rows[late])
    now = {a: Q.soft(u[late]) for a, u in arms.items()}
    core.say(f"\nfolds 1 to 4, {len(late):,} runners")
    pool.read(Q, now, control, base="gate", cuts=True, say=core.say)
    for a, b in (("gate served+old", "gate served"), ("gate all+old", "gate all"), ("gate all", "gate served"), ("pool all+old", "pool all"), ("pool all", "gate all"),
                 ("gate all+old", "gate"), ("gate served+old", "gate"), ("pool all+old", "gate")):
        d = Q.paired(Q.stats(now[a]), Q.stats(now[b]))
        core.say(f"  {a} less {b}: error {pool._iv(d['error'], '+.5f')}, CE {pool._iv(d['ce'], '+.2f')}, Brier skill {pool._iv(d['brier_skill'], '+.5f')}")
    core.say("\nMONEY, the 3% bar, GBP250 to win, at the morning average price")
    lo.money(Q, {a: now[a] for a in ("gate", "gate curve", "gate served", "gate served+old", "gate all", "gate all+old")}, "gate", core.say)
    lo.money(Q, {a: now[a] for a in ("gate", "pool", "pool curve", "pool all", "pool all+old", "gate placebo")}, "gate", core.say)
    out = lab.meta.iloc[rows[late]][core.KEY].copy()
    for a, u in now.items():
        out[a.replace(" ", "_")] = np.round(np.exp(-u), 4)
    out.to_csv(core.out_dir() / "leftover.csv", index=False)


core.main(run)

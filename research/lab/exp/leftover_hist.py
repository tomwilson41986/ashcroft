"""leftover_hist: the one weighted sum taught by four and a half years of our own misses (exp/wf_history.py: 571,059 runners from July 2021, each priced by
race-loss trees fitted on earlier races only), instead of by one.

lab-last-ridge-gate-1224: the sum's gain grew with the misses it had learnt from, and a year of an older, different price helped its money but not its error.
Here the older rows are priced by the same kind of model as the scored ones, so their misses are of the same kind. Prices, each with the full miss memory two
days old (which now also reaches back to 2021):
    H     wf_history's own price on every row (one short booster)
    T     tree_rel's on the folds, H's before them
    P     the pool of cx2, rx16 and tree_rel on the folds, H's before them
The sum on every column, taught by the folds alone, from October 2023, or from July 2021.

PASS (one rule a price): taught from 2021 less taught by the folds alone has its error or its race cross-entropy below zero with the 90% race interval and the
other not resolved worse, and its money at equal turnover is not resolved worse. Beside: every arm less its curve, and less the price live from 26 December.
"""
# needs: db
import numpy as np

from research.lab import core, leftover as lo, pool, score

FIRST_WAVE = 51673096434


def run(lab):
    who, day, lb = lab.people()["jockey"].to_numpy(), lab.meta["race_date"].to_numpy(object), np.log(lab.meta["bfsp"].to_numpy(float))
    hist, te = lab.history(), np.flatnonzero(lab.fold >= 0)
    rel = lab.earlier(FIRST_WAVE, "tree_rel")
    three = np.full(lab.n, np.nan)
    three[te] = pool.pool_smooth(np.column_stack([lab.base("cx2")[te], lab.base("fxhm_rx16_stn")[te], rel[te]]), lb[te], lab.race[te], lab.fold[te], "pos")[0]
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    label = np.where(lab.fold[rows] >= 0, lab.fold[rows], -1)
    m = lab.meta.iloc[rows].reset_index(drop=True).assign(jockey=who[rows])
    M, P = pool.Memory(m, lag=2), {}
    core.say(f"{len(rows):,} rows from {m.race_date.min()}, {(label < 0).sum():,} before the folds; the memory reads {', '.join(M.coef)}")
    on = np.flatnonzero(label >= 0)
    for k, u in (("H", hist), ("T", rel), ("P", three)):
        z = hist[rows].copy()
        z[on] = u[rows[on]]
        P[k] = M.on(z)
    z = hist[rows].copy()
    z[on] = lab.base("gate_fxhm")[rows[on]]
    live = pool.soft(M.on(z), pool.starts(m["race"].to_numpy()))
    R = lo.Rows(lab, rows, label)
    every, d = np.ones(len(R.groups), bool), day[rows]
    arms, control = {"live price": live}, {"live price": None}
    for k in P:
        arms[k], control[k] = pool.soft(P[k], R.s), "live price"
        for nm, teach in (("folds", np.zeros(len(rows), bool)), ("2023", d >= "2023-10-01"), ("2021", np.ones(len(rows), bool))):
            if k != "H" and nm == "2023":
                continue
            c, u, _ = lo.walk(R, P[k], every, teach=teach, name=f"{k} {nm}")
            arms[f"{k} curve {nm}"], arms[f"{k} {nm}"] = c, u
            control[f"{k} curve {nm}"], control[f"{k} {nm}"] = k, f"{k} curve {nm}"
    late = np.flatnonzero(label >= 1)
    Q = score.Races(lab, rows[late])
    now = {a: Q.soft(u[late]) for a, u in arms.items()}
    core.say(f"\nfolds 1 to 4, {len(late):,} runners")
    pool.read(Q, now, control, base="live price", cuts=False, say=core.say)
    for a, b in (("H 2021", "H folds"), ("H 2021", "H 2023"), ("T 2021", "T folds"), ("P 2021", "P folds"), ("H 2021", "live price"), ("T 2021", "live price"),
                 ("P 2021", "live price"), ("P 2021", "T 2021")):
        x = Q.paired(Q.stats(now[a]), Q.stats(now[b]))
        core.say(f"  {a} less {b}: error {pool._iv(x['error'], '+.5f')}, CE {pool._iv(x['ce'], '+.2f')}, Brier skill {pool._iv(x['brier_skill'], '+.5f')}, "
                 f"concordance {pool._iv(x['concordance'], '+.5f')}")
    core.say("\nMONEY, the 3% bar, GBP250 to win, at the morning average price")
    lo.money(Q, {a: now[a] for a in ("live price", "H", "H folds", "H 2023", "H 2021", "H curve 2021")}, "live price", core.say)
    lo.money(Q, {a: now[a] for a in ("live price", "T", "T folds", "T 2021")}, "live price", core.say)
    lo.money(Q, {a: now[a] for a in ("live price", "P", "P folds", "P 2021")}, "live price", core.say)
    out = lab.meta.iloc[rows[late]][core.KEY].copy()
    for a, u in now.items():
        out[a.replace(" ", "_")] = np.round(np.exp(-u), 4)
    out.to_csv(core.out_dir() / "leftover_hist.csv", index=False)


core.main(run)

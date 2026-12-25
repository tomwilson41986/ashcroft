"""chain_lin: the miss memory and the one weighted sum (taught by our own misses since July 2021) on tonight's best models, whose trees already hold a sum.

lab-leftover-hist-1224 passed on trees that had no sum inside. tree_race_lin has one, fitted to the price itself; what the last sum finds after it is what
the trees and the memory leave. Prices, wf_history's on the rows before the folds, each with the full memory two days old:
    L   tree_race_lin
    Q   the pool of tree_race_lin, tree_rel and rx16 (weights by price at or above zero, earlier folds only)
    L1  L, with penalties a tenth and a third of the smallest offered so far (every fold took the smallest)

PASS (one rule a price): the price with the sum less its own redrawn curve has its error and its race cross-entropy below zero, each with the 90% race
interval, and its money at equal turnover not resolved worse. L1 replaces L when its error or cross-entropy is resolved lower and the other not worse.
"""
# needs: db
import numpy as np

from research.lab import core, leftover as lo, pool, score

FIRST_WAVE = 51673096434


def run(lab):
    who, lb, te = lab.people()["jockey"].to_numpy(), np.log(lab.meta["bfsp"].to_numpy(float)), np.flatnonzero(lab.fold >= 0)
    hist, lin, rel = lab.history(), lab.earlier(FIRST_WAVE, "tree_race_lin"), lab.earlier(FIRST_WAVE, "tree_rel")
    three = np.full(lab.n, np.nan)
    three[te], W = pool.pool_smooth(np.column_stack([lin[te], rel[te], lab.base("fxhm_rx16_stn")[te]]), lb[te], lab.race[te], lab.fold[te], "pos")[:2]
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    label = np.where(lab.fold[rows] >= 0, lab.fold[rows], -1)
    M, on, P = pool.Memory(lab.meta.iloc[rows].reset_index(drop=True).assign(jockey=who[rows]), lag=2), np.flatnonzero(label >= 0), {}
    for k, u in (("live", lab.base("gate_fxhm")), ("L", lin), ("Q", three)):
        z = hist[rows].copy()
        z[on] = u[rows[on]]
        P[k] = M.on(z)
    R = lo.Rows(lab, rows, label)
    every, teach, usual = np.ones(len(R.groups), bool), np.ones(len(rows), bool), lo.LAMS
    arms, control = {"live price": pool.soft(P["live"], R.s)}, {"live price": None}
    for k, name, lams in (("L", "L", usual), ("L", "L1", (0.001, 0.003) + usual), ("Q", "Q", usual)):
        lo.LAMS = lams
        arms[k], control[k] = pool.soft(P[k], R.s), "live price"
        c, u, _ = lo.walk(R, P[k], every, teach=teach, name=name)
        arms[f"{k} curve"], arms[f"{name} sum"], control[f"{k} curve"], control[f"{name} sum"] = c, u, k, f"{k} curve"
    late = np.flatnonzero(label >= 1)
    S = score.Races(lab, rows[late])
    now = {a: S.soft(u[late]) for a, u in arms.items()}
    core.say(f"\nfolds 1 to 4, {len(late):,} runners")
    pool.read(S, now, control, base="live price", cuts=False, say=core.say)
    for a, b in (("L sum", "L"), ("L sum", "L curve"), ("L1 sum", "L sum"), ("Q sum", "Q curve"), ("Q sum", "L sum"), ("L sum", "live price"), ("Q sum", "live price")):
        x = S.paired(S.stats(now[a]), S.stats(now[b]))
        core.say(f"  {a} less {b}: error {pool._iv(x['error'], '+.5f')}, CE {pool._iv(x['ce'], '+.2f')}, Brier skill {pool._iv(x['brier_skill'], '+.5f')}, "
                 f"concordance {pool._iv(x['concordance'], '+.5f')}")
    core.say("\nMONEY, the 3% bar, GBP250 to win, at the morning average price")
    for names in (("live price", "L", "L curve", "L sum", "L1 sum"), ("live price", "Q", "Q curve", "Q sum"), ("L curve", "L sum", "L1 sum"), ("Q curve", "Q sum")):
        lo.money(S, {a: now[a] for a in names}, names[0], core.say)
    out = lab.meta.iloc[rows[late]][core.KEY].copy()
    for a, u in now.items():
        out[a.replace(" ", "_")] = np.round(np.exp(-u), 4)
    out.to_csv(core.out_dir() / "chain_lin.csv", index=False)


core.main(run)

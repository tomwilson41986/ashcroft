"""stage2_all: the market blend given every feature (research/lab/stage2.py), on the price that is live from 26 December and on tonight's two-member pool.

Idea: the biggest money of the review came from letting the blend read 23 facts and 50 features. Here it may read all 1,460, among them the composite, the
seven blocks and class_move, which the live price does not hold. Prices of ours: the served gate with the miss memory, and the pool (cx2, rx16) with it, both
with misses two days old. Arms by price: L the two weights (the live rule's form), S trees on the prices' shape, A trees on the shape and every feature,
F = L + (A - S). Placebo: A with each race's features dealt among its runners.

PASS (one rule a price, F less L, and A less S for the features' part): cross-entropy below zero and GBP a day above zero, as staked and at equal money, all
with their 90% day intervals; the placebo not. It would earn a replay on the recorded books, not a change of the live rule.
"""
import numpy as np

from research.lab import core, linear as ln, pool, stage2 as s2
from model import race_book as rb


def run(lab):
    te = np.flatnonzero(lab.fold >= 0)
    lb, race, fold = np.log(lab.meta["bfsp"].to_numpy(float))[te], lab.race[te], lab.fold[te]
    M, full = pool.Memory(lab.meta.iloc[te].reset_index(drop=True), lag=2), lambda u: np.put(z := np.full(lab.n, np.nan), te, u) or z
    two = pool.pool_smooth(np.column_stack([lab.base("cx2")[te], lab.base("fxhm_rx16_stn")[te]]), lb, race, fold, "pos")[0]
    P = {"gate": full(M.on(lab.base("gate_fxhm")[te])), "pool": full(M.on(two))}
    w = s2.frame(lab, P)
    X = lab.X(w["at"].to_numpy())
    ln.say(f"{len(w):,} runners in {w['race'].nunique():,} whole races, {w['race_date'].min()} to {w['race_date'].max()}, {X.shape[1]:,} features")
    g, rng = rb.race_codes(w["race"]), np.random.default_rng(1224)
    o1, o2 = np.lexsort((np.arange(len(g)), g)), np.lexsort((rng.random(len(g)), g))
    D = np.empty_like(X)
    D[o1] = X[o2]                                                    # each race's rows of features dealt among its runners
    few, arms = {"feature_fraction": 0.1}, []
    for k in P:
        S = s2.shape(w, k)
        u, fs, book, _ = s2.walk(w, k, S, f"{k} S", {"feature_fraction": 0.5})
        _, fa, _, gain = s2.walk(w, k, np.column_stack([S, X]), f"{k} A", few)
        names = [f"shape{i}" for i in range(S.shape[1])] + list(lab.names)
        top = np.argsort(-gain)[:40]
        ln.say(f"{k} A: share of the gain on the shape {gain[:S.shape[1]].sum() / gain.sum():.2f}; the first forty", ", ".join(f"{names[i]} {gain[i] / gain.sum():.3f}" for i in top))
        got = {"L": u, "S": u + fs, "A": u + fa, "F": u + fa - fs}
        if k == "gate":
            _, fp, _, _ = s2.walk(w, k, np.column_stack([S, D]), f"{k} placebo", few)
            got["placebo"] = u + fp - fs
        for a, v in got.items():
            ok = np.isfinite(v)
            w[f"lq_{k}_{a}"] = np.where(ok, rb.group_log_softmax(np.where(ok, v, 0.0), g), np.nan)
            w[f"book_{k}_{a}"], w[f"px_{k}_{a}"] = book, w[k]
            arms.append(f"{k}_{a}")
    w["q"] = rb.normalise_within(1 / w["bsp"].to_numpy(float), g)
    s = w[w["lq_gate_L"].notna()].reset_index(drop=True)
    core.say(f"\nscored: {len(s):,} runners in {s['race'].nunique():,} races on {s['race_date'].nunique()} days, {s['race_date'].min()} to {s['race_date'].max()}; "
             "entered a tick worse than the morning average price")
    for a in arms:
        core.say(f"  {a:14s} {s2.money(s, a)}")
    for a, b in (("gate_F", "gate_L"), ("gate_A", "gate_S"), ("gate_A", "gate_L"), ("gate_S", "gate_L"), ("gate_placebo", "gate_L"), ("pool_L", "gate_L"),
                 ("pool_F", "pool_L"), ("pool_A", "pool_S"), ("pool_S", "pool_L"), ("pool_F", "gate_F"), ("pool_F", "gate_L")):
        s2.read(s, a, b)
    out = s[core.KEY].copy()
    for a in arms:
        out[a] = np.round(np.exp(-s[f"lq_{a}"]), 4)
    out.to_csv(core.out_dir() / "stage2_all.csv", index=False)


core.main(run)

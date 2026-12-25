"""cand_sum: the candidate's price on the folds, alone and in the market blend with its own weighted sum, and that sum frozen for the one replay.
Part s: the short forms of its two members (tree_race_lin, race_ce), to try the chain; part l: the long ones, from which the candidate is made.

    c1    long_race_lin (one booster), and on it the sequence layer (model/seq_layer.py's trees, two seeds, taught by our own misses since 30 September 2023,
          each fold by the days before it): seq-layer-live-1224 passed on the recorded books, trees and net together
    c2    long_race_lin and long_ce joined, weights by price at or above zero, learnt on the folds before; the layer on that
    m1,m2 the same two with the miss memory instead (no rider in it), to see what the layer adds on them
    L     each with the closing model's two weights; the arm itself with research/lab/blend_sum.py's sum (races since January 2024, as g24)
    g24   the same on the price live from 26 December (lab-stage2-sum-1225, PASS)

READING, fixed before the run: c2 is the candidate when, with the layer, it is at least 0.0007 below c1 in error on folds 1 to 4 with the 90% race interval
below zero and the race cross-entropy not resolved worse; else c1. The layer stays when the same holds for it less the memory on that price; else the memory. Each form's sum is written out; the candidate's goes to the replay (candidate_replay.py).
"""
# needs: db
# parts: s
import os

import numpy as np

from research.lab import blend_sum as bs, candidate as cand, core, leftover as lo, linear as ln, pool, score, stage2 as s2
from model import race_book as rb

WAYS = {"s": (("tree_race_lin", 51673096434), ("race_ce", 51673096434)), "l": (("long_race_lin", 51690303444), ("long_ce", 51684933880))}


def run(lab):
    te, lb = np.flatnonzero(lab.fold >= 0), np.log(lab.meta["bfsp"].to_numpy(float))
    who = lab.people()["jockey"].to_numpy()
    u1, u2 = (cand.price(lab, tag, [run]) for tag, run in WAYS[os.environ["LAB_FOLD"]])
    both = np.full(lab.n, np.nan)
    both[te], fits = pool.pool_smooth(np.column_stack([u1[te], u2[te]]), lb[te], lab.race[te], lab.fold[te], "pos")
    s2.morning(lab, "2023-10-01")
    hist, P = lab.history(), {}
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    m, on = lab.meta.iloc[rows].drop(columns="jockey", errors="ignore").reset_index(drop=True), lab.fold[rows] >= 0
    bare, full = pool.Memory(m, lag=2), pool.Memory(m.assign(jockey=who[rows]), lag=2)
    for k, u, M in (("live", lab.base("gate_fxhm"), full), ("c1", u1, bare), ("c2", both, bare)):
        P[k] = np.full(lab.n, np.nan)
        P[k][rows] = M.on(np.where(on, u[rows], hist[rows]))
    since = lab.meta["race_date"].to_numpy(object)[rows] >= "2023-09-30"
    old, label = rows[since], np.where(on, lab.fold[rows], -1)[since]
    for k, u in (("c1", u1), ("c2", both)):
        P["m" + k[1]] = P[k]
        z = cand.layers(lab, {"layer": "seq"}, old, pool.soft(np.where(label >= 0, u[old], hist[old]), pool.starts(lab.race[old])), label)
        P[k] = np.full(lab.n, np.nan)
        P[k][old] = np.where(label >= 0, z, P["m" + k[1]][old])                                # before the folds: the memory, as every arm has it there
    late = np.flatnonzero(lab.fold >= 1)
    Q = score.Races(lab, late)
    now = {"live": P["live"], "c1 raw": u1, "c2 raw": both, "m1": P["m1"], "m2": P["m2"], "c1": P["c1"], "c2": P["c2"]}
    now = {k: Q.soft(u[late]) for k, u in now.items()}
    core.say(f"\nTHE PRICE, folds 1 to 4, {len(late):,} runners")
    pool.read(Q, now, {"live": None, "c1 raw": None, "c2 raw": "c1 raw", "m1": "live", "m2": "live", "c1": "m1", "c2": "m2"}, base="live", cuts=False, say=core.say)
    less = {}
    for a, b in (("c2", "c1"), ("c1", "m1"), ("c2", "m2"), ("m2", "m1")):
        d = less[a, b] = Q.paired(Q.stats(now[a]), Q.stats(now[b]))
        core.say(f"  {a} less {b}: error {pool._iv(d['error'], '+.5f')}, CE {pool._iv(d['ce'], '+.2f')}, Brier skill {pool._iv(d['brier_skill'], '+.5f')}")
    better = lambda d: d["error"][0] <= -.0007 and d["error"][2] < 0 and not d["ce"][1] > 0  # noqa: E731
    k = "2" if better(less["c2", "c1"]) else "1"
    core.say(f"THE CANDIDATE: {'two boosters' if k == '2' else 'one booster'}, with the {'sequence layer' if better(less[f'c{k}', f'm{k}']) else 'memory'}")
    lo.money(Q, {k: now[k] for k in ("live", "m1", "m2", "c1", "c2")}, "live", core.say)
    w = s2.frame(lab, P)
    w = w[w["race_date"] >= "2024-01-01"].reset_index(drop=True)
    R = lo.Rows(lab, w["at"].to_numpy(), np.full(len(w), -1))
    Z, g, every = R.Z, rb.race_codes(w["race"]), np.ones(len(w), bool)
    w["q"] = rb.normalise_within(1 / w["bsp"].to_numpy(float), g)
    q, race, mo, months = w["q"].to_numpy(), w["race"].to_numpy(), w["month"].to_numpy(), sorted(w["month"].unique())
    ln.say(f"\n{len(w):,} runners in whole races, {w['race_date'].min()} to {w['race_date'].max()}; {Z.shape[1]:,} columns")
    for k in P:
        u, f, book = bs.walk(w, k, Z, every, k)
        for name, z in ((f"{k}_L", u), (k + "_sum", u + f)):
            ok = np.isfinite(z)
            w[f"lq_{name}"], w[f"book_{name}"], w[f"px_{name}"] = np.where(ok, rb.group_log_softmax(np.where(ok, z, 0.0), g), np.nan), book, w[k]
        c, lin = bs.two_weights(w, k, np.arange(len(w)))
        a, b = np.flatnonzero(mo < months[-2]), np.flatnonzero(mo >= months[-2])
        lam = bs.penalty(Z, a, lin(a), b, lin(b), q, race)
        v = bs.fit(Z, np.arange(len(w)), lin(np.arange(len(w))), q, race, lam)
        lo.form(R, np.ones(len(v), bool), v).to_csv(core.out_dir() / f"cand_sum_form_{k}.txt", index=False)
        core.say(f"{k}: frozen on {len(w):,} rows, penalty {lam:g}, two weights {np.round(c.beta[:2], 3)}, the sum's spread {np.std(Z @ v.astype(np.float32)):.4f}")
    s = w[w["lq_live_L"].notna()].reset_index(drop=True)
    for k in P:
        core.say(f"  {k + '_L':10s} {s2.money(s, k + '_L')}\n  {k + '_sum':10s} {s2.money(s, k + '_sum')}")
    for a, b in (("live_sum", "live_L"), ("c1_sum", "c1_L"), ("c2_sum", "c2_L"), ("m2_sum", "m2_L"), ("m1_L", "live_L"), ("c1_L", "live_L"), ("c2_L", "live_L"),
                 ("c1_sum", "live_sum"), ("c2_sum", "live_sum"), ("m2_sum", "live_sum"), ("c2_sum", "c1_sum"), ("c2_sum", "m2_sum"), ("c1_sum", "m1_sum"), ("c1_sum", "live_L"),
                 ("m1_sum", "live_L"), ("m2_sum", "live_L"), ("c2_sum", "live_L")):
        s2.read(s, a, b)
    o = lab.meta.iloc[te][core.KEY].astype(str)
    o.assign(**{k: np.round(np.exp(-P[k][te]), 4) for k in P}).to_csv(core.out_dir() / "cand_sum.csv", index=False)
    s[core.KEY].assign(**{c[3:]: np.round(np.exp(-s[c]), 4) for c in s.columns if c.startswith("lq_")}).to_csv(core.out_dir() / "cand_sum_blend.csv", index=False)
    core.say(f"weights of main and ce on all five folds' misses by fold: {({k: np.round(f.w, 2).tolist() for k, f in fits.items()})}")


core.main(run)

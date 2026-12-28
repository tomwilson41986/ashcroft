"""cand_v2 (ledger lab-cand-v2-layer-1225): the candidate's second version, four boosters, with the last-five-runs layer on the folds, against the first version and the price
live from 26 December; and its own two weights beside the market in place of today's. cand_sum.py's walk: each fold by the days before it.

    live   the price from 26 December        c2   the first version (long_race_lin, long_ce)        v2   the second (they and long_plain, long_ce_plain)
    own    the closing model's two weights fitted again on that price's earlier months, a quarter at a time; today: the weights the trader holds
"""
# needs: db
# pip: torch==2.16.0
import numpy as np

from research.lab import blend_sum as bs, candidate as cand, core, leftover as lo, linear as ln, pool, score, stage2 as s2
from model import race_book as rb

TAGS = {"main": ("long_race_lin", [51690303444]), "ce": ("long_ce", [51684933880]), "main_plain": ("long_plain", [51700185362]), "ce_plain": ("long_ce_plain", [51700185362, 51712735452])}
WAYS = {"c2": ("main", "ce"), "v2": tuple(TAGS)}


def run(lab):
    te, lb = np.flatnonzero(lab.fold >= 0), np.log(lab.meta["bfsp"].to_numpy(float))
    who, U = lab.people()["jockey"].to_numpy(), {k: cand.price(lab, t, r) for k, (t, r) in TAGS.items()}
    s2.morning(lab, "2023-10-01")
    hist, P = lab.history(), {}
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    m, on = lab.meta.iloc[rows].drop(columns="jockey", errors="ignore").reset_index(drop=True), lab.fold[rows] >= 0
    P["live"] = np.full(lab.n, np.nan)
    P["live"][rows] = pool.Memory(m.assign(jockey=who[rows]), lag=2).on(np.where(on, lab.base("gate_fxhm")[rows], hist[rows]))
    bare, since = pool.Memory(m, lag=2), lab.meta["race_date"].to_numpy(object)[rows] >= "2023-09-30"
    old, label = rows[since], np.where(on, lab.fold[rows], -1)[since]
    for k, names in WAYS.items():
        u = np.full(lab.n, np.nan)
        u[te] = pool.pool_smooth(np.column_stack([U[n][te] for n in names]), lb[te], lab.race[te], lab.fold[te], "pos")[0]
        before = np.full(lab.n, np.nan)
        before[rows] = bare.on(np.where(on, u[rows], hist[rows]))
        z = cand.layers(lab, {"layer": "seq_full"}, old, pool.soft(np.where(label >= 0, u[old], hist[old]), pool.starts(lab.race[old])), label)
        P[k] = np.full(lab.n, np.nan)
        P[k][old] = np.where(label >= 0, z, before[old])                                 # before the folds: the memory, as every arm has it there
    late = np.flatnonzero(lab.fold >= 1)
    Q = score.Races(lab, late)
    now = {k: Q.soft(u[late]) for k, u in P.items()}
    core.say(f"\nTHE PRICE, folds 1 to 4, {len(late):,} runners")
    pool.read(Q, now, {"live": None, "c2": "live", "v2": "c2"}, base="live", cuts=True, say=core.say)
    d = Q.paired(Q.stats(now["v2"]), Q.stats(now["c2"]))
    core.say(f"  v2 less c2: error {pool._iv(d['error'], '+.5f')}, CE {pool._iv(d['ce'], '+.2f')}, Brier skill {pool._iv(d['brier_skill'], '+.5f')}, concordance {pool._iv(d['concordance'], '+.5f')}")
    core.say(f"READING 1, the second version: {'PASS' if d['error'][0] <= -.0007 and d['error'][2] < 0 and not d['ce'][1] > 0 and not d['brier_skill'][2] < 0 else 'FAIL'}")
    lo.money(Q, now, "live", core.say)
    w = s2.frame(lab, P)
    w = w[w["race_date"] >= "2024-01-01"].reset_index(drop=True)
    g, mo, months, frozen = rb.race_codes(w["race"]), w["month"].to_numpy(), sorted(w["month"].unique()), {}
    w["q"] = rb.normalise_within(1 / w["bsp"].to_numpy(float), g)
    today = rb.load_closing_model(core.ROOT / "data/models/closing_model_novol.json")
    for k in P:
        u, book = np.full(len(w), np.nan), np.full(len(w), np.nan)
        scored = [x for x in months if x >= "2025-04"]
        for at in range(0, len(scored), 3):
            c, lin = bs.two_weights(w, k, np.flatnonzero(mo < scored[at]))
            i = np.flatnonzero(np.isin(mo, scored[at:at + 3]))
            u[i], book[i] = lin(i), c.book
        c, _ = bs.two_weights(w, k, np.arange(len(w)))
        rb.save_closing_model(c, core.out_dir() / f"cand_v2_closing_{k}.json")
        frozen[k] = np.round(np.asarray(c.beta, float), 4).tolist()
        inp = rb.closing_inputs(w.assign(morning_vol=0.0), model_col=k)
        for name, z, b in ((f"{k}_own", u, book), (f"{k}_today", np.where(np.isfinite(u), today.design(inp) @ today.beta, np.nan), np.where(np.isfinite(u), today.book, np.nan))):
            ok = np.isfinite(z)
            w[f"lq_{name}"], w[f"book_{name}"], w[f"px_{name}"] = np.where(ok, rb.group_log_softmax(np.where(ok, z, 0.0), g), np.nan), b, w[k]
    core.say(f"\nthe two weights on all months to 27 March 2026: {frozen}; today's {np.round(today.beta, 4).tolist()}")
    s = w[w["lq_live_own"].notna()].reset_index(drop=True)
    for k in P:
        for a in (f"{k}_today", f"{k}_own"):
            core.say(f"  {a:12s} {s2.money(s, a)}")
    for a, b in (("v2_today", "live_today"), ("v2_today", "c2_today"), ("v2_own", "v2_today"), ("c2_own", "c2_today"), ("v2_own", "live_today")):
        s2.read(s, a, b)
    lab.meta.iloc[te][core.KEY].astype(str).assign(**{k: np.round(np.exp(-P[k][te]), 4) for k in P}).to_csv(core.out_dir() / "cand_v2.csv", index=False)


core.main(run)

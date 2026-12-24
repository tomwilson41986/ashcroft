"""stage2_long: the market blend on every feature (stage2_all, PASS on 24 Dec 2026), trained to the end and on a year more of races.

stage2_all's trees hit their cap of 500 in every month, and it learned only from the months since December 2024. Three arms on the price live from 26 December
(gate and memory), scored on the same months, Apr 2025 to Mar 2026:
    ref   stage2_all's form again (0.03, at most 500 trees)
    long  0.06, at most 1,600 trees on a grid of 50
    y24   long, with the races of Jan to Dec 2024 as training rows too, on the older out-of-sample price of ours (oos_stack_b, run 43713746163) and a flag for it
and y24 on the two-member pool with the memory: the form that would go to the recorded books. F = the two weights + (A - S), as before.

PASS (one rule): y24's F less ref's F has cross-entropy below zero and GBP a day at equal money above zero, both with their 90% day intervals; the same for
long less ref says how much of it is the length. The better form is frozen for ONE replay on the recorded books of October to December 2026.
"""
import numpy as np

from research.lab import core, linear as ln, pool, stage2 as s2
from model import race_book as rb


def run(lab):
    te, lb = np.flatnonzero(lab.fold >= 0), np.log(lab.meta["bfsp"].to_numpy(float))
    two = pool.pool_smooth(np.column_stack([lab.base("cx2")[te], lab.base("fxhm_rx16_stn")[te]]), lb[te], lab.race[te], lab.fold[te], "pos")[0]
    old, P = s2.earlier(lab, 43713746163, "research-iter124b", "oos_stack_b.csv"), {}
    for k, u in (("gate", lab.base("gate_fxhm")[te]), ("pool", two)):
        z = np.where(lab.fold >= 0, np.nan, old)
        z[te] = u
        at = np.flatnonzero(np.isfinite(z))
        P[k] = np.full(lab.n, np.nan)
        P[k][at] = pool.Memory(lab.meta.iloc[at].reset_index(drop=True), lag=2).on(z[at])     # the memory of 2024's misses too
    w = s2.frame(lab, P)
    late = (w["race_date"] >= "2024-12-28").to_numpy()
    X = np.column_stack([lab.X(w["at"].to_numpy()), ~late]).astype(np.float32)
    ln.say(f"{len(w):,} runners in {w['race'].nunique():,} whole races, {w['race_date'].min()} to {w['race_date'].max()}, {(~late).sum():,} of them before the folds")
    few, w["q"], arms = {"feature_fraction": 0.1}, rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"])), []

    def arm(name, k, rows, params, cap, step):
        v = w[rows]
        S = s2.shape(v, k)
        u, fs, book, _ = s2.walk(v, k, S, f"{name} S", {**params, "feature_fraction": 0.5}, cap, step, "2025-04")
        _, fa, _, _ = s2.walk(v, k, np.column_stack([S, X[rows]]), f"{name} A", {**params, **few}, cap, step, "2025-04")
        for a, z in ((f"{name}_L", u), (f"{name}_A", u + fa), (f"{name}_F", u + fa - fs)):
            ok, g = np.isfinite(z), rb.race_codes(v["race"])
            w.loc[rows, f"lq_{a}"] = np.where(ok, rb.group_log_softmax(np.where(ok, z, 0.0), g), np.nan)
            w.loc[rows, f"book_{a}"], w.loc[rows, f"px_{a}"] = book, v[k]
            arms.append(a)
    arm("ref", "gate", late, {}, 500, 25)
    arm("long", "gate", late, {"learning_rate": 0.06}, 1600, 50)
    arm("y24", "gate", np.ones(len(w), bool), {"learning_rate": 0.06}, 1600, 50)
    arm("pool24", "pool", np.ones(len(w), bool), {"learning_rate": 0.06}, 1600, 50)
    s = w[w["lq_ref_L"].notna() & w["lq_y24_L"].notna()].reset_index(drop=True)
    core.say(f"\nscored: {len(s):,} runners in {s['race'].nunique():,} races on {s['race_date'].nunique()} days, {s['race_date'].min()} to {s['race_date'].max()}; "
             "entered a tick worse than the morning average price")
    for a in arms:
        core.say(f"  {a:14s} {s2.money(s, a)}")
    for a, b in (("ref_F", "ref_L"), ("long_F", "ref_F"), ("y24_F", "ref_F"), ("y24_F", "long_F"), ("y24_F", "y24_L"), ("y24_A", "y24_F"), ("y24_L", "ref_L"),
                 ("y24_F", "ref_L"), ("pool24_F", "pool24_L"), ("pool24_F", "y24_F"), ("pool24_F", "ref_L")):
        s2.read(s, a, b)
    out = s[core.KEY].copy()
    for a in arms:
        out[a] = np.round(np.exp(-s[f"lq_{a}"]), 4)
    out.to_csv(core.out_dir() / "stage2_long.csv", index=False)


core.main(run)

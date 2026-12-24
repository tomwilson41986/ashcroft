"""stage2_2021: the market blend on every feature taught by the races since July 2021 (lab-stage2-long-1224, PASS: 2024's races were worth GBP+11.53 a day).

Morning prices are held from 2018; our own out-of-sample price of one kind from July 2021 (exp/wf_history.py). Prices before the folds are wf_history's, on
the folds the one live from 26 December (gate) or the pool of cx2, rx16 and tree_rel, each with the full miss memory two days old. At most 3,000 trees at 0.06,
refitted each quarter (not each month), scored Apr 2025 to Mar 2026, F = the two weights + (A - S).
    y24    races from January 2024                 the control
    y21    races from July 2021
    y21mv  and what the horse's, the yard's and the rider's earlier prices did between the morning and the off (seven columns, two days old or older)
    P21mv  y21mv on the pool's price

PASS, two rules: y21 less y24, and y21mv less y21: F's cross-entropy below zero and GBP a day at equal money above zero, each with its 90% day interval.
"""
# needs: db
import numpy as np
import pandas as pd

from research.lab import core, linear as ln, pool, stage2 as s2
from model import race_book as rb

FIRST_WAVE = 51673096434


def moves(lab, people) -> np.ndarray:
    """The morning-to-close move of earlier runs, a share of the book (above zero: it shortened), races priced whole: the horse's last one and its mean, the
    trainer's and the jockey's means, their counts; runs of day d - 2 and before."""
    m = lab.meta
    ok = (m["wap"] > 1) & (m["wap_bsp"] > 1)
    whole = np.bincount(lab.race, ~ok, lab.R)[lab.race] == 0
    share = lambda x: np.log(1 / x) - np.log(np.bincount(lab.race, np.where(whole, 1 / x, 0.0), lab.R))[lab.race]  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        mv = np.where(whole, np.clip(share(m["wap_bsp"].to_numpy(float)) - share(m["wap"].to_numpy(float)), -1.5, 1.5), np.nan)
    day = (pd.to_datetime(m["race_date"]) - pd.Timestamp("2015-01-01")).dt.days.to_numpy()
    from model import miss_memory as mm
    keys = {"ho": (m["horse_name"].map(mm.horse_key), 3.0), "tr": (people["trainer"], 30.0), "jk": (people["jockey"], 30.0)}
    out = []
    for k, (name, shrink) in keys.items():
        g = pd.factorize(name)[0].astype(np.int64)
        o = np.flatnonzero(np.isfinite(mv))
        o = o[np.lexsort((day[o], g[o]))]
        at, c = g[o] * 100_000 + day[o], np.r_[0.0, np.cumsum(mv[o])]
        a, b = np.searchsorted(at, g * 100_000), np.searchsorted(at, g * 100_000 + day - 1)          # earlier days up to d - 2
        n = b - a
        known = name.ne("").to_numpy() & (n > 0)
        out += [np.where(known, (c[b] - c[a]) / (n + shrink), 0.0), np.where(known, np.log1p(n), 0.0)]
        if k == "ho":
            out.append(np.where(known, mv[o[np.maximum(b - 1, 0)]], np.nan))
    return np.column_stack(out).astype(np.float32)


def run(lab):
    who, lb, te = lab.people(), np.log(lab.meta["bfsp"].to_numpy(float)), np.flatnonzero(lab.fold >= 0)
    s2.morning(lab, "2021-07-01")
    hist, rel, P = lab.history(), lab.earlier(FIRST_WAVE, "tree_rel"), {}
    three = pool.pool_smooth(np.column_stack([lab.base("cx2")[te], lab.base("fxhm_rx16_stn")[te], rel[te]]), lb[te], lab.race[te], lab.fold[te], "pos")[0]
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    M, on = pool.Memory(lab.meta.iloc[rows].reset_index(drop=True).assign(jockey=who["jockey"].to_numpy()[rows]), lag=2), lab.fold[rows] >= 0
    for k, u in (("gate", lab.base("gate_fxhm")[te]), ("pool", three)):
        z = hist[rows].copy()
        z[on] = u
        P[k] = np.full(lab.n, np.nan)
        P[k][rows] = M.on(z)
    w = s2.frame(lab, P)
    mv, y24 = moves(lab, who)[w["at"].to_numpy()], (w["race_date"] >= "2024-01-01").to_numpy()
    ln.say(f"{len(w):,} runners in {w['race'].nunique():,} whole races, {w['race_date'].min()} to {w['race_date'].max()}, {(~y24).sum():,} of them before 2024; "
           f"a horse's earlier move known for {np.isfinite(mv[:, 2]).mean():.3f}")
    n0 = 11
    X = np.empty((len(w), n0 + len(lab.names) + mv.shape[1]), np.float32)
    X[:, n0:n0 + len(lab.names)], X[:, n0 + len(lab.names):] = lab.X(w["at"].to_numpy()), mv
    w["q"], base = rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"])), None
    go, few = {"learning_rate": 0.06}, {"learning_rate": 0.06, "feature_fraction": 0.1}

    def arm(name, k, take, cols):
        v, i = w[take], np.flatnonzero(take)
        S = s2.shape(v, k)
        X[i, :n0] = S
        u, fs, book, _ = s2.walk(v, k, S, f"{name} S", {**go, "feature_fraction": 0.5}, 1600, 50, "2025-04", 3)
        _, fa, _, gain = s2.walk(v, k, X[i, :cols] if len(i) < len(w) else X[:, :cols], f"{name} A", few, 3000, 100, "2025-04", 3)
        if cols == X.shape[1]:
            ln.say(f"{name}: the moves' share of the gain " + ", ".join(f"{x / gain.sum():.4f}" for x in gain[-mv.shape[1]:]))
        for a, z in ((f"{name}_L", u), (f"{name}_A", u + fa), (f"{name}_F", u + fa - fs)):
            ok, g = np.isfinite(z), rb.race_codes(v["race"])
            w.loc[take, f"lq_{a}"] = np.where(ok, rb.group_log_softmax(np.where(ok, z, 0.0), g), np.nan)
            w.loc[take, f"book_{a}"], w.loc[take, f"px_{a}"] = book, v[k]

    def read(name, *pairs):
        s = w[w["lq_y24_L"].notna()].reset_index(drop=True)
        for a in (f"{name}_L", f"{name}_A", f"{name}_F"):
            core.say(f"  {a:14s} {s2.money(s, a)}")
        for a, b in pairs:
            s2.read(s, a, b)
        out = s[core.KEY].copy()
        for c in s.columns:
            if c.startswith("lq_"):
                out[c[3:]] = np.round(np.exp(-s[c]), 4)
        out.to_csv(core.out_dir() / "stage2_2021.csv", index=False)

    every, no_mv = np.ones(len(w), bool), n0 + len(lab.names)
    arm("y24", "gate", y24, no_mv)
    s = w[w["lq_y24_L"].notna()]
    core.say(f"\nscored: {len(s):,} runners in {s['race'].nunique():,} races on {s['race_date'].nunique()} days, {s['race_date'].min()} to {s['race_date'].max()}")
    read("y24", ("y24_F", "y24_L"))
    arm("y21", "gate", every, no_mv)
    read("y21", ("y21_F", "y24_F"), ("y21_F", "y24_L"), ("y21_A", "y21_F"))
    arm("y21mv", "gate", every, X.shape[1])
    read("y21mv", ("y21mv_F", "y21_F"), ("y21mv_F", "y24_L"))
    arm("P21mv", "pool", every, X.shape[1])
    read("P21mv", ("P21mv_L", "y24_L"), ("P21mv_F", "P21mv_L"), ("P21mv_F", "y21mv_F"), ("P21mv_F", "y24_L"))


core.main(run)

"""(Finished; run 51692165386. blend_sum.walk has since changed how it picks the penalty and returns the frozen form too: this file reads the old one.)

stage2_sum: the market blend's features' part as one weighted sum of every feature (research/lab/blend_sum.py) and not as trees.

lab-stage2-all-features-1224 and -long-1224: trees on the prices' shape and every feature, F = the two weights + (A - S), GBP+116.71 a day over the two weights.
They read the book at trade time, need two boosters beside the trader, and were taught by the prices' shape at a morning average nobody was offered. A sum
reads no market price: the 03:00 job could write it, one number a runner. A look on 118 features, Aug 2025 to Mar 2026: the sum alone GBP+47 a day where the
trees made +74; letting it vary with the price, the code or bends added nothing. Here every feature, scored Apr 2025 to Mar 2026, refitted each quarter:
    g24    on the price live from 26 December (the gate with the miss memory two days old), taught by the races since January 2024
    g21    since July 2021 (exp/wf_history.py's prices before the folds)
    l21    g21 on tonight's best single model (tree_race_lin) with the memory
    g21x   g21 with each race's features dealt among its runners: the placebo
    F      the trees of stage2_long (y24), read from its own file; FR half their part and half g21's

PASS (one rule an arm: g24, g21, l21): the sum less its own two weights has cross-entropy below zero and GBP a day at equal money above zero, each with its 90%
day interval, the placebo not above zero. The better of g24 and g21 is frozen (its weights are written out, text) for ONE replay on the recorded books, and
stands in for the trees when it is not resolved below F at equal money.
"""
# needs: db
import numpy as np
import pandas as pd

from research.lab import blend_sum as bs, core, leftover as lo, linear as ln, pool, stage2 as s2
from model import race_book as rb

FIRST_WAVE, LONG = 51673096434, 51678484620


def run(lab):
    who, te = lab.people()["jockey"].to_numpy(), np.flatnonzero(lab.fold >= 0)
    s2.morning(lab, "2021-07-01")
    hist, P = lab.history(), {}
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    M, on = pool.Memory(lab.meta.iloc[rows].reset_index(drop=True).assign(jockey=who[rows]), lag=2), lab.fold[rows] >= 0
    for k, u in (("gate", lab.base("gate_fxhm")), ("lin", lab.earlier(FIRST_WAVE, "tree_race_lin"))):
        z = np.where(on, u[rows], hist[rows])
        P[k] = np.full(lab.n, np.nan)
        P[k][rows] = M.on(z)
    w = s2.frame(lab, P)
    R = lo.Rows(lab, w["at"].to_numpy(), np.full(len(w), -1))
    Z, g = R.Z, rb.race_codes(w["race"])
    w["q"], every, y24 = rb.normalise_within(1 / w["bsp"].to_numpy(float), g), np.ones(len(w), bool), (w["race_date"] >= "2024-01-01").to_numpy()
    ln.say(f"{len(w):,} runners in {w['race'].nunique():,} whole races, {w['race_date'].min()} to {w['race_date'].max()}, {(~y24).sum():,} of them before 2024; {Z.shape[1]:,} columns")
    parts = {}

    def put(name, z, book, k):
        ok = np.isfinite(z)
        w[f"lq_{name}"] = np.where(ok, rb.group_log_softmax(np.where(ok, z, 0.0), g), np.nan)
        w[f"book_{name}"], w[f"px_{name}"] = book, w[k]

    def show(*pairs):
        ok = w["lq_g24_L"].notna()
        for a in {x for p in pairs for x in p}:
            ok &= w[f"lq_{a}"].notna()
        s = w[ok].reset_index(drop=True)
        for a in dict.fromkeys(x for p in pairs for x in p):
            core.say(f"  {a:8s} {s2.money(s, a)}")
        for a, b in pairs:
            s2.read(s, a, b)
        s[core.KEY].assign(**{c[3:]: np.round(np.exp(-s[c]), 4) for c in s.columns if c.startswith("lq_")}).to_csv(core.out_dir() / "stage2_sum.csv", index=False)

    def arm(name, k, take, X):
        u, f, book = bs.walk(w, k, X, take, name)
        parts[name] = u, f, book
        put(f"{name}_L", u, book, k)
        put(name, u + f, book, k)

    arm("g24", "gate", y24, Z)
    old = core._lab_csv(LONG, "stage2_long", None, False).drop_duplicates(core.KEY).set_index(core.KEY)[["y24_L", "y24_F"]]
    x = old.reindex(pd.MultiIndex.from_frame(w[core.KEY].astype(str)))
    u, _, book = parts["g24"]
    F = np.where(np.isfinite(u), -np.log(x["y24_F"].to_numpy(float)), np.nan)
    trees = F + np.log(x["y24_L"].to_numpy(float))                              # their part, up to a number a race
    core.say(f"the trees' file has {np.isfinite(F).sum():,} of the {np.isfinite(u).sum():,} scored; its two weights against these, mean |log| "
             f"{np.nanmean(np.abs(-np.log(x['y24_L'].to_numpy(float)) - w['lq_g24_L'].to_numpy())):.4f}")
    put("F", F, book, "gate")
    show(("g24", "g24_L"), ("F", "g24_L"), ("g24", "F"))
    arm("g21", "gate", every, Z)
    put("FR", u + (trees + parts["g21"][1]) / 2, book, "gate")
    show(("g21", "g21_L"), ("g21", "g24"), ("g21", "g24_L"), ("g21", "F"), ("FR", "F"), ("FR", "g21"), ("FR", "g24_L"))
    arm("l21", "lin", every, Z)
    show(("l21", "l21_L"), ("l21_L", "g24_L"), ("l21", "g21"), ("l21", "F"), ("l21", "g24_L"))
    rng, i = np.random.default_rng(1225), np.arange(len(w))
    order = i[np.lexsort((rng.random(len(w)), g))]                              # another runner of the race
    arm("g21x", "gate", every, Z[order])
    show(("g21x", "g21x_L"))
    q, race = w["q"].to_numpy(), w["race"].to_numpy()
    for name, take in (("g24", y24), ("g21", every)):                           # the form that would go to the recorded books, on every development row
        ix = np.flatnonzero(take)
        c, lin = bs.two_weights(w, "gate", ix)
        months = sorted(w["month"].unique())
        a, b = ix[w["month"].to_numpy()[ix] < months[-2]], ix[w["month"].to_numpy()[ix] >= months[-2]]
        lam = bs.penalty(Z, a, lin(a), b, lin(b), q, race)
        v = bs.fit(Z, ix, lin(ix), q[ix], race[ix], lam)
        lo.form(R, np.ones(len(v), bool), v).to_csv(core.out_dir() / f"stage2_sum_form_{name}.txt", index=False)
        core.say(f"{name}, frozen on {len(ix):,} rows to {w['race_date'].max()}: penalty {lam:g}, two weights {np.round(c.beta[:2], 3)}, the sum's spread {np.std(Z[ix] @ v.astype(np.float32)):.4f}")


core.main(run)

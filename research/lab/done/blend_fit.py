"""blend_fit: the market blend's trees on the candidate's price (cand_sum's c2: two long boosters and the last-five-runs layer), read walk-forward on the folds
and then frozen for the recorded books.

The form that passed there on the memory's price (stage2-all-live-1224): trees A on the prices' shape and every feature less trees S on the shape alone, races
since January 2024, at most 1,600 trees at 0.06, the number from the two months before. Our price: c2 on the folds, exp/wf_history.py's with the memory on 2024.
    F    the two weights and A less S, each quarter fitted on the months before it        live_F   the same on the price live from 26 December (stage2_long's y24)
    sum  c2 with its one weighted sum (cand_sum's own file)

PASS: F less its own two weights has cross-entropy below zero and GBP a day at equal money above zero, 90% day intervals. It goes to the recorded books when it
is also not resolved below live_F at equal money.
"""
# needs: db
import io
import sys

import numpy as np
import pandas as pd

from research.lab import core, linear as ln, pool, stage2 as s2
from model import race_book as rb

sys.path.insert(0, str(core.ROOT / "research/lab/done"))
import stage2_live as live  # noqa: E402

CAND, LONG = 51706702550, 51678484620


def file(run, art, name):
    from research.strat100 import data_a
    z = [z for a, z in data_a._artifact_zips(run, art, {}) if a == art][0]
    return pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if n.endswith(f"/{name}") or n == name][0])), dtype={"race_time": str}).drop_duplicates(core.KEY).set_index(core.KEY)


def run(lab):
    hist, ix = lab.history(), pd.MultiIndex.from_frame(lab.meta[core.KEY].astype(str))
    rows = np.flatnonzero(np.isfinite(hist) & (np.bincount(lab.race, ~np.isfinite(hist), lab.R) == 0)[lab.race])
    z = np.full(lab.n, np.nan)
    z[rows] = pool.Memory(lab.meta.iloc[rows].drop(columns="jockey", errors="ignore").reset_index(drop=True), lag=2).on(hist[rows])
    c2 = -np.log(file(CAND, "lab-cand_sum_l", "cand_sum.csv")["c2"].reindex(ix).to_numpy(float))
    P = np.where(lab.fold >= 0, lab.race_softmax(np.where(lab.fold >= 0, c2, np.nan)), np.where(lab.meta["race_date"] >= "2024-01-01", z, np.nan))
    w = s2.frame(lab, {"gate": P})                                     # named as stage2_live.fit reads it
    X = np.column_stack([lab.X(w["at"].to_numpy()), w["race_date"] < "2024-12-28"]).astype(np.float32)
    ln.say(f"{len(w):,} runners in {w['race'].nunique():,} whole races, {w['race_date'].min()} to {w['race_date'].max()}")
    both, *how = live.FORMS["y24"]
    params, cap, step = how
    S, w["q"], g = s2.shape(w, "gate"), rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"])), rb.race_codes(w["race"])
    u, fs, book, _ = s2.walk(w, "gate", S, "S", {**params, "feature_fraction": 0.5}, cap, step, "2025-04", 3)
    _, fa, _, _ = s2.walk(w, "gate", np.column_stack([S, X]), "A", {**params, "feature_fraction": 0.1}, cap, step, "2025-04", 3)
    k = pd.MultiIndex.from_frame(w[core.KEY].astype(str))
    b, o = file(CAND, "lab-cand_sum_l", "cand_sum_blend.csv").reindex(k), file(LONG, "lab-stage2_long", "stage2_long.csv").reindex(k)
    te, gate = np.flatnonzero(lab.fold >= 0), np.full(lab.n, np.nan)
    gate[te] = np.exp(-pool.Memory(lab.meta.iloc[te].reset_index(drop=True), lag=2).on(lab.base("gate_fxhm")[te]))          # for the never-under-our-price guard
    gate = gate[w["at"].to_numpy()]
    for a, v, px in (("L", u, w["gate"]), ("A", u + fa, w["gate"]), ("F", u + fa - fs, w["gate"]), ("sum", -np.log(b["c2_sum"].to_numpy(float)), w["gate"]),
                     ("live_L", -np.log(o["y24_L"].to_numpy(float)), gate), ("live_F", -np.log(o["y24_F"].to_numpy(float)), gate)):
        ok = np.isfinite(v)
        w[f"lq_{a}"] = np.where(ok, rb.group_log_softmax(np.where(ok, v, 0.0), g), np.nan)
        w[f"book_{a}"], w[f"px_{a}"] = book, px
    s = w[w[[f"lq_{a}" for a in ("L", "F", "sum", "live_F")]].notna().all(axis=1)].reset_index(drop=True)
    core.say(f"\nscored: {len(s):,} runners in {s['race'].nunique():,} races on {s['race_date'].nunique()} days, {s['race_date'].min()} to {s['race_date'].max()} "
             "(entered a tick worse than the morning average price)")
    for a in ("live_L", "live_F", "L", "sum", "F", "A"):
        core.say(f"  {a:7s} {s2.money(s, a)}")
    for a, c in (("F", "L"), ("F", "live_F"), ("F", "sum"), ("F", "live_L"), ("A", "F")):
        s2.read(s, a, c)
    s[core.KEY].assign(**{c[3:]: np.round(np.exp(-s[c]), 4) for c in s.columns if c.startswith("lq_")}).to_csv(core.out_dir() / "blend_fit.csv", index=False)
    live.TAG, live.FORM = "blend_fit", "c2"
    live.save(live.fit(w, X, params, cap, step), [*live.SHAPE, *lab.names, "price_of_2024"])


if __name__ == "__main__":
    core.main(run)

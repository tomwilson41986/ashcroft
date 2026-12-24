"""memory-layer-1224, reading 2b (the money), run again (read-only): research-query 51552774592 made every price of the
test and passed 2a, but its money half stopped on a division by zero: the closing model must see no morning volume (the
live feed gives none), and I left the volume at nothing for the betting rule too, whose GBP100-matched floor then refused
every bet. miss_memory_1224.py puts the real volume back before the bets are chosen; so does this. The prices are that
run's own files, unchanged. Nothing else in the registered reading changes.

READING 2b: beside 2024's morning price, the 3% rule's net CLV in GBP a day, the layer less no memory: the 90% day
interval above zero. The layer less the horse alone, the same at equal stakes, and the development folds are beside.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from model import race_book as rb  # noqa: E402
from research.strat100 import data_a  # noqa: E402
from scripts import clv_betfair as cb  # noqa: E402

DB, OUT, RUN = "horse_racing.db", Path("out/memory_layer_money_1224"), 51552774592
OUT.mkdir(parents=True, exist_ok=True)


def boot(x, n=4000):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(7).integers(0, len(x), (n, len(x)))].mean(1)
    return f"{x.mean():+.2f} ({np.quantile(b, .05):+.2f} to {np.quantile(b, .95):+.2f})"


def book(path, until):
    x = cb.load(str(path), DB, None, until=until)
    w = rb.whole_races(x, field=x.groupby("race")["field"].first())
    w = w.sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True)
    w = w.assign(real=w["morning_vol"], morning_vol=0.0)
    s = rb.expected_clv_walk_forward(w)
    s["morning_vol"] = s["real"]
    s["err"] = np.abs(np.log((s["ev"] + 1) / s["morningwap"] * s["bsp"]))
    return s, rb.to_win_selection(s, bar=0.03)


files = {}
for name, zf in data_a._artifact_zips(RUN, "research-query", {}):
    for n in zf.namelist():
        if n.endswith(".csv") and "memory_layer_1224/" in n:
            files[os.path.basename(n)[:-4]] = OUT / os.path.basename(n)
            files[os.path.basename(n)[:-4]].write_bytes(zf.read(n))
print("files:", sorted(files), flush=True)
for tag, names, until in (("THE TEST: the unseen year, 30 Dec 2023 to 27 Dec 2024", ("unseen_none", "unseen_horse", "unseen_layer"), "2024-12-28"),
                          ("development, 29 Mar 2025 to 27 Mar 2026", ("dev_served", "dev_horse", "dev_layer"), "2026-03-28")):
    print(f"\n== {tag}", flush=True)
    res = {}
    for n in names:
        assert pd.read_csv(files[n], usecols=["race_date"])["race_date"].max() < until
        s, b = book(files[n], until)
        lo, hi = rb.ratio_interval(b["clv"], b["staked"])
        print(f"   {n}: {s['race'].nunique():,} races scored, {s['race_date'].min()} to {s['race_date'].max()}; closing forecast error {s['err'].mean():.4f}; "
              f"{int(b['bets'].sum()):,} bets, GBP{b['staked'].sum():,.0f}, net CLV {100 * b['clv'].sum() / b['staked'].sum():+.2f}% "
              f"({100 * lo:+.2f} to {100 * hi:+.2f})", flush=True)
        res[n] = (s.set_index(["race", "horse_name"])["err"], b.groupby("race_date")[["clv", "staked"]].sum())
    for a, c in ((names[2], names[0]), (names[1], names[0]), (names[2], names[1])):
        days = sorted(set(res[a][1].index) | set(res[c][1].index))
        A, B = (res[z][1].reindex(days, fill_value=0.0) for z in (a, c))
        d = A["clv"] - B["clv"]
        eq = A["clv"] * B["staked"].sum() / A["staked"].sum() - B["clv"]
        m = d.groupby(d.index.astype(str).str[:7]).mean()
        print(f"   {a} less {c}: closing forecast error {(res[a][0] - res[c][0]).mean():+.5f}; GBP a day {boot(d)}; at equal stakes {boot(eq)}; "
              f"{len(days)} days; months above zero {int((m > 0).sum())} of {len(m)}", flush=True)
print("\ndone")

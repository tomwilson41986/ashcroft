"""stale_year: live_prices.py one year earlier, on days already studied. The same three boosters with the same settings, fitted once on 1 January 2021 to
27 March 2025 and pricing 1 October to 21 December 2025: as old on the day as the ones that priced the live days of 2026.

Why: on the live days the new boosters gained more on today's way of learning than they did on the folds, where a booster is at most three months old. If
an old booster of today's kind simply ages faster, the gain here is as large as there. If it is not, the live rows hold something they should not.
A check, not a test: nothing is chosen from it.
    m c t    as in live_prices.py
"""
# parts: m c t
import os

import numpy as np

from research.lab import build, candidate as cand, core

LONG = {"rate": 0.04, "rounds": 12000}
MEMBERS = {"m": {"name": "main", "loss": "race", "extras": ["ridge"]}, "c": {"name": "ce", "loss": "ce"}, "t": {"name": "twin", "loss": "hub", "out": sorted(build.NEWER)}}


def run(lab):
    k, d = os.environ["LAB_FOLD"], lab.meta["race_date"].to_numpy(object)
    tr = np.flatnonzero((lab.fold > -2) & (d <= "2025-03-27"))
    te = np.flatnonzero((lab.fold >= 0) & (d >= "2025-10-01") & (d <= "2025-12-21"))
    m = {**cand.EVERY, **LONG, **MEMBERS[k]}
    cand.save(lab, f"stale_year_{k}", te, {m["name"]: cand.fit_member(lab, m, tr, te, "stale", blind=True)})


core.main(run)

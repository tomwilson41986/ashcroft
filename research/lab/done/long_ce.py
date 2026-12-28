"""long_ce: the race cross-entropy member (race_ce, PASS on 24 Dec 2026) trained four times as far: 12,000 rounds at 0.04 for 3,000 at 0.06. One job a fold.

Idea: race_ce makes more money alone than the served blend of three (GBP+34.50 a day, no memory on either) at a worse error, and its error was still falling
at its last round. Everything else is race_ce's: 63 bins, 30% of the features and half the rows a tree, 127 leaves of 500 rows, extra_trees, seed 42.

PASS: less race_ce, both with the miss memory two days old and curve matched on folds 1 to 4, error or race cross-entropy below zero with its 90% race
interval and the other not resolved worse, and the pool (cx2, rx16, it) not resolved worse than with race_ce.
"""
# folds: 0 1 2 3 4
import os

from research.lab import candidate as cand, core, race_trees as rt


def run(lab):
    k = int(os.environ["LAB_FOLD"])
    (te, u), = rt.fit(lab, f"long_ce_f{k}", absolute=0.0, folds=(k,), rate=0.04, rounds=12000, minutes=300.0, report=False, stretch=False)
    cand.save(lab, f"long_ce_f{k}", te, {"predicted_bfsp": lab.race_softmax(u, te)})


core.main(run)

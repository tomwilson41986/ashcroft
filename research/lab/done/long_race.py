"""long_race: the race-loss member (tree_race, PASS on 24 Dec 2026, the best single model of the night) trained four times as far: 12,000 rounds at 0.04 for
3,000 at 0.06. One job a fold; every feature, class_move included; 63 bins, 30% of the features and half the rows a tree, 127 leaves of 500 rows,
extra_trees, seed 42.

PASS: less tree_race, both with the miss memory two days old and curve matched on folds 1 to 4, error or race cross-entropy below zero with its 90% race
interval and the other not resolved worse; kept when it gains at least 0.001 of error or 0.5 of cross-entropy.
"""
# folds: 0 1 2 3 4
import os

from research.lab import candidate as cand, core, race_trees as rt


def run(lab):
    k = int(os.environ["LAB_FOLD"])
    (te, u), = rt.fit(lab, f"long_race_f{k}", folds=(k,), rate=0.04, rounds=12000, minutes=300.0, report=False, stretch=False)
    cand.save(lab, f"long_race_f{k}", te, {"predicted_bfsp": lab.race_softmax(u, te)})


core.main(run)

"""long_race_lin: tonight's best single model (tree_race_lin: the race loss, every feature, and one cross-fitted sum of every feature as a column; PASS,
-0.0049 on the same trees without the sum) trained four times as far: 12,000 rounds at 0.04 for 3,000 at 0.06. One job a fold, nothing else changed.

PASS: less tree_race_lin, both with the miss memory two days old and curve matched on folds 1 to 4, error or race cross-entropy below zero with its 90% race
interval and the other not resolved worse; it is the candidate's main member when it gains at least 0.001 of error or 0.5 of cross-entropy on it and is not
resolved worse than long_race on either.
"""
# folds: 0 1 2 3 4
import os

from research.lab import candidate as cand, core, race_trees as rt


def run(lab):
    k = int(os.environ["LAB_FOLD"])
    (te, u), = rt.fit(lab, f"long_race_lin_f{k}", extra=rt.ridge_columns, folds=(k,), rate=0.04, rounds=12000, minutes=300.0, report=False, stretch=False)
    cand.save(lab, f"long_race_lin_f{k}", te, {"predicted_bfsp": lab.race_softmax(u, te)})


core.main(run)

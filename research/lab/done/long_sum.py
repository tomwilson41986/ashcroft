"""long_sum: the night's best single model (tree_sum: the race loss, every feature, and the sum whose weights belong to the race's code, a handicap or not, and
the runs held; PASS, -0.0016 on the pooled sum as a column) trained four times as far: 12,000 rounds at 0.04 for 3,000 at 0.06. One job a fold.

PASS: less tree_sum, both with the miss memory two days old and curve matched on folds 1 to 4, error or race cross-entropy below zero with its 90% race
interval and the other not resolved worse. It is the candidate's main member when it is at least 0.0007 below long_race_lin in error, the same test's interval
below zero and the cross-entropy not resolved worse; else long_race_lin, the simpler sum.
"""
# folds: 0 1 2 3 4
import os

from research.lab import candidate as cand, cells, core, race_trees as rt


def run(lab):
    k = int(os.environ["LAB_FOLD"])
    (te, u), = rt.fit(lab, f"long_sum_f{k}", extra=cells.sum_columns, folds=(k,), rate=0.04, rounds=12000, minutes=300.0, report=False, stretch=False)
    cand.save(lab, f"long_sum_f{k}", te, {"predicted_bfsp": lab.race_softmax(u, te)})


core.main(run)

"""long_plain: long_sum with the two settings the screen (lab-tree-tune-1225, fold 3) spoke for: ordinary split points in place of extra_trees' random ones
(-0.0021, -0.0035 to -0.0009), and trees of 63 leaves of 1,000 rows in place of 127 of 500 (level at 5,000 rounds and falling faster at the end, half the size;
255 of 250 was worse by 0.0028). The race loss, every feature, the sum by cell inside, 12,000 rounds at 0.04. One job a fold.

PASS: less long_sum, both with the miss memory two days old and curve matched on folds 1 to 4, error or race cross-entropy below zero with its 90% race
interval and the other not resolved worse. It is the candidate's main member when at least 0.0007 below long_sum in error, that interval below zero and the
cross-entropy not resolved worse. Fold 3 is read apart: the settings were chosen on it.
"""
# folds: 0 1 2 3 4
import os

from research.lab import candidate as cand, cells, core, race_trees as rt

PLAIN = {"extra_trees": False, "num_leaves": 63, "min_child_samples": 1000}


def run(lab):
    k = int(os.environ["LAB_FOLD"])
    (te, u), = rt.fit(lab, f"long_plain_f{k}", extra=cells.sum_columns, folds=(k,), params=PLAIN, rate=0.04, rounds=12000, minutes=300.0, report=False, stretch=False)
    cand.save(lab, f"long_plain_f{k}", te, {"predicted_bfsp": lab.race_softmax(u, te)})


core.main(run)

"""long_ce_plain: long_ce (the race cross-entropy alone) with long_plain's settings: ordinary split points, 63 leaves of 1,000. One job a fold.

PASS: less long_ce, both with the miss memory two days old and curve matched on folds 1 to 4, error or race cross-entropy below zero with its 90% race interval
and the other not resolved worse; it takes long_ce's place in the candidate when, joined with the main member, the pool is not resolved worse on either and
lower on one.
"""
# folds: 0 2 4
import os

from research.lab import candidate as cand, core, race_trees as rt


def run(lab):
    k = int(os.environ["LAB_FOLD"])
    (te, u), = rt.fit(lab, f"long_ce_plain_f{k}", absolute=0.0, folds=(k,), params={"extra_trees": False, "num_leaves": 63, "min_child_samples": 1000}, rate=0.04,
                      rounds=12000, minutes=300.0, report=False, stretch=False)
    cand.save(lab, f"long_ce_plain_f{k}", te, {"predicted_bfsp": lab.race_softmax(u, te)})


core.main(run)

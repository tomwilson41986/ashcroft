"""tree_tune: a screen of the race-loss member's settings, which it inherited from the runner-by-runner loss. One change a job, on one fold.

tree_race_lin's features (all, and the cross-fitted sum), 5,000 rounds at 0.06, fold 3 (27 Sep to 26 Dec 2025, 30,064 runners), seed 42:
    a   as it is: 127 leaves of 500, 30% of the features, half the rows, 63 bins, extra_trees, absolute error past 0.3 plus 10 x the race cross-entropy
    b   255 leaves of 250
    c   63 leaves of 1,000
    d   10% of the features a tree
    e   60% of the features a tree
    g   255 bins
    h   no extra_trees
    i   30 x the race cross-entropy
    j   3 x the race cross-entropy

A SCREEN, no pass: one fold tells 0.002 from nothing and not 0.001. A setting at least 0.0015 lower in error or 0.7 in cross-entropy than a with the memory on
both, the other not resolved worse, goes to the five folds.
"""
# parts: a b c d e g h i j
import os

import numpy as np

from research.lab import candidate as cand, core, race_trees as rt

WAYS = {"a": {}, "b": {"params": {"num_leaves": 255, "min_child_samples": 250}}, "c": {"params": {"num_leaves": 63, "min_child_samples": 1000}},
        "d": {"params": {"feature_fraction": 0.1}}, "e": {"params": {"feature_fraction": 0.6}}, "g": {"bins": 255}, "h": {"params": {"extra_trees": False}},
        "i": {"kl": 30.0}, "j": {"kl": 3.0}}


def run(lab):
    k = os.environ["LAB_FOLD"]
    (te, u), = rt.fit(lab, f"tree_tune_{k}", extra=rt.ridge_columns, folds=(3,), rounds=5000, minutes=300.0, report=False, stretch=False, **WAYS[k])
    u = lab.race_softmax(u, te)
    e = u - lab.y[te]
    core.say(f"{k} {WAYS[k]}: error {np.abs(e).mean():.5f}, race cross-entropy {-1000 * (np.exp(lab.y[te]) * e).sum() / len(np.unique(lab.race[te])):.2f}")
    cand.save(lab, f"tree_tune_{k}", te, {"predicted_bfsp": u})


core.main(run)

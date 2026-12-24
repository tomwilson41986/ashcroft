"""tree_linear: LightGBM with a small linear model in every leaf (linear_tree), on the race-centred features.

Idea: a leaf that holds a line fits a sum in one step where constant leaves need hundreds. The inputs are lin_ridge's
(winsorised, race-centred, over their spread, so that linear_lambda means the same for each and no leaf's line runs off
an outlier), with the features constant within a race beside them for the splits. Target: the race-centred log share.
A round is dear (the leaves' solves), so 63 bins, few leaves and two arms, which are two rules. Folds 2 and 4: the rounds
are chosen on the newest quarter of fold 2's training rows and kept for fold 4.

Pass: an arm's error is below cx2's, or its blend with cx2 beats cx2 (90% race interval below zero)."""
import gc
import os
import sys

sys.path.insert(0, os.getcwd())
from research.lab import core, linear as ln  # noqa: E402

FOLDS = (2, 4)
BASE = dict(objective="regression", metric="None", linear_tree=True, feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
            min_child_samples=500, lambda_l2=1.0, verbose=-1, seed=42, deterministic=True, force_col_wise=True)
ARMS = {"tree_linear_15": dict(BASE, num_leaves=15, linear_lambda=5.0),
        "tree_linear_31": dict(BASE, num_leaves=31, linear_lambda=50.0)}


def run():
    lab, clock = core.open_lab(), ln.Clock()
    got, left, known = {nm: [] for nm in ARMS}, len(ARMS) * (len(FOLDS) + 1), None
    for k, tr, te in lab.folds():
        if k not in FOLDS:
            continue
        ln.say(f"fold {k}")
        d = ln.frame(lab, tr, te, context=True)
        n, Xt = d.n_tr, d.Z[d.n_tr:].copy()
        fits, known = ln.staged(ARMS, lambda a, b: d.Z[a:b], d.y, n, d.block[:n] == 0, clock, left, 60.0, (0.02, 0.1),
                                dict(linear_tree=True, max_bin=63), lambda: setattr(d, "Z", None), known)
        left = len(ARMS)
        for nm, b in fits.items():
            got[nm].append((d.rows[n:], b.predict(Xt)))
            ln.say(f"  {nm}")
            ln.curve(b, Xt, 0.0, d.race[n:], d.ly[n:])
        del fits, d, Xt
        gc.collect()
    for nm, p in got.items():
        ln.report(lab, nm, p, f"(folds {FOLDS})")


if __name__ == "__main__":
    core.main(run)

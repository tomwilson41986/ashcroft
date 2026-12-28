"""tree_deep: LightGBM without extra_trees, more leaves, smaller leaves, few features a tree: are the served trees too stiff?

Idea: the served member draws one random cut a feature (extra_trees) and keeps 500 rows a leaf. With 1,300 features
that is a strong brake, and the sums it misses may simply be what a freer tree would find. Here every cut is searched,
leaves are smaller, and the brake is few features a tree (10 or 15%). Target: the race-centred log share, squared error.
63 bins a feature (served: 255), which halves the time of a 255-leaf tree. Folds 2 and 4 (tree_on_lin's): the rounds are
chosen on the newest quarter of fold 2's training rows and kept for fold 4. Two arms are two rules. The nearest thing to
a control is cx2, the served settings at 12,000 rounds, two seeds, on an earlier set of features.

Pass: an arm's error is below cx2's, or its blend with cx2 beats cx2 (90% race interval below zero)."""
import gc
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from research.lab import core, linear as ln  # noqa: E402

FOLDS = (2, 4)
BASE = dict(objective="regression", metric="None", bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=42,
            deterministic=True, force_col_wise=True)
ARMS = {"tree_deep_63": dict(BASE, num_leaves=63, min_child_samples=100, feature_fraction=0.1),
        "tree_deep_255": dict(BASE, num_leaves=255, min_child_samples=100, feature_fraction=0.15)}


def run():
    lab, clock = core.open_lab(), ln.Clock()
    meta, got, left, known = lab.meta, {nm: [] for nm in ARMS}, len(ARMS) * (len(FOLDS) + 1), None
    race, ly = meta["race"].to_numpy().astype(np.int64), np.asarray(lab.y, float)
    race = np.unique(race, return_inverse=True)[1]
    y = ln.centre(ly, race, race.max() + 1)
    day = np.asarray(meta["race_date"].to_numpy(), dtype="datetime64[D]").astype(np.int64)
    for k, tr, te in lab.folds():
        if k not in FOLDS:
            continue
        ln.say(f"fold {k}")
        tr, te = np.sort(np.asarray(tr)), np.sort(np.asarray(te))
        tr = tr[np.isfinite(ly[tr])]
        Xt = lab.X(te)
        fits, known = ln.staged(ARMS, lambda a, b: lab.X(tr[a:b]), y[tr], len(tr), day[tr].max() - day[tr] < ln.QUARTER, clock, left, 80.0,
                                (0.01, 0.08), dict(max_bin=63), known=known)
        left = len(ARMS)
        for nm, b in fits.items():
            got[nm].append((te, b.predict(Xt)))
            ln.say(f"  {nm}")
            ln.curve(b, Xt, 0.0, race[te], ly[te])
        del fits, Xt
        gc.collect()
    for nm, p in got.items():
        ln.report(lab, nm, p, f"(folds {FOLDS})")


if __name__ == "__main__":
    core.main(run)

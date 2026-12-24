"""lin_hinge: lin_ridge with the strongest 300 features also given as their rank within the race and three hinges.

Idea: a straight line in each feature is the ridge's limit; a rank within the race and hinges at the training 20, 50 and
80% points let the strongest features bend while everything is still a sum. The 300 are the heaviest of the pooled ridge
at a stiff penalty (copies share the weight), read on the fold's training rows only.

Pass: its error is below lin_ridge's on the same rows, and its blend with cx2 beats cx2 (90% race interval below zero)."""
import gc
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from research.lab import core, linear as ln  # noqa: E402

N_BENT = int(os.environ.get("LAB_BENT", "300"))


def strongest(d, g):
    A, c, n = ln._sum(g, ln._decay(g.G.shape[1], 0, None))
    b = np.abs(ln.solve(A.sum(0), c.sum(0), 0.03 * n.sum()))
    own = [i for i in np.argsort(-b) if ":" not in d.cols[i] and "=" not in d.cols[i]]
    return [d.cols[i] for i in own[:N_BENT]]


def run():
    lab = core.open_lab()
    l2, l1 = [], []
    for k, tr, te in lab.folds():
        ln.say(f"fold {k}")
        d = ln.frame(lab, tr, te)
        g = ln.gram(d)
        bent = strongest(d, g)
        ln.say("  bent:", ", ".join(bent[:30]), "...")
        del d, g
        gc.collect()
        d = ln.frame(lab, tr, te, hinge=bent)
        g = ln.gram(d)
        ch = ln.select(d, g)
        B, b0 = ln.final(d, g, ch)
        del g
        gc.collect()
        ln.heaviest(d, b0)
        l2.append((d.rows[d.n_tr:], ln.predict(d, B, d.n_tr)))
        l1.append((d.rows[d.n_tr:], ln.predict(d, ln.absolute(d, ch, B, steps=2), d.n_tr)))
        for nm, p in (("squared", l2), ("absolute", l1)):
            ln.say(f"  fold {k} {nm}: error {ln.error(p[-1][1], d.race[d.n_tr:], d.ly[d.n_tr:]).mean():.5f}")
        del d, B
        gc.collect()
    ln.report(lab, "lin_hinge", l2)
    ln.report(lab, "lin_hinge_l1", l1)


if __name__ == "__main__":
    core.main(run)

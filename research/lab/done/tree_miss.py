"""tree_miss: tree_race with twelve columns made from our own past misses (research/lab/misses.py), in place of the memory that sits on the price.

Idea: the miss memory moves the finished price by three fixed weights. Inside the trees the same misses can count for more where they mean more: by
code, by price, by how many runs we have priced, beside what the features already say. The misses are those of exp/wf_history.py's prices, one kind of
walk-forward price from July 2021, two days old as the 03:00 run holds them. All else is tree_race's.

PASS: tree_miss with NO memory on top, less tree_race WITH the served memory on it, both curve matched, folds 1 to 4: below zero by at least 0.0007 with
the 90% race interval below zero, cross-entropy, Brier skill and concordance not resolved worse. The memory on tree_race is given what the columns are
given: wf_history's misses before the first fold, and the riders. Beside it, and deciding where the misses go: tree_race with the memory's five terms
(trainer and sire too) refitted on the earlier folds; if tree_miss is not below that one too, the memory stays outside. Last, the same refit on tree_miss.

To run: when run 51674840790 (core.HISTORY_RUN) and run WAVE have ended whole, this file moved to exp/."""
# needs: db
import gc

import numpy as np

from research.lab import core, misses, race_trees as rt

WAVE = 51673096434        # the first wave: its artifact lab-tree_race holds the control's prices


def run(lab, **kw):
    hist, race, people = lab.history(), lab.earlier(WAVE, "tree_race"), lab.people()      # what is not there is said before the hours are spent
    C = misses.columns(misses.memory(lab.meta, people), hist)
    misses.describe(lab, C, hist)
    gc.collect()
    mine = np.full(lab.n, np.nan)
    for te, u in rt.fit(lab, "tree_miss", extra=lambda lab, k, rows, n: {c: x[rows] for c, x in C.items()}, **kw):      # on tree_race's clock
        mine[te] = u
    return misses.against(lab, "tree_miss", lab.race_softmax(mine), "tree_race", race, hist, people)


if __name__ == "__main__":
    core.main(run)

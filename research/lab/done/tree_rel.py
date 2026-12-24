"""tree_rel: tree_race's settings on the squared error with the race's mean taken off the residual (not off the label, as the served dml member does).

Idea: two pilots tonight each claimed 0.005 to 0.007 for a loss that leaves the race's level out, this one and tree_race's. The better goes into the long fit.

PASS: below tree_hub by at least 0.0007 with the 90% race interval below zero, nothing resolved worse; between it and tree_race the lower error after
the curve with cross-entropy not resolved worse, a tie to tree_race."""
from research.lab import core, race_trees as rt


def run(lab):
    rt.fit(lab, "tree_rel", loss=rt.RelLoss)


core.main(run)

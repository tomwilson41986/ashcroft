"""tree_race_lin: tree_race with one column more, the cross-fitted ridge of every feature (each training quarter scored by a fit without it).

Idea: the composite's lesson made general: hand the trees the whole sum as a feature, not as the start (a pilot had the column better than the start).

PASS: below tree_race by at least 0.0007 with the 90% race interval below zero, nothing resolved worse."""
from research.lab import core, race_trees as rt


def run(lab):
    rt.fit(lab, "tree_race_lin", extra=rt.ridge_columns)


core.main(run)

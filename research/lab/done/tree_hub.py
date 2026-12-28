"""tree_hub: the control of tree_race and its arms: the served loss (Huber, runner by runner) on the log share, everything else as tree_race."""
from research.lab import core, race_trees as rt


def run(lab):
    rt.fit(lab, "tree_hub", kl=None)


core.main(run)

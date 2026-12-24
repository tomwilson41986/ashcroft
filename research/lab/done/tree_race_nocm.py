"""tree_race_nocm: tree_race without the class_move block (the company a horse has kept): what the block adds beside the composite.

PASS for class_move: tree_race less this below zero by at least 0.0007 with the 90% race interval below zero, nothing resolved worse."""
from research.lab import core, race_trees as rt


def run(lab):
    rt.fit(lab, "tree_race_nocm", groups_out=("class_move",))


core.main(run)

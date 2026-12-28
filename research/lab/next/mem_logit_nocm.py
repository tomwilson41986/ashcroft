"""mem_logit_nocm: mem_logit without class_move (the company a horse has kept): what the block adds beside the composite.

PASS for class_move: mem_logit less this at least 0.0007 lower, 90% race interval below zero, nothing resolved worse."""
# folds: 0 1 2 3 4
from research.lab import core, members


def run(lab):
    members.run(lab, "mem_logit_nocm", "logit", groups_out=("class_move",))


core.main(run)

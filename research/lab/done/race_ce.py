"""race_ce: tree_race with the absolute term off: the race's cross-entropy to the BSP book alone, on every feature.

Idea: the served rx16 member (this loss, 16,000 rounds, without the composite, the seven blocks and class_move) takes weights of 0.26 to 0.52 in every pool
fitted tonight. It counts a runner for its share of the book, so it is read in the pool, not alone.

PASS: the pool (rx16, race_ce, cx2) less the pool (cx2, rx16), both with the memory and curve matched, below zero by at least 0.0007 with the 90%
race interval below zero, cross-entropy, Brier skill and concordance not resolved worse."""
from research.lab import core, race_trees as rt


def run(lab):
    rt.fit(lab, "race_ce", absolute=0.0)


core.main(run)

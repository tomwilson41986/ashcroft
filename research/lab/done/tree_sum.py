"""tree_sum: tree_race on top of a sum of every feature whose weights belong to the race's code, a handicap or not, and the runs held on the horse.

Idea: the trees under-fit sums (composite took 0.013 off them), and the right sum is not the same one for a debutant in a bumper and an old
handicapper. research/lab/cells.py: a ridge of every feature by cell (50 cells), each pulled to the pooled ridge, cross-fitted over 10 time blocks
with the neighbours left out. It is the trees' start and three columns: the sum, the log of the field times its share, the gap to the best rival.
A stand-in on 118 features read -0.0074 curve matched against the pooled sum as a column. Settings, rounds and seed are tree_race's.

PASS: below tree_race by at least 0.0007, both with the miss memory and curve matched, the 90% race interval below zero, cross-entropy, Brier skill
and concordance not resolved worse, and not above tree_race_lin (the paired control: a pooled ridge of the same features as one column). A training
error of the sum far under its scored one in the log voids the arm: a leak."""
from research.lab import cells, core, race_trees as rt


def run(lab):
    rt.fit(lab, "tree_sum", extra=cells.sum_columns)


core.main(run)

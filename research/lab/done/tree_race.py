"""tree_race: trees on the race-normalised miss (research/lab/race_trees.py: pseudo-Huber 0.3 and 10 x the race cross-entropy), every feature.

Idea: the owner's error is read after the race is normalised; the served loss is read runner by runner. 3,000 rounds at 0.06, 63 bins, 30% of the
features and half the rows a tree, five folds. Its pair is tree_hub, the same but for the loss; cx2 (12,000 rounds at 0.02, two seeds) is not.

PASS: below tree_hub by at least 0.0007 with the 90% race interval below zero, cross-entropy, Brier skill and concordance not resolved worse; and its
walk-forward blend with cx2 less cx2 the same."""
from research.lab import core, race_trees as rt


def run(lab):
    rt.fit(lab, "tree_race")


core.main(run)

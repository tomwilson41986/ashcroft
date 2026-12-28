"""mem_rel: the main member with a loss that ignores the race's level (idea race_rel).

The race's mean is taken off the residual, not off the label as the served partner does, so the trees never spend a split on how strong the field is.
On 118 features and 175,000 rows it took 0.0053 off the member (90% -0.0064 to -0.0043). One seed.

PASS: less mem_logit at least 0.0007 lower, 90% race interval below zero, cross-entropy, Brier skill and concordance not resolved worse."""
# folds: 0 1 2 3 4
from research.lab import core, members


def run(lab):
    members.run(lab, "mem_rel", "rel")


core.main(run)

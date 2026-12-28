"""mem_logit: the served main member (Huber on the logit of the share), every lab feature, at half the served length.

It is the control of mem_rel and mem_own and, less mem_logit_nocm, the reading of class_move. Beside the member of cx2 it has the seven blocks (repaired),
class_move, the repairs, one seed for two, the last 60 training days, and learning rate 0.04 with 6,000 rounds for 0.02 with 12,000.

PASS: its walk-forward blend with cx2 less cx2 at least 0.0007 lower, 90% race interval below zero, cross-entropy, Brier skill and concordance not resolved worse."""
# folds: 0 1 2 3 4
from research.lab import core, members


def run(lab):
    members.run(lab, "mem_logit", "logit")


core.main(run)

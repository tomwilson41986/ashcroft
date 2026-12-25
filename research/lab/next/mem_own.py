"""mem_own: specialists (idea own_half): mem_rel's rule, one booster fitted on handicaps and one on the rest, each pricing its own races.

Not meant to win alone. PASS: its walk-forward blend with mem_rel less mem_rel at least 0.0007 lower, 90% race interval below zero, and lower by more than a second
seed gives, which is not fitted: averaging two seeds took 0.0011 to 0.0014 off a served member, so a gain under that is no evidence for specialists."""
# folds: 0 1 2 3 4
from research.lab import core, members


def run(lab):
    members.run(lab, "mem_own", "rel", split=True)


core.main(run)

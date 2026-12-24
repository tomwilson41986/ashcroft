"""net_mlp: a residual MLP on each runner's own columns, up to five seeds averaged (as many as the clock allows). Nothing but trees has been tried on the horses' price.

Idea: the served trees draw one random cut a feature and under-fit sums; a net adds first and bends after. Inputs, loss, length and clock:
research/lab/nets.py. Width 384, two residual blocks, dropout 0.3, a tenth of the columns dropped a batch, AdamW, one cycle.
PASS: half and half or better with cx2 its blend lowers the error by at least 0.0007 with the 90% race interval below zero, Brier skill and
concordance not resolved worse. Alone it need only come near the main member (0.3692); a net that errs elsewhere is worth more than one that ties.
"""
# pip: torch==2.16.0
import os
import sys

sys.path.insert(0, os.getcwd())
from research.lab import core, nets  # noqa: E402


def run(lab=None):
    return nets.run_net(lab or core.open_lab(), "net_mlp", lambda I, pos: nets.Net(I.P))


if __name__ == "__main__":
    core.main(run)

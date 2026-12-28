"""net_set: each runner read against its actual rivals. net_mlp's first layer and one block encode a runner, then two rounds in which it sees the
mean and the maximum of what its race's runners were encoded to (DeepSets), then its score.

Idea: a price is a share of the race. The trees see the rivals only through hand-made race-relative columns; here the net learns which rivals
matter (how many can win, how good the best is, how much pace there is). Pooling, not attention: no padding, one setting less and steadier.
PASS: its blend with cx2 lowers the error by at least 0.0007 with the 90% race interval below zero, Brier skill and concordance not resolved
worse; the idea itself is shown only if it also beats net_mlp (same seeds, inputs and loss: compare the two files with scripts/compare_quick.py).
"""
# pip: torch==2.16.0
import os
import sys

sys.path.insert(0, os.getcwd())
from research.lab import core, nets  # noqa: E402


def run(lab=None):
    return nets.run_net(lab or core.open_lab(), "net_set", lambda I, pos: nets.Net(I.P, depth=1, sets=2))


if __name__ == "__main__":
    core.main(run)

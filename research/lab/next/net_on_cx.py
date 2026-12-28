"""net_on_cx: the composite's line first, then wide and deep. Score = a line on the composite block's columns, started at its least-squares fit on the
fold's own training rows, + a straight line over every column, started at zero, + net_mlp, started at zero.

Idea: the composite's fitted sums took 0.012 off the main member, so the first thing a net should hold is that sum; the wide line may add any
of the other columns, and the deep path is left what lines cannot draw. (What an out-of-sample tree price leaves cannot be fitted inside the
training folds: there is no out-of-sample price there. The composite's own weights are refitted walk-forward, so its columns are honest.)
PASS: alone below net_mlp by at least 0.0007 with the 90% race interval below zero, or its blend with cx2 lowers the error by as much, Brier
skill and concordance not resolved worse. It is void if composite-cut-1224 finds a look ahead in the block.
"""
# pip: torch==2.16.0
import os
import sys

sys.path.insert(0, os.getcwd())
from research.lab import core, nets  # noqa: E402


def run(lab=None):
    lab = lab or core.open_lab()
    cx = {c for c in lab.names if lab.group(c) == "composite" or c.startswith("cx_")}
    nets.say(f"composite columns held: {len(cx)}" + ("" if cx else "; none, so the line over every column stands alone"))
    return nets.run_net(lab, "net_on_cx", lambda I, pos: nets.Net(I.P, wide=True, first=nets.line_on(I, pos, cx)))


if __name__ == "__main__":
    core.main(run)

"""composite-cut-1224 (ledger, registered before its run; read-only): does the composite block read its own race's result or price, or a later day?

Iteration 137: model/blocks/composite.py (17 columns) takes 0.0120 off the served recipe's main member's error at both seeds, nine times what the
feature repairs took. The marks of a leak that the walk-forward files can show are absent (the shift says nothing of the winner beyond the BSP, +0.104,
se 0.068, nor of the horse's next miss, +0.035 where a leak reads near 1), but no file can show a block that reads its OWN race's BSP: that is asked here,
on the real matrix (ASHCROFT_FEATURE_FIXES=1130), by the code and the readings of rob-blocks-cut-1224 (research/queries/done/rob_blocks_cut_1224.py):

READING 1, the cut: built on the whole matrix and with every row after a day removed, at four days: not one cell up to the cut moves by more than 1e-6.
READING 2, the card: two days' results, margins, times, prices and prize-winnings blanked, built by the live path: the card's rows equal the matrix's.
The control, public_r2 looking two days ahead, must move in both. mm_ratings rides along because the days are picked off its snapshots.
Both PASS, or the composite goes into no further iteration until the column that moved is explained. Beside: time, memory, each column's correlation with
our price's own miss. The locked holdout is a later day for the full build and nothing else. out/ holds totals and one line a feature.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "research", "queries", "done"))
import rob_blocks_cut_1224 as q  # noqa: E402

q.__file__ = os.path.abspath(__file__)                      # its stages start this file again
q.SEVEN = ["composite", "mm_ratings", "public_r2"]
q.OUT, q.TMP = Path("out/composite_cut_1224"), Path("composite_cut_tmp").resolve()
q.SLIM = q.TMP / "slim.parquet"
#: what the composite reads that a card has not: the results, and the engine's columns made from the race itself
q.RESULTS = q.RESULTS + ["comment", "place", "distbt", "won", "comptime"]

if __name__ == "__main__":
    q.TMP.mkdir(parents=True, exist_ok=True)
    q.OUT.mkdir(parents=True, exist_ok=True)
    step = {"base": q.base, "build": q.build, "control": q.control, "counts": lambda: None, "miss": q.miss}
    step[sys.argv[1]](*sys.argv[2:]) if sys.argv[1:] else q.main()

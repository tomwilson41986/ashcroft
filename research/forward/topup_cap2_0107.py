"""topup-cap2-forward-1207 (ledger, registered 7 Dec 2026 before any of its days was raced): "at most 2 top-ups a
horse" against the live rule on the live trader's REAL fills, on days AFTER the registration only.

The owner, 7 Dec 2026: 'Re-test "at most 2 top-ups" on days after today only, as a fresh test.' The rule was the
nearest of ten in topup-real-fills-1207 (+GBP6.73 a day, -7.61 to +22.51, 10 Oct-6 Dec), so it is read once more on
unseen days. Window: 8 Dec 2026 to 6 Jan 2027 (the race days in it with a ledger). Read on 7 Jan 2027 by copying this
file into research/queries/ (the scheduled reading). It runs research/queries/done/topup_real_fills_1207.py
unchanged except for its days; that file's other nine rules print beside, not read.

Reading (registered): PASS if R6 ("at most 2 top-ups") against the live record in GBP a day has its 90% day-bootstrap
interval (seed 7, 10,000 draws) above zero over the window, and the deflated Sharpe of the daily difference is at
least 0.95 with every horse-racing rule in the ledger counted. Else FAIL: no change. Void if the live rule's top-up
cap, bar or staking changes inside the window (then the days after the change are dropped and the reading says so).

Amended 14 Dec 2026 (ledger topup-cap2-forward-1207-amend-1214), before the reading: the file's all-weather split (R9,
printed beside, and the 'surface' table) is read by race (research/surface.py via research/forward/topup_core.py), not
by course. R6, the read rule, does not use it and is unchanged.
"""
import os
import sys

sys.path.insert(0, os.getcwd())
from research.forward.topup_core import PATH, source  # noqa: E402

src = source("2026-12-08", "2027-01-06")
sys.argv = ["topup_real_fills_1207.py"]
exec(compile(src, PATH, "exec"), {"__name__": "__main__", "__file__": PATH})

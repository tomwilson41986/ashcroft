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
"""
import os
import sys

path = os.path.join(os.getcwd(), "research", "queries", "done", "topup_real_fills_1207.py")
src = open(path).read()
old = 'DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-10-10", "2026-12-06")]'
assert old in src
src = src.replace(old, 'DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-12-08", "2027-01-06")]')
sys.argv = ["topup_real_fills_1207.py"]
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})

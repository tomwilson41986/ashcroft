"""Plumbing check for aw-topup-guard-forward-1208 (not a reading): the two arms replayed on 8 Dec 2026, the first
day with the all-weather correction served, which is outside the test's window (9 Dec to 7 Jan). Intraday books,
counts only: the pre-correction prices found, the horses and stakes of each arm."""
import os
import sys

os.environ["SMOKE"], os.environ["DAYS"] = "1", "2026-12-08"
path = os.path.join(os.getcwd(), "research", "forward", "aw_topup_guard_0108.py")
sys.argv = [path]
exec(compile(open(path).read(), path, "exec"), {"__name__": "__main__", "__file__": path})

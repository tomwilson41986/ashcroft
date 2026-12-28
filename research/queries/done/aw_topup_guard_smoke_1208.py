"""Plumbing check for aw-topup-guard-forward-1208 (not a reading): the two arms replayed on 8 Dec 2026, the first
day with the all-weather correction served, which is outside the test's window (9 Dec to 7 Jan). Intraday books,
counts only: the pre-correction prices found, the horses and stakes of each arm."""
import os
import subprocess
import sys

path = os.path.join(os.getcwd(), "research", "forward", "aw_topup_guard_0108.py")
subprocess.run([sys.executable, path], env={**os.environ, "SMOKE": "1", "DAYS": "2026-12-08"}, check=False)

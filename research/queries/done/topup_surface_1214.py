"""topup-surface-1214 (read-only, descriptive): topup-real-fills-1207 run again on its own window (10 Oct-6 Dec 2026)
with its all-weather split read by race (research/surface.py via research/forward/topup_core.py), not by course (the
owner, 14 Dec 2026: "apply the race-based surface to the other all-weather queries"). Only R9 ("no top-ups on the
all-weather") and the 'surface' table can move; the other rules are the same arithmetic and print as a check against
the recorded run (research-query 47783700726: R9 -14.69 a day, -25.97 to -3.05; all-weather venue top-ups -0.03% since
9 Nov). No rule is tested."""
import os
import sys

sys.path.insert(0, os.getcwd())
from research.forward.topup_core import PATH, source  # noqa: E402

src = source("2026-10-10", "2026-12-06")
sys.argv = ["topup_real_fills_1207.py"]
exec(compile(src, PATH, "exec"), {"__name__": "__main__", "__file__": PATH})

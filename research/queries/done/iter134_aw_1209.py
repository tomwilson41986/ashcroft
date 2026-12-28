"""iter134-lead-chance-aw (ledger, registered before its run): the chance-of-leading block on all-weather runners only.

The owner, 9 Dec 2026: "try chance of leading in the all-weather only". Reads research-loop run 48266841993's
out-of-sample prices (oos_stn.csv, oos_stn_lc.csv, artifact research-iter134-lead-chance-*), keeps the runners with
model/race_shape.race_code 'aw' (and, as a control beside, 'flat'), and pairs stn_lc against stn with scripts/compare_oos_runs.py.
Usage: python research/queries/done/iter134_aw_1209.py <folder holding oos_stn.csv and oos_stn_lc.csv>
"""
from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from model.race_shape import race_code  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "out/i134"
out = os.path.join(src, "by_code")
os.makedirs(out, exist_ok=True)
for code in ("aw", "flat"):
    for arm in ("stn", "stn_lc"):
        d = pd.read_csv(f"{src}/oos_{arm}.csv", dtype={"race_time": str})
        assert d["race_date"].max() < "2026-04-01", arm
        d = d[race_code(d).to_numpy() == code]  # model/race_shape.race_code, the codebase's code
        d.to_csv(f"{out}/oos_{arm}_{code}.csv", index=False)
        print(f"{arm} {code}: {len(d):,} runners, {d['race_date'].min()} to {d['race_date'].max()}", flush=True)
    print(f"\n{'=' * 100}\n{'READING' if code == 'aw' else 'CONTROL'}: stn_lc against stn, race_code {code}\n{'=' * 100}")
    r = subprocess.run([sys.executable, "scripts/compare_oos_runs.py", "--base", f"{out}/oos_stn_{code}.csv",
                        "--variant", f"{out}/oos_stn_lc_{code}.csv"], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-2000:], flush=True)

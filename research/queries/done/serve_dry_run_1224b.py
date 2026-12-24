"""serve-dry-run-1224 (ledger; plumbing, not a test): the real predictions path with the miss memory in place of the price.

predict_bfsp_today.py --from-db on 21 Dec 2026's runners, with MISS_MEMORY_FILE (data/models/miss_memory.json) serving and the all-weather
correction refitted on its price (data/models/aw_member_memory/, swapped in by miss_memory.aw_for), the settings predict.yml would carry. Writes out/ only:
nothing goes to S3, nothing is served. Read: did both apply, are the prices whole, is each race's book kept, how far do prices move,
the time and the memory it took. No outcome is read.
"""
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

DAY, OUT = "2026-12-21", "out/serve_dry_run_1224b"
os.makedirs(OUT, exist_ok=True)
env = {**os.environ, "MISS_MEMORY_FILE": "data/models/miss_memory.json", "MISS_MEMORY_REPLACE": "yes",
       "AW_MEMBER_FILE": "data/models/aw_member/aw_member_meta.json", "CARD_AS_TABLE": "stall",      # miss_memory.aw_for swaps in its own
       "ULTRA_BETTING_S3_BUCKET": os.environ.get("PRED_BUCKET") or "ashcroft", "AWS_DEFAULT_REGION": os.environ.get("PRED_REGION") or "eu-west-2",
       "PYTHONPATH": "src"}
pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml"], capture_output=True, text=True)     # the package itself wants Python 3.12
print(f"pyyaml: exit {pip.returncode}")
tic = time.time()
r = subprocess.run([sys.executable, "predict_bfsp_today.py", "--from-db", "--date", DAY, "--dry-run", "--output-csv", f"{OUT}/predictions.csv"],
                   capture_output=True, text=True, env=env)
log = (r.stdout + "\n" + r.stderr).splitlines()
print(f"exit {r.returncode} in {(time.time() - tic) / 60:.1f} min; peak memory {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6:.1f} GB")
print("\n".join(x[:300] for x in log if any(k in x.lower() for k in ("miss memory", "all-weather", "aw member", "feature fixes", "not applied", "error", "traceback"))))
if r.returncode:
    print("\n".join(x[:300] for x in log[-40:]))
    raise SystemExit(0)
d = pd.read_csv(f"{OUT}/predictions.csv")
print(d.shape, list(d.columns))
key = ["track", "race_time"]
book = lambda c: (1 / d[c]).groupby([d[k] for k in key]).sum()  # noqa: E731
if "predicted_bfsp_pre_memory" in d.columns:
    p0, p1, last = d["predicted_bfsp_pre_memory"], d["predicted_bfsp_memory"], d["predicted_bfsp"]
    m = np.log(p1 / p0)
    print(f"{len(d)} runners, {d.groupby(key).ngroups} races; missing prices {int(last.isna().sum())}; memory moves |log| median {m.abs().median():.3f}, "
          f"95% {m.abs().quantile(.95):.3f}, largest {m.abs().max():.3f}; book before and after, largest gap {(book('predicted_bfsp_pre_memory') - book('predicted_bfsp_memory')).abs().max():.1e}")
    aw = d["aw_factor"].notna() if "aw_factor" in d.columns else pd.Series(False, index=d.index)
    print(f"all-weather correction on {int(aw.sum())} runners, median factor {np.exp(np.log(last / p1)[aw]).median():.3f}; elsewhere the price is the memory's: "
          f"{bool(np.allclose(last[~aw], p1[~aw]))}")
else:
    print("!! the memory did not replace the price")

"""The lay book's registered forward paper reading, run as registered, with its daily correlation to the live back book
beside it (model-review-1217, lay-book-forward-read-with-correlation; ledger lay-book-corr-1217 and the registered
trial desk-lay-book-paper-1112).

Part 1 runs research/queries/done/desk_lay_book_paper_1112.py byte for byte (its sha256 is checked against the pin in
the registration first; a mismatch stops the run before anything is read). That script is blind until its window is
complete and reads its pinned gate once.

Part 2 (descriptive, uncounted, only if part 1 read): the lay book's daily result_reduced against the live trader's
settled P&L on the same days (s3 trading/live/<day>/summary.json settled_pnl): correlation, and the sd of the sum
against the sd of the backs alone. The lay book is a paper replay; the back book is real.
"""
import hashlib
import json
import os
import runpy
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
PATH = os.path.join(os.getcwd(), "research", "queries", "done", "desk_lay_book_paper_1112.py")
PIN = "93195d68bfc87dffef7a6f8b41e253df94ac4ef9896cfde5b480d5ec86db8e9d"
got = hashlib.sha256(open(PATH, "rb").read()).hexdigest()
if got != PIN:
    print(f"NOT RUN: {PATH} sha256 {got} is not the registered {PIN}")
    sys.exit(0)
reg = next(json.loads(x) for x in open("reports/research_ledger.jsonl")
           if x.strip() and json.loads(x).get("tag") == "desk-lay-book-paper-1112")
for path, pin in json.loads(reg["design"].split("Code pinned by sha256: ")[1].split("}.")[0] + "}").items():
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"pin {path}: {'ok' if h == pin else 'CHANGED ' + h}")
    if h != pin:
        print("NOT RUN: the registered code has changed")
        sys.exit(0)

# 25 Dec 2026: the 17 December run lost its machine 60 minutes in. The replays' plan cache is only a speed-up and was
# never emptied while a day was being read; it is emptied at each day here, which moves no figure, and the memory is
# printed so that a second loss can be explained.
import gc  # noqa: E402
import resource  # noqa: E402

from research.arms import core as _core  # noqa: E402

_load = _core.load_day


def _load_day(day, *a, **k):
    _core._plan_cache.clear()
    gc.collect()
    print(f"[{day}: at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.1f} GB held so far]", flush=True)
    return _load(day, *a, **k)


_core.load_day = _load_day
try:
    G = runpy.run_path(PATH, run_name="__main__")
except SystemExit:
    print("\npart 2 not run: the registered script stopped before its reading (see above)")
    sys.exit(0)
res = G.get("res")
if res is None or "result_reduced" not in res or G.get("n_fills", 0) < G.get("MIN_BETS", 0):
    print("\npart 2 not run: no reading")
    sys.exit(0)

print("\n== part 2 (descriptive, uncounted): the lay book's day against the live back book's")
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
back = {}
for day in res.day.astype(str):
    try:
        j = json.loads(s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/summary.json")["Body"].read())
        if j.get("mode") == "live" and j.get("settled_pnl") is not None:
            back[day] = float(j["settled_pnl"])
    except Exception:  # noqa: BLE001
        pass
d = pd.DataFrame({"day": res.day.astype(str), "lay": res.result_reduced.astype(float)})
d["back"] = d.day.map(back)
print(d.round(2).to_string(index=False))
d = d.dropna()
if len(d) < 10:
    print(f"no data found: only {len(d)} days carry both")
    sys.exit(0)
x, y = d.back.to_numpy(), d.lay.to_numpy()
rng = np.random.default_rng(7)
idx = rng.integers(0, len(d), (10000, len(d)))
cors = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
ratio = (x + y)[idx].std(axis=1, ddof=1) / x[idx].std(axis=1, ddof=1)
print(f"{len(d)} days with both: backs mean GBP{x.mean():+.2f} a day, sd GBP{x.std(ddof=1):.2f}; lay book mean "
      f"GBP{y.mean():+.2f}, sd GBP{y.std(ddof=1):.2f}; correlation {np.corrcoef(x, y)[0, 1]:+.3f} "
      f"(90% {np.nanpercentile(cors, 5):+.3f} to {np.nanpercentile(cors, 95):+.3f})")
print(f"the sum: mean GBP{(x + y).mean():+.2f}, sd GBP{(x + y).std(ddof=1):.2f}; sd of the sum over the backs alone "
      f"{(x + y).std(ddof=1) / x.std(ddof=1):.3f} (90% {np.percentile(ratio, 5):.3f} to {np.percentile(ratio, 95):.3f}); "
      f"daily Sharpe backs {x.mean() / x.std(ddof=1):.3f}, sum {(x + y).mean() / (x + y).std(ddof=1):.3f}")
print("done")

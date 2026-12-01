"""Join one arm's per-fold prediction files (juvenile-served.yml runs each (arm, fold) as its own job) into the arm's
file, refusing an incomplete or doubled set: every fold of the plan must be present (a winter fold may hold no
two-year-old race and so no rows), and no runner may appear twice.

    python -m juvenile.merge_folds --plan out/folds.json --arm A3 --dir out --out out/juv_A3.csv
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

KEY = ["race_date", "race_time", "track", "horse_name"]


def merge(plan: list[dict], arm: str, folder: str) -> tuple[pd.DataFrame, dict]:
    want = [int(p["fold"]) for p in plan]
    missing = [k for k in want if not os.path.exists(os.path.join(folder, f"juv_{arm}_f{k}.csv"))]
    if missing:
        raise SystemExit(f"{arm}: fold files missing for folds {missing}")
    parts, rows = [], {}
    for k in want:
        f = pd.read_csv(os.path.join(folder, f"juv_{arm}_f{k}.csv"),
                        dtype={"race_date": str, "race_time": str, "track": str, "horse_name": str})
        rows[k] = int(len(f))
        parts.append(f)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEY)
    dup = int(out.duplicated(KEY).sum()) if len(out) else 0
    if dup:
        raise SystemExit(f"{arm}: {dup} runners appear in more than one fold")
    return out, {"arm": arm, "folds": len(want), "rows": int(len(out)), "rows_by_fold": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.plan) as f:
        plan = json.load(f)
    out, rep = merge(plan, a.arm, a.dir)
    out.to_csv(a.out, index=False)
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

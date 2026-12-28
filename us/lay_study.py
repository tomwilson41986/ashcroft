"""Laying US runners at the Betfair SP, on Betfair's own US history (the owner, 4 Dec 2026: "is there a potential lay
strategy"; ledger us-lay-bsp-1204).

From sources/us/bsp_targets.parquet (us/data.py: Betfair's US win price files, one row a runner, the BSP and the
result), thoroughbreds only (harness left out), runners with a BSP. A lay at the SP is executable as it stands (a lay
order at SP with a liability limit), so the only price is the BSP itself. Per runner, two stakings:

    backer's stake GBP1   +1 x (1 - c) when it loses, -(BSP - 1) when it wins
    liability GBP1        +1 / (BSP - 1) x (1 - c) when it loses, -1 when it wins

with commission c on the winnings of each bet (us.config.COMMISSIONS_SHOWN: the working 2%, confirmed 10 Dec 2026, and
the earlier unconfirmed 5%, which is the rate the registered read us-lay-bsp-1204 judged a cell at and still does; Betfair charges on a market's net, us/settle.py, so this is a slight overstatement
where bets net off). Cut by BSP band, by the runner's rank on the BSP within its race, by field size and
by track. The cells are chosen on 2018-2024 (the design years) and read once on 2025-2026 (the hold-out): a cell is a
candidate only if its liability ROI at 5% is above zero in the design years with the 90% race-bootstrap interval
above zero, and it is reported on the hold-out beside the same interval. Nothing is traded.

    python -m us.lay_study                         # S3 in, JSON on stdout and to sources/us/lay_study.json
    python -m us.lay_study --thoroughbred-only     # the same on us/breed.py's rows, to sources/us/lay_study_tb.json

The targets hold harness and quarter-horse racing under Betfair's track-name marks (reports/us_scorecard_1204.md),
so the read of us-lay-bsp-1204 was not thoroughbreds only. --thoroughbred-only (off by default: the registered read
is as it was) drops those rows and gives each track one name before the cells are cut. It is a new read of years
already seen, to be registered before it is run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from us import config

log = logging.getLogger(__name__)

BANDS = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 1001.0]
DESIGN = (2018, 2024)
HOLDOUT = (2025, 2026)
COMMISSIONS = config.COMMISSIONS_SHOWN
#: the rate a candidate cell is chosen and read at: the 5% us-lay-bsp-1204 registered and read ("a cell is a candidate
#: if its 5%-commission ..."). Frozen there, not moved to the confirmed 2%: a registered read is not rewritten
JUDGED_AT = config.COMMISSION_US_UNCONFIRMED
OUT_KEY = "us/lay_study.json"                   # the registered read (us-lay-bsp-1204)
OUT_KEY_TB = "us/lay_study_tb.json"             # --thoroughbred-only: never the registered read's file


def prepare(t: pd.DataFrame) -> pd.DataFrame:
    d = t[(t["bsp"] > 1) & t["won"].isin([0, 1])].copy()
    if "harness" in d:
        d = d[~d["harness"].fillna(False).astype(bool)]
    d["year"] = d["meeting_date"].astype(str).str[:4].astype(int)
    d["band"] = pd.cut(d["bsp"], BANDS, right=False).astype(str)
    d["bsp_rank"] = d.groupby("market_id")["bsp"].rank(method="first").astype(int)
    d["rank_cell"] = d["bsp_rank"].clip(upper=6).map(lambda r: f"{r}" if r < 6 else "6+")
    d["field"] = d.groupby("market_id")["bsp"].transform("size")
    d["field_cell"] = pd.cut(d["field"], [0, 6, 8, 10, 99], labels=["<=6", "7-8", "9-10", "11+"]).astype(str)
    return d


def returns(d: pd.DataFrame, c: float) -> pd.DataFrame:
    w = d["won"] == 1
    b = d["bsp"]
    return d.assign(stake=np.where(w, -(b - 1), 1 - c), liab=np.where(w, -1.0, (1 - c) / (b - 1)))


def boot(df: pd.DataFrame, col: str, n: int = 1000, seed: int = 7) -> tuple[float, float]:
    from au.model import _race_boot
    return _race_boot(df, col, n, seed)


def cell(g: pd.DataFrame) -> dict:
    if len(g) < 200:
        return {"runners": int(len(g))}
    lo, hi = boot(g, "liab")
    return {"runners": int(len(g)), "races": int(g["market_id"].nunique()), "win_rate": round(float(g["won"].mean()), 4),
            "median_bsp": round(float(g["bsp"].median()), 2),
            "roi_backers_stake": round(float(g["stake"].mean()), 4),
            "roi_liability": round(float(g["liab"].mean()), 4), "ci90_liability": [round(lo, 4), round(hi, 4)],
            "pl_liability_gbp1": round(float(g["liab"].sum()), 2)}


def study(d: pd.DataFrame) -> dict:
    out: dict = {}
    yrs = lambda a, b: d[(d["year"] >= a) & (d["year"] <= b)]
    des, hol = yrs(*DESIGN), yrs(*HOLDOUT)
    out["rows"] = {"all": int(len(d)), "design": int(len(des)), "holdout": int(len(hol)),
                   "dates": [str(d["meeting_date"].min()), str(d["meeting_date"].max())]}
    for c in COMMISSIONS:
        k = f"c{int(round(c * 100))}"
        rd, rh, ra = returns(des, c), returns(hol, c), returns(d, c)
        out[k] = {"every_runner": {"design": cell(rd), "holdout": cell(rh)},
                  "by_year_roi_liability": {int(y): round(float(g["liab"].mean()), 4) for y, g in ra.groupby("year")}}
        for dim in ("band", "rank_cell", "field_cell"):
            out[k][dim] = {str(v): {"design": cell(g), "holdout": cell(rh[rh[dim] == v])}
                           for v, g in rd.groupby(dim)}
        tr = {str(v): {"design": cell(g), "holdout": cell(rh[rh["track"] == v])}
              for v, g in rd.groupby("track") if len(g) >= 2000}
        out[k]["track_with_2000_design_runners"] = tr
        if c == JUDGED_AT:
            cand = []
            for dim in ("band", "rank_cell", "field_cell"):
                for v, r in out[k][dim].items():
                    dd = r["design"]
                    if dd.get("roi_liability", -1) > 0 and dd.get("ci90_liability", [-1])[0] > 0:
                        cand.append({"cut": dim, "cell": v, "design": dd, "holdout": r["holdout"]})
            for v, r in tr.items():
                dd = r["design"]
                if dd.get("roi_liability", -1) > 0 and dd.get("ci90_liability", [-1])[0] > 0:
                    cand.append({"cut": "track", "cell": v, "design": dd, "holdout": r["holdout"]})
            out[f"candidates_{k}"] = cand
            out["cells_tried"] = sum(len(out[k][x]) for x in ("band", "rank_cell", "field_cell")) + len(tr)
    return out


def main(argv=None) -> int:
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", default="s3")
    ap.add_argument("--thoroughbred-only", action="store_true",
                    help="drop the harness and quarter-horse rows and give each track one name (us/breed.py) first")
    a = ap.parse_args(argv)
    store = Store()
    t = store.get_parquet(config.TARGETS_KEY) if a.targets == "s3" else pd.read_parquet(a.targets)
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "source": store.where(config.TARGETS_KEY)}
    if a.thoroughbred_only:
        from us import breed
        t, rep["thoroughbred_only"] = breed.apply(t)
    rep.update(study(prepare(t)))
    if a.targets == "s3":
        store.put(OUT_KEY_TB if a.thoroughbred_only else OUT_KEY, json.dumps(rep, indent=1, default=str).encode())
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

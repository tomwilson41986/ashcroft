"""What US MORNINGWAP holds, by the race's UK off time (read-only diagnostic, ledger us-morningwap-check-1202).

us-bsp-model-1202 (run 46848320847) found backing every US runner at its MORNINGWAP lost 53% with a CLV of -28%, and
laying them all won: not a tradable price. If a race off after midnight UK sits in the next day's file, its "morning"
window could hold the race's own in-running trades. Here, by UK off hour: how many runners have a MORNINGWAP, the
mean log(MORNINGWAP / BSP) for winners and losers, how often MORNINGWAP lies outside the pre-play range (PPMIN-PPMAX),
and the level back at MORNINGWAP; and the source file's day against the race's UK day.

    python -m us.morning_check
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from us import config


def main() -> int:
    from sources.common import Store
    t = Store().get_parquet(config.TARGETS_KEY)
    t = t[(t["bsp"] > 1) & (t["morningwap"] > 1)].copy()
    off = pd.to_datetime(t["off_uk"], errors="coerce")
    t["off_hour"] = off.dt.hour
    fday = pd.to_datetime(t["source_file"].str.extract(r"(\d{8})\.csv$")[0], format="%d%m%Y", errors="coerce")
    t["file_vs_off_days"] = (fday - off.dt.normalize()).dt.days
    t["lr"] = np.log(t["morningwap"] / t["bsp"])
    t["outside_pp"] = (t["morningwap"] < t["ppmin"] - 1e-9) | (t["morningwap"] > t["ppmax"] + 1e-9)
    t["back"] = np.where(t["won"] == 1, (t["morningwap"] - 1) * (1 - config.COMMISSION_US), -1.0)
    out = {"runners_with_morningwap": int(len(t)), "file_vs_off_days": t["file_vs_off_days"].value_counts().head(5).to_dict()}

    def summ(g: pd.DataFrame) -> dict:
        w, l = g[g["won"] == 1], g[g["won"] == 0]
        return {"runners": int(len(g)), "winners": int(len(w)),
                "mean_log_mwap_over_bsp_winners": round(float(w["lr"].mean()), 3) if len(w) else None,
                "mean_log_mwap_over_bsp_losers": round(float(l["lr"].mean()), 3) if len(l) else None,
                "share_outside_preplay_range": round(float(g["outside_pp"].mean()), 3),
                "winners_mwap_le_1_1": round(float((w["morningwap"] <= 1.1).mean()), 3) if len(w) else None,
                "back_every_runner_roi_pct": round(100 * float(g["back"].mean()), 1)}

    out["by_off_hour_uk"] = {int(h): summ(g) for h, g in t.groupby("off_hour")}
    out["by_file_vs_off_days"] = {int(k): summ(g) for k, g in t.groupby("file_vs_off_days") if len(g) > 100}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

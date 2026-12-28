"""Is Betfair's football close less accurate in thin markets? Calibration of the close by liquidity tier.

racing² football research, 4 Dec 2026 (the owner: "run tests 2, 3 and 7"; reports/football_ideation_1202.md idea 7).
Registered as ``football-close-tier-1204`` in reports/research_ledger.jsonl before its run. Descriptive (0 trials): a
cell found here is a hypothesis for a lay or back at the close, registered on its own before any test.

The closing selections of ``football_bf_efficiency.selections`` (fresh closes, normalised to the book), by the match's
liquidity tier (``TIER_CUTS``: A busiest to D thinnest, from its pre-off match-odds price updates) and, within each
tier, by selection (home, draw, away, over, under) and by chance band. Per cell: selections, mean chance, realised
rate, the gap with a standard error from resampled days, the return to backing every selection at its closing price
before commission, and the logistic slope of the result on the closing log odds (above one: favourites win more often
than priced) with match-clustered errors.

    python -m research.open_close.football_close_by_tier --out-json out/close_by_tier.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

TAG = "football-close-tier-1204"
BANDS = [0.0, 0.10, 0.25, 0.40, 0.60, 1.0]


def run(store) -> dict:
    from research.open_close import football_bf_efficiency as eff
    d = eff.selections(store)
    if d.empty:
        return {"tag": TAG, "status": "no data found: gold/event is not built"}
    out = {"tag": TAG, "selections": int(len(d)), "matches": int(d["event_id"].nunique()),
           "days": int(d["day"].nunique()), "first_day": str(d["day"].min()), "last_day": str(d["day"].max()),
           "tier_cuts_mo_updates": list(eff.TIER_CUTS),
           "note": "descriptive, 0 trials; closing last traded prices normalised to the book; back returns before "
                   "commission", "tiers": {}}
    for tier, g in d.groupby("tier"):
        mo = g[g["selection"].isin(["home", "draw", "away"])]
        t = {"matches": int(g["event_id"].nunique()),
             "slope_match_odds": eff.logistic_slope(mo["p"].to_numpy(float), mo["won"].to_numpy(float),
                                                    mo["event_id"].to_numpy()) if len(mo) >= 300 else None,
             "by_selection": {k: eff.cell(s) for k, s in g.groupby("selection")},
             "by_chance_band_match_odds": {k: eff.cell(s) for k, s in mo.groupby(
                 pd.cut(mo["p"], BANDS, include_lowest=True).astype(str))},
             "draw_by_chance_band": {k: eff.cell(s) for k, s in mo[mo["selection"] == "draw"].groupby(
                 pd.cut(mo[mo["selection"] == "draw"]["p"], [0.0, 0.22, 0.27, 0.32, 1.0], include_lowest=True)
                 .astype(str))}}
        out["tiers"][str(tier)] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    from sources.common import Store
    res = run(Store(root=a.root) if a.root else Store())
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())

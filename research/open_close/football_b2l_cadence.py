"""Would finer polling before six hours out sharpen the live back-to-lay model?

racing² football research, 30 Nov 2026 (the owner: "work on all items"; item: sharper recent-path data). Registered as
``football-b2l-cadence-1130`` in reports/research_ledger.jsonl before its run. The live feed reads a market every 30
minutes until six hours before the off (``football.exchange_feed.CADENCE``), so the 360-minute checkpoint's price-path
features are coarse: the live-feed model's move skill was 3.5% against the full tick history's 4.7%
(``football-b2l-live-model-1125``). The history is thinned to each candidate cadence (``football.live_features``),
the live-feed model refitted walk-forward by month on it, and scored as ``football_b2l_live_model`` scores the cells:

- ``current``: 30 minutes from 24 h, 10 from 6 h, 5 from 2 h, 2 from 1 h, 1 from 15 minutes;
- ``ten_from_24h``: 10 minutes from 24 h (then as now);
- ``five_from_12h``: 10 minutes from 24 h, 5 from 12 h to 2 h (then as now).

Reported: the move skill (paired by day against ``current``), the four cells' returns, and the polls a market takes in
its last 24 hours (the cost against Betfair's 12,000 calls an hour, which the feed's throttle keeps).

    python -m research.open_close.football_b2l_cadence --out-json out/b2l_cadence.json [--only current,ten_from_24h]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

TAG = "football-b2l-cadence-1130"
CADENCES = {
    "current": None,
    "ten_from_24h": ((360.0, 600.0), (120.0, 600.0), (60.0, 300.0), (15.0, 120.0), (0.0, 60.0)),
    "five_from_12h": ((720.0, 600.0), (120.0, 300.0), (60.0, 300.0), (15.0, 120.0), (0.0, 60.0)),
}


def polls_a_market(cadence) -> int:
    from football.live_features import poll_times
    return int(len(poll_times(1440 * 60_000, 0, cadence=cadence)))


def run(store, only: list[str] | None = None) -> dict:
    from research.open_close import football_b2l_live_model as lm
    from research.open_close import football_bf_close_model as bf
    from research.open_close.football_strategy_100 import rules_counted
    n_rules = rules_counted()
    res = {"tag": TAG, "n_rules": n_rules, "arms": {}, "note": "development evidence; nothing is traded"}
    preds, base = {}, None
    for name, cad in CADENCES.items():
        if only and name not in only and name != "current":
            continue
        d, _full, live = lm.frame(store, cadence=cad)
        p, _ = bf.walk_forward(d, live)
        preds[name] = (d, p)
        res["arms"][name] = {"polls_a_market_24h": polls_a_market(cad), "rows": int(len(d)),
                             "cells": lm.score_cells(d, p, n_rules)}
        log.info("cadence %s done", name)
    d0, p0 = preds["current"]
    key = bf.KEY
    for name, (d, p) in preds.items():
        m = d[key + ["y_logit", "usable", "day"]].assign(p=p).merge(
            d0[key].assign(p0=p0), on=key, how="inner")
        m = m[m["usable"] & np.isfinite(m["p"]) & np.isfinite(m["p0"])]
        y, day = m["y_logit"].to_numpy(float), m["day"].to_numpy()
        res["arms"][name]["skill"] = bf.skill_ci(day, y, m["p"].to_numpy(float),
                                                 base=None if name == "current" else m["p0"].to_numpy(float))
    res["passes"] = sorted(f"{a} / {c}" for a, v in res["arms"].items() for c, x in v["cells"].items() if x["pass"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    res = run(Store(root=a.root) if a.root else Store(), [x for x in a.only.split(",") if x])
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("tag", "passes")} | {a: {"polls": v["polls_a_market_24h"],
                                                                   "skill": v.get("skill")}
                                                               for a, v in res["arms"].items()}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

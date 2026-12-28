"""The live back-to-lay cells refined on history: a cap on the back price, the market's activity, stakes by forecast.

racing² football research, 30 Nov 2026 (the owner: "run the price cap test", "work on all items"). Registered as
``football-b2l-refine-1130`` in reports/research_ledger.jsonl before its run. The first live days (26-30 Nov) lost
GBP 3.88 on four backs priced over 20 and made GBP 0.24 on nine under 6: too few to change a rule, so the question
goes to the history the cells were found on.

The same rows, model and costs as ``football_b2l_live_model`` (the live-feed model, walk-forward by month; back at the
last traded price a tick worse, lay at the close a tick longer, 2% commission; odd months find, even months confirm;
the deflated Sharpe with every football rule counted). For each of the four live cells:

- **caps** (rules): only backs at a last traded price at or under 3, 5, 10 or 20 at the checkpoint;
- **stakes by forecast** (rules): a stake proportional to how far the forecast clears the cell's threshold (mean
  stake 1), against the flat stake;
- **descriptive** (not rules): the cell by back-price band, and by the runner's activity at the checkpoint (price
  updates so far, terciles: the history's stand-in for matched money, which BASIC files do not carry).

    python -m research.open_close.football_b2l_refine --out-json out/b2l_refine.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "football-b2l-refine-1130"
CAPS = (3.0, 5.0, 10.0, 20.0)
BANDS = ([1.0, 3.0, 10.0, 20.0, 1001.0], ["under 3", "3-10", "10-20", "20 and over"])


def cell_rows(d: pd.DataFrame, pred: np.ndarray, cp: int, t: float) -> pd.DataFrame:
    from research.open_close.football_strategy_100 import back_to_lay, tick_longer
    from research.open_close.football_strategy_scan import tick_worse
    m = (d["cp_min"] == cp).to_numpy() & np.isfinite(pred) & (pred > t) & d["usable"].to_numpy(bool)
    s = d[m].copy()
    s["forecast"] = pred[m]
    p1, p2 = s["ltp_cp"].to_numpy(float), s["ltp_close"].to_numpy(float)
    s["ret"] = back_to_lay(p1, p2)
    s["ret_worse"] = back_to_lay(tick_worse(p1), tick_longer(p2))
    return s[np.isfinite(s["ret"]) & np.isfinite(s["ret_worse"])]


def weighted(s: pd.DataFrame, t: float) -> pd.DataFrame:
    w = (s["forecast"] - t).clip(lower=0)
    w = w / w.mean() if w.mean() > 0 else w * 0 + 1
    return s.assign(ret=s["ret"] * w, ret_worse=s["ret_worse"] * w)


def run(store) -> dict:
    from research.open_close import football_b2l_live_model as lm
    from research.open_close import football_bf_close_model as bf
    from research.open_close.football_strategy_100 import rules_counted, score
    d, _full, live_cols = lm.frame(store)
    pred, _ = bf.walk_forward(d, live_cols)
    n_rules = rules_counted()
    res = {"tag": TAG, "rows": int(len(d)), "n_rules": n_rules, "cells": {},
           "note": "development evidence: last traded prices a tick worse; nothing is traded"}
    terc = d["n_ticks_before"].rank(pct=True) if "n_ticks_before" in d else None
    for name, (cp, t) in lm.CELLS.items():
        s = cell_rows(d, pred, cp, t)
        out = {"base": score(name, s["day"].to_numpy(), s["ret"].to_numpy(), s["ret_worse"].to_numpy(), n_rules)}
        for cap in CAPS:
            c = s[s["ltp_cp"] <= cap]
            out[f"cap {cap:g}"] = score(f"{name} cap {cap:g}", c["day"].to_numpy(), c["ret"].to_numpy(),
                                        c["ret_worse"].to_numpy(), n_rules)
        w = weighted(s, t)
        out["stakes by forecast"] = score(f"{name} by forecast", w["day"].to_numpy(), w["ret"].to_numpy(),
                                          w["ret_worse"].to_numpy(), n_rules)
        band = pd.cut(s["ltp_cp"], BANDS[0], labels=BANDS[1], right=False)
        out["by_price_band"] = {str(b): {"bets": int(len(g)), "mean_tick_worse": round(float(g["ret_worse"].mean()), 4),
                                         "mean_at_price": round(float(g["ret"].mean()), 4)}
                                for b, g in s.groupby(band, observed=True)}
        if terc is not None:
            tier = pd.cut(terc.loc[s.index], [0, 1 / 3, 2 / 3, 1.0001], labels=["quiet", "middle", "busy"])
            out["by_activity"] = {str(b): {"bets": int(len(g)), "mean_tick_worse": round(float(g["ret_worse"].mean()), 4)}
                                  for b, g in s.groupby(tier, observed=True)}
        res["cells"][name] = out
    res["passes"] = sorted(f"{c} / {k}" for c, v in res["cells"].items() for k, x in v.items()
                           if isinstance(x, dict) and x.get("pass"))
    res["leads"] = sorted(f"{c} / {k}" for c, v in res["cells"].items() for k, x in v.items()
                          if isinstance(x, dict) and x.get("lead"))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    res = run(Store(root=a.root) if a.root else Store())
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("tag", "rows", "n_rules", "passes", "leads")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

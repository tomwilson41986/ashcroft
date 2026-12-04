"""Back-to-lay on busy markets only: is there an edge where the live trader can actually trade?

racing² football research, 2 Dec 2026 (the owner: "Yes register and run"). Registered as ``football-b2l-busy-1202``
in reports/research_ledger.jsonl before its run. Live, 122 of the 147 cells cleared from 26 Nov to 2 Dec were skipped
for a thin book (under GBP 5,000 matched), and the 17 trades taken locked -GBP 6.41. On history, the cells' returns
come from the longest prices and the quietest runners (``football-b2l-refine-1130``), where a last traded price is a
stale print. This asks whether the cells make money on the rows the trader can trade.

Betfair's BASIC files carry no matched money, so a market's activity stands in for it: the price updates on all its
runners up to the checkpoint (``n_ticks_before``, summed over the market). A market is **busy** at or above the
two-thirds quantile of that number among the rows at the same checkpoint in the first three months (the walk-forward's
burn-in, never scored), **busy half** at or above the median. A runner is **runner busy** with 60 or more updates of
its own (``football_bf_close_model.LIQUID_TICKS``). Every row also has the live cap: a back at 10 or under.

Arms, each scored as ``football_b2l_live_model`` scores the cells (back at the last traded price a tick worse, lay at
the close a tick longer, 2% commission; odd months find, even months confirm; deflated Sharpe with every football rule
counted):

- ``pooled``: the live-feed model as traded (fitted walk-forward on every row), scored on busy rows;
- ``busy_trained``: the same model fitted walk-forward on busy rows only, scored on busy rows;
- ``pooled`` on busy half and on runner busy (robustness);
- descriptive: each cell by market-activity quintile (pooled model, cap 10).

    python -m research.open_close.football_b2l_busy --out-json out/b2l_busy.json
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

TAG = "football-b2l-busy-1202"
CAP = 10.0
BURN_IN_MONTHS = 3


def market_activity(d: pd.DataFrame) -> pd.Series:
    """The market's price updates up to the checkpoint: ``n_ticks_before`` summed over its runners."""
    return d.groupby(["market_id", "cp_min"])["n_ticks_before"].transform("sum").astype(float)


def thresholds(d: pd.DataFrame, act: pd.Series, q: float) -> dict:
    """Per checkpoint, the ``q`` quantile of market activity in the burn-in months (the first three, never scored)."""
    months = sorted(d["month"].unique())[:BURN_IN_MONTHS]
    burn = d["month"].isin(months)
    return {cp: float(act[burn & (d["cp_min"] == cp)].quantile(q)) for cp in sorted(d["cp_min"].unique())}


def busy_mask(d: pd.DataFrame, act: pd.Series, th: dict) -> np.ndarray:
    return (act >= d["cp_min"].map(th)).to_numpy(bool)


def score_on(d: pd.DataFrame, pred: np.ndarray, mask: np.ndarray, n_rules: int) -> dict:
    """The live cells on the rows in ``mask`` with the back capped at ``CAP``."""
    from research.open_close import football_b2l_live_model as lm
    p = np.where(mask & (d["ltp_cp"].to_numpy(float) <= CAP), pred, np.nan)
    return lm.score_cells(d, p, n_rules)


def by_quintile(d: pd.DataFrame, pred: np.ndarray, act: pd.Series) -> dict:
    from research.open_close import football_b2l_live_model as lm
    from research.open_close.football_strategy_100 import back_to_lay, tick_longer
    from research.open_close.football_strategy_scan import tick_worse
    out = {}
    for name, (cp, t) in lm.CELLS.items():
        at = (d["cp_min"] == cp).to_numpy()
        q = pd.Series(np.nan, index=d.index)
        q[at] = pd.qcut(act[at].rank(method="first"), 5, labels=False) + 1
        m = at & np.isfinite(pred) & (pred > t) & d["usable"].to_numpy(bool) & (d["ltp_cp"].to_numpy(float) <= CAP)
        s = d[m]
        r = back_to_lay(tick_worse(s["ltp_cp"].to_numpy(float)), tick_longer(s["ltp_close"].to_numpy(float)))
        ok = np.isfinite(r)
        g = pd.DataFrame({"q": q[m].to_numpy()[ok], "r": r[ok], "act": act[m].to_numpy()[ok]})
        out[name] = {f"q{int(k)}": {"bets": int(len(v)), "mean_tick_worse": round(float(v["r"].mean()), 4),
                                    "activity_min": int(v["act"].min()), "activity_max": int(v["act"].max())}
                     for k, v in g.groupby("q")}
    return out


def run(store) -> dict:
    from research.open_close import football_b2l_live_model as lm
    from research.open_close import football_bf_close_model as bf
    from research.open_close.football_strategy_100 import rules_counted
    d, _full, live = lm.frame(store)
    n_rules = rules_counted()
    act = market_activity(d)
    th = {"busy": thresholds(d, act, 2 / 3), "busy_half": thresholds(d, act, 0.5)}
    busy = busy_mask(d, act, th["busy"])
    half = busy_mask(d, act, th["busy_half"])
    runner = (d["n_ticks_before"] >= bf.LIQUID_TICKS).to_numpy(bool)
    pooled, _ = bf.walk_forward(d, live)
    db = d[busy].reset_index(drop=True)
    own_b, _ = bf.walk_forward(db, live)
    own = np.full(len(d), np.nan)
    own[np.flatnonzero(busy)] = own_b
    ok = d["usable"].to_numpy(bool)
    res = {"tag": TAG, "rows": int(len(d)), "n_rules": n_rules, "cap": CAP,
           "thresholds_market_updates": {k: {str(int(c)): v for c, v in t.items()} for k, t in th.items()},
           "share_of_usable_rows": {"busy": round(float(busy[ok].mean()), 4), "busy_half": round(float(half[ok].mean()), 4),
                                    "runner_busy": round(float(runner[ok].mean()), 4)},
           "note": "development evidence: last traded prices a tick worse; activity stands in for matched money",
           "arms": {
               "all_rows_cap10": score_on(d, pooled, np.ones(len(d), bool), n_rules),
               "pooled_busy": score_on(d, pooled, busy, n_rules),
               "busy_trained_busy": score_on(d, own, busy, n_rules),
               "pooled_busy_half": score_on(d, pooled, half, n_rules),
               "pooled_runner_busy": score_on(d, pooled, runner, n_rules),
           },
           "by_activity_quintile": by_quintile(d, pooled, act)}
    sc = ok & busy & np.isfinite(pooled) & np.isfinite(own)
    res["busy_skill"] = {"pooled": bf.skill_ci(d["day"].to_numpy()[sc], d["y_logit"].to_numpy(float)[sc], pooled[sc]),
                         "busy_trained_vs_pooled": bf.skill_ci(d["day"].to_numpy()[sc], d["y_logit"].to_numpy(float)[sc],
                                                               own[sc], base=pooled[sc])}
    headline = [res["arms"][a][c] for a in ("pooled_busy", "busy_trained_busy") for c in res["arms"][a]]
    res["passes"] = sorted(f"{a} / {c}" for a, v in res["arms"].items() for c, x in v.items() if x["pass"])
    res["leads"] = sorted(f"{a} / {c}" for a, v in res["arms"].items() for c, x in v.items() if x["lead"])
    res["any_busy_lead"] = any(x["lead"] for x in headline)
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
    print(json.dumps({k: res[k] for k in ("tag", "rows", "n_rules", "thresholds_market_updates", "share_of_usable_rows",
                                          "passes", "leads", "any_busy_lead", "busy_skill")}, indent=1, default=float))
    for a_, v in res["arms"].items():
        for c, x in v.items():
            print(a_, "|", c, "|", json.dumps({k: x["all"].get(k) for k in ("bets", "return", "lo90", "hi90")}
                                              | {"odd": x["odd_months"].get("return"), "even": x["even_months"].get("return"),
                                                 "dsr": (x["all"].get("deflated_sharpe") or {}).get("dsr"),
                                                 "lead": x["lead"], "pass": x["pass"]}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

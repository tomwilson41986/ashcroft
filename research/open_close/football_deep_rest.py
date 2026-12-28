"""A back resting above the forecast close, held to the result: does it get round the stale-close exit?

racing² football research, 4 Dec 2026 (the owner: "run tests 2, 3 and 7"; reports/football_ideation_1202.md idea 2).
Registered as ``football-deep-rest-1204`` in reports/research_ledger.jsonl before its run.

Back-to-lay pays the spread twice and its historic edge was a stale last traded price at the exit
(``football-b2l-busy-1202``). This rests one back, never takes a price, and holds it to the result: Betfair's close is
calibrated (``football-win-prob-1124``), so a back filled at a price above the fair close is worth about
price / close - 1. The greyhound version (back at the forecast SP x 1.20) made +2.89% but failed on CLV
(``greyhound-fav-back-gate-1202``).

At the checkpoint (360 or 120 minutes before the off) each match-odds runner gets a back at the forecast close x k,
rounded up to Betfair's ladder, only where that is above the price now (a resting order, not a taken one). The
forecast close is the live-feed move model's (``football_b2l_live_model``, walk-forward by month): the chance now moved
by the forecast, as a price. The control rests at the price now x k (no model). The order is filled when a later
pre-off trade prints at or above it (``silver/tick``): an upper bound, as Betfair's BASIC files carry no volume, so the
queue is not modelled. A filled back is settled at its price against the result, 2% commission on a win.

Rules (12): forecast and control x k in (1.05, 1.10, 1.20) x checkpoint (360, 120). Per rule: orders, fill rate, the
fills' CLV against the close (price / close - 1, 90% interval by day), and the return held to the result scored as
the other football rules (odd months find, even months confirm; deflated Sharpe with every football rule counted).
Busy matches (the match-odds market's activity in its top third, as ``football-b2l-busy-1202``) reported beside.
A rule passes only if it passes on the result and its fills' mean CLV is above zero.

    python -m research.open_close.football_deep_rest --out-json out/deep_rest.json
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

TAG = "football-deep-rest-1204"
KS = (1.05, 1.10, 1.20)
CPS = (360, 120)


def tick_ceil(price) -> np.ndarray:
    """The lowest price on Betfair's ladder at or above ``price``."""
    from research.open_close.football_strategy_100 import LADDER
    p = np.asarray(price, float)
    out = np.full(p.shape, np.nan)
    lo = 1.01
    for top, step in LADDER:
        m = np.isnan(out) & (p <= top + 1e-9)
        out[m] = np.maximum(lo, lo + np.ceil((p[m] - lo) / step - 1e-9) * step)
        lo = top
    out[np.isnan(out) & (p > 1000.0)] = 1000.0
    return np.round(np.minimum(out, 1000.0), 2)


def max_after(store, markets: set[str]) -> pd.DataFrame:
    """Per match-odds runner: the highest pre-off traded price after each checkpoint (``mx_<cp>``)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from football.warehouse.store_io import list_parts, read_part
    mk = pa.array(sorted(markets))
    out = []
    for y, m in list_parts(store, "silver/tick"):
        t = read_part(store, "silver/tick", y, m, ["market_id", "selection_id", "ltp", "pre_off", "t_off_s"])
        if t is None:
            continue
        t = t.filter(pc.and_(pc.is_in(t.column("market_id"), value_set=mk), t.column("pre_off")))
        if not t.num_rows:
            continue
        f = t.to_pandas()
        f = f[f["t_off_s"] > 0]
        g = {}
        for cp in CPS:
            s = f[f["t_off_s"] < cp * 60]
            g[f"mx_{cp}"] = s.groupby(["market_id", "selection_id"])["ltp"].max()
        out.append(pd.DataFrame(g).reset_index())
        log.info("ticks %d-%02d: %d runners", y, m, len(out[-1]))
    if not out:
        return pd.DataFrame(columns=["market_id", "selection_id"] + [f"mx_{cp}" for cp in CPS])
    a = pd.concat(out, ignore_index=True)
    return a.groupby(["market_id", "selection_id"], as_index=False).max()


def orders(d: pd.DataFrame, pred: np.ndarray, mx: pd.DataFrame, busy: np.ndarray) -> pd.DataFrame:
    """Every order of every rule: its runner, rule, price, whether it filled, and the fill's CLV and return."""
    from research.open_close.football_strategy_100 import back_ret
    base = d.assign(pred=pred, busy=busy).merge(mx, on=["market_id", "selection_id"], how="left")
    base = base[base["cp_min"].isin(CPS) & base["usable"].astype(bool) & base["won"].notna()]
    x = np.log(np.clip(base["p_cp"], 1e-6, 1 - 1e-6) / (1 - np.clip(base["p_cp"], 1e-6, 1 - 1e-6)))
    fair = 1.0 + np.exp(-(x + base["pred"]))                     # 1 / sigmoid(x + pred)
    rows = []
    for ref, anchor in (("forecast", fair), ("control", base["ltp_cp"])):
        for k in KS:
            o = base.assign(rule=f"{ref} x{k:g}", price=tick_ceil(np.asarray(anchor, float) * k))
            o = o[np.isfinite(o["price"]) & (o["price"] > o["ltp_cp"]) & np.isfinite(o["pred"])]
            mxcol = np.where(o["cp_min"] == 360, o["mx_360"], o["mx_120"])
            o = o.assign(filled=np.nan_to_num(mxcol, nan=0.0) >= o["price"].to_numpy() - 1e-9)
            o = o.assign(clv=o["price"] / o["ltp_close"] - 1.0, ret=back_ret(o["price"], o["won"].astype(bool)))
            rows.append(o[["day", "cp_min", "rule", "price", "ltp_cp", "ltp_close", "filled", "clv", "ret", "busy",
                           "won"]])
    return pd.concat(rows, ignore_index=True)


def read(o: pd.DataFrame, n_rules: int) -> dict:
    from research.open_close.football_strategy_100 import score
    from research.open_close.football_trade_model import summary
    out = {}
    for (rule, cp), g in o.groupby(["rule", "cp_min"]):
        f = g[g["filled"]]
        r = score(f"{rule} {cp}", f["day"].to_numpy(), f["ret"].to_numpy(), f["ret"].to_numpy(), n_rules)
        clv = summary(f["day"].to_numpy(), f["clv"].to_numpy())
        r["orders"], r["fill_rate"] = int(len(g)), round(float(g["filled"].mean()), 4) if len(g) else None
        r["clv"] = clv
        r["pass_with_clv"] = bool(r["pass"] and (clv.get("return") or -1) > 0)
        out[f"{cp} {rule}"] = r
    return out


def run(store) -> dict:
    from research.open_close import football_b2l_busy as busy
    from research.open_close import football_b2l_live_model as lm
    from research.open_close import football_bf_close_model as bf
    from research.open_close.football_strategy_100 import rules_counted
    d, _full, live = lm.frame(store)
    n_rules = rules_counted()
    act = busy.market_activity(d)
    is_busy = busy.busy_mask(d, act, busy.thresholds(d, act, 2 / 3))
    pred, _ = bf.walk_forward(d, live)
    mx = max_after(store, set(d.loc[d["cp_min"].isin(CPS), "market_id"].astype(str)))
    o = orders(d, pred, mx, is_busy)
    res = {"tag": TAG, "rows": int(len(d)), "n_rules": n_rules, "runners_with_ticks": int(len(mx)),
           "note": "development evidence: a fill is a later pre-off trade at or above the order (an upper bound: no "
                   "volume, no queue); settled at the order's price against the result, 2% commission on a win",
           "all": read(o, n_rules), "busy": read(o[o["busy"]], n_rules)}
    res["passes"] = sorted(f"{a} / {c}" for a in ("all", "busy") for c, x in res[a].items() if x["pass_with_clv"])
    res["leads"] = sorted(f"{a} / {c}" for a in ("all", "busy") for c, x in res[a].items() if x["lead"])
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
    print(json.dumps({k: res[k] for k in ("tag", "rows", "n_rules", "runners_with_ticks", "passes", "leads")},
                     indent=1, default=float))
    for arm in ("all", "busy"):
        for c, x in res[arm].items():
            al = x["all"]
            print(arm, "|", c, "|", json.dumps({"orders": x["orders"], "fill_rate": x["fill_rate"],
                                                "bets": al.get("bets"), "return": al.get("return"),
                                                "lo90": al.get("lo90"), "hi90": al.get("hi90"),
                                                "clv": x["clv"].get("return"), "clv_lo90": x["clv"].get("lo90"),
                                                "odd": x["odd_months"].get("return"),
                                                "even": x["even_months"].get("return"),
                                                "dsr": (al.get("deflated_sharpe") or {}).get("dsr"),
                                                "lead": x["lead"], "pass": x["pass_with_clv"]}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

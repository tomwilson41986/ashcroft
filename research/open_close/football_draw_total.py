"""Match odds against over/under 2.5: when the draw price and the goals line disagree, which one moves?

racing² football research, 4 Dec 2026 (the owner: "run tests 2, 3 and 7"; reports/football_ideation_1202.md idea 3).
Registered as ``football-draw-total-1204`` in reports/research_ledger.jsonl before its run.

``gold/implied`` fits the goal rates to the over 2.5 chance (the total) and the 1X2 (the supremacy), then solves for the
Dixon-Coles low-score correction ``rho`` that the market's draw price needs at those rates. A rho far from its usual
level says the two markets disagree: a rho well below usual means the draw is priced high for the goals the over/under
expects (or the total is too high for the draw); well above, the reverse. ``rho_dev`` is rho less the burn-in months'
median at the same checkpoint (the first three months, never scored); the tails are the burn-in's 10th and 90th
percentiles.

Rules (checkpoints 360 and 60 minutes; each traded towards agreement and closed at the close; last traded prices, the
entry a tick worse and the exit a tick worse, 2% commission on a gain):
- low tail: lay the draw (lay now, back at the close); back the under (back now, lay at the close);
- high tail: back the draw; back the over.

Headline on busy matches (the match-odds market's price updates up to the checkpoint at or above the burn-in's
two-thirds quantile, as ``football-b2l-busy-1202``); every match reported beside. Odd months find, even months
confirm; a pass needs a deflated Sharpe of 0.95 with every football rule counted. Descriptive: the correlation of
rho_dev with the draw's and the over's move to the close, busy and all.

    python -m research.open_close.football_draw_total --out-json out/draw_total.json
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

TAG = "football-draw-total-1204"
CPS = (360, 60)
BURN_IN_MONTHS = 3
TAILS = (0.10, 0.90)


def frames(store) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(implied rows at the checkpoints, move rows: match-odds draw, home, away and over/under 2.5)."""
    from research.open_close import football_bf_close_model as bf
    im = bf.read_rows(store, "gold/implied", ["event_id", "cp_min", "rho", "p_draw", "p_over"], horizons=True)
    import pyarrow as pa
    import pyarrow.compute as pc
    from football.warehouse.store_io import list_parts, read_part
    cols = ["event_id", "market_id", "market_type", "role", "cp_min", "kickoff", "ltp_cp", "ltp_close", "y_logit",
            "usable", "cp_fresh", "n_ticks_before"]
    got = []
    for y, mo in list_parts(store, "gold/move"):             # a partition at a time, cut as read (the handicap lines)
        t = read_part(store, "gold/move", y, mo, cols)
        if t is None:
            continue
        keep = pc.and_(pc.is_in(t.column("market_type"), value_set=pa.array(["MATCH_ODDS", "OVER_UNDER_25"])),
                       pc.is_in(t.column("cp_min"), value_set=pa.array(list(CPS), t.column("cp_min").type)))
        got.append(t.filter(keep))
    if im is None or not got:
        return pd.DataFrame(), pd.DataFrame()
    i, m = im.to_pandas(), pa.concat_tables(got).to_pandas()
    i = i[i["cp_min"].isin(CPS)]
    m = m[m["cp_min"].isin(CPS) & m["market_type"].isin(["MATCH_ODDS", "OVER_UNDER_25"])]
    m["kickoff"] = pd.to_datetime(m["kickoff"], utc=True)
    m["day"] = m["kickoff"].dt.strftime("%Y-%m-%d")
    m["month"] = m["kickoff"].dt.strftime("%Y-%m")
    return i.reset_index(drop=True), m.reset_index(drop=True)


def add_dev(i: pd.DataFrame, m: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """rho_dev and the tails from the burn-in months; the match-odds activity and the busy flag."""
    month = m.groupby("event_id")["month"].first()
    i = i.merge(month.rename("month"), left_on="event_id", right_index=True, how="inner")
    burn_months = sorted(i["month"].unique())[:BURN_IN_MONTHS]
    burn = i["month"].isin(burn_months)
    meta = {"burn_in_months": burn_months, "by_cp": {}}
    act = (m[m["market_type"] == "MATCH_ODDS"].groupby(["event_id", "cp_min"])["n_ticks_before"].sum()
           .rename("mo_activity").reset_index())
    i = i.merge(act, on=["event_id", "cp_min"], how="left")
    i["rho_dev"] = np.nan
    i["busy"] = False
    for cp in CPS:
        at = i["cp_min"] == cp
        med = float(i.loc[burn & at, "rho"].median())
        i.loc[at, "rho_dev"] = i.loc[at, "rho"] - med
        lo, hi = (float(i.loc[burn & at, "rho_dev"].quantile(q)) for q in TAILS)
        th = float(i.loc[burn & at, "mo_activity"].quantile(2 / 3))
        i.loc[at, "busy"] = i.loc[at, "mo_activity"] >= th
        meta["by_cp"][str(cp)] = {"rho_median": med, "low_tail": lo, "high_tail": hi, "busy_mo_updates": th}
    i["scored"] = ~burn
    return i, meta


def returns(rows: pd.DataFrame, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(return at the prices, return a tick worse each side) per unit: back-to-lay per unit staked; lay-to-back per
    unit of liability."""
    from research.open_close.football_strategy_100 import back_to_lay, lay_to_back, tick_longer
    from research.open_close.football_strategy_scan import tick_worse
    p1, p2 = rows["ltp_cp"].to_numpy(float), rows["ltp_close"].to_numpy(float)
    if side == "back":
        return back_to_lay(p1, p2), back_to_lay(tick_worse(p1), tick_longer(p2))
    return lay_to_back(p1, p2), lay_to_back(tick_longer(p1), tick_worse(p2))


RULES = (  # (name, tail, market_type, role, side)
    ("lay draw", "low", "MATCH_ODDS", "draw", "lay"),
    ("back under", "low", "OVER_UNDER_25", "under", "back"),
    ("back draw", "high", "MATCH_ODDS", "draw", "back"),
    ("back over", "high", "OVER_UNDER_25", "over", "back"),
)


def run(store) -> dict:
    from research.open_close.football_strategy_100 import rules_counted, score
    i, m = frames(store)
    if i.empty:
        return {"tag": TAG, "status": "no data found: gold/implied or gold/move is not built"}
    i, meta = add_dev(i, m)
    n_rules = rules_counted()
    ok_rho = i["rho"].notna()
    res = {"tag": TAG, "n_rules": n_rules, **meta,
           "events_scored": int(i.loc[i["scored"] & ok_rho, "event_id"].nunique()),
           "rho_blank_share": round(float((~ok_rho).mean()), 4),
           "note": "development evidence: last traded prices a tick worse each side; rows with no rho (books too far "
                   "apart to fit) are left out", "arms": {"busy": {}, "all": {}}, "descriptive": {}}
    usable = m[m["usable"].astype(bool) & m["cp_fresh"].astype(bool)]
    for arm in ("busy", "all"):
        for cp in CPS:
            th = meta["by_cp"][str(cp)]
            sel = i[(i["cp_min"] == cp) & i["scored"] & ok_rho & (i["busy"] if arm == "busy" else True)]
            for name, tail, mt, role, side in RULES:
                ev = sel[sel["rho_dev"] <= th["low_tail"]] if tail == "low" else sel[sel["rho_dev"] >= th["high_tail"]]
                r = usable[(usable["cp_min"] == cp) & (usable["market_type"] == mt) & (usable["role"] == role)
                           & usable["event_id"].isin(ev["event_id"])]
                ret, worse = returns(r, side)
                ok = np.isfinite(ret) & np.isfinite(worse)
                res["arms"][arm][f"{cp} {name}"] = score(f"{arm} {cp} {name}", r["day"].to_numpy()[ok], ret[ok],
                                                         worse[ok], n_rules)
            for mt, role in (("MATCH_ODDS", "draw"), ("OVER_UNDER_25", "over")):
                r = usable[(usable["cp_min"] == cp) & (usable["market_type"] == mt) & (usable["role"] == role)]
                j = r.merge(sel[["event_id", "rho_dev"]], on="event_id")
                if len(j) >= 200:
                    res["descriptive"][f"{arm} {cp} corr(rho_dev, {role} move)"] = {
                        "n": int(len(j)), "corr": round(float(np.corrcoef(j["rho_dev"], j["y_logit"])[0, 1]), 4)}
    res["passes"] = sorted(f"{a} / {c}" for a, v in res["arms"].items() for c, x in v.items() if x.get("pass"))
    res["leads"] = sorted(f"{a} / {c}" for a, v in res["arms"].items() for c, x in v.items() if x.get("lead"))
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
    print(json.dumps({k: v for k, v in res.items() if k != "arms"}, indent=1, default=float))
    for arm, v in res.get("arms", {}).items():
        for c, x in v.items():
            al = x["all"]
            print(arm, "|", c, "|", json.dumps({k: al.get(k) for k in ("bets", "return", "lo90", "hi90")}
                                               | {"odd": x["odd_months"].get("return"),
                                                  "even": x["even_months"].get("return"),
                                                  "dsr": (al.get("deflated_sharpe") or {}).get("dsr"),
                                                  "lead": x["lead"], "pass": x["pass"]}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The favourite back's registered gate (reports/preregistration_greyhound_fav_back.md, registered 10 Nov 2026 before
its test days), read once, exactly as registered:

- **Price:** the live model's (``greyhound/live/predictions/<day>.csv``), written as day files for
  ``research.greyhound.limit_study.load``'s ``pred_dir`` (as ``greyhound.fastloop.publish_pred`` /
  ``score_full.score_days`` write them), each settled race's winner from the recorder's final book; the limit study's
  walk-forward forecast of the SP at the first traded book (fitted on every recorded day before the day).
- **Which dog:** the market's favourite at the first traded book; **the order:** a back at the forecast SP x 1.20 on
  the ladder (rounded up), stake to win GBP100; **filled:** 'strict'; **exit:** closed at the SP; 2% commission on
  each market's net; the recorder's books, re-timed.
- **The gate:** the first 20 test days from 11 Nov 2026 with at least 300 matched backs: PASS when the return on the
  money at risk is above zero with its 90% interval (a bootstrap over the test days) above zero, and the matched
  backs' mean CLV against the SP is above zero; FAIL otherwise.
- **Beside it, not gated:** the model's favourite; the 10% margin; the same entries greened in the last book; held
  to the result.

Read-only: S3 and the recorded books; nothing reaches Betfair.

    python -m research.greyhound.fav_back_gate --out out/study
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "greyhound-fav-back-gate-1202"
TEST_FROM = date(2026, 11, 11)          # the first test day (registered 10 Nov 2026)
TEST_DAYS = 20
MIN_BACKS = 300
GATED = {"mark": "first_traded", "order": "ask", "param": 0.20, "gate": "fav", "fill": "strict", "exit": "sp"}
PRED_COLS = ["race_id", "race_date", "race_time", "track", "trap", "field", "won", "p_model", "market_id",
             "selection_id"]


def day_pred(store, day: date) -> pd.DataFrame | None:
    """The live model's prices for ``day`` with each settled race's winner (the recorder's final book, as
    ``greyhound.laytest.today_rows`` reads it); only races whose result is in."""
    from betfair_recorder import _read_day_csv
    raw = store.get(f"greyhound/live/predictions/{day:%Y-%m-%d}.csv")
    if not raw:
        return None
    p = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str})
    if not {"market_id", "selection_id", "p_model"} <= set(p.columns):
        return None
    finals = []
    for f in ("books_greyhound.csv",):
        b = _read_day_csv(day, f)
        if b is not None and "source" in b:
            finals.append(b[b.source == "final"])
    if not finals:
        return None
    fin = pd.concat(finals, ignore_index=True)
    fin = fin.assign(market_id=fin.market_id.astype(str), selection_id=pd.to_numeric(fin.selection_id, errors="coerce"))
    win = fin[fin.runner_status.astype(str) == "WINNER"][["market_id", "selection_id"]].drop_duplicates()
    p["market_id"] = p.market_id.astype(str)
    p["selection_id"] = pd.to_numeric(p.selection_id, errors="coerce")
    p = p.dropna(subset=["selection_id"]).merge(win.assign(won=1), on=["market_id", "selection_id"], how="left")
    p["won"] = p.won.fillna(0).astype(int)
    p = p[p.market_id.isin(set(fin.market_id))]
    if "race_date" not in p:
        p["race_date"] = f"{day:%Y-%m-%d}"
    p["race_date"] = p.race_date.astype(str)
    return p[[c for c in PRED_COLS if c in p.columns]]


def write_pred_dir(store, first: date, last: date, root: Path) -> dict:
    """Each day's live prices as ``<root>/<day>.parquet``; returns the days written and those with no prices."""
    root.mkdir(parents=True, exist_ok=True)
    have, missing, d = [], [], first
    while d <= last:
        p = day_pred(store, d)
        if p is None or not len(p):
            missing.append(f"{d}")
        else:
            p.to_parquet(root / f"{d:%Y-%m-%d}.parquet", index=False)
            have.append(f"{d}")
        d += timedelta(days=1)
    return {"days_priced": have, "days_without_prices": missing}


def pick(t: pd.DataFrame, **kw) -> dict | None:
    """One row of the back study's table."""
    if t is None or not len(t):
        return None
    m = np.ones(len(t), bool)
    for k, v in kw.items():
        m &= (np.isclose(t[k].astype(float).to_numpy(), v) if isinstance(v, float)
              else (t[k].astype(str) == str(v)).to_numpy())
    r = t[m]
    return json.loads(r.iloc[0].to_json()) if len(r) else None


def run(store, last: date, out: Path) -> dict:
    from greyhound import tradeout as to
    from research.greyhound import back_study as bs
    from research.greyhound import limit_study as ls
    res: dict = {"tag": TAG, "registered": "reports/preregistration_greyhound_fav_back.md", "test_from": f"{TEST_FROM}"}
    with tempfile.TemporaryDirectory() as tmp:
        pd_root = Path(tmp) / "pred"
        res.update(write_pred_dir(store, to.FIRST_BOOK_DAY, last, pd_root))
        paths: list = []
        panel = ls.load(store, to.FIRST_BOOK_DAY, last, source="retimed", pred_dir=str(pd_root), books_out=paths)
    if not len(panel):
        res["note"] = "no panel: no data found"
        return res
    books = pd.concat(paths, ignore_index=True) if paths else None
    all_days = sorted(panel.race_date.astype(str).unique())
    fc = ls.forecast(panel)
    fc_days = sorted(fc.race_date.astype(str).unique()) if len(fc) else []
    test = [d for d in fc_days if d >= f"{TEST_FROM}"][:TEST_DAYS]
    res.update({"panel_days": len(all_days), "panel_first": all_days[0], "panel_last": all_days[-1],
                "forecast_days": len(fc_days), "test_days": test, "n_test_days": len(test)})
    if len(test) < TEST_DAYS:
        res["note"] = f"only {len(test)} test days with a forecast from {TEST_FROM}: the gate needs {TEST_DAYS}"
    fct = fc[fc.race_date.astype(str).isin(test) & (fc["mark"] == "first_traded")]
    o = bs.back_orders(fct, books)
    t = bs.table(o, test)
    # the gated rule's matched backs: their count and mean CLV against the SP
    g = o[(o["order"] == "ask") & np.isclose(o.param.astype(float), 0.20) & o.G_fav.fillna(False).astype(bool)
          & (o.fill == "strict") & (o["exit"] == "sp") & o.filled]
    gated = pick(t, mark="first_traded", order="ask", param=0.20, gate="fav", fill="strict", exit="sp") or {}
    backs = int(len(g))
    clv = float(g.clv.mean()) if backs else float("nan")
    lo = (gated.get("roi_90%") or [None, None])[0]
    roi = gated.get("roi%")
    enough = backs >= MIN_BACKS and len(test) >= TEST_DAYS
    passed = bool(enough and roi is not None and roi > 0 and lo is not None and lo > 0 and clv > 0)
    res["gate"] = {"rule": GATED, "matched_backs": backs, "min_backs": MIN_BACKS, "roi%": roi,
                   "roi_90%": gated.get("roi_90%"), "p": gated.get("p"), "per_day": gated.get("per_day"),
                   "mean_clv%": round(100 * clv, 3) if backs else None,
                   "clv_weighted%": round(100 * float(g.clv_value.sum() / g.stake.sum()), 3) if backs else None,
                   "median_price": round(float(g.price.median()), 2) if backs else None,
                   "orders_placed": int(((o["order"] == "ask") & np.isclose(o.param.astype(float), 0.20)
                                         & o.G_fav.fillna(False).astype(bool) & (o.fill == "strict")
                                         & (o["exit"] == "sp")).sum()),
                   "enough": enough,
                   "verdict": ("PASS" if passed else "FAIL") if enough else "NOT READABLE (too few days or backs)"}
    beside = {
        "model_favourite": pick(t, mark="first_traded", order="ask", param=0.20, gate="model_fav", fill="strict",
                                exit="sp"),
        "margin_10%": pick(t, mark="first_traded", order="ask", param=0.10, gate="fav", fill="strict", exit="sp"),
        "greened_in_last_book": pick(t, mark="first_traded", order="ask", param=0.20, gate="fav", fill="strict",
                                     exit="last"),
        "held_to_win": pick(t, mark="first_traded", order="ask", param=0.20, gate="fav", fill="strict", exit="hold"),
    }
    res["beside_not_gated"] = beside
    # the ledger rule (the owner, 5 and 9 Nov 2026) read beside the registered verdict, which it does not change: the
    # deflated Sharpe of the gated rule's daily return on the money at risk, every greyhound trial counted
    try:
        from research.greyhound.trial_count import greyhound_trials
        from research.overfit import dsr_check
        day = g.groupby(g.race_date.astype(str)).agg(pnl=("pnl", "sum"), risk=("risk", "sum")).reindex(test)
        daily = (day.pnl.fillna(0) / day.risk.where(day.risk > 0)).to_numpy(float)
        res["gate"]["deflated_sharpe"] = dsr_check(daily, greyhound_trials())
    except Exception as exc:                        # reported, never a reason to change the verdict
        res["gate"]["deflated_sharpe"] = {"error": str(exc)[:200]}
    by_day = g.groupby(g.race_date.astype(str)).agg(backs=("pnl", "size"), pnl=("pnl", "sum"), risk=("risk", "sum"))
    res["gated_by_day"] = json.loads(by_day.reset_index().to_json(orient="records")) if len(by_day) else []
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    return res


def markdown(res: dict) -> str:
    g = res.get("gate", {})
    lines = [f"## The favourite back's registered gate ({res['tag']})", "",
             f"Registered: {res['registered']}. Test days ({res.get('n_test_days')}): "
             f"{', '.join(res.get('test_days') or [])}. Panel {res.get('panel_first')} to {res.get('panel_last')}; "
             f"days without live prices: {', '.join(res.get('days_without_prices') or []) or 'none'}.", "",
             "| Rule | Matched backs | Return % | 90% | Mean CLV % | Verdict |", "|---|---|---|---|---|---|",
             f"| market favourite, forecast x 1.20, strict, closed at the SP (gated) | {g.get('matched_backs')} | "
             f"{g.get('roi%')} | {g.get('roi_90%')} | {g.get('mean_clv%')} | **{g.get('verdict')}** |", "",
             f"Deflated Sharpe beside it (the ledger rule; not part of the registered verdict): "
             f"{json.dumps(g.get('deflated_sharpe'), default=str)}", ""]
    lines += ["Beside it, not gated:", "", "| Variant | Trades | Return % | 90% |", "|---|---|---|---|"]
    for k, v in (res.get("beside_not_gated") or {}).items():
        v = v or {}
        lines.append(f"| {k} | {v.get('trades', 'no data found')} | {v.get('roi%')} | {v.get('roi_90%')} |")
    if res.get("note"):
        lines += ["", f"Note: {res['note']}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    from betfair_recorder import uk_today
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=None)
    ap.add_argument("--to", dest="last", default=None)
    ap.add_argument("--out", default="out/study")
    a = ap.parse_args(argv)
    last = date.fromisoformat(a.last) if a.last else uk_today() - timedelta(days=1)
    res = run(Store(root=a.store), last, Path(a.out))
    print(markdown(res) if "gate" in res else json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

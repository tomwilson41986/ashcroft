"""Did every MARKET_ON_CLOSE back of the US picks bettor fill at the Betfair SP? (US review, 7 Dec 2026, section 6
row 1 and section 8 PR A; decision 1: US_ORDER_MODE=sp is the owner's switch once this check passes.)

Read-only: S3 in, a JSON report out (stdout, and s3://$CAPTURE_BUCKET/sources/us/execution/sp_verify_<first>_<last>.json
unless --no-store). No Betfair login, no order.

Inputs, for each day asked (default 4 and 5 Dec 2026, the days the review names):
  - s3 sources/us/bets/<day>_bets_bsp.csv, written by ``python -m us.bettor --settle``: one row a bet, with the price
    the ledger sent (blank for a MARKET_ON_CLOSE back), Betfair's settled average matched price (``price_matched``,
    from listClearedOrders) and the runner's BSP read from Betfair after the off (``bsp``);
  - s3 sources/us/review/<day>_runners.parquet, written by us/review_day.py from the Exchange Stream: each runner's
    BSP from the settled market definition. Used where the CSV has no BSP, and checked against it where both do.

A MARKET_ON_CLOSE back is a placed row (status SUCCESS, UNKNOWN or settled outside the ledger) with no limit price:
the sp mode's order and the take mode's BSP fallback both write the price blank. A take-mode LIMIT carries its price
and is not read here.

Pass rule (fixed before the read; 0 trials, a reconciliation): every settled MARKET_ON_CLOSE back's matched price
equals its BSP within TOL, and there is at least one. The review expects 17 of 17 (the MOC body accepted live 17
times through the take fallback); the count is reported as found, never assumed. Reported beside it, not part of the
rule: the fills with a BSP above the 30-1 cap (MAX_EARLY_PRICE), which is drift after the decision that no order type
can stop (us/bettor.py sp_instruction), the backs with no settled price (void or unsettled) and the backs with no BSP.

    python -m us.sp_verify --days 2026-12-04,2026-12-05
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import sys
from datetime import date, datetime, timezone

import pandas as pd

from us.bettor import LEDGER_PREFIX, MAX_EARLY_PRICE

log = logging.getLogger(__name__)

DAYS = ("2026-12-04", "2026-12-05")
REVIEW_PREFIX = "us/review"
OUT_PREFIX = "us/execution"
#: a fill equals the BSP when they differ by no more than this (Betfair's BSP and the cleared priceMatched are both
#: decimal prices; half a hundredth allows for a figure written to two places)
TOL = 0.005
PLACED = ("SUCCESS", "UNKNOWN", "settled (not in the ledger)")


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def is_moc(row: dict) -> bool:
    """A placed back with no limit price: a MARKET_ON_CLOSE order (us/bettor.py bsp_instruction, sp_instruction)."""
    status = str(row.get("status") or "")
    price = _num(row.get("price"))
    return status.startswith(PLACED) and (price is None or price <= 1)


def verify(bets: pd.DataFrame, stream_bsp: dict | None = None, tol: float = TOL, cap: float = MAX_EARLY_PRICE) -> dict:
    """The check on one or more days' bets_bsp rows (a ``day`` column carried where given). ``stream_bsp`` is
    {(market id, selection id): BSP} from the stream review. Returns the counts, every mismatch and the verdict."""
    stream_bsp = stream_bsp or {}
    rows = bets.to_dict("records") if len(bets) else []
    moc = [r for r in rows if is_moc(r)]
    out_rows, mismatches, no_fill, no_bsp, over_cap, csv_vs_stream = [], [], [], [], [], []
    for r in moc:
        k = (str(r.get("market_id")), int(_num(r.get("selection_id")) or 0))
        b_csv, b_stream = _num(r.get("bsp")), _num(stream_bsp.get(k))
        bsp = b_csv if b_csv is not None and b_csv > 1 else (b_stream if b_stream is not None and b_stream > 1 else None)
        src = "bets_bsp.csv" if bsp is not None and bsp == b_csv else ("stream review" if bsp is not None else None)
        got = _num(r.get("price_matched"))
        rec = {"day": r.get("day"), "ref": r.get("ref"), "kind": r.get("kind"), "market_id": k[0], "selection_id": k[1],
               "status": r.get("status"), "price_matched": got, "bsp": bsp, "bsp_source": src}
        if b_csv is not None and b_stream is not None and b_csv > 1 and b_stream > 1 and abs(b_csv - b_stream) > tol:
            csv_vs_stream.append({**rec, "bsp_csv": b_csv, "bsp_stream": b_stream})
        if got is None or got <= 1:
            rec["result"] = "no settled price (void or unsettled)"
            no_fill.append(rec)
        elif bsp is None:
            rec["result"] = "no BSP held"
            no_bsp.append(rec)
        elif abs(got - bsp) <= tol:
            rec["result"] = "at BSP"
        else:
            rec["result"] = "MISMATCH"
            rec["diff"] = round(got - bsp, 4)
            mismatches.append(rec)
        if bsp is not None and bsp > cap:
            over_cap.append(rec)
        out_rows.append(rec)
    checked = [x for x in out_rows if x["result"] in ("at BSP", "MISMATCH")]
    at = sum(1 for x in checked if x["result"] == "at BSP")
    return {
        "rows_read": len(rows), "moc_backs": len(moc), "checked": len(checked), "at_bsp": at,
        "mismatches": mismatches, "no_settled_price": len(no_fill), "no_bsp": len(no_bsp),
        "bsp_over_cap_after_decision": {"n": len(over_cap), "cap": cap,
                                        "refs": [x["ref"] for x in over_cap]},
        "bsp_csv_vs_stream_disagree": csv_vs_stream,
        "pass": bool(checked) and not mismatches,
        "pass_rule": "every settled MARKET_ON_CLOSE back matched at its BSP within TOL, at least one checked",
        "tol": tol, "rows": out_rows,
    }


def _stream_bsp(store, day: str) -> dict:
    df = store.get_parquet(f"{REVIEW_PREFIX}/{day}_runners.parquet")
    if df is None or not {"market_id", "selection_id", "bsp"} <= set(df.columns):
        return {}
    df = df.dropna(subset=["selection_id"])
    return {(str(m), int(s)): b for m, s, b in zip(df["market_id"], df["selection_id"], df["bsp"])}


def main(argv=None) -> int:
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", default=",".join(DAYS), help="US racing days, comma separated (YYYY-MM-DD)")
    ap.add_argument("--no-store", action="store_true", help="print the report only")
    a = ap.parse_args(argv)
    days = [str(date.fromisoformat(d.strip())) for d in a.days.split(",") if d.strip()]
    store = Store()
    frames, stream, sources = [], {}, {}
    for d in days:
        key = f"{LEDGER_PREFIX}/{d}_bets_bsp.csv"
        raw = store.get(key)
        sources[d] = {"bets_bsp": store.where(key) if raw else f"no data found: {store.where(key)}"}
        if raw:
            f = pd.read_csv(io.BytesIO(raw), dtype={"ref": str, "market_id": str, "status": str})
            f["day"] = d
            frames.append(f)
        try:
            s = _stream_bsp(store, d)
        except Exception as exc:
            log.warning("stream review for %s not read (%s)", d, exc)
            s = {}
        rk = f"{REVIEW_PREFIX}/{d}_runners.parquet"
        sources[d]["stream_review"] = store.where(rk) if s else f"no data found: {store.where(rk)}"
        stream.update(s)
    bets = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    rep = {"built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "days": days,
           "sources": sources, **verify(bets, stream)}
    if not frames:
        rep["pass"] = False
        rep["note"] = "no data found: no bets_bsp file for any day asked"
    text = json.dumps(rep, indent=1, default=str)
    if not a.no_store:
        store.put(f"{OUT_PREFIX}/sp_verify_{days[0]}_{days[-1]}.json", text.encode())
    print(text)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""An order whose state placeOrders left unknown, settled by its customerOrderRef before the bettor decides anything
(the owner, 11 Dec 2026: "Fix"; us-stream.yml run 48560777499: at 17:48:06 UTC on 10 Dec 2026 placeOrders answered
500 ANGX-0006, Betfair's UNEXPECTED_ERROR, on usp-w-1210-92171689, and the bettor halted with 2 of 121 picks bet).

Each try reads Betfair's current orders under the reference (listCurrentOrders, through the live exchange's
``orders``: the same session that places the orders) and, where none is there, its cleared orders
(listClearedOrders under each bet status, through the exchange's BetfairData reader, which allows that method). The
tries come after waits of WAITS seconds (5, 10, 20: at 5, 15 and 35 s after the failed reply). The night is one loop,
so every second waited here is a second no other pick is looked at; 35 s in all keeps a race whose 2-minute mark
falls inside the wait inside its window (LATE_MINUTES puts its bet on at the BSP if the early price has gone), where
the 65 s of 5 + 15 + 45 could carry it past the off.

The result, one of:
  found    one order under the reference (matched, part-matched, executable, lapsed, or cleared): its state, size and
           price as Betfair holds them
  absent   no order under it on a clean read of both lists at every try: not placed, and never placed again
  failed   a read raised on the last try, the exchange has no reader for cleared orders, or the record is ambiguous
           (more than one bet, a bet with no id, a bet on another market): the bettor halts as before

No figure here is data; nothing here places, cancels or changes an order.
"""

from __future__ import annotations

import logging
import math
import time

log = logging.getLogger(__name__)

WAITS = (5.0, 10.0, 20.0)         # seconds before each try: 3 tries, 35 s in all
MAX_TOTAL_WAIT = 40.0             # the bound the tests hold WAITS to
CLEARED_STATUSES = ("SETTLED", "LAPSED", "VOIDED", "CANCELLED")   # listClearedOrders takes one betStatus a call


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def cleared_reader(ex):
    """The exchange's read-only BetfairData client (trading/exchange.py: its _read allows listClearedOrders), or
    None when the exchange has none."""
    data = getattr(ex, "data", None)
    return data if callable(getattr(data, "_read", None)) else None


def cleared_orders(reader, market_id: str, ref: str) -> list[dict]:
    """Our cleared orders on this market under this reference, every bet status."""
    out = []
    for status in CLEARED_STATUSES:
        reply = reader._read("listClearedOrders", {"betStatus": status, "marketIds": [market_id],
                                                   "customerOrderRefs": [ref], "fromRecord": 0,
                                                   "recordCount": 1000}) or {}
        out += [dict(o, betStatus=o.get("betStatus") or status) for o in reply.get("clearedOrders") or []
                if o.get("customerOrderRef") == ref]
    return out


def current_state(o: dict) -> str:
    """An order of listCurrentOrders in words: matched, part-matched, executable, lapsed (or Betfair's own status)."""
    st = str(o.get("status") or o.get("orderStatus") or "")
    sm = _num(o.get("sizeMatched")) or 0.0
    lapsed = (_num(o.get("sizeLapsed")) or 0.0) + (_num(o.get("sizeCancelled")) or 0.0) + (_num(o.get("sizeVoided")) or 0.0)
    if st == "EXECUTABLE":
        return "part-matched" if sm > 0 else "executable"
    if st == "EXECUTION_COMPLETE":
        if sm > 0:
            return "part-matched, the rest lapsed" if lapsed > 0 else "matched"
        return "lapsed" if lapsed > 0 else "complete"
    return st.lower() or "unknown status"


def _found(orders: list[dict], source: str, market_id: str) -> dict:
    ids = {str(o.get("betId")) for o in orders if o.get("betId")}
    if len(ids) != 1 or any(not o.get("betId") for o in orders):
        return {"result": "failed", "why": f"ambiguous: {len(orders)} records, bet ids {sorted(ids)} in {source}"}
    o = orders[0]
    if o.get("marketId") not in (None, market_id):
        return {"result": "failed", "why": f"ambiguous: bet {o.get('betId')} is on market {o.get('marketId')}"}
    if source == "listCurrentOrders":
        size = _num((o.get("priceSize") or {}).get("size")) or _num(o.get("bspLiability"))
        return {"result": "found", "source": source, "state": current_state(o), "bet_id": o.get("betId"),
                "order_status": o.get("status") or o.get("orderStatus"), "order_type": o.get("orderType"),
                "size": size, "size_matched": _num(o.get("sizeMatched")),
                "size_remaining": _num(o.get("sizeRemaining")), "size_lapsed": _num(o.get("sizeLapsed")),
                "price": _num((o.get("priceSize") or {}).get("price")),
                "avg_price": _num(o.get("averagePriceMatched")), "placed_utc": o.get("placedDate")}
    bs = str(o.get("betStatus") or "")
    return {"result": "found", "source": source,
            "state": {"SETTLED": "matched (settled)"}.get(bs, bs.lower()), "bet_id": o.get("betId"),
            "order_status": bs, "order_type": o.get("orderType"),
            "size": _num(o.get("sizeSettled")) or _num(o.get("sizeCancelled")),
            "size_matched": _num(o.get("sizeSettled")) if bs == "SETTLED" else 0.0,
            "price": _num(o.get("priceRequested")), "avg_price": _num(o.get("priceMatched")),
            "placed_utc": o.get("placedDate")}


def reconcile(ex, market_id: str, ref: str, waits=WAITS, sleep=time.sleep) -> dict:
    """What Betfair holds under ``ref`` on ``market_id``: a dict with ``result`` (found, absent, failed), the tries,
    the seconds waited and any read errors, plus the order's state, size and price when found."""
    out = {"tries": 0, "waited_s": 0.0, "errors": []}
    reader = cleared_reader(ex)
    if reader is None:
        return {**out, "result": "failed", "why": "no reader for cleared orders on this exchange"}
    clean = False
    for w in waits:
        if w > 0:
            sleep(w)
            out["waited_s"] += w
        out["tries"] += 1
        try:
            cur = [o for o in ex.orders([market_id], [ref]) or [] if o.get("customerOrderRef") == ref]
        except Exception as exc:
            out["errors"].append(f"try {out['tries']} listCurrentOrders: {exc}"[:300])
            clean = False
            continue
        if cur:
            return {**out, **_found(cur, "listCurrentOrders", market_id)}
        try:
            got = cleared_orders(reader, market_id, ref)
        except Exception as exc:
            out["errors"].append(f"try {out['tries']} listClearedOrders: {exc}"[:300])
            clean = False
            continue
        if got:
            return {**out, **_found(got, "listClearedOrders", market_id)}
        clean = True
    if clean and out["tries"] == len(waits):
        return {**out, "result": "absent"}
    return {**out, "result": "failed", "why": "reads failed: " + "; ".join(out["errors"][-2:])}

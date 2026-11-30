"""The SP lay's markets Betfair never showed as settled (read-only).

greyhound/sp_lay.py's reconciliation asks listClearedOrders with betStatus SETTLED only, so a market whose lays were
voided, lapsed or cancelled, or that is still open at Betfair, stays "unsettled" there for ever. Six such markets by
30 Nov 2026 (each a race's WIN and PLACE market): 22 Nov 1.265831819 and 1.265831820; 23 Nov 1.265881280 and
1.265881281; 25 Nov 1.266010457 and 1.266010458.

For each market this asks Betfair, through ``trading.exchange.BetfairData`` (which refuses every method but the reads
of catalogues, books and settled bets: no order can be placed, changed or cancelled from here):

- listClearedOrders with betStatus SETTLED, VOIDED, LAPSED and CANCELLED (this account's bets, one record a bet, with
  the item description);
- listMarketBook with the account's orders on it (``orderProjection`` ALL: the orders Betfair still holds as current)
  and each runner's status (a REMOVED runner and its removal time), where Betfair still serves the market;

beside the live ledger's rows for the market (S3 sources/greyhound/sp_lay/live/<day>/ledger.csv). Printed per market:
our orders (reference, side, liability, status), what Betfair says happened, and the conclusion: money at stake or
not. Writes out/sp_lay_check/{report.json, report.md}.

    python -m research.greyhound.sp_lay_unsettled
    python -m research.greyhound.sp_lay_unsettled --markets 1.265831819:2026-11-22,1.265831820:2026-11-22
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
from datetime import date
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

#: the markets the reconciliation never found settled (each a race's WIN and PLACE market) and their UK day
DEFAULT_MARKETS = (("1.265831819", "2026-11-22"), ("1.265831820", "2026-11-22"),
                   ("1.265881280", "2026-11-23"), ("1.265881281", "2026-11-23"),
                   ("1.266010457", "2026-11-25"), ("1.266010458", "2026-11-25"))
STATUSES = ("SETTLED", "VOIDED", "LAPSED", "CANCELLED")
LEDGER = "greyhound/sp_lay/live/{day}/ledger.csv"
OPEN_ORDER = ("EXECUTABLE", "EXECUTION_COMPLETE", "PENDING")


def parse_markets(spec: str | None) -> list[tuple[str, str]]:
    """``1.23:2026-11-22,1.24:2026-11-22`` -> [(market, day)]; the default six when empty."""
    if not spec:
        return list(DEFAULT_MARKETS)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(1\.\d+):(\d{4}-\d{2}-\d{2})", part)
        if not m:
            raise ValueError(f"a market is <market id>:<YYYY-MM-DD>, not {part!r}")
        date.fromisoformat(m.group(2))
        out.append((m.group(1), m.group(2)))
    return out


def _f(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def is_ours(ref) -> bool:
    """A reference of the SP lay (``spl-<mmdd>-`` win, ``spl-p<mmdd>-`` place)."""
    return str(ref or "").startswith("spl-")


def cleared_rows(records: list[dict], status: str) -> list[dict]:
    """listClearedOrders' records as rows: what Betfair did with each bet. A lay's liability is its settled stake
    times (price - 1) where a price is known."""
    rows = []
    for c in records or []:
        size = _f(c.get("sizeSettled"))
        price = _f(c.get("priceMatched")) or _f(c.get("priceRequested"))
        desc = c.get("itemDescription") or {}
        rows.append({"bet_status": status, "market_id": str(c.get("marketId")), "selection_id": c.get("selectionId"),
                     "bet_id": str(c.get("betId") or ""), "ref": str(c.get("customerOrderRef") or ""),
                     "ours": is_ours(c.get("customerOrderRef")), "side": c.get("side"),
                     "order_type": c.get("orderType"), "price_requested": _f(c.get("priceRequested")),
                     "price_matched": _f(c.get("priceMatched")), "size_settled": size,
                     "size_cancelled": _f(c.get("sizeCancelled")),
                     "liability": round(size * (price - 1), 2) if size is not None and price and c.get("side") == "LAY"
                     else None, "profit": _f(c.get("profit")), "outcome": c.get("betOutcome"),
                     "placed": c.get("placedDate"), "settled": c.get("settledDate"),
                     "runner": desc.get("runnerDesc"), "market_desc": desc.get("marketDesc"),
                     "market_type": desc.get("marketType"), "event": desc.get("eventDesc"),
                     "market_start": desc.get("marketStartTime")})
    return rows


def book_summary(raw: dict | None) -> dict:
    """One market's book as Betfair still serves it: status, the runners removed (and when), and the account's
    current orders on it (orderProjection ALL). None of it when Betfair no longer serves the market."""
    if not raw:
        return {"served": False}
    runners, orders = [], []
    for r in raw.get("runners") or []:
        runners.append({"selection_id": r.get("selectionId"), "status": r.get("status"),
                        "removal": r.get("removalDate"), "adjustment_factor": r.get("adjustmentFactor")})
        for o in r.get("orders") or []:
            orders.append({"selection_id": r.get("selectionId"), "bet_id": str(o.get("betId") or ""),
                           "ref": str(o.get("customerOrderRef") or ""), "ours": is_ours(o.get("customerOrderRef")),
                           "side": o.get("side"), "order_type": o.get("orderType"), "status": o.get("status"),
                           "bsp_liability": _f(o.get("bspLiability")), "size": _f(o.get("size")),
                           "size_matched": _f(o.get("sizeMatched")), "size_remaining": _f(o.get("sizeRemaining")),
                           "size_lapsed": _f(o.get("sizeLapsed")), "size_cancelled": _f(o.get("sizeCancelled")),
                           "size_voided": _f(o.get("sizeVoided")), "placed": o.get("placedDate")})
    return {"served": True, "status": raw.get("status"), "inplay": bool(raw.get("inplay")),
            "bsp_reconciled": bool(raw.get("bspReconciled")), "complete": bool(raw.get("complete")),
            "runners_removed": [r for r in runners if str(r["status"]) == "REMOVED"],
            "runner_status": {str(r["selection_id"]): r["status"] for r in runners}, "orders": orders}


def ledger_lays(led: pd.DataFrame | None, market_id: str) -> list[dict]:
    """The live ledger's rows for the market: every lay sent and any cancel written."""
    if led is None or not len(led):
        return []
    x = led[led.market_id.astype(str) == str(market_id)]
    x = x[x.action.astype(str).isin(["lay", "cancel", "skip", "hold"])]
    cols = [c for c in ("time_utc", "kind", "action", "selection_id", "dog", "trap", "track", "race_time", "off_utc",
                        "liability", "bet_id", "status", "error", "note") if c in x]
    out = x[cols].fillna("").astype(str).to_dict("records")
    for r in out:                                   # a bet id read back as a float: 123.0 -> 123
        if r.get("bet_id", "").endswith(".0"):
            r["bet_id"] = r["bet_id"][:-2]
    return out


def conclude(ledger: list[dict], cleared: list[dict], book: dict) -> dict:
    """What happened to our lays on one market, and whether any money is at stake. Ours only (the ``spl-``
    references, or a ledger bet id)."""
    sent = [r for r in ledger if r.get("action") == "lay" and r.get("status") in ("PENDING", "UNKNOWN")]
    ids = {r.get("bet_id") for r in sent if r.get("bet_id")}
    mine = [c for c in cleared if c["ours"] or c["bet_id"] in ids]
    by = {s: [c for c in mine if c["bet_status"] == s] for s in STATUSES}
    live = [o for o in book.get("orders", []) if (o["ours"] or o["bet_id"] in ids) and o["status"] in OPEN_ORDER]
    liab = sum(_f(r.get("liability")) or 0.0 for r in sent)
    if not sent:
        return {"verdict": "no lay sent", "money_at_stake": False,
                "why": "the live ledger holds no lay sent on this market"}
    if by["SETTLED"]:
        p = sum(c["profit"] or 0.0 for c in by["SETTLED"])
        return {"verdict": "settled", "money_at_stake": False, "settled_profit": round(p, 2),
                "why": f"Betfair settled {len(by['SETTLED'])} of our bets here (profit GBP{p:.2f} before commission); "
                       "the reconciliation missed it (asked before Betfair settled, or a ledger bet id differs)"}
    if live and str(book.get("status")) != "CLOSED":
        return {"verdict": "open at Betfair", "money_at_stake": True, "open_liability": round(liab, 2),
                "why": f"Betfair still holds {len(live)} of our orders as current on a market that is "
                       f"{book.get('status')}: up to GBP{liab:.2f} of liability until it settles"}
    done = [s for s in ("VOIDED", "LAPSED", "CANCELLED") if by[s]]
    if done:
        removed = [str(r["selection_id"]) for r in book.get("runners_removed", [])]
        return {"verdict": " and ".join(s.lower() for s in done), "money_at_stake": False,
                "bets": {s.lower(): len(by[s]) for s in done},
                "why": "Betfair " + ", ".join(f"{s.lower()} {len(by[s])} of our bets" for s in done)
                       + ": nothing was matched and nothing is paid or owed"
                       + (f" (runners removed: {', '.join(removed)})" if removed else "")}
    if book.get("served"):
        return {"verdict": "no record", "money_at_stake": None,
                "why": f"Betfair returns none of our bets on this market in any cleared status and no current order; "
                       f"the market is {book.get('status')}: the ledger's bet ids ({', '.join(sorted(ids)) or 'none'}) "
                       "need asking of Betfair"}
    return {"verdict": "no record", "money_at_stake": None,
            "why": "Betfair returns none of our bets on this market in any cleared status and no longer serves its "
                   f"book: the ledger's bet ids ({', '.join(sorted(ids)) or 'none'}) need asking of Betfair"}


# --------------------------------------------------------------------------------------------------------------------
# Betfair (read-only: trading.exchange.BetfairData refuses every order method)
# --------------------------------------------------------------------------------------------------------------------

def read_cleared(data, market_ids: list[str], status: str) -> list[dict]:
    out, start = [], 0
    while True:
        reply = data._read("listClearedOrders", {"betStatus": status, "marketIds": list(market_ids),
                                                  "includeItemDescription": True, "fromRecord": start,
                                                  "recordCount": 1000}) or {}
        got = reply.get("clearedOrders", []) or []
        out += got
        if not reply.get("moreAvailable") or not got:
            return out
        start += len(got)


def read_books(data, market_ids: list[str]) -> dict:
    raw = data._read("listMarketBook", {"marketIds": list(market_ids), "orderProjection": "ALL",
                                        "matchProjection": "NO_ROLLUP"}) or []
    return {str(b.get("marketId")): b for b in raw}


def check(store, data, markets: list[tuple[str, str]]) -> dict:
    mids = [m for m, _ in markets]
    cleared: list[dict] = []
    errors = {}
    for s in STATUSES:
        try:
            cleared += cleared_rows(read_cleared(data, mids, s), s)
        except Exception as exc:
            errors[f"listClearedOrders {s}"] = str(exc)[:300]
    try:
        books = read_books(data, mids)
    except Exception as exc:
        books = {}
        errors["listMarketBook"] = str(exc)[:300]
    ledgers: dict = {}
    out = []
    for mid, day in markets:
        if day not in ledgers:
            raw = store.get(LEDGER.format(day=day))
            ledgers[day] = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "bet_id": str}) if raw else None
        led = ledger_lays(ledgers[day], mid)
        cl = [c for c in cleared if c["market_id"] == mid]
        bk = book_summary(books.get(mid))
        out.append({"market_id": mid, "day": day, "ledger_found": ledgers[day] is not None, "ledger": led,
                    "cleared": cl, "book": bk, "conclusion": conclude(led, cl, bk)})
    return {"markets": out, "errors": errors}


def report_md(res: dict) -> str:
    L = ["## The SP lay's markets never found settled (read-only)", "",
         "Betfair's listClearedOrders (SETTLED, VOIDED, LAPSED, CANCELLED) and listMarketBook with the account's "
         "orders, beside the live ledger (sources/greyhound/sp_lay/live/<day>/ledger.csv). No order method is called.",
         ""]
    if res.get("errors"):
        L += ["Calls that failed: " + "; ".join(f"{k}: {v}" for k, v in res["errors"].items()), ""]
    L += ["| Market | Day | Our lays (ledger) | Betfair | Market | Money at stake | Why |", "|---|---|---|---|---|---|---|"]
    for m in res["markets"]:
        lays = [r for r in m["ledger"] if r.get("action") == "lay"]
        ours = "; ".join(f"{r.get('kind') or 'win'} sel {r.get('selection_id')} GBP{r.get('liability')} "
                         f"bet {r.get('bet_id') or '-'} {r.get('status')}" for r in lays) or (
            "no data found: no ledger" if not m["ledger_found"] else "none")
        bf = "; ".join(f"{c['bet_status']} {c['side']} {c['order_type']} sel {c['selection_id']} bet {c['bet_id']} "
                       f"ref {c['ref'] or '-'} size {c['size_settled']} cancelled {c['size_cancelled']} "
                       f"profit {c['profit']}" for c in m["cleared"]) or "no cleared record"
        if m["book"].get("orders"):
            bf += "; current: " + "; ".join(f"{o['status']} {o['side']} bet {o['bet_id']} matched {o['size_matched']} "
                                            f"lapsed {o['size_lapsed']} voided {o['size_voided']}"
                                            for o in m["book"]["orders"])
        bk = m["book"]
        mk = (f"{bk.get('status')}{' in play' if bk.get('inplay') else ''}, removed: "
              f"{', '.join(str(r['selection_id']) for r in bk.get('runners_removed', [])) or 'none'}"
              if bk.get("served") else "not served by Betfair")
        c = m["conclusion"]
        stake = {True: "yes", False: "no", None: "unknown"}[c.get("money_at_stake")]
        L.append(f"| {m['market_id']} | {m['day']} | {ours} | {bf} | {mk} | {stake} | {c['verdict']}: {c['why']} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    from sources.common import Store
    from trading.exchange import BetfairData
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markets", default=None, help="<market id>:<YYYY-MM-DD>, comma separated (default: the six)")
    ap.add_argument("--store", default=None)
    ap.add_argument("--out", default="out/sp_lay_check")
    a = ap.parse_args(argv)
    markets = parse_markets(a.markets)
    data = BetfairData(source="greyhound")          # reads only: no order method exists on it
    data.login()
    res = check(Store(root=a.store), data, markets)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "report.json").write_text(json.dumps(res, indent=1, default=str))
    md = report_md(res)
    (o / "report.md").write_text(md)
    print(md)
    for m in res["markets"]:
        print(f"{m['market_id']} ({m['day']}): {m['conclusion']['verdict']}: {m['conclusion']['why']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

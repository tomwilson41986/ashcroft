"""Does every matched back on the horse WIN markets carry its lay at the SP? (read-only)

The owner, 15 Dec 2026, after a live trading run was cancelled mid-morning ("Check all bets have equivalent SP lay"):
the live trader lays each back at the Betfair SP as soon as it matches (trading/config.py trade_out_at "fill"), for a
liability of the back's matched stake x (its price - 1). A cancelled run can leave a back without its lay.

For one UK racing day this asks Betfair, through ``trading.exchange.BetfairData`` (which refuses every method but the
reads of catalogues, books and settled bets: nothing is placed, changed or cancelled from here):
- the day's GB/IE WIN markets (listMarketCatalogue);
- the account's orders on each market still open (listMarketBook, orderProjection ALL, NO_ROLLUP);
- the settled bets of markets already closed (listClearedOrders SETTLED).
Per runner: the backs matched (stake, average price, the liability a full lay at SP needs), the lays at SP (their
liability, or for a settled market the stake laid at the SP), backs still unmatched, and the shortfall. Every order on
the account counts, the trader's and any the owner placed by hand.

    python -m research.horse_hedge_check --day 2026-12-15 --out out/hedge_check
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
TOL = 0.05  # GBP: Betfair rounds stakes and liabilities to the penny


def _is_sp(o: dict) -> bool:
    """An order at the Betfair SP: Betfair marks it by its order type (MARKET_ON_CLOSE, LIMIT_ON_CLOSE)."""
    sp = ("MARKET_ON_CLOSE", "LIMIT_ON_CLOSE")
    return o.get("orderType") in sp or o.get("persistenceType") in sp


def runner_rows(book: dict, names: dict) -> list[dict]:
    """One row a runner with any order of ours on an open market's book."""
    out = []
    for r in book.get("runners", []) or []:
        orders = r.get("orders") or []
        if not orders:
            continue
        sid = int(r["selectionId"])
        back_m = back_sxp = back_open = lay_liab = lay_open_limit = 0.0
        n_back = n_lay = 0
        for o in orders:
            side = o.get("side")
            sp = _is_sp(o)
            if side == "BACK":
                n_back += 1
                sm = float(o.get("sizeMatched") or 0)
                back_m += sm
                back_sxp += sm * float(o.get("avgPriceMatched") or 0)
                back_open += float(o.get("sizeRemaining") or 0)
            elif side == "LAY" and sp:
                n_lay += 1
                lay_liab += float(o.get("bspLiability") or 0) or float(o.get("size") or 0) * \
                    max(float(o.get("price") or 1) - 1, 0)
            elif side == "LAY":
                lay_open_limit += float(o.get("sizeRemaining") or 0)
        out.append(_row(book.get("marketId"), sid, names.get(sid, ""), "open", n_back, back_m, back_sxp, back_open,
                        n_lay, lay_liab, extra={"other_lays_open": round(lay_open_limit, 2)}))
    return out


def cleared_rows(market_id: str, cleared: list[dict], names: dict) -> list[dict]:
    """One row a runner from a closed market's settled bets: a lay at the SP is settled at the SP itself."""
    by = {}
    for o in cleared:
        by.setdefault(int(o["selectionId"]), []).append(o)
    out = []
    for sid, os_ in by.items():
        backs = [o for o in os_ if o.get("side") == "BACK"]
        lays = [o for o in os_ if o.get("side") == "LAY" and _is_sp(o)]
        bm = sum(float(o.get("sizeSettled") or 0) for o in backs)
        bsxp = sum(float(o.get("sizeSettled") or 0) * float(o.get("priceMatched") or 0) for o in backs)
        ll = sum(float(o.get("sizeSettled") or 0) * max(float(o.get("priceMatched") or 1) - 1, 0) for o in lays)
        out.append(_row(market_id, sid, names.get(sid, ""), "settled", len(backs), bm, bsxp, 0.0, len(lays), ll))
    return out


def _row(mid, sid, name, state, n_back, back_m, back_sxp, back_open, n_lay, lay_liab, extra=None) -> dict:
    avg = back_sxp / back_m if back_m else 0.0
    need = back_m * max(avg - 1, 0)
    short = max(need - lay_liab, 0.0)
    return {"market_id": mid, "selection_id": sid, "runner": name, "state": state, "backs": n_back,
            "back_matched": round(back_m, 2), "back_avg_price": round(avg, 3), "liability_needed": round(need, 2),
            "sp_lays": n_lay, "sp_lay_liability": round(lay_liab, 2), "shortfall": round(short, 2),
            "back_unmatched": round(back_open, 2), "covered": short <= TOL, **(extra or {})}


def check(data, day: date) -> dict:
    from trading.exchange import uk_day_window
    start, end = uk_day_window(day)
    markets = data.markets(start, end)
    names = {m.market_id: m.runners for m in markets}
    meta = {m.market_id: (m.venue, m.start) for m in markets}
    mids = list(meta)
    rows, errors, open_ids, census = [], {}, set(), {}
    for i in range(0, len(mids), 10):
        try:
            raw = data._read("listMarketBook", {"marketIds": mids[i:i + 10], "orderProjection": "ALL",
                                                "matchProjection": "NO_ROLLUP"}) or []
        except Exception as exc:  # noqa: BLE001
            errors[f"listMarketBook {i}"] = str(exc)[:300]
            continue
        for b in raw:
            mid = str(b.get("marketId"))
            for r in b.get("runners", []) or []:
                for o in r.get("orders") or []:
                    k = f"{o.get('side')} {o.get('orderType')} {o.get('persistenceType')} {o.get('status')}"
                    census[k] = census.get(k, 0) + 1
            if b.get("status") != "CLOSED":
                open_ids.add(mid)
                rows += runner_rows(b, names.get(mid, {}))
    closed = [m for m in mids if m not in open_ids]
    for i in range(0, len(closed), 50):
        try:
            got, s = [], 0
            while True:
                rep = data._read("listClearedOrders", {"betStatus": "SETTLED", "marketIds": closed[i:i + 50],
                                                        "fromRecord": s, "recordCount": 1000}) or {}
                part = rep.get("clearedOrders", []) or []
                got += part
                if not rep.get("moreAvailable") or not part:
                    break
                s += len(part)
            for mid in {str(o["marketId"]) for o in got}:
                rows += cleared_rows(mid, [o for o in got if str(o["marketId"]) == mid], names.get(mid, {}))
        except Exception as exc:  # noqa: BLE001
            errors[f"listClearedOrders {i}"] = str(exc)[:300]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["venue"] = df.market_id.map(lambda m: meta.get(m, ("", None))[0])
        df["off_utc"] = df.market_id.map(lambda m: meta[m][1].strftime("%H:%M") if m in meta else "")
    with_back = df[df.back_matched > 0] if not df.empty else df
    summary = {
        "day": str(day), "read_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "markets": len(mids), "markets_open": len(open_ids), "runners_with_orders": len(df),
        "runners_backed": len(with_back),
        "back_matched": round(float(with_back.back_matched.sum()), 2) if len(with_back) else 0.0,
        "liability_needed": round(float(with_back.liability_needed.sum()), 2) if len(with_back) else 0.0,
        "sp_lay_liability": round(float(with_back.sp_lay_liability.sum()), 2) if len(with_back) else 0.0,
        "runners_short": int((~with_back.covered).sum()) if len(with_back) else 0,
        "shortfall": round(float(with_back.shortfall.sum()), 2) if len(with_back) else 0.0,
        "backs_unmatched": round(float(df.back_unmatched.sum()), 2) if not df.empty else 0.0,
        "sp_lays_without_back": int(((df.back_matched == 0) & (df.sp_lays > 0)).sum()) if not df.empty else 0,
        "orders_by_type": census,
        "errors": errors,
    }
    return {"summary": summary, "rows": df}


def report(res: dict) -> str:
    s, df = res["summary"], res["rows"]
    lines = [f"# Backs and their lays at the SP, {s['day']} (read {s['read_at_utc']})", "",
             (f"- markets {s['markets']} ({s['markets_open']} open); runners backed {s['runners_backed']}, "
             f"GBP{s['back_matched']:,.2f} matched"),
             f"- liability a full lay at SP needs GBP{s['liability_needed']:,.2f}; laid at SP GBP{s['sp_lay_liability']:,.2f}",
             f"- **runners short of a full lay: {s['runners_short']}, shortfall GBP{s['shortfall']:,.2f}**",
             f"- backs still unmatched GBP{s['backs_unmatched']:,.2f}; lays at SP with no back {s['sp_lays_without_back']}"]
    lines.append(f"- orders on the open markets by side, type, persistence, status: {s['orders_by_type']}")
    if s["errors"]:
        lines.append(f"- errors: {s['errors']}")
    if not df.empty:
        short = df[(df.back_matched > 0) & ~df.covered]
        if len(short):
            lines += ["", "## Short", "", short.to_string(index=False)]
        lines += ["", "## Every runner with an order", "",
                  df.sort_values(["off_utc", "market_id"]).to_string(index=False)]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", default=None, help="UK racing day, YYYY-MM-DD (default today UK)")
    ap.add_argument("--out", default="out/hedge_check")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from zoneinfo import ZoneInfo
    day = date.fromisoformat(a.day) if a.day else datetime.now(ZoneInfo("Europe/London")).date()
    from trading.exchange import BetfairData
    data = BetfairData()
    data.login()
    res = check(data, day)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res["summary"], indent=2))
    res["rows"].to_csv(out / "runners.csv", index=False)
    md = report(res)
    (out / "report.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""What Betfair charges this account on the US picks' markets (US review, 7 Dec 2026, section 6 row 2 and section 8
PR A; decision 2: until this read, every US P&L used 5%, unconfirmed. Read 10 Dec 2026, run 48525682868: 2.00% on
market net, pass; us.config.COMMISSION_US is now 2%, so working_rate below reports 0.02 on a later read).

Read-only. It never places, cancels or changes an order: every Betfair call goes through trading.exchange.BetfairData,
whose reader refuses any method but listMarketCatalogue, listMarketBook, listClearedOrders, listEventTypes and
listMarketTypes, and the account read is research.greyhound.commission_check's getAccountDetails (imported, unchanged).
It needs the owner's go-ahead for these Betfair read calls (review decision 2), and runs only by hand
(us-execution-check.yml with commission=yes).

What is read:
  - the markets: every market in the US bettor's ledgers (s3 sources/us/bets/<day>.jsonl and <day>_bets_bsp.csv) and
    in the stream recorder's catalogue (us/bettor.py stream_markets), for each day asked;
  - the account's settled bets on them, one record a bet (listClearedOrders, SETTLED), kept when the customer order
    reference starts with the picks' prefix (us/bettor.py REF_PREFIX, ``usp-``). A bet's ``profit`` there is before
    commission (trading/exchange.py BetfairData.cleared);
  - the same markets grouped by market (listClearedOrders, groupBy MARKET), for the commission Betfair took on each;
  - the account's discount rate (getAccountDetails).

The rate is inferred on each market's net, as Betfair charges it (us/settle.py): rate = commission / the sum of our
bets' profits in the market, on markets with a net win that were charged. A market that also holds a bet under another
reference is left out and counted (its commission is not ours alone). Commission is paid in pence, so a market only
pins the rate inside [(c - 0.005) / net, (c + 0.005) / net]; the rate the account pays lies in every market's interval.

Pass rule (fixed before the read; 0 trials, a reconciliation): the intervals of all charged markets intersect, and the
intersection is no wider than 0.1 percentage point (one rate within 0.1 pp on market net). Reported beside it: the
pooled rate (total commission over total net of the charged markets), the per-market rates, the markets won and not
charged, and both of research.greyhound.commission_check's readings of Betfair's market-level profit.

    python -m us.commission_check_us --from 2026-12-02 --to 2026-12-06
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from research.greyhound import commission_check as gc
from us import config
from us.bettor import LEDGER_PREFIX, REF_PREFIX, stream_markets

log = logging.getLogger(__name__)

FIRST_DAY = date(2026, 12, 2)         # the first day the US picks were bet (us/bettor.py: the owner, 2 Dec 2026)
OUT_PREFIX = "us/execution"
PENNY_HALF = 0.005                    # commission is paid in pence: a market's figure is good to half a penny
WIDTH_PP = 0.001                      # the pass rule's width: 0.1 percentage point, as a share


def infer(bets: pd.DataFrame, markets: pd.DataFrame, prefix: str = REF_PREFIX, half: float = PENNY_HALF,
          width: float = WIDTH_PP) -> dict:
    """The commission rate on market net from settled bets (``market_id``, ``customerOrderRef``, ``profit``: one row a
    bet) and the same markets grouped (``market_id``, ``profit``, ``commission``: one row a market)."""
    b = bets.copy()
    b["ours"] = b["customerOrderRef"].fillna("").astype(str).str.startswith(prefix)
    b["profit"] = pd.to_numeric(b["profit"], errors="coerce")
    per = b.groupby("market_id").agg(bets=("ours", "size"), ours=("ours", "sum"), net=("profit", "sum"))
    mixed = per[(per["ours"] > 0) & (per["ours"] < per["bets"])].index
    mine = per[(per["ours"] > 0) & (per["ours"] == per["bets"])]
    m = markets.copy()
    for c in ("profit", "commission"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    j = mine.join(m.set_index("market_id")[["profit", "commission"]].rename(columns={"profit": "market_profit"}),
                  how="left")
    no_market_row = int(j["commission"].isna().sum())
    j = j.dropna(subset=["commission"])
    won = j[j["net"] > 0]
    charged = won[won["commission"] > 0].copy()
    out = {"bets_read": int(len(b)), "our_bets": int(b["ours"].sum()), "markets_with_our_bets": int((per["ours"] > 0).sum()),
           "markets_mixed_left_out": int(len(mixed)), "markets_without_a_market_row": no_market_row,
           "markets_read": int(len(j)), "markets_net_won": int(len(won)), "markets_charged": int(len(charged)),
           "markets_won_not_charged": int(len(won) - len(charged)),
           "markets_lost_but_charged": int(((j["net"] <= 0) & (j["commission"] > 0)).sum()),
           "prefix": prefix, "half_penny": half, "pass_width": width, "working_rate": config.COMMISSION_US}
    if charged.empty:
        out.update(rate=None, interval=None, consistent=False,
                   note="no data found: no settled market of ours with a net win and a commission")
        out["pass"] = False
        return out
    charged["rate"] = charged["commission"] / charged["net"]
    lo = float(((charged["commission"] - half) / charged["net"]).max())
    hi = float(((charged["commission"] + half) / charged["net"]).min())
    consistent = lo <= hi
    out.update(
        pooled_rate=round(float(charged["commission"].sum() / charged["net"].sum()), 5),
        interval=[round(lo, 5), round(hi, 5)], interval_width_pp=round(100 * (hi - lo), 4),
        consistent=bool(consistent),
        rate=round((lo + hi) / 2, 5) if consistent else None,
        per_market_rate=charged["rate"].round(4).value_counts().sort_index().to_dict(),
        outliers=charged.assign(market_id=charged.index)[["market_id", "net", "commission", "rate"]]
        .round(5).to_dict("records") if not consistent else [],
    )
    out["pass"] = bool(consistent and hi - lo <= width)
    if out["rate"] is not None:
        out["working_rate_inside_interval"] = bool(lo <= config.COMMISSION_US <= hi)
    # research.greyhound.commission_check's two readings of Betfair's market-level profit, on our charged markets
    g = j.reset_index().rename(columns={"market_id": "market"})[["market", "market_profit", "commission"]]
    g = g.rename(columns={"market_profit": "profit"}).assign(settled=None)
    out["greyhound_check_readings"] = gc.summarise({}, pd.DataFrame(), g).get("settled_markets")
    return out


def _cleared_by_market(data, market_ids: list[str]) -> pd.DataFrame:
    rows = []
    for i in range(0, len(market_ids), 50):
        start = 0
        while True:
            reply = data._read("listClearedOrders", {"betStatus": "SETTLED", "marketIds": list(market_ids[i:i + 50]),
                                                     "groupBy": "MARKET", "fromRecord": start, "recordCount": 1000}) or {}
            got = reply.get("clearedOrders", []) or []
            rows += [{"market_id": o.get("marketId"), "profit": o.get("profit"), "commission": o.get("commission"),
                      "settled": o.get("settledDate")} for o in got]
            if not reply.get("moreAvailable") or not got:
                break
            start += len(got)
    return pd.DataFrame(rows, columns=["market_id", "profit", "commission", "settled"])


def ledger_markets(store, day: date) -> set:
    mids = set()
    raw = store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}.jsonl") or b""
    for x in raw.decode().splitlines():
        try:
            m = json.loads(x).get("market_id")
        except ValueError:
            continue
        if m:
            mids.add(str(m))
    csv = store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_bets_bsp.csv")
    if csv and csv.strip():                              # a night with no bets leaves an empty file (6 Dec 2026)
        try:
            f = pd.read_csv(io.BytesIO(csv), dtype={"market_id": str})
        except pd.errors.EmptyDataError:
            f = pd.DataFrame()
        mids |= set(f.get("market_id", pd.Series(dtype=str)).dropna().astype(str))
    return mids


def main(argv=None) -> int:
    from sources.common import Store
    from trading.exchange import BetfairData
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="first", default=str(FIRST_DAY))
    ap.add_argument("--to", dest="last", default=None, help="default yesterday (UTC)")
    ap.add_argument("--no-store", action="store_true", help="print the report only")
    a = ap.parse_args(argv)
    first = date.fromisoformat(a.first)
    last = date.fromisoformat(a.last) if a.last else datetime.now(timezone.utc).date() - timedelta(days=1)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    store = Store()
    mids: set = set()
    for d in days:
        mids |= ledger_markets(store, d) | stream_markets(d)
    mids_l = sorted(mids)
    data = BetfairData(source="us_commission")                  # read-only: its reader refuses every order method
    data.login()
    errors = {}
    try:
        bets = pd.DataFrame([{"market_id": c.get("marketId"), "customerOrderRef": c.get("customerOrderRef"),
                              "profit": c.get("profit")} for c in (data.cleared(mids_l) if mids_l else [])],
                            columns=["market_id", "customerOrderRef", "profit"])
    except Exception as exc:
        errors["settled_bets"] = str(exc)[:300]
        bets = pd.DataFrame(columns=["market_id", "customerOrderRef", "profit"])
    ours = sorted(set(bets.loc[bets["customerOrderRef"].fillna("").astype(str).str.startswith(REF_PREFIX), "market_id"]))
    try:
        markets = _cleared_by_market(data, ours) if ours else pd.DataFrame(columns=["market_id", "profit", "commission"])
    except Exception as exc:
        errors["settled_markets"] = str(exc)[:300]
        markets = pd.DataFrame(columns=["market_id", "profit", "commission"])
    try:
        acct = gc._account(data.client, "getAccountDetails", {})
    except Exception as exc:
        errors["account"] = str(exc)[:300]
        acct = {}
    rep = {"built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "days": [str(days[0]), str(days[-1])] if days else [], "markets_asked": len(mids_l),
           "sources": {"ledgers": store.where(f"{LEDGER_PREFIX}/"), "betfair": "listClearedOrders SETTLED (by bet and "
                       "by market), getAccountDetails"},
           "account": {k: acct.get(k) for k in ("discountRate", "pointsBalance", "currencyCode")},
           **infer(bets, markets)}
    if errors:
        rep["errors"] = errors
        rep["pass"] = False
    text = json.dumps(rep, indent=1, default=str)
    if not a.no_store and days:
        store.put(f"{OUT_PREFIX}/commission_{days[0]}_{days[-1]}.json", text.encode())
    print(text)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

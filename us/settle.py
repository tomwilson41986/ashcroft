"""Settling bets the way Betfair does: commission on a MARKET's net winnings, not on each winning bet (US review,
4 Dec 2026, section 2 item 7).

Two of our picks often run in the same race. Charged bet by bet, the winner pays commission on its whole profit while
the loser's stake beside it is ignored; Betfair nets the two first and charges the rate on what is left, and charges
nothing on a market that lost. So the per-bet sum overstates the commission wherever bets net off.

A bet is a row with:

    market_id   the Betfair market (commission is netted inside it; a WIN and a PLACE market are two markets)
    side        'back' or 'lay'
    price       decimal odds, above 1
    stake       the backer's stake (for a lay: what the backer put on, so the layer's liability is stake x (price - 1))
    won         1 if the runner won the market, 0 if it lost
    day         (only for by_day) the racing day the market belongs to

    gross       back: + stake x (price - 1) if it won, - stake if it lost
                lay:  - stake x (price - 1) if it won, + stake if it lost
    commission  rate x the market's gross where that is above zero, else nothing
    net         gross - commission

The rate defaults to us.config.COMMISSION_US (2%: the account's rate, confirmed 10 Dec 2026 from its settled bets,
us-execution-check.yml run 48525682868; ledger us-commission-1203).
Discounts, the Expert Fee and any other account-level charge are not modelled. A bet with no result, a price of 1 or
less, or a side that is neither word is an error, never a silent zero: void and unsettled bets are the caller's to
leave out and count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from us import config

NEEDS = ("market_id", "side", "price", "stake", "won")
SIDES = ("back", "lay")


def _frame(bets) -> pd.DataFrame:
    d = bets.copy() if isinstance(bets, pd.DataFrame) else pd.DataFrame(list(bets))
    if d.empty:
        return pd.DataFrame(columns=list(NEEDS) + ["gross"])
    missing = [c for c in NEEDS if c not in d]
    if missing:
        raise ValueError(f"bets need {missing}")
    d["side"] = d["side"].astype(str).str.lower()
    d["price"], d["stake"] = pd.to_numeric(d["price"], errors="coerce"), pd.to_numeric(d["stake"], errors="coerce")
    won = pd.to_numeric(d["won"], errors="coerce")
    bad = ~d["side"].isin(SIDES) | ~(d["price"] > 1) | ~(d["stake"] > 0) | ~won.isin([0, 1]) | d["market_id"].isna()
    if bad.any():
        raise ValueError(f"{int(bad.sum())} of {len(d)} bets cannot be settled (side, price over 1, stake over 0, "
                         "won 0 or 1 and a market id are all needed): leave void and unsettled bets out and count them")
    w, back = won == 1, d["side"] == "back"
    profit = d["stake"] * (d["price"] - 1)
    d["gross"] = np.where(back, np.where(w, profit, -d["stake"]), np.where(w, -profit, d["stake"]))
    return d


def _rate(rate) -> float:
    r = config.COMMISSION_US if rate is None else float(rate)
    if not 0 <= r < 1:
        raise ValueError(f"commission rate {r!r} is not a share between 0 and 1")
    return r


def by_market(bets, rate: float | None = None) -> pd.DataFrame:
    """One row a market: bets, stake, gross, commission (the rate on the market's net winnings) and net. With a
    ``day`` column the market's day is carried; a market on two days is an error."""
    r, d = _rate(rate), _frame(bets)
    cols = ["market_id", "bets", "stake", "gross", "commission", "net"]
    if d.empty:
        return pd.DataFrame(columns=cols + (["day"] if "day" in d else []))
    g = d.groupby("market_id", sort=False)
    m = g.agg(bets=("gross", "size"), stake=("stake", "sum"), gross=("gross", "sum")).reset_index()
    m["commission"] = r * m["gross"].clip(lower=0)
    m["net"] = m["gross"] - m["commission"]
    if "day" in d:
        if (g["day"].nunique(dropna=False) > 1).any():
            raise ValueError("a market has bets on more than one day")
        m["day"] = g["day"].first().to_numpy()
    return m


def by_day(bets, rate: float | None = None) -> pd.DataFrame:
    """One row a day, in day order: markets, bets, stake, gross, commission and net, the commission charged market
    by market. The ``net`` column is the daily P&L series us/gate.py takes."""
    d = _frame(bets)
    cols = ["day", "markets", "bets", "stake", "gross", "commission", "net"]
    if d.empty:
        return pd.DataFrame(columns=cols)
    if "day" not in d or d["day"].isna().any():
        raise ValueError("every bet needs a day to be settled by day")
    m = by_market(d, rate)
    out = m.groupby("day").agg(markets=("market_id", "size"), bets=("bets", "sum"), stake=("stake", "sum"),
                               gross=("gross", "sum"), commission=("commission", "sum"), net=("net", "sum"))
    return out.reset_index().sort_values("day").reset_index(drop=True)[cols]


def per_bet_net(bets, rate: float | None = None) -> float:
    """The total with commission charged on every winning bet by itself: how the US scripts scored before 4 Dec
    2026. Kept only to show the difference beside the market-net figure; never the P&L."""
    r, d = _rate(rate), _frame(bets)
    return float((d["gross"] - r * d["gross"].clip(lower=0)).sum()) if len(d) else 0.0


def summary(bets, rate: float | None = None, nd: int = 2) -> dict:
    """The totals of a set of bets: commission on each market's net, with the per-bet figure beside it."""
    r, d = _rate(rate), _frame(bets)
    m = by_market(d, r)
    return {"bets": int(len(d)), "markets": int(len(m)), "markets_with_two_or_more_bets": int((m["bets"] > 1).sum()),
            "stake": round(float(d["stake"].sum()), nd) if len(d) else 0.0,
            "gross": round(float(m["gross"].sum()), nd), "commission_rate": r, "charged_on": "market net",
            "commission": round(float(m["commission"].sum()), nd), "net": round(float(m["net"].sum()), nd),
            "net_if_charged_per_bet": round(per_bet_net(d, r), nd)}


def backs(df: pd.DataFrame, price_col: str, stake: float, won_col: str = "won", market_col: str = "market_id",
          day_col: str | None = None) -> pd.DataFrame:
    """A table of runners as level-stake backs at ``price_col``, in the shape the functions above take."""
    out = pd.DataFrame({"market_id": df[market_col].to_numpy(), "side": "back", "price": df[price_col].to_numpy(),
                        "stake": float(stake), "won": df[won_col].to_numpy()})
    if day_col:
        out["day"] = df[day_col].to_numpy()
    return out

"""The resting-back arms on the live trader's own backs, replayed through the recorded stream and scored (read-only).

For each back the live trader actually made (``live_orders``: event 'back' with stake matched; the first back on a
horse and each top-up alike), the counterfactual: instead of taking the best back at the order's time t, the same
stake rests as a BACK at

- ``k1``, ``k2``, ``k3``: the best back at t plus 1, 2 or 3 ticks of Betfair's ladder;
- ``lay1``: the best lay at t (the price the layers now offer at; the order joins their queue);

placed against the book as it stood ``lead_s`` before t (the trader's order went in and was matched before the ledger
stamped it, so the book at t can already show its take), filled by ``fill.RestingBack`` and cancelled at the off less
15 minutes. What is unmatched at the stop either lapses (``_none``) or is taken from the best three backs then
(``_take``), at their prices and sizes. Eight arms.

Each position is closed at the BSP as the live rule lays at the SP for the winnings: P&L = stake x (price / BSP - 1),
the price first cut by the reduction factors of the runners removed after the fill (Betfair's rule; as
research/arms/core.py ``score_side``), and 2% commission on each market's net win. The real fills are scored the same
way, so the paired difference is the arm's effect alone. A horse later removed is void in both and left out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from research.horse_maker import fill as fl
from research.horse_maker import stream as st

EPS = 1e-9
PRICE_RULES = ("k1", "k2", "k3", "lay1")
FALLBACKS = ("none", "take")
ARMS = tuple(f"{p}_{f}" for p in PRICE_RULES for f in FALLBACKS)
STOP_MINUTES = 15.0
LEAD_S = 2.0
MAX_LATE_S = 60.0          # the market's record began more than this after the order: no book, left out
COMMISSION = 0.02
SETTINGS = {
    # the registered setting: queue shortened by trades only, half the printed volume, 10% more queue, capped through
    "conservative": {"vol_factor": 0.5, "queue_haircut": 0.10, "mode": "strict"},
    # descriptive beside it: the greyhound calibration's trusted cell (queue as shown, capped, half the volume)
    "calibrated": {"vol_factor": 0.5, "queue_haircut": 0.0, "mode": "shown"},
}

#: Betfair's price ladder: (upper bound of the band, tick size); the same table as trading/exchange.py (copied so this
#: research module imports nothing from the live trader)
_LADDER = ((2.0, 0.01), (3.0, 0.02), (4.0, 0.05), (6.0, 0.1), (10.0, 0.2), (20.0, 0.5),
           (30.0, 1.0), (50.0, 2.0), (100.0, 5.0), (1000.0, 10.0))


def tick_up(price: float, n: int = 1) -> float:
    """``n`` ticks above ``price`` (a price on the ladder), capped at 1000."""
    p = float(price)
    for _ in range(n):
        lo = 1.0
        for top, step in _LADDER:
            if p < top - EPS:
                k = math.floor(round((p - lo) / step, 9)) + 1
                p = round(min(lo + k * step, 1000.0), 2)
                break
            lo = top
        else:
            return 1000.0
    return p


def resting_price(rule: str, back1: float | None, lay1: float | None) -> float | None:
    if rule == "lay1":
        return float(lay1) if lay1 and lay1 > 1 else None
    if not back1 or back1 <= 1:
        return None
    return tick_up(back1, int(rule[1:]))


@dataclass
class RealBack:
    key: str
    day: str
    market_id: str
    selection_id: int
    t: datetime
    stake: float
    price: float
    first: bool = True
    best_back: float | None = None


# --------------------------------------------------------------------------------------------------------------------
# The replay
# --------------------------------------------------------------------------------------------------------------------

def replay(lines, orders: list[RealBack], stop_minutes: float = STOP_MINUTES, lead_s: float = LEAD_S,
           settings: dict | None = None, stats: st.ParseStats | None = None) -> tuple[pd.DataFrame, dict]:
    """Every order through every price rule and fill setting. Returns one row per (order, rule, setting) and the
    markets' last definitions ({market_id: defn}) for the reductions and the BSP."""
    settings = settings or SETTINGS
    by_market: dict = {}
    for o in orders:
        by_market.setdefault(str(o.market_id), []).append(o)
    for v in by_market.values():
        v.sort(key=lambda o: o.t)
    markets: dict = {}
    info: dict = {}                       # order key -> what the book showed at placement and at the stop
    sims: dict = {}                       # (order key, rule, setting) -> RestingBack | None
    live: dict = {}                       # market -> {sid: [sim keys placed]}
    first_seen: dict = {}                 # market -> the time of its first change in the record

    def place_all(m, mid, t):
        for o in by_market[mid]:
            if o.key in info:
                continue
            t_place = o.t - timedelta(seconds=lead_s)
            if t < t_place:
                break
            r = m.runners.get(int(o.selection_id))
            off = m.off
            if r is None or off is None or not st.is_open(m):
                continue
            if first_seen.get(mid, t) > t_place + timedelta(seconds=MAX_LATE_S):
                info[o.key] = None                        # the record of the market began after the order: no book
                continue
            b1, _ = r.best_back()
            l1, _ = r.best_lay()
            info[o.key] = {"back1_at_t": b1, "lay1_at_t": l1, "off": off,
                           "stop": off - timedelta(minutes=stop_minutes), "stop_atb": None, "stop_back1": None}
            for rule in PRICE_RULES:
                price = resting_price(rule, b1, l1)
                for sname, cfg in settings.items():
                    sk = (o.key, rule, sname)
                    if price is None:
                        sims[sk] = None
                        continue
                    own = sum(s.remaining for k in live.get(mid, {}).get(o.selection_id, [])
                              if k[1] == rule and k[2] == sname and (s := sims[k]) is not None and not s.done
                              and abs(s.price - price) < EPS)
                    s = fl.RestingBack(price=price, size=o.stake, t=t_place, stop=info[o.key]["stop"], key=o.key,
                                       **cfg)
                    s.place(r.atb, r.atl, r.trd, t_place, own_ahead=own)
                    sims[sk] = s
                    live.setdefault(mid, {}).setdefault(o.selection_id, []).append(sk)

    def snap_stops(m, mid, t):
        for o in by_market[mid]:
            i = info.get(o.key)
            if not i or i["stop_atb"] is not None or t < i["stop"]:
                continue
            r = m.runners.get(int(o.selection_id))
            i["stop_atb"] = sorted(r.atb.items(), key=lambda x: -x[0])[:st.DEPTH] if r is not None else []
            i["stop_back1"] = i["stop_atb"][0][0] if i["stop_atb"] else None
            i["stop_open"] = st.is_open(m)

    for t, mc in st.events(lines, stats):
        mid = str(mc.get("id"))
        mine = mid in by_market
        first_seen.setdefault(mid, t)
        if mine and mid in markets:                       # the book as it stood before this change
            place_all(markets[mid], mid, t)
            snap_stops(markets[mid], mid, t)
        if not mine:                                      # a market none of the orders is in: never rebuilt
            continue
        mid2, changed = st.apply(markets, mc, stats)
        if mid2 is None:
            continue
        m = markets[mid2]
        open_ = st.is_open(m)
        for sid, keys in live.get(mid2, {}).items():
            r = m.runners.get(int(sid))
            if r is None:
                continue
            for k in keys:
                s = sims[k]
                if s is None or s.done:
                    continue
                if int(sid) in changed or not open_ or t >= s.stop:
                    s.update(r.atl, r.trd, t, open_)
    for mid, os_ in by_market.items():                     # the stop never reached in the record: the last book
        m = markets.get(mid)
        if m is not None:
            snap_stops(m, mid, datetime.max.replace(tzinfo=os_[0].t.tzinfo))
    rows = []
    for o in orders:
        i = info.get(o.key)
        for rule in PRICE_RULES:
            for sname in settings:
                s = sims.get((o.key, rule, sname))
                row = {"key": o.key, "rule": rule, "setting": sname, "placed": s is not None,
                       "price": s.price if s else None, "stake": o.stake,
                       "queue_at_place": round(s.queue_at_place, 2) if s else None,
                       "matched": round(s.matched, 2) if s else 0.0, "avg": s.avg if s else None,
                       "first_fill": s.first_fill if s else None, "via_through": round(s.via_through, 2) if s else 0.0,
                       "fills": list(s.fills) if s else []}
                if i:
                    row.update({k: i.get(k) for k in ("back1_at_t", "lay1_at_t", "off", "stop", "stop_atb",
                                                      "stop_back1")})
                    row["no_book"] = False
                else:
                    row["no_book"] = True
                rows.append(row)
    defs = {mid: m.defn for mid, m in markets.items()}
    return pd.DataFrame(rows), defs


def take_at_stop(remaining: float, stop_atb) -> list[tuple[float, float]]:
    """The unmatched stake taken from the best three backs at the stop, dearest first: [(stake, price)]."""
    out, left = [], float(remaining)
    for p, s in stop_atb or []:
        if left <= EPS:
            break
        x = min(float(s), left)
        if x > EPS:
            out.append((x, float(p)))
            left -= x
    return out


# --------------------------------------------------------------------------------------------------------------------
# Positions, closed at the BSP
# --------------------------------------------------------------------------------------------------------------------

def reduction(removed: pd.DataFrame, sid: int, at) -> float:
    """The product of (1 - factor / 100) over the other runners removed after ``at`` (a removal with no time is read
    as after: the cut is applied)."""
    if removed is None or not len(removed):
        return 1.0
    x = removed[removed.selection_id != int(sid)]
    at = pd.Timestamp(at)
    later = x[x.removed_at.isna() | (x.removed_at > at)]
    return float(np.prod(1 - later.af.to_numpy() / 100.0)) if len(later) else 1.0


def positions(real: pd.DataFrame, sims: pd.DataFrame, removed: dict, setting: str = "conservative") -> pd.DataFrame:
    """Every position, real and counterfactual: (day, arm, market_id, selection_id, key, t, stake, price, kind).
    ``real``: one row per live back (key, day, market_id, selection_id, t, stake, price). ``removed``:
    {market_id: removals frame}."""
    rows = []
    for r in real.itertuples(index=False):
        rows.append({"day": r.day, "arm": "real", "market_id": r.market_id, "selection_id": r.selection_id,
                     "key": r.key, "t": r.t, "stake": r.stake, "price": r.price, "kind": "real"})
    s = sims[sims.setting == setting]
    meta = real.set_index("key")
    for x in s.itertuples(index=False):
        if x.key not in meta.index:
            continue
        o = meta.loc[x.key]
        for fb in FALLBACKS:
            arm = f"{x.rule}_{fb}"
            for (tf, stake, price) in (x.fills or []):
                rows.append({"day": o.day, "arm": arm, "market_id": o.market_id, "selection_id": o.selection_id,
                             "key": x.key, "t": tf, "stake": stake, "price": price, "kind": "rest"})
            if fb == "take":
                rem = float(x.stake) - float(x.matched or 0.0)
                stop_atb = x.stop_atb if isinstance(x.stop_atb, list) else []
                for stake, price in take_at_stop(rem, stop_atb):
                    rows.append({"day": o.day, "arm": arm, "market_id": o.market_id, "selection_id": o.selection_id,
                                 "key": x.key, "t": x.stop, "stake": stake, "price": price, "kind": "take"})
    out = pd.DataFrame(rows, columns=["day", "arm", "market_id", "selection_id", "key", "t", "stake", "price", "kind"])
    if len(out):
        out["factor"] = [reduction(removed.get(str(m)), sid, t) for m, sid, t in
                         zip(out.market_id, out.selection_id, out.t)]
    else:
        out["factor"] = []
    return out


def close_at_bsp(pos: pd.DataFrame, bsp: pd.Series) -> pd.DataFrame:
    """Each position closed at the BSP after its cut: hedge = stake x (max(1.01, price x factor) / BSP - 1).
    ``bsp``: indexed by key."""
    p = pos.copy()
    p["bsp"] = p.key.map(bsp)
    p = p[p.bsp > 1]
    p["price_cut"] = np.maximum(1.01, p.price * p.factor)
    p["hedge"] = p.stake * (p.price_cut / p.bsp - 1.0)
    p["hedge_uncut"] = p.stake * (p.price / p.bsp - 1.0)
    return p


def daily_net(closed: pd.DataFrame, commission: float = COMMISSION) -> pd.DataFrame:
    """Each arm's GBP a day after 2% commission on each market's net win (and the stake)."""
    if closed.empty:
        return pd.DataFrame(columns=["day", "arm", "net", "gross", "staked"])
    mk = closed.groupby(["day", "arm", "market_id"]).agg(h=("hedge", "sum"), staked=("stake", "sum")).reset_index()
    mk["net"] = mk.h - commission * mk.h.clip(lower=0)
    return mk.groupby(["day", "arm"]).agg(net=("net", "sum"), gross=("h", "sum"), staked=("staked", "sum")).reset_index()


def boot_ci(x, draws: int = 2000, seed: int = 7, lo: float = 0.05, hi: float = 0.95) -> tuple[float, float]:
    """A 90% interval for the mean of ``x`` (one value a day), days resampled."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(draws, len(x)))].mean(1)
    return (float(np.quantile(m, lo)), float(np.quantile(m, hi)))


def adverse(sims: pd.DataFrame, bsp: pd.Series, setting: str = "conservative") -> pd.DataFrame:
    """Adverse selection: the CLV at the best back the trader took (back1 at t / BSP - 1), stake-weighted, for the
    orders the resting back filled at all against those it never filled. A filled set with the worse CLV means the
    resting order fills on the horses the market is turning against."""
    s = sims[(sims.setting == setting) & sims.placed].copy()
    s["bsp"] = s.key.map(bsp)
    s = s[(s.bsp > 1) & (pd.to_numeric(s.back1_at_t, errors="coerce") > 1)]
    s["clv_t"] = s.back1_at_t.astype(float) / s.bsp - 1
    s["filled"] = s.matched > EPS
    out = []
    for rule, g in s.groupby("rule"):
        row = {"rule": rule}
        for flag, name in ((True, "filled"), (False, "unfilled")):
            h = g[g.filled == flag]
            row[f"{name}_n"] = int(len(h))
            row[f"{name}_clv"] = round(float((h.clv_t * h.stake).sum() / h.stake.sum()), 4) if len(h) else None
        out.append(row)
    return pd.DataFrame(out)

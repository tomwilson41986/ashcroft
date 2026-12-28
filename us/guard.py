"""The US picks bettor's orders through the desk's risk kernel (reports/us_model_review_1207.md section 5, Limits;
section 8, PR B).

Every order us/bettor.py would send is first an ``Intent`` checked by ``desk.risk.RiskKernel.check``, with the limits
the owner sets in ``desk/strategies/horse_racing/horse-us-picks.json`` ``owner_limits``:

    max_market_worst_case   GBP: the worst case of the bettor's bets on one market together (the kernel's
                            max_market_exposure)
    max_day_loss            GBP: the day's loss, settled plus the worst case still open (the kernel's max_day_loss).
                            The bettor reads no settled P&L during the night, so every bet sent today counts at its
                            worst case (a back loses its stake) until --settle: a conservative stop
    funds_floor             GBP: no bet that takes the account's available funds (getAccountFunds) under it; the
                            funds are read only when this is set and the orders are live (paper money is never
                            short: trading/exchange.py PaperExchange.funds), and a failed read sends nothing
    max_book_age_s          seconds: no bet on a book read longer ago than this (the stale-book block). The age is
                            measured from the start of the pass that read the book (the decision time the bettor
                            logs), so it is never under the book's true age

Each slot is null until the owner fills it, and a null slot binds nothing: with every slot unset, the kernel passes
every order the bettor sends today (tests/test_us_guard.py). What the kernel always enforces still holds: a price on
Betfair's ladder (1.01 to 1000) and a well-formed order. No figure is invented here.

The horse-us-picks registration is a legacy trader, governed from outside the desk's envelope (desk/warden.py), so
the kernel runs in its envelope-free mode (``paper=True``: every check of the strategy's own limits, none of the
DESK_* envelope's or the stage's) on a view of the registration whose limits are the owner's slots above. The
bettor's stake is fixed (STAKE), so an order the kernel would cut is not sent at all: the kernel's minimum stake is
the bettor's stake.

A BSP back carries no price. Its worst case is its stake whatever the price, and its price only raises the outcome
where it wins, so it is checked at Betfair's lowest price (1.01): the conservative reading.

The legacy UK horse trader never imports the desk (tests/test_desk.py); this module is the US bettor's, not that
trader's.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from datetime import datetime, timezone

from desk.registry import LIMIT_FIELDS, OWNER_LIMIT_FIELDS, load
from desk.risk import MIN_PRICE, DeskState, Intent, RiskKernel, Verdict

log = logging.getLogger(__name__)

STRATEGY_ID = "horse-us-picks"
NO_LIMIT = math.inf


def owner_limits(strategy) -> dict:
    """The owner's slots as numbers, None where unset."""
    raw = (strategy.raw.get("owner_limits") or {}) if strategy is not None else {}
    return {k: (None if raw.get(k) is None else float(raw[k])) for k in OWNER_LIMIT_FIELDS}


def kernel_limits(slots: dict, stake: float) -> dict:
    """The kernel's LIMIT_FIELDS from the owner's slots: an unset slot is no limit, and every field the slots do not
    name is no limit (the bettor keeps its own stake, price cap and day ceiling); the minimum is the bettor's stake."""
    lim = {k: NO_LIMIT for k in LIMIT_FIELDS}
    if slots.get("max_market_worst_case") is not None:
        lim["max_market_exposure"] = slots["max_market_worst_case"]
    if slots.get("max_day_loss") is not None:
        lim["max_day_loss"] = slots["max_day_loss"]
    if slots.get("max_book_age_s") is not None:
        lim["max_book_age_s"] = slots["max_book_age_s"]
    lim["min_stake"] = float(stake)
    return lim


class Guard:
    """One night's kernel for the bettor: ``check`` before an order, ``sent`` after one goes on."""

    def __init__(self, strategy, stake: float, funds=None, live: bool = False, clock=None, now=None):
        if strategy is None:
            raise ValueError(f"{STRATEGY_ID} is not in the registry: no order without its limits")
        self.slots = owner_limits(strategy)
        self.stake = float(stake)
        view = replace(strategy, stage="paper", limits=kernel_limits(self.slots, stake))
        self.state = DeskState()
        kw = {"clock": clock} if clock is not None else {}
        self.kernel = RiskKernel([view], envelope=None, state=self.state, paper=True, **kw)
        self.funds = funds                    # a callable returning getAccountFunds' dict, or None
        self.live = bool(live)
        self.now = now or (lambda: datetime.now(timezone.utc))     # the wall clock the book's age is read on

    @property
    def armed(self) -> bool:
        """Whether the owner has set any slot."""
        return any(v is not None for v in self.slots.values())

    def intent(self, market_id: str, selection_id: int, price: float | None, book_age_s: float) -> Intent:
        p = float(price) if price else MIN_PRICE
        return Intent(STRATEGY_ID, str(market_id), int(selection_id), "BACK", p, self.stake, p, float(book_age_s))

    def order(self, market_id: str, selection_id: int, price: float | None, decision: dict | None) -> Intent:
        """The intent of one of the bettor's orders, its book's age from the decision the bettor logged."""
        return self.intent(market_id, selection_id, price, book_age(decision, self.now()))

    def check(self, it: Intent) -> Verdict:
        floor = self.slots.get("funds_floor")
        if floor is not None and self.live:
            got = None
            try:
                got = (self.funds() or {}) if self.funds is not None else None
            except Exception as exc:
                log.warning("funds not read (%s)", exc)
            avail = (got or {}).get("availableToBetBalance")
            if avail is None:
                return Verdict(0, "funds not read: no order under a funds floor")
            self.state.funds_available = float(avail) - floor
        v = self.kernel.check(it)
        if v.ok and v.size + 1e-9 < self.stake:
            return Verdict(0, f"below the stake after limits ({v.reason})")
        return v

    def sent(self, it: Intent) -> None:
        """An order went on: counted at its worst case for the rest of the night."""
        self.state.note_sent(it)
        self.state.record(it, it.size)

    def seed(self, lines, stake: float) -> int:
        """Bets already on today (an earlier run's ledger lines, and Betfair's record the bettor wrote into the
        ledger): each counted once, at its worst case, so a restart does not reopen the day's loss or a market's room.
        ``lines`` are ledger lines (JSON text or dicts). The number counted."""
        n, seen = 0, set()
        for x in lines:
            try:
                rec = json.loads(x) if isinstance(x, (str, bytes)) else dict(x)
            except ValueError:
                continue
            ref, st = rec.get("ref"), str(rec.get("status") or "")
            # NOT PLACED (a lost reply reconciled absent, us/reconcile.py) counts too: absence is Betfair's word a
            # few seconds on, so it is held at its worst case like an unknown order, never undercounted
            if (not st.startswith(("SUCCESS", "PAPER", "UNKNOWN", "NOT PLACED")) or not rec.get("market_id")
                    or ref in seen):
                continue
            seen.add(ref)
            it = replace(self.intent(rec["market_id"], int(rec.get("selection_id") or 0), rec.get("price"), 0.0),
                         size=float(rec.get("stake") or stake))
            self.state.record(it, it.size)
            n += 1
        return n


def from_registry(stake: float, funds=None, live: bool = False) -> Guard:
    """The guard on horse-us-picks as registered; a registry that does not load it stops the bettor before any
    order (fails safe)."""
    strategies, errs = load()
    s = next((x for x in strategies if x.id == STRATEGY_ID), None)
    if s is None:
        raise SystemExit(f"{STRATEGY_ID} not loaded from the registry ({errs[:3]}): no order")
    return Guard(s, stake, funds=funds, live=live)


def book_age(decision: dict | None, now: datetime | None = None) -> float:
    """Seconds since the pass that read the book began (the bettor's decision_time_utc, whole seconds, so never under
    the true age). Unknown is infinite: refused only where the owner set max_book_age_s."""
    t = (decision or {}).get("decision_time_utc")
    if not t:
        return NO_LIMIT
    try:
        at = datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return NO_LIMIT
    return max(((now or datetime.now(timezone.utc)) - at).total_seconds(), 0.0)

"""horse-lay-book on the exchange: the lay book's trader, on paper unless every one of the owner's switches is set.

The owner, 25 Dec 2026: "Go live with; Horse lay book". The stakes are still the owner's to set, so this ships OFF.

The choices are ``desk/algos/lay_book.py`` LayBook, unchanged, on the live horse trader's own inputs (the day's served
predictions, trading/config_live.json, the closing model fitted without volume) and window (05:15-10:00 UK, 15 minutes
before the off at the latest, GB/IE WIN). Every lay goes through ``desk/risk.py`` RiskKernel. The closing back does not,
by design: it only takes risk off, so no limit, stop or order rate may hold it back.

An order is a LAY, LIMIT, FILL_OR_KILL at the plan's limit. Each fill is closed at once by a BACK at the Betfair SP
(MARKET_ON_CLOSE) for the matched stake: lay S at L, back S at the BSP, so it pays S x (BSP - L) if the horse wins and
nothing if it loses (before commission).

**That is not the position the registered test scores.** The gate's figure (research/arms/core.py score_side
result_reduced) pays every lay S x (1 - L / BSP) whether the horse wins or loses: a fully greened close, which needs a
back of S x L / BSP and so a stake nobody knows until the SP is made. The two have the same mean only if a horse wins
1 / BSP of the time. The daily swings here are larger and ride on a few winners, so the test's interval, deflated
Sharpe and share of days up do not carry over. The settlement writes both figures each day (``net``, what this trader
makes, and ``registered_result_reduced``).

Real orders need all of these; anything missing or malformed means paper:
    --live and LAY_BOOK_LIVE=yes
    LAY_BOOK_LIABILITY        GBP at risk a horse, every fill together, at most the registered 400
    LAY_BOOK_DAY_LIABILITY    GBP of lay liability a day, at most the registered 4,000
    LAY_BOOK_DAILY_LOSS       GBP: settled loss plus the full liability of every open lay never passes it
    LAY_BOOK_FUNDS_RESERVE    GBP of the account's available funds left for the live back trader (0 is an answer)
    DESK_*                    the desk's envelope, all six (desk/envelope.py): CLAUDE.md, "unset means paper only"
    "stage": "pilot" in desk/strategies/horse_racing/horse-lay-book.json (it ships as "paper"), with the ``approved``
    block naming that stage and who approved it, when and in what words
The kernel runs with ``paper=False`` on real orders, under the tighter of the owner's figures and the desk's envelope
field by field (``Limits.envelope``), so it refuses every order while the stage is not a money stage. **After the
owner's yes the one file to change is that registry entry** (stage and approved); the rest are repository variables.

Stakes under the registered GBP400: LayBook's stake floor (GBP15) and stake cap (GBP200) are scaled by liability / 400,
so the book is the registered one in miniature. Unscaled, the floor alone would put GBP285 at risk on a 20.0 lay
(15 x 19) whatever the owner's figure. Betfair's GBP2 is not scaled and never rounded up to: a horse whose stake would
be under it is dropped (under GBP38 at risk, that begins below 20.0: 2 x 19). Two things the registered replay did
not do: the per-horse figure is a hard cap here (the replay sizes a top-up by stake, and its limit walks up the ladder,
so a horse could pass 400), and the funds must cover the lay's liability and the closing back's stake together.

Safety:
  * Betfair's own record is read each minute (orders under ``dlb<mmdd>``) and the positions, top-ups and liability are
    rebuilt from it before any new order; a read that fails means no order that minute.
  * A lost or unclear reply is settled by that record, as trading/exchange.py LiveExchange does. An order that cannot
    be found after an unclear reply is UNKNOWN: no new lay for the rest of the day. A lay is never sent twice. A closing
    back is sent again only once Betfair's record, read each minute, has not shown it for five minutes.
  * A refused close is sent again each minute to the off, with an alarm, and no new lay goes on until it is in.
  * A cancelled run finishes the lay and its close it is in, then stops and names whatever it leaves open.
  * A horse the live back trader (``ash``) holds a back on is never laid.
  * The S3 objects desk/STOP, trading/STOP and lay_book/STOP stop new lays, and so does one that cannot be read. They
    never stop a closing back.
Records: s3://$ULTRA_BETTING_S3_BUCKET/lay_book/<live|paper>/<day>/ledger.csv and summary.json (summary_close.json from
the close step, alarm.json if any).

    python -m desk.live_lay_book --trade [--live] [--release-utc 07:45]
    python -m desk.live_lay_book --close --live      # send again any closing back an earlier session left refused
    python -m desk.live_lay_book --settle            # yesterday and today, live and paper, whichever has a ledger
    python -m desk.live_lay_book --check-switches    # exit 0 only if real orders are allowed; prints why not
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import signal
import sys
import threading
import time as _time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from desk import envelope as desk_envelope
from desk import registry
from desk.account import Position
from desk.algos.lay_book import LayBook
from desk.envelope import Envelope
from desk.risk import DeskState, RiskKernel
from desk.session import DeskSession
from desk.strategy import MarketView
from trading.exchange import Fill, LiveExchange, PaperExchange, _floor2, uk_day_window
from trading.session import _hhmm, _settled_price, _uk

log = logging.getLogger("desk.live_lay_book")

STRATEGY = "horse-lay-book"
REF_PREFIX = "dlb"                     # desk/strategies/horse_racing/horse-lay-book.json order_ref_prefix
LIVE_TRADER_PREFIX = "ash"
PREFIX = "lay_book"
SWITCH = "LAY_BOOK_LIVE"
STOP_KEYS = ("desk/STOP", "trading/STOP", "lay_book/STOP")
CONFIG = "trading/config_live.json"
# The smallest back at the SP sent. The repository's figure for it (greyhound/early_lay.py, quote_mid.py min_sp_back);
# not verified against Betfair (us/bettor.py sp_instruction says so too). Every fill is at least this, so each can be
# closed; were Betfair's minimum higher, the close is refused, the alarm goes and no more lays follow.
MIN_SP_BACK = 2.0
LAST_LAY_BEFORE_RELEASE = timedelta(minutes=10)      # time to send a refused close again before the runner is given up
RESEND_AFTER = timedelta(minutes=5)    # a closing back of unknown state is sent again once Betfair's record has not
RESEND_READS = 3                       # shown it for this long, over at least this many reads
RETRY_WAITS = (5, 15, 30, 60, 120, 300)              # s between tries to start; the last repeats (the login is shared)
LEDGER_RETRY_WAIT = 5.0                # s between tries to read the ledger
RETRY_FOR = timedelta(minutes=10)      # how long to try when no open lay is known of
LEDGER_BACKED = "the live back trader holds a back on it"
RESEARCH_LEDGER = Path(__file__).resolve().parents[1] / "reports" / "research_ledger.jsonl"
UNREAD_ALARM = 3                       # Betfair's record unread this many minutes in a row: an alarm
LEDGER_FIELDS = ["ts", "mode", "event", "market_id", "venue", "off", "selection_id", "runner", "side", "ref", "bet_id",
                 "price", "best_price", "asked", "matched", "avg_price", "liability", "ev", "model_price", "reason",
                 "status", "error", "bsp", "clv", "result", "pnl_lay", "pnl_back", "pnl", "commission"]


# ------------------------------------------------------------------------------------------------- the owner's limits

@dataclass(frozen=True)
class Limits:
    """The owner's four figures. No default anywhere: ``limits_from_env`` returns None if one is missing."""
    liability: float
    day_liability: float
    daily_loss: float
    reserve: float

    def envelope(self, desk: Envelope | None = None) -> Envelope:
        """The kernel's envelope: these figures, each cut to horse racing's part of the desk's own envelope where that
        is tighter (``desk``; None only on paper). The pilot budget is in stakes and a lay's stake passes its liability
        only under 2.0, so the day's liability is the tighter reading of both."""
        e = Envelope(bankroll=self.day_liability, daily_loss=self.daily_loss, sport_share={"horse_racing": 1.0},
                     reserve=self.reserve, pilot_budget=self.day_liability,
                     max_market_exposure=min(self.day_liability, self.daily_loss))
        if desk is None:
            return e
        return replace(e, bankroll=min(e.bankroll, desk.sport_bankroll("horse_racing")),
                       daily_loss=min(e.daily_loss, desk.sport_daily_loss("horse_racing")),
                       reserve=max(e.reserve, desk.reserve), pilot_budget=min(e.pilot_budget, desk.pilot_budget),
                       max_market_exposure=min(e.max_market_exposure, desk.max_market_exposure))

    def params(self, registered: dict) -> dict:
        """The registered parameters at the owner's size: the floor and the cap scaled with the liability."""
        k = self.liability / registered["liability"]
        return {**registered, "liability": self.liability, "day_liability": self.day_liability,
                "stake_floor": registered["stake_floor"] * k, "max_stake": registered["max_stake"] * k}


LIMIT_VARS = {"liability": "LAY_BOOK_LIABILITY", "day_liability": "LAY_BOOK_DAY_LIABILITY",
              "daily_loss": "LAY_BOOK_DAILY_LOSS", "reserve": "LAY_BOOK_FUNDS_RESERVE"}


def limits_from_env(env=None, registered: dict | None = None) -> tuple[Limits | None, str]:
    """The owner's limits and "", or None and what is wrong with them."""
    env = os.environ if env is None else env
    registered = registered or strategy().params
    raw = {k: str(env.get(v) or "").strip() for k, v in LIMIT_VARS.items()}
    unset = [LIMIT_VARS[k] for k, v in raw.items() if not v]
    if unset:
        return None, "unset: " + ", ".join(unset)
    vals = {}
    for k, v in raw.items():
        try:
            x = float(v)
        except ValueError:
            x = float("nan")
        if not math.isfinite(x) or x < 0 or (x == 0 and k != "reserve"):
            return None, f"malformed: {LIMIT_VARS[k]}"
        vals[k] = x
    for k in ("liability", "day_liability"):
        if vals[k] > registered[k]:
            return None, f"{LIMIT_VARS[k]} is over the registered GBP{registered[k]:g}"
    for k in ("day_liability", "daily_loss"):
        if vals[k] < vals["liability"]:
            return None, f"{LIMIT_VARS[k]} is under {LIMIT_VARS['liability']}: no lay could go on"
    return Limits(**vals), ""


def strategy() -> registry.Strategy:
    found = [s for s in registry.load()[0] if s.id == STRATEGY]
    if not found:
        raise SystemExit(f"{STRATEGY} is not in the registry, or its entry has an error")
    s = found[0]
    if s.order_ref_prefix != REF_PREFIX or REF_PREFIX.startswith(LIVE_TRADER_PREFIX):
        raise SystemExit(f"{STRATEGY}: the registry's prefix {s.order_ref_prefix!r} is not {REF_PREFIX!r}")
    return s


def real_orders(env=None, reg: registry.Strategy | None = None) -> tuple[bool, str]:
    """Whether real orders are allowed, and if not why: the switch, the four limits, the desk's envelope, the stage
    and the approval of that stage."""
    env = os.environ if env is None else env
    reg = reg or strategy()
    if str(env.get(SWITCH, "")).strip().lower() != "yes":
        return False, f"{SWITCH} is not yes"
    lim, why = limits_from_env(env, reg.params)
    if lim is None:
        return False, f"the owner's limits, {why}"
    if reg.stage not in registry.MONEY_STAGES:
        return False, f"the registry holds {reg.id} at stage {reg.stage}, not pilot ({gate_status(reg)})"
    a = reg.approved or {}
    if a.get("stage") != reg.stage or not all(str(a.get(k) or "").strip() for k in ("by", "on", "source")):
        return False, (f"the registry's approval is for stage {a.get('stage')}, not {reg.stage}, or does not say who, "
                       f"when and in what words ({gate_status(reg)})")
    desk, why = desk_envelope.from_env(env)
    if desk is None:
        return False, why
    e = lim.envelope(desk)
    if min(e.bankroll, e.daily_loss, e.pilot_budget, e.max_market_exposure) <= 0:
        return False, "the DESK_* envelope leaves horse racing nothing"
    return True, ""


def gate_status(reg: registry.Strategy, path: Path | None = None) -> str:
    """What the research ledger says of the strategy's registered reading: its verdict, or that there is none. For the
    owner to see; the decision is his, so it does not hold orders back by itself."""
    found = None
    try:
        for line in (path or RESEARCH_LEDGER).read_text().splitlines():
            if str(reg.ledger_tag) not in line:
                continue
            d = json.loads(line)
            if d.get("tag") == reg.ledger_tag and (d.get("result") or d.get("verdict")):
                found = d
    except (OSError, ValueError) as exc:
        return f"gate {reg.ledger_tag}: the research ledger could not be read ({type(exc).__name__})"
    if found is None:
        return f"gate {reg.ledger_tag}: no reading in the research ledger"
    return f"gate {reg.ledger_tag}: read {found.get('when')}, {str(found.get('verdict') or found.get('result'))[:160]}"


# ------------------------------------------------------------------------------------------------------ the exchanges

class LiveLayExchange(LiveExchange):
    """LiveExchange with the two orders of this book. Each order has a reference of its own, so a lost reply is
    settled by exactly the order it was for."""

    def lay(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0) -> Fill:
        size = _floor2(size)
        fill = Fill(market_id=market_id, selection_id=int(selection_id), side="LAY", order_type="LIMIT",
                    price=float(price), size=size)
        return self._send(fill, ref, {"orderType": "LIMIT", "limitOrder": {
            "size": size, "price": float(price), "persistenceType": "LAPSE", "timeInForce": "FILL_OR_KILL",
            "minFillSize": _floor2(min(min_fill, size))}})

    def back_at_sp(self, market_id, selection_id, stake, ref) -> Fill:
        """A back at the Betfair SP: for a back, ``liability`` is the stake."""
        stake = _floor2(stake)
        fill = Fill(market_id=market_id, selection_id=int(selection_id), side="BACK", order_type="MARKET_ON_CLOSE",
                    price=0.0, size=stake)
        return self._send(fill, ref, {"orderType": "MARKET_ON_CLOSE", "marketOnCloseOrder": {"liability": stake}})

    def _send(self, fill: Fill, ref: str, order: dict) -> Fill:
        limit = fill.order_type == "LIMIT"
        reply = self._place(fill.market_id, {"selectionId": fill.selection_id, "handicap": 0, "side": fill.side,
                                             "customerOrderRef": ref[:32], **order}, ref)
        if reply is None:
            return self._confirm(fill, ref, answered=False)
        rep, ok = self._report(reply)
        # "BACK" there means "a fill-or-kill Betfair says expired unmatched is an answer": true of this lay too
        if self._answered(reply, rep, "BACK" if limit else "") == "LOST":
            log.error("placeOrders %s %s: reply %s / %s; asking Betfair what was placed", fill.market_id, ref,
                      reply.get("status"), rep.get("status"))
            return self._confirm(fill, ref, answered=True)
        fill.bet_id = str(rep.get("betId") or "")
        if fill.bet_id:
            self._known().add(fill.bet_id)
        matched = _floor2(rep.get("sizeMatched") or 0.0)
        if ok and not limit:
            fill.status = "PENDING"                            # matched at the off, at the Betfair SP
        elif ok and matched > 0:
            fill.matched, fill.status = matched, "SUCCESS"
            fill.avg_price = float(rep.get("averagePriceMatched") or fill.price)
        else:
            fill.status = "FAILURE"
            fill.error = self._reason(reply, rep, str(rep.get("orderStatus") or "NOT_MATCHED") if limit else "FAILURE")
        return fill

    def _confirm(self, fill: Fill, ref: str, answered: bool) -> Fill:
        """What Betfair holds under the reference, read again for up to 15 s. Nothing there: after an unclear reply
        (``answered``) UNKNOWN, since Betfair had the order; after no reply at all FAILURE, as LiveExchange. If such an
        order does turn up later, the session's own read of the record each minute takes it up and closes it."""
        limit, waits = fill.order_type == "LIMIT", list(self._reread())
        while True:
            try:
                got = [o for o in self.orders([fill.market_id], [ref[:32]])
                       if o.get("side") == fill.side and int(o.get("selectionId", 0)) == fill.selection_id
                       and (not limit or float(o.get("sizeMatched") or 0) > 0)]
            except Exception as exc:
                fill.status, fill.error = "UNKNOWN", f"no reply, and the orders could not be read: {exc}"[:200]
                return fill
            if got or not waits:
                break
            _time.sleep(waits.pop(0))
        if len(got) == 1:
            o = got[0]
            fill.bet_id = str(o.get("betId") or "")
            self._known().add(fill.bet_id)
            fill.error = "reply lost; confirmed from Betfair's orders"
            if limit:
                fill.matched, fill.status = _floor2(o["sizeMatched"]), "SUCCESS"
                fill.avg_price = float(o.get("averagePriceMatched") or fill.price)
            else:
                fill.status = "PENDING"
        elif got:
            fill.status, fill.error = "UNKNOWN", f"reply lost; {len(got)} orders under one reference"
        elif answered:
            fill.status, fill.error = "UNKNOWN", "reply unclear (TIMEOUT or no status); no order found yet"
        else:
            fill.status, fill.error = "FAILURE", "reply lost; no order found under the reference"
        return fill


class PaperLayExchange(PaperExchange):
    """Paper: a lay fills against the book last read (as research/arms/core.py ReplayExchange fills it) and what it
    took stays taken, since the real offer is still in the next book; the back at the SP is held for the settlement."""

    def __init__(self, data, bank: float = 1000.0):
        super().__init__(data, bank)
        self.taken: dict = defaultdict(float)

    def books(self, market_ids, with_sp: bool = False) -> dict:
        got = super().books(market_ids, with_sp)
        for mid, b in got.items():
            for sid, q in b.runners.items():
                left = [(p, round(s - self.taken.get((mid, sid, round(p, 2)), 0.0), 2)) for p, s in q.lay]
                q.lay = [(p, s) for p, s in left if s > 0.01]
        return got

    def lay(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0) -> Fill:
        fill = Fill(market_id=market_id, selection_id=int(selection_id), side="LAY", order_type="LIMIT",
                    price=float(price), size=round(float(size), 2), bet_id=f"paper-{ref}")
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        if not book or book.status != "OPEN" or book.inplay or q is None or q.status != "ACTIVE":
            fill.status, fill.error = "FAILURE", "MARKET_NOT_OPEN_FOR_BETTING"
            return fill
        left, cost, got, takes = fill.size, 0.0, 0.0, []
        for p, s in q.lay:                                      # best (lowest) first
            if p - 1e-9 > price or left <= 0:
                break
            take = min(s, left)
            got, cost, left = got + take, cost + take * p, left - take
            takes.append((p, take))
        if got + 1e-9 < min(min_fill, fill.size):
            fill.status, fill.error = "FAILURE", "NOT_MATCHED"
            return fill
        for p, take in takes:
            self.taken[(market_id, int(selection_id), round(float(p), 2))] += take
        fill.matched, fill.avg_price, fill.status = round(got, 2), round(cost / got, 4), "SUCCESS"
        return fill

    def back_at_sp(self, market_id, selection_id, stake, ref) -> Fill:
        return Fill(market_id=market_id, selection_id=int(selection_id), side="BACK", order_type="MARKET_ON_CLOSE",
                    price=0.0, size=_floor2(stake), bet_id=f"paper-{ref}", status="PENDING")


# --------------------------------------------------------------------------------------------------------- S3, STOP

class Store:
    """The trader's bucket. ``get`` and ``exists`` say None / False only when S3 says there is no such object; any
    other error is raised, never read as "not there"."""

    def __init__(self, s3=None):
        if s3 is None:
            import boto3
            s3 = boto3.client("s3")
        self.s3 = s3
        self.bucket = os.getenv("ULTRA_BETTING_S3_BUCKET") or "ashcroft"
        # the warden writes a desk strategy's STOP to the capture bucket (desk/warden.py bucket_for): both are read
        self.stop_buckets = tuple(dict.fromkeys((self.bucket, os.getenv("CAPTURE_BUCKET") or self.bucket)))

    def get(self, key: str) -> bytes | None:
        from auto_trade import _missing
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except Exception as exc:
            if _missing(exc):
                return None
            raise

    def put(self, key: str, body: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body)

    def exists(self, key: str) -> bool:
        from auto_trade import _missing
        for b in self.stop_buckets:
            try:
                self.s3.head_object(Bucket=b, Key=key)
                return True
            except Exception as exc:
                if not _missing(exc):
                    raise
        return False


def stop_switch(store, keys=STOP_KEYS, every: float = 10.0, clock=_time.monotonic):
    """Why new lays are stopped ("" when they are not), read at most every ``every`` seconds. Fails safe: a switch
    that cannot be read counts as set for as long as it cannot be read."""
    state = {"at": None, "why": ""}

    def check() -> str:
        now = clock()
        if state["at"] is not None and now - state["at"] < every:
            return state["why"]
        state["at"], state["why"] = now, ""
        for k in keys:
            try:
                if store.exists(k):
                    state["why"] = f"{k} is set"
            except Exception as exc:
                state["why"] = f"{k} could not be read ({type(exc).__name__})"
            if state["why"]:
                break
        return state["why"]
    return check


def key_for(mode: str, day: date, name: str) -> str:
    return f"{PREFIX}/{mode}/{day:%Y-%m-%d}/{name}"


def send_email(subject: str, html: str) -> None:
    """Sent as the other traders send theirs; a failed email never costs the trading."""
    try:
        from ultra_betting.reporting.daily_report import send_email_report
        send_email_report(html, subject=subject)
    except Exception as exc:
        log.warning("email not sent: %s", exc)


def notify(subject: str, text: str) -> None:
    """An alarm to the owner, off the trading thread: a slow mail server must not hold up a closing back."""
    threading.Thread(target=send_email, args=(subject, f"<p>{text}</p>")).start()


# ------------------------------------------------------------------------------------------------------- the session

def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def _sp_back_size(o: dict) -> float | None:
    """The stake of a back at the SP on Betfair's current orders; None when the record names no size at all (which
    must never read as "no close": the horse would be closed twice)."""
    for v in (o.get("bspLiability"), o.get("sizeMatched"), o.get("sizeRemaining"),
              (o.get("priceSize") or {}).get("size")):
        if _f(v) > 0:
            return max(0.0, _f(v) - _f(o.get("sizeCancelled")) - _f(o.get("sizeLapsed")) - _f(o.get("sizeVoided")))
    gone = _f(o.get("sizeCancelled")) + _f(o.get("sizeLapsed")) + _f(o.get("sizeVoided"))
    return 0.0 if gone > 0 else None


def _ref_n(ref) -> int:
    tail = str(ref or "").rsplit("-", 1)[-1].rstrip("c")
    return int(tail) if tail.isdigit() else 0


class LayBookSession(DeskSession):
    """One day. ``x`` is a LiveLayExchange (real) or a PaperLayExchange; ``reg`` the registry entry; ``limits`` the
    owner's, or None (paper at the registered size). ``self.lays`` and ``self.closes`` hold every order by bet id:
    Betfair's record is merged into them each minute and every tally is counted from them."""

    def __init__(self, x, predictions, cfg, day, *, reg, limits: Limits | None = None, stop=lambda: "",
                 desk: Envelope | None = None, live_backs=lambda: set(), put=None, alert=notify,
                 release: datetime | None = None, **k):
        params = limits.params(reg.params) if limits else reg.params
        self.algo = LayBook(**params)
        envelope = limits.envelope(desk) if limits else None
        super().__init__(x, predictions, cfg, day, policy={"algos": [self.algo], "registry": [reg],
                                                           "envelope": envelope}, **k)
        self.real = self.mode == "live"
        if self.real and (limits is None or desk is None or reg.stage not in registry.MONEY_STAGES):
            raise ValueError("real orders need the owner's limits, the desk's envelope and a money stage")
        self.reg, self.limits, self.stop, self.put, self.alert = reg, limits, stop, put, alert
        self.kernel = RiskKernel([reg], envelope, state=DeskState(), paper=not self.real,
                                 clock=lambda: self.clock().timestamp())
        self.read_live_backs, self.release = live_backs, release
        self.lays: dict[str, dict] = {}
        self.closes: dict[str, dict] = {}
        self.rows: list[dict] = []
        self.live_backs: set = set()                     # (market, selection) the live back trader holds a back on
        self.blocked: set = set()                        # horses not laid for that
        self.close_unknown: dict = {}                    # horse -> its close of unknown state: ref, since, reads
        self.size_unread: set = set()                    # horses with a close on Betfair whose stake is not said
        self.booked: set = set()                         # references of the orders the ledger holds
        self.void: set = set()                           # horses Betfair says were withdrawn
        self.refused: dict = {}                          # horse -> closes refused so far
        self.halted = ""                                 # no new lay for the rest of the day, and why
        self.alarms: list[str] = []
        self.sent_now = self.alarms_now = 0              # by this session, not one it was restored from
        self.interrupted, self._busy = "", 0
        self.said: set = set()
        self.unread = 0
        self.settled_net = 0.0
        self.ledger_name = "ledger.csv"
        at = self.clock()                                # references count on from the second of the day: a restart
        self._n = at.hour * 3600 + at.minute * 60 + at.second      # never uses one an unrecorded order may carry
        self._cleared_read = False

    # ---------------------------------------------------------------------------------------------- the record
    def row(self, now, event: str, mid: str, sid: int, **kw) -> dict:
        m = self.markets.get(mid)
        r = {"ts": self._ts(now), "mode": self.mode, "event": event, "market_id": mid, "selection_id": sid,
             "venue": m.venue if m else "", "off": _uk(m.start).strftime("%H:%M") if m else "",
             "runner": (m.runners.get(sid, "") if m else ""), **kw}
        self.rows.append(r)
        self._book(r)
        return r

    def _book(self, r: dict) -> None:
        if r.get("event") in ("lay", "close", "sync") and r.get("status") != "UNKNOWN" and r.get("bet_id"):
            self.booked.add(str(r.get("ref") or "")[:32])

    def note(self, now, event: str, mid: str, sid: int, reason: str, **kw) -> None:
        """A row once for each horse and reason, not one a minute."""
        if (event, mid, sid, reason) not in self.said:
            self.said.add((event, mid, sid, reason))
            self.row(now, event, mid, sid, reason=reason, **kw)

    def alarm(self, now, kind: str, text: str, mid: str = "", sid: int = 0, direct: bool = False) -> None:
        """``direct``: the session is ending, so the email is sent here and not on a thread."""
        if (kind, mid, sid) in self.said:
            return
        self.said.add((kind, mid, sid))
        self.alarms.append(text)
        self.alarms_now += 1
        log.error("ALARM %s", text)
        print(f"::error::lay book ({self.mode}): {text}", flush=True)
        self.row(now, "alarm", mid, sid, reason=kind, error=text)
        if self.put is not None:
            try:
                self.put("alarm.json", json.dumps(self.alarms, indent=1).encode())
            except Exception as exc:
                log.warning("alarm not written to S3: %s", exc)
        subject = f"Lay book ALARM {self.day} ({self.mode}): {kind}"
        if direct:
            self.flush()                                 # the record first: the mail server may be slow
        if direct and self.alert is notify:
            send_email(subject, f"<p>{text}</p>")
        else:
            self.alert(subject, text)

    @contextmanager
    def _whole(self):
        """An order and what must follow it (a lay's close, the ledger row) finish together: a run cancelled here
        stops at the end of it."""
        self._busy += 1
        try:
            yield
        finally:
            self._busy -= 1
            if self.interrupted and not self._busy:
                raise SystemExit(self.interrupted)

    def interrupt(self, why: str) -> None:
        """A cancelled run: at once when no order is in hand, else after it. A second signal changes nothing: the
        session is already on its way out, writing what it has."""
        if self.interrupted:
            return
        self.interrupted = why
        if not self._busy:
            raise SystemExit(why)

    def flush(self) -> None:
        if self.put is None:
            return
        try:
            self.put(self.ledger_name, ledger_bytes(self.rows))
        except Exception as exc:                         # the next flush tries again
            log.warning("ledger not copied to S3: %s", exc)

    def restore(self, rows: list[dict]) -> None:
        """An earlier session of the day, from its ledger. Live, only what Betfair cannot say: an order of unknown
        state keeps the day stopped, and the horses not laid and the alarms so far are kept for the summary. On paper
        the ledger is the record."""
        self.rows = list(rows)
        unknown = {str(r.get("ref"))[:32] for r in unknown_orders(rows)}
        for r in rows:
            mid, sid = str(r.get("market_id") or ""), int(_f(r.get("selection_id")))
            self._n = max(self._n, _ref_n(r.get("ref")))
            self._book(r)
            if r.get("status") == "UNKNOWN":
                self.halted = self.halted or f"an order of unknown state earlier today ({r.get('ref')})"
                if r.get("event") == "close" and str(r.get("ref"))[:32] in unknown:
                    self.close_unknown[(mid, sid)] = {"ref": str(r.get("ref")), "since": None, "reads": 0}
            if r.get("event") in ("skip", "refused", "stopped"):
                self.said.add((r["event"], mid, sid, r.get("reason")))
                if r.get("reason") == LEDGER_BACKED:
                    self.blocked.add((mid, sid))
            elif r.get("event") == "alarm":
                self.alarms.append(str(r.get("error") or r.get("reason")))
            o = {"mid": mid, "sid": sid, "ref": r.get("ref"), "ts": r.get("ts"), "settled": False}
            if self.real or not r.get("bet_id"):
                continue
            if r.get("event") == "lay" and _f(r.get("matched")) > 0:
                self.lays[r["bet_id"]] = {**o, "size": _f(r["matched"]), "price": _f(r["avg_price"])}
            elif r.get("event") == "close" and r.get("status") == "PENDING":
                self.closes[r["bet_id"]] = {**o, "size": _f(r["asked"])}

    # ----------------------------------------------------------------------------------------- Betfair's record
    def reconcile(self, now) -> bool:
        """Every tally from the orders. Live, Betfair's record is read first; False when it could not be (then
        nothing is sent). An order the session does not know of is taken up; one it knows is never forgotten."""
        ok = True
        try:
            if self.real:
                self._read_betfair(now)
            else:
                self.live_backs = self.read_live_backs()
            self.unread = 0
        except Exception as exc:
            ok = False
            self.unread += 1
            log.warning("the record of the orders was not read (%d in a row): %s", self.unread, str(exc)[:200])
            if self.unread == UNREAD_ALARM:
                self.alarm(now, "record unread", f"the record of the orders could not be read {self.unread} minutes "
                                                 f"running: no order is sent until it is ({str(exc)[:120]})")
        self._tally()
        return ok

    def _read_betfair(self, now) -> None:
        mids = sorted(set(self.markets) | {o["mid"] for o in self.lays.values()}
                      | {str(r["market_id"]) for r in self.rows if r.get("market_id")})
        if not mids:
            return
        mine = f"{REF_PREFIX}{self.day:%m%d}"
        orders = self.x.orders(mids)
        ours = [o for o in orders if str(o.get("customerOrderRef") or "").startswith(mine)]
        backs = {(str(o["marketId"]), int(o["selectionId"])) for o in orders
                 if str(o.get("customerOrderRef") or "").startswith(LIVE_TRADER_PREFIX) and o.get("side") == "BACK"
                 and _f(o.get("sizeMatched")) > 0}
        seen = {str(o.get("betId")) for o in ours}
        cleared = []
        if not self._cleared_read or any(b not in seen and not o["settled"] for b, o in self.lays.items()):
            cleared = [o for o in self.x.cleared(mids) if str(o.get("customerOrderRef") or "").startswith(mine)]
            self._cleared_read = True
        self.live_backs |= backs                         # a back since settled still counts for the day
        self.x.note_orders(ours + cleared)
        for o in ours + cleared:
            settled = "sizeSettled" in o or "profit" in o
            bet, side = str(o["betId"]), o.get("side")
            mid, sid, ref = str(o["marketId"]), int(o["selectionId"]), str(o.get("customerOrderRef"))
            self._n = max(self._n, _ref_n(ref))
            base = {"mid": mid, "sid": sid, "ref": ref, "ts": self._ts(now), "settled": settled,
                    "profit": _f(o.get("profit"))}
            if side == "LAY":
                size = _f(o.get("sizeSettled")) if settled else _f(o.get("sizeMatched"))
                price = _f(o.get("priceMatched")) if settled else _f(o.get("averagePriceMatched"))
                if size <= 0 and bet not in self.lays:
                    continue
                self.lays.pop(ref, None)                 # booked under its reference when the reply gave no bet id
                if bet not in self.lays and ref[:32] not in self.booked:
                    self.row(now, "sync", mid, sid, side="LAY", ref=ref, bet_id=bet, matched=size, avg_price=price,
                             status="SUCCESS", error="from Betfair's record: this session did not place it")
                self.lays[bet] = {**base, "size": size, "price": price or self.lays.get(bet, {}).get("price", 0.0)}
            elif side == "BACK":
                size = _f(o.get("sizeSettled")) if settled else _sp_back_size(o)
                if size is None:                         # a close is there, its stake is not said: never a second one
                    size = self.closes.get(bet, {}).get("size")
                    if size is None:
                        self.size_unread.add((mid, sid))
                        self.alarm(now, "close size unread", f"Betfair holds a closing back on {mid} {sid} without its "
                                                             "stake: check it by hand", mid, sid)
                        size = 0.0
                if size > 0:
                    self.size_unread.discard((mid, sid))
                self.closes.pop(ref, None)
                if size > 0 and ref[:32] not in self.booked:
                    self.row(now, "sync", mid, sid, side="BACK", ref=ref, bet_id=bet, asked=size, status="PENDING",
                             error="from Betfair's record: a closing back this ledger did not hold")
                self.closes[bet] = {**base, "size": size}
        self._read_unknown(now, {str(o.get("customerOrderRef"))[:32] for o in ours + cleared})

    def _read_unknown(self, now, refs: set) -> None:
        """The closes of unknown state against the record just read. On it: settled. Not on it for RESEND_AFTER, over
        RESEND_READS reads, this one included: Betfair never took it, and the step sends it again now. The day stays
        stopped for new lays either way."""
        for key, u in list(self.close_unknown.items()):
            u["reads"] += 1
            u["since"] = u["since"] or now
            if u["ref"][:32] in refs:
                why = "on Betfair's record"
            elif u["reads"] >= RESEND_READS and now - u["since"] >= RESEND_AFTER:
                why = f"not on Betfair's record in {u['reads']} reads over {RESEND_AFTER.seconds // 60} minutes"
            else:
                continue
            del self.close_unknown[key]
            self.said.discard(("close unknown", *key))
            self.row(now, "resolved", *key, ref=u["ref"], reason=f"the closing back of unknown state is {why}")

    def _tally(self) -> None:
        """Every figure from the orders. Under the owner's limits a lay wins nothing: its close pays the same stake
        out when the horse loses, so one lay's stake is no cover for another horse's liability in the race. With no
        limits (paper at the registered size) the kernel's own positions stand, as in the registered replay."""
        a, st = self.algo, self.kernel.state
        a.matched, a.fills, a.day_liability_used = {}, {}, 0.0
        turnover, open_, by_market = 0.0, [], defaultdict(float)
        for o in self.lays.values():
            if o["size"] <= 0:
                continue
            key, liab = (o["mid"], o["sid"]), o["size"] * (o["price"] - 1.0)
            a.matched[key] = a.matched.get(key, 0.0) + o["size"]
            a.fills[key] = a.fills.get(key, 0) + 1
            a.day_liability_used += liab
            turnover += o["size"]
            if not o["settled"]:
                open_.append(Position(o["mid"], o["sid"], if_wins=-liab,
                                      if_loses=0.0 if self.limits else o["size"]))
        for o in [*self.lays.values(), *self.closes.values()]:
            if o["settled"]:
                by_market[o["mid"]] += o.get("profit", 0.0)
        self.settled_net = sum(v - self.cfg.commission * max(v, 0.0) for v in by_market.values())
        st.turnover[self.reg.id], st.positions[self.reg.id] = turnover, open_
        st.settled[self.reg.id] = self.settled_net

    def held_liability(self, key) -> float:
        return sum(o["size"] * (o["price"] - 1.0) for o in self.lays.values() if (o["mid"], o["sid"]) == key)

    def open_liability(self) -> float:
        return sum(o["size"] * (o["price"] - 1.0) for o in self.lays.values() if not o["settled"])

    def unclosed(self) -> dict:
        """(market, selection) -> the matched lay stake with no closing back against it."""
        need: dict = defaultdict(float)
        for o in self.lays.values():
            if not o["settled"]:
                need[(o["mid"], o["sid"])] += o["size"]
        for o in self.closes.values():
            if not o["settled"]:
                need[(o["mid"], o["sid"])] -= o["size"]
        return {k: round(v, 2) for k, v in need.items() if v > 0.005 and k not in self.void}

    def to_close(self, now) -> dict:
        """The unclosed lays a back at the SP can still close: before the off, big enough, state known."""
        return {k: v for k, v in self.unclosed().items() if v >= MIN_SP_BACK and k not in self.close_unknown
                and k not in self.size_unread and self._before_off(k[0], now)}

    def _before_off(self, mid, now) -> bool:
        return mid not in self.markets or self.markets[mid].start > now

    def awaited(self, now) -> set:
        """The horses whose close of unknown state may still have to be sent again."""
        open_ = self.unclosed()
        return {k for k in self.close_unknown if k in open_ and self._before_off(k[0], now)}

    # ---------------------------------------------------------------------------------------------- the orders
    def close(self, key, stake: float, now) -> None:
        mid, sid = key
        ref = self.ref(self.reg.id, mid, sid)[:31] + "c"
        f = self.x.back_at_sp(mid, sid, stake, ref)
        self.sent_now += 1
        self.row(now, "close", mid, sid, side="BACK", ref=ref, bet_id=f.bet_id, asked=stake, status=f.status,
                 error=f.error)
        who = f"{self.markets[mid].runners.get(sid, sid) if mid in self.markets else sid} in {mid}"
        if f.status == "PENDING":
            self.closes[f.bet_id or ref] = {"mid": mid, "sid": sid, "ref": ref, "ts": self._ts(now), "settled": False,
                                            "size": f.size, "profit": 0.0}
            if self.refused.pop(key, 0):
                self.row(now, "alarm_cleared", mid, sid, reason="the closing back is in")
        elif f.status == "UNKNOWN":
            self.close_unknown[key] = {"ref": ref, "since": None, "reads": 0}
            self.halt(now, f"the closing back on {who} is of unknown state ({f.error})")
            self.alarm(now, "close unknown", f"GBP{stake:.2f} back at the SP on {who}: {f.error}. It is sent again if "
                                             f"Betfair's record has not shown it in {RESEND_AFTER.seconds // 60} "
                                             "minutes: do not close it by hand meanwhile", mid, sid)
        elif "RUNNER_REMOVED" in f.error:
            self.void.add(key)                           # a withdrawn horse: Betfair voids the lay
        else:
            self.refused[key] = self.refused.get(key, 0) + 1
            self.alarm(now, "close refused", f"GBP{stake:.2f} back at the SP on {who} refused: {f.error}. Sent again each "
                                             "minute to the off; no new lay until it is in", mid, sid)
        self.flush()

    def halt(self, now, why: str) -> None:
        if not self.halted:
            self.halted = why
            self.row(now, "halted", "", 0, reason=why)

    def cut(self, it):
        """The limits the kernel does not hold: the owner's figure a horse over every fill; every open lay at its full
        liability inside the day loss (less what is lost already) and the bankroll, where the kernel takes only each
        race's worst horse; and funds for the lay and its close together (whether Betfair holds both is not known, so
        both are kept)."""
        size, why = it.size, ""
        if self.limits:
            room = self.limits.liability - self.held_liability((it.market_id, it.selection_id))
            if size * (it.price - 1.0) > room + 1e-9:
                size, why = max(0.0, room) / (it.price - 1.0), "the owner's liability a horse"
            e = self.kernel.envelope
            room = min(e.daily_loss + self.settled_net, e.bankroll) - self.open_liability()
            if size * (it.price - 1.0) > room + 1e-9:
                size, why = max(0.0, room) / (it.price - 1.0), "the day's loss, every open lay at its full liability"
        funds = self.kernel.state.funds_available
        if self.real and funds is not None:
            free = max(0.0, funds - self.kernel.envelope.reserve)
            if size * it.price > free + 1e-9:
                size, why = free / it.price, "the funds, less the reserve, for the lay and its close"
        if why:
            size = math.floor(round(size * 100, 6)) / 100
        return (replace(it, size=size) if size >= self.algo.p["min_stake"] else None), why

    def send(self, algo, m, it, now, read_at=None) -> None:
        mid, sid = it.market_id, int(it.selection_id)
        it = algo.revise(it)                             # sized after the minute's earlier fills, as the replay
        if it is None:
            return
        info = {"side": "LAY", "price": it.price, "best_price": it.best_price, "ev": round(it.expected_value, 4),
                "model_price": self.prices.get((mid, sid))}
        if (mid, sid) in self.live_backs:
            self.blocked.add((mid, sid))
            self.note(now, "skip", mid, sid, LEDGER_BACKED, **info)
            return
        want = it.size
        it, why = self.cut(it)
        if it is None:
            self.note(now, "skip", mid, sid, f"under the minimum stake after {why}", asked=want, **info)
            return
        if read_at is not None:
            it = replace(it, book_age_s=max(0.0, (self.clock() - read_at).total_seconds()))
        self.kernel.state.stopped = self.halted or self.stop()
        v = self.kernel.check(it)
        if not v.ok:
            self.note(now, "refused", mid, sid, v.reason, asked=want, **info)
            return
        self.kernel.state.note_sent(it, now.timestamp())
        ref = self.ref(self.reg.id, mid, sid)
        f = self.x.lay(mid, sid, it.price, v.size, ref, min_fill=max(self.cfg.limits.min_stake, MIN_SP_BACK))
        self.sent_now += 1
        self.row(now, "lay", mid, sid, ref=ref, bet_id=f.bet_id, asked=v.size, matched=f.matched,
                 avg_price=f.avg_price, liability=round(f.matched * (f.avg_price - 1.0), 2) if f.matched else 0.0,
                 reason="; ".join(x for x in (why, v.reason) if x), status=f.status, error=f.error, **info)
        if f.status == "UNKNOWN":
            self.halt(now, f"a lay of unknown state on {mid} {sid} ({f.error})")
            self.alarm(now, "lay unknown", f"a lay of GBP{v.size:.2f} at {it.price} on {mid} {sid}: {f.error}. No new lay "
                                           "today; if Betfair shows it, it is closed", mid, sid)
        if f.matched > 0:
            self.lays[f.bet_id or ref] = {"mid": mid, "sid": sid, "ref": ref, "ts": self._ts(now), "settled": False,
                                          "size": f.matched, "price": f.avg_price, "profit": 0.0}
            self.kernel.state.record(it, f.matched, f.avg_price)
            if self.kernel.state.funds_available is not None:
                self.kernel.state.funds_available -= f.matched          # the closing back's stake
            algo.on_fill(it, f.matched, f.avg_price)
            if self.limits:
                self._tally()                            # the next lay this minute is held to the same figures
            self.close((mid, sid), self.unclosed().get((mid, sid), f.matched), now)
        self.flush()

    # ---------------------------------------------------------------------------------------------- the minute
    def last_lay(self) -> datetime | None:
        return self.release - LAST_LAY_BEFORE_RELEASE if self.release else None

    def laying(self, now) -> bool:
        """Whether the window is still to come or open: a lay could go on now or later today."""
        uk = _uk(now)
        return (uk.hour * 60 + uk.minute <= _hhmm(self.cfg.trade_until)
                and (self.release is None or now < self.last_lay()) and bool(self.tradable_markets(now)))

    def step(self, now=None, lay: bool = True) -> None:
        now = now or self.clock()
        if not self.reconcile(now):
            return
        for key, stake in self.to_close(now).items():
            with self._whole():
                self.close(key, stake, now)
        if not lay or not self.in_window(now) or not self.laying(now):
            return
        why = self.halted or self.stop()
        if not why and self.to_close(now):
            why = "a closing back is refused: no new lay until it is in"
        if why:
            self.note(now, "stopped", "", 0, why)
            return
        to_trade = self.tradable_markets(now)
        books, read_at = self.x.books([m.market_id for m in to_trade]), self.clock()
        funds = self.x.funds()
        self.kernel.state.funds_available = None if not funds else funds.get("available")
        wanted = []
        for m in to_trade:
            b = books.get(m.market_id)
            if b is None or b.status != "OPEN" or b.inplay:
                continue
            view = MarketView(market=m, book=b, runners=self.race_views(m, b), now=now,
                              closing_fn=lambda v: self.closing(v, self.cfg.clv_draws))
            wanted += [(m, it) for it in self.algo.intents(view, self.held(m.market_id))]
        wanted.sort(key=lambda t: -(t[1].expected_value if t[1].expected_value is not None else -np.inf))
        for m, it in wanted:
            if self.halted or self.to_close(now):        # an order of unknown state or a refused close, this minute
                break
            with self._whole():
                self.send(self.algo, m, it, now, read_at)

    def run(self, until: datetime, lay: bool = True) -> dict:
        until = min(until, self.release) if self.release else until
        try:
            self._loop(until, lay)
        finally:                                         # a cancelled session names what it leaves open too
            now = self.clock()
            self.flush()
            for (mid, sid), stake in self.unclosed().items():
                self.alarm(now, "left unclosed", f"GBP{stake:.2f} laid on {mid} {sid} has no closing back at the end of "
                                                 "the session: the horse-lay-book close step sends it again", mid, sid,
                           direct=True)
            self.flush()
        return self.summary()

    def _loop(self, until: datetime, lay: bool) -> None:
        errors, read_once = 0, False
        while (now := self.clock()) < until:
            try:
                self.step(now, lay)
                errors, read_once = 0, read_once or not self.unread
            except Exception as exc:                     # one bad minute must not end the day
                errors += 1
                log.exception("step failed (%d in a row)", errors)
                if errors == 10:
                    self.halt(now, "10 failed minutes in a row")
                    self.alarm(now, "failing", f"10 minutes in a row failed ({str(exc)[:160]}): no new lay today")
            self.flush()
            at = self.clock()
            if read_once and not self.unread and not (lay and self.laying(at)) and not self.to_close(at) \
                    and not self.awaited(at):
                break
            self.sleep(self.cfg.poll_seconds)

    def summary(self) -> dict:
        lays = [o for o in self.lays.values() if o["size"] > 0]
        why = defaultdict(int)
        for r in self.rows:
            if r["event"] in ("skip", "refused", "stopped"):
                why[str(r.get("reason"))] += 1
        ours = {(o["mid"], o["sid"]) for o in lays}
        return {"day": str(self.day), "mode": self.mode, "stage": self.reg.stage, "gate": gate_status(self.reg), "params": self.algo.p,
                "owner_limits": vars(self.limits) if self.limits else None, "markets": len(self.markets),
                "lays_matched": len(lays), "horses": len(ours), "staked": round(sum(o["size"] for o in lays), 2),
                "liability": round(self.algo.day_liability_used, 2), "closing_backs": len(self.closes),
                "unclosed": {f"{m} {s}": v for (m, s), v in self.unclosed().items()},
                "close_unknown": sorted(f"{m} {s}" for m, s in {*self.close_unknown, *self.size_unread}),
                # how often the "never lay the live trader's horse" rule bites, and the case it cannot prevent
                "not_laid_live_trader_backed": len(self.blocked),
                "laid_and_also_backed_by_the_live_trader": len(ours & self.live_backs),
                "halted": self.halted, "alarms": self.alarms, "sent_this_run": self.sent_now,
                "alarms_this_run": self.alarms_now, "interrupted": self.interrupted, "horses_not_laid_by_reason": dict(why)}


# -------------------------------------------------------------------------------------------------------- settlement

def ledger_bytes(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def read_rows(raw: bytes | None) -> list[dict] | None:
    return None if raw is None else list(csv.DictReader(io.StringIO(raw.decode())))


def ledger_orders(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """The matched lays and the closing backs in, each order once: a "sync" row (from Betfair's record) counts only for
    an order with no row of its own."""
    lays, closes = {}, {}
    for r in rows:
        key = str(r.get("ref") or "")[:32] or str(r.get("bet_id"))
        ev, side = r.get("event"), r.get("side")
        if side == "LAY" and ev in ("lay", "sync") and _f(r.get("matched")) > 0:
            into = lays
        elif side == "BACK" and ev in ("close", "sync") and r.get("status") == "PENDING":
            into = closes
        else:
            continue
        if ev != "sync" or key not in into:
            into[key] = r
    return list(lays.values()), list(closes.values())


def open_lays(rows: list[dict]) -> dict:
    """market and selection -> the stake laid with no closing back, by the ledger alone."""
    left: dict = defaultdict(float)
    lays, closes = ledger_orders(rows)
    for r in lays:
        left[f"{r['market_id']} {int(_f(r['selection_id']))}"] += _f(r["matched"])
    for r in closes:
        left[f"{r['market_id']} {int(_f(r['selection_id']))}"] -= _f(r["asked"])
    return {k: round(v, 2) for k, v in left.items() if v > 0.005}


def unknown_orders(rows: list[dict]) -> list[dict]:
    """The orders of unknown state that no later row settles (found on Betfair's record, or shown not to be there)."""
    settled = {str(r.get("ref"))[:32] for r in rows if r.get("event") in ("sync", "resolved")}
    return [r for r in rows if r.get("event") in ("lay", "close") and r.get("status") == "UNKNOWN"
            and str(r.get("ref"))[:32] not in settled]


def removals(x, market_ids: list[str]):
    """The runners withdrawn from these markets, with Betfair's reduction factor and time (listMarketBook, read-only),
    in the columns research/arms/core.py score_side reads; None when they could not be read. One with no time given is
    never taken as withdrawn after a lay."""
    import pandas as pd
    out = []
    try:
        for i in range(0, len(market_ids), 25):
            for b in x.data._read("listMarketBook", {"marketIds": market_ids[i:i + 25]}) or []:
                out += [{"market_id": str(b["marketId"]), "selection_id": int(r["selectionId"]),
                         "af": _f(r.get("adjustmentFactor")), "rt": r.get("removalDate")}
                        for r in b.get("runners") or [] if r.get("status") == "REMOVED"]
    except Exception as exc:
        log.warning("the reduction factors were not read: %s", str(exc)[:200])
        return None
    f = pd.DataFrame(out, columns=["market_id", "selection_id", "af", "rt"])
    f["rt"] = pd.to_datetime(f["rt"], utc=True, errors="coerce")
    return f


def _cut_price(price: float, ts, mid: str, sid: int, removed) -> float:
    """A lay price after the reduction factors of the runners withdrawn since (as score_side cuts it)."""
    import pandas as pd
    t = pd.to_datetime(ts, utc=True, errors="coerce")
    if removed is None or not len(removed) or pd.isna(t):
        return price
    hit = removed[(removed.market_id == mid) & (removed.selection_id != sid) & (removed.rt > t)]
    return max(1.01, price * float(np.prod(1 - hit.af.to_numpy() / 100.0)))


def registered_result(rows: list[dict], day: date, removed) -> float:
    """The day as the registered test scores it (research/arms/core.py score_side result_reduced: every lay greened at
    the BSP, after the reduction factors and 2% a market): beside what this trader made, never instead of it."""
    import pandas as pd
    from research.arms import core
    none = pd.DataFrame(columns=["market_id", "selection_id", "af", "rt"])
    return core.score_side(pd.DataFrame(rows), SimpleNamespace(day=day, removed=none if removed is None else removed),
                           "lay_book")["result_reduced"]


def settle_rows(rows: list[dict], x, day: date, mode: str, commission: float, now: datetime) -> tuple[list, dict]:
    """The day's ledger settled again from the start (so a rerun changes nothing). Live: Betfair's cleared orders, what
    it paid on each lay and each closing back. Paper: the closed market's result and BSP, stake x (BSP - lay price) on a
    winner (the lay price cut by the reduction factors since) and nothing on a loser. Beside it, the day as the registered
    test scores it. A lay with less closed than
    laid is flagged, whatever it made. The commission is this book's own market by market; Betfair charges it on the
    whole account's net a market."""
    rows = [r for r in rows if r.get("event") not in ("settle", "commission")]
    horses: dict = {}
    lays, backs = ledger_orders(rows)
    for r in lays:
        h = horses.setdefault((str(r["market_id"]), int(_f(r["selection_id"]))),
                              {"row": r, "size": 0.0, "value": 0.0, "closed": 0.0})
        h["size"] += _f(r["matched"])
        h["value"] += _f(r["matched"]) * _f(r["avg_price"])
    for r in backs:
        k = (str(r["market_id"]), int(_f(r["selection_id"])))
        if k in horses:
            horses[k]["closed"] += _f(r["asked"])
    traded = {str(r["market_id"]) for r in rows if r["event"] in ("lay", "sync", "close") and r.get("market_id")}
    if mode == "live" and traded:                        # an order of unknown state may have settled too
        cleared = [o for o in x.cleared(sorted(traded))
                   if str(o.get("customerOrderRef") or "").startswith(f"{REF_PREFIX}{day:%m%d}")]
        for o in cleared:
            k = (str(o["marketId"]), int(o["selectionId"]))
            horses.setdefault(k, {"row": {"market_id": k[0], "selection_id": k[1]}, "size": 0.0, "value": 0.0,
                                  "closed": 0.0})
    else:
        cleared = []
    books = x.books(sorted({m for m, _ in horses}), with_sp=True) if horses else {}
    removed = removals(x, sorted({m for m, _ in horses})) if horses else None
    out, net, greened = [], defaultdict(float), []
    for (mid, sid), h in horses.items():
        b = books.get(mid)
        q = b.runners.get(sid) if b is not None else None
        result, bsp = (q.status if q else ""), (q.bsp if q and q.bsp and q.bsp > 1 else None)
        size, value, closed, err = h["size"], h["value"], h["closed"], ""
        ts, laid_at = h["row"].get("ts"), (size, value)          # as matched, before Betfair's reductions
        pnl_lay = pnl_back = None
        if result == "REMOVED":
            pnl_lay = pnl_back = 0.0                     # a non-runner: both bets void
        elif mode == "live":
            bets = [o for o in cleared if (str(o["marketId"]), int(o["selectionId"])) == (mid, sid)]
            lay = [o for o in bets if o.get("side") == "LAY"]
            back = [o for o in bets if o.get("side") == "BACK"]
            if bets:
                pnl_lay, pnl_back = (sum(_f(o.get("profit")) for o in s) for s in (lay, back))
                laid = sum(_f(o.get("sizeSettled")) for o in lay)
                if abs(laid - size) >= 0.01:
                    err = f"Betfair settled GBP{laid:.2f} of lays; the ledger holds GBP{size:.2f}"
                size, value = laid, (_settled_price(lay) or 0.0) * laid
                closed = sum(_f(o.get("sizeSettled")) for o in back)
                bsp = _settled_price(back) or bsp
                if result not in ("WINNER", "LOSER"):
                    result = "WINNER" if pnl_lay < 0 else "LOSER"
        elif result in ("WINNER", "LOSER") and bsp:
            won = result == "WINNER"
            cut = _cut_price(value / size, ts, mid, sid, removed) if size > 0 else 1.0
            pnl_lay = -size * (cut - 1.0) if won else size
            pnl_back = closed * (bsp - 1.0) if won else -closed
        flag = "" if result == "REMOVED" or closed >= size - 0.005 else f"LEFT UNCLOSED GBP{size - closed:.2f}"
        base = {k: h["row"].get(k, "") for k in ("market_id", "venue", "off", "selection_id", "runner")}
        base = {**base, "ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": mode, "event": "settle", "side": "LAY",
                "matched": round(size, 2), "avg_price": round(value / size, 4) if size > 0 else None,
                "liability": round(value - size, 2), "error": "; ".join(e for e in (flag, err) if e)}
        if pnl_lay is None:
            out.append({**base, "result": "UNSETTLED"})
            continue
        net[mid] += pnl_lay + pnl_back
        s0, v0 = laid_at if laid_at[0] > 0 else (size, value)
        if result != "REMOVED" and bsp and s0 > 0:
            greened.append({"market_id": mid, "selection_id": sid, "ts": ts, "matched": s0, "avg_price": v0 / s0,
                            "bsp": bsp, "result": result, "liability": v0 - s0})
        out.append({**base, "result": result, "bsp": bsp, "pnl_lay": round(pnl_lay, 2), "pnl_back": round(pnl_back, 2),
                    "pnl": round(pnl_lay + pnl_back, 2),
                    "clv": round(1.0 - value / size / bsp, 4) if bsp and size > 0 and result != "REMOVED" else None})
    comm = {m: round(commission * max(v, 0.0), 2) for m, v in net.items()}
    out += [{"ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": mode, "event": "commission", "market_id": m,
             "commission": c, "pnl": -c} for m, c in comm.items()]
    done = [r for r in out if r["event"] == "settle" and r["result"] not in ("UNSETTLED", "REMOVED")]
    priced = [r for r in done if r.get("clv") is not None]
    staked = sum(r["matched"] for r in priced)
    return rows + out, {
        "horses_settled": len(done), "void": sum(r.get("result") == "REMOVED" for r in out),
        "unsettled": sum(r.get("result") == "UNSETTLED" for r in out),
        "staked": round(sum(r["matched"] for r in done), 2), "liability": round(sum(r["liability"] for r in done), 2),
        "winners": sum(r["result"] == "WINNER" for r in done), "commission": round(sum(comm.values()), 2),
        "net": round(sum(net.values()) - sum(comm.values()), 2),
        # the registered test's figure (each lay greened at the BSP), which this trader's close does not lock in
        "registered_result_reduced": registered_result(greened, day, removed) if greened else 0.0,
        "registered_horses": len(greened),
        "registered_note": "" if removed is not None or not greened else "the reduction factors were not read: none applied",
        "clv_x_stake": round(sum(r["matched"] * r["clv"] for r in priced), 2),
        "clv": round(sum(r["matched"] * r["clv"] for r in priced) / staked, 4) if staked else None,
        "left_unclosed": [f"{r['market_id']} {r['selection_id']} {r['error']}" for r in out
                          if "LEFT UNCLOSED" in str(r.get("error"))]}


def settle(day: date, mode: str, store, x, commission: float, now=None) -> dict:
    now = now or datetime.now(timezone.utc)
    rows = read_rows(store.get(key_for(mode, day, "ledger.csv")))
    if rows is None:
        return {"day": str(day), "mode": mode, "note": "no data found: no ledger"}
    rows, res = settle_rows(rows, x, day, mode, commission, now)
    store.put(key_for(mode, day, "ledger.csv"), ledger_bytes(rows))
    raw = store.get(key_for(mode, day, "summary.json"))
    summary = {**(json.loads(raw) if raw else {"day": str(day), "mode": mode}), "settled": res}
    raw = store.get(key_for(mode, day, "summary_close.json"))
    if raw:                                              # what the close step left, over what the morning did
        summary.update({k: v for k, v in json.loads(raw).items() if k in ("unclosed", "close_unknown")})
    store.put(key_for(mode, day, "summary.json"), json.dumps(summary, indent=2, default=str).encode())
    return summary


def email(summary: dict) -> None:
    s = summary.get("settled")
    head = (f"settled {s['net']:+,.2f} after commission on {s['horses_settled']} horses" if s
            else f"{summary.get('lays_matched', 0)} lays, GBP{summary.get('liability', 0):,.2f} at risk")
    unclosed = s["left_unclosed"] if s else summary.get("unclosed")
    alert = f"<p><b>LEFT UNCLOSED: {unclosed}</b></p>" if unclosed else ""
    cells = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in {**summary, **(s or {})}.items()
                    if k not in ("settled", "params"))
    send_email(f"racing² lay book ({summary['mode']}) {summary['day']}: {head}" + (" - LEFT UNCLOSED" if unclosed else ""),
               f"<h3>Lay book, {summary['mode']}, {summary['day']}: {head}</h3>{alert}<table>{cells}</table>")


# --------------------------------------------------------------------------------------------------------------- main

def paper_live_backs(store, day: date):
    """The live back trader's horses for a paper session, from its ledger in S3 (read-only). Not readable: raised, so
    that minute sends nothing, as a live session's unread record does."""
    def read() -> set:
        rows = read_rows(store.get(f"trading/live/{day:%Y-%m-%d}/ledger.csv")) or []
        return {(str(r["market_id"]), int(_f(r["selection_id"]))) for r in rows
                if r.get("event") == "back" and _f(r.get("matched")) > 0}
    return read


def insist(fn, what: str, until: datetime, tell=lambda text: None, clock=lambda: datetime.now(timezone.utc),
           sleep=_time.sleep, waits=RETRY_WAITS):
    """``fn()``, tried again with a growing wait until ``until``. ``tell`` hears of the third failure and of the end."""
    n = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            n += 1
            why = f"{what} failed {n} times ({type(exc).__name__}: {str(exc)[:120]})"
            log.warning(why)
            wait = waits[min(n, len(waits)) - 1]
            if clock() + timedelta(seconds=wait) >= until:
                tell(f"{why}: given up")
                raise
            if n == 3:
                tell(f"{why}: still trying, to {until:%H:%M} UTC")
            sleep(wait)


def start_deadline(rows: list[dict] | None, day: date, end: datetime, now: datetime) -> datetime:
    """How long to try to start: to the last off of an open lay (each can be closed until its own), or the end of the
    session when the ledger cannot say; ten minutes when nothing is open."""
    from auto_trade import uk_time_on
    if rows is None:
        return end
    left = {*open_lays(rows), *(f"{r['market_id']} {int(_f(r['selection_id']))}" for r in unknown_orders(rows))}
    offs = [str(r.get("off")) for r in rows if f"{r.get('market_id')} {int(_f(r.get('selection_id')))}" in left]
    if not left:
        return min(end, now + RETRY_FOR)
    known = [uk_time_on(day, o) for o in offs if len(o) == 5 and o[2] == ":"]
    return min(end, max(known)) if known else end


def at_risk(rows: list[dict] | None) -> str:
    """What the ledger says is open, in words, for an alarm; "" when nothing is."""
    if rows is None:
        return "the day's ledger could not be read, so whether a lay is open is not known: look on Betfair"
    out = [f"GBP{v:.2f} laid on {k} has no closing back" for k, v in open_lays(rows).items()]
    out += [f"a {r['event']} on {r['market_id']} {r['selection_id']} ({r.get('runner') or 'no name'}, GBP"
            f"{_f(r.get('asked')):.2f} asked) is of unknown state" for r in unknown_orders(rows)]
    return "; ".join(out)


def read_ledger(store, mode: str, day: date) -> list[dict] | None:
    """The day's ledger, [] when there is none, None when S3 could not say (three tries)."""
    for i in range(3):
        try:
            return read_rows(store.get(key_for(mode, day, "ledger.csv"))) or []
        except Exception as exc:
            log.warning("the ledger was not read (%d of 3): %s", i + 1, str(exc)[:200])
            if i < 2:
                _time.sleep(LEDGER_RETRY_WAIT)
    return None


def shout(day: date, kind: str, text: str) -> None:
    """An alarm with no session to raise it."""
    print(f"::error::lay book: {text}", flush=True)
    send_email(f"Lay book ALARM {day}: {kind}", f"<p>{text}</p>")


def trade(day: date, live: bool, store, until: str, release: datetime | None, lay: bool, predictions: str | None) -> dict:
    from auto_trade import load_predictions, uk_time_on
    from trading.config import load_config
    from trading.exchange import BetfairData
    from trading.matching import attach_ids
    reg = strategy()
    limits, _ = limits_from_env(registered=reg.params)
    mode = "live" if live else "paper"
    cfg = load_config(CONFIG, env={})
    end = min([uk_time_on(day, until)] + ([release] if release else []))
    data = BetfairData(source="lay_book")
    x = LiveLayExchange(data) if live else PaperLayExchange(data, bank=cfg.limits.bank)
    led = read_ledger(store, mode, day)
    risk = at_risk(led) if live else ""

    def tell(text: str) -> None:
        if live and (risk or not lay):
            shout(day, "the session cannot start", f"{text}. {risk or 'No lay is open by the ledger'}")
    deadline = start_deadline(led, day, end, datetime.now(timezone.utc))
    insist(x.login, "the Betfair login", deadline, tell)
    window = min([uk_time_on(day, cfg.trade_until)] + ([release - LAST_LAY_BEFORE_RELEASE] if release else []))
    preds = load_predictions(day, predictions, wait_until=window) if lay else None
    markets = insist(lambda: x.markets(*uk_day_window(day), cfg.countries), "the market list", deadline, tell)
    if preds is None:
        import pandas as pd
        preds = pd.DataFrame(columns=["market_id", "selection_id", "predicted_bfsp"])
    elif not {"market_id", "selection_id"} <= set(preds.columns) or preds["market_id"].isna().any():
        preds = attach_ids(preds, markets)
    s = LayBookSession(x, preds, cfg, day, reg=reg, limits=limits, stop=stop_switch(store),
                       desk=desk_envelope.from_env()[0],
                       live_backs=paper_live_backs(store, day), release=release,
                       put=lambda name, body: store.put(key_for(mode, day, name), body))
    priced = {mid for mid, _ in s.prices}
    s.markets = {m.market_id: m for m in markets if m.market_id in priced or not lay}
    if led is None:                                      # never start blank over the day's record
        s.ledger_name = f"ledger_unrestored_{datetime.now(timezone.utc):%H%M%S}.csv"
        s.halt(s.clock(), "the day's ledger could not be read: no new lay")
        s.alarm(s.clock(), "ledger unread", s.halted + "; lays on Betfair's record are still closed")
    elif led:
        s.restore(led)
    log.info("lay book %s, %s: stage %s, params %s, owner's limits %s, %d markets, to %s", mode, day, reg.stage,
             s.algo.p, limits, len(s.markets), end.isoformat())

    name = ("summary" if lay else "summary_close") + ("" if s.ledger_name == "ledger.csv" else "_unrestored") + ".json"

    def terminated(signum, _frame):
        s.interrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, terminated)
    signal.signal(signal.SIGINT, terminated)
    funds = data.funds()                                 # read-only: what the account had, for the owner's figures
    try:
        out = s.run(end, lay)
    except SystemExit:                                   # a cancelled run writes what it has
        store.put(key_for(mode, day, name), json.dumps({**s.summary(), "funds_start": funds}, indent=2,
                                                       default=str).encode())
        raise
    out.update(funds_start=funds, funds_end=data.funds())
    if lay and led:                                      # a second session of the morning: the day's own first figure
        try:
            first = json.loads(store.get(key_for(mode, day, name)) or b"{}").get("funds_start")
            out["funds_start"] = first or funds
        except Exception as exc:
            log.warning("the morning's first funds were not read: %s", str(exc)[:200])
    store.put(key_for(mode, day, name), json.dumps(out, indent=2, default=str).encode())
    if live and (out["lays_matched"] or out["alarms"] if lay else out["sent_this_run"] or out["alarms_this_run"]):
        email(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--trade", action="store_true")
    g.add_argument("--close", action="store_true", help="only send again the closing backs still missing")
    g.add_argument("--settle", action="store_true")
    g.add_argument("--check-switches", action="store_true", help="exit 0 only if real orders are allowed")
    ap.add_argument("--live", action="store_true", help="real orders (only with every switch set)")
    ap.add_argument("--date", default=None, help="UK racing day, YYYY-MM-DD (default today)")
    ap.add_argument("--until", default="21:30", help="UK time to give up on a refused close")
    ap.add_argument("--release-utc", default=None, help="HH:MM UTC by which the runner must be free")
    ap.add_argument("--predictions", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    try:
        allowed, why = real_orders()
    except (Exception, SystemExit) as exc:               # the registry is broken: no real order, and a close step that
        if not a.close:                                  # still says what is open
            raise
        allowed, why = False, str(exc)
    if a.check_switches:
        print(f"real orders allowed ({gate_status(strategy())})" if allowed else f"paper: {why}")
        return 0 if allowed else 1
    from auto_trade import uk_today
    day = date.fromisoformat(a.date) if a.date else uk_today()
    store = Store()
    if a.settle:
        from trading.config import load_config
        from trading.exchange import BetfairData
        x = PaperExchange(BetfairData(source="lay_book"))        # read-only: the settlement places nothing
        x.login()
        bad = False
        for mode in ("live", "paper"):
            for d in (day - timedelta(days=1), day):
                out = settle(d, mode, store, x, load_config(CONFIG, env={}).commission)
                print(json.dumps(out, indent=1, default=str))
                if "settled" in out and d == day and (out["settled"]["horses_settled"] or out["settled"]["unsettled"]):
                    email(out)
                bad |= mode == "live" and bool((out.get("settled") or {}).get("left_unclosed"))
        return 2 if bad else 0
    live = a.live and allowed
    if a.live and not live:
        log.warning("--live, but %s: paper, nothing is sent", why)
    if a.close and not live:
        # no real order may be sent. If the switches went off after a real lay, that lay may be open: said out loud
        left = at_risk(read_ledger(store, "live", day))
        if not left:
            print("nothing to close")
            return 0
        shout(day, "open lays cannot be closed",
              f"{day}: {left}. Real orders are off ({why or 'no --live'}), so nothing is sent: check each on Betfair and "
              "close it by hand, or set the switches back and run the close step")
        return 2
    release = None
    if a.release_utc:
        h, mi = (int(v) for v in a.release_utc.split(":"))
        release = datetime(day.year, day.month, day.day, h, mi, tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= release - LAST_LAY_BEFORE_RELEASE:
            print(f"too late: the runner is given up at {a.release_utc} UTC")
            return 0
    out = trade(day, live, store, a.until, release, lay=a.trade, predictions=a.predictions)
    print(json.dumps(out, indent=1, default=str))
    return 2 if out["unclosed"] or out["close_unknown"] or (out["halted"] if a.trade else out["alarms_this_run"]) else 0


if __name__ == "__main__":
    sys.exit(main())

"""The lay book as a trader of its own (the owner, 25 Dec 2026: "Bring all profitable strategies live"): on paper unless
the owner switches it on.

The rule is desk/algos/lay_book.py, unchanged: lay a horse where the closing model expects its Betfair SP at least 3%
longer than the best lay, at a lay no longer than our own price, and back it at the SP for the lay's stake. The price
is the day's served one (s3 predictions/<day>.csv), the runners matched and the closing model read as the live trader
does (auto_trade.py, trading/config_live.json). Evidence: reports/research_ledger.jsonl desk-lay-book-paper-1112,
plans-recorded-1225, lays-attack-1225. Settings: laybook/config.json, GBP1,000 of liability a day.

Each minute from 05:15 to 07:30 UK:
  1. live, Betfair's record of the day's orders is read and taken up (ours by reference); not read, nothing is sent but a
     back at the SP that Betfair itself refused a moment ago
  2. any lay without its back at the SP is backed, STOP or not: tried each minute to 07:40, the horse not laid again
     meanwhile
  3. no new lay with a STOP object there or unreadable (laybook/STOP, desk/STOP, trading/STOP), two lays without their
     back, an order whose state cannot be told, or the live trader's ledger unread
  4. the live trader comes first: what is left of its day limit is kept back from what the account has available and
     from the room under its exposure limit; what remains is the most the lays may risk. The log says each time the
     funds, not the market, stopped a lay
  5. the best expected drift first, each order through the desk's limits (desk/risk.py: the day's worst case, the order
     cap, the price collar, the book's age) and the cap on one race; never a horse the live trader has backed (its
     ledger and, live, Betfair's record read again before each order); only races Betfair bets at the SP. Filled at
     once or not at all, then backed at the SP before the next lay

Orders carry "dlb<mmdd><selection>", the backs at the SP the same with an "x": never "ash", so the live trader never
takes them up. Started again, it takes up the day from its ledger and, live, from Betfair's record. At the end Betfair's
record is read once more: a horse it shows laid for more than is backed turns the run red. So does a morning that could
not be worked (no prices by 07:30, no closing model, a STOP object or the live trader's ledger that could not be read all
morning); a day with no racing does not. Ledger and summary: s3://$ULTRA_BETTING_S3_BUCKET/laybook/<paper|live>/<day>/;
the day in plain words on the run's own page on GitHub, with no account balance and no horse in it but one left open,
since the repository's runs are public.

Real orders need all three: LAY_BOOK_LIVE=yes, --live, and the live application key as BETFAIR_APP_KEY. Paper reads the
delayed key and never the live one.

    python -m laybook.live --trade                               # paper
    LAY_BOOK_LIVE=yes python -m laybook.live --trade --live      # real orders
    python -m laybook.live --settle [--live] [--days 3]          # results; live, from 07:40 also any missing back

To stop new lays use a STOP object. Not the switch: with it off nothing can place a missing back. Not a cancelled run: the
second scheduled one takes the morning up.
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
import time as _time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import auto_trade  # noqa: E402
from auto_trade import BUCKET, _err, _missing, load_predictions, uk_time_on, uk_today  # noqa: E402
from betfair_client import BetfairAPIError  # noqa: E402
from desk import registry  # noqa: E402
from desk.account import Position  # noqa: E402
from desk.algos.lay_book import LayBook  # noqa: E402
from desk.risk import Intent, RiskKernel  # noqa: E402
from desk.strategy import MarketView  # noqa: E402
from laybook.exchange import LiveLays, PaperLays, listed, sp_gone, sp_stake  # noqa: E402
from model import race_book as rb  # noqa: E402
from trading.config import load_config  # noqa: E402
from trading.exchange import BetfairData, Market, uk_day_window  # noqa: E402
from trading.matching import attach_ids  # noqa: E402
from trading.session import _settled_price, _short_of_funds  # noqa: E402
from trading.strategy import RunnerView, _closing_model, _market_price  # noqa: E402

log = logging.getLogger("laybook.live")
UK = ZoneInfo("Europe/London")

REF = "dlb"                                          # desk/strategies/horse_racing/horse-lay-book.json; never "ash"
LIVE_TRADER = "ash"
PREFIX = "laybook"
STOP_KEYS = (f"{PREFIX}/STOP", "desk/STOP", "trading/STOP")
STOP_AGE = 20.0                                      # seconds a reading of the STOP objects stands
EARLIEST = timedelta(hours=2)                        # a job started longer before the window is the wrong firing
UNCLEAR = timedelta(minutes=3)                       # a timed-out order can show on Betfair's record two minutes on
PENNY = 0.01
DUST = 1.0                                           # under Betfair's smallest bet: no back at the SP can be sent for it
LEDGER_COLS = ["ts", "mode", "event", "market_id", "venue", "off", "selection_id", "runner", "model_price", "ev",
               "best_lay", "limit", "asked", "matched", "avg_price", "liability", "funds_room", "bet_id", "status",
               "error", "result", "bsp", "settled_price", "locked", "pnl"]


def load_settings(path: Path = ROOT / PREFIX / "config.json") -> dict:
    return json.loads(Path(path).read_text())


def live_allowed(env=None) -> bool:
    """The owner's switch and the live key: LAY_BOOK_LIVE=yes, and the key this process calls Betfair with is the live
    one. --live is the third."""
    env = os.environ if env is None else env
    key = str(env.get("BETFAIR_LIVE_APP_KEY") or "")
    return str(env.get("LAY_BOOK_LIVE", "")).strip().lower() == "yes" and bool(key) and env.get("BETFAIR_APP_KEY") == key


def ref(day: date, selection_id: int, sp: bool = False) -> str:
    return f"{REF}{day:%m%d}{int(selection_id)}{'x' if sp else ''}"[:32]


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------- S3

@lru_cache(maxsize=1)
def _s3():
    return auto_trade._s3()


def s3_read(key: str, tries: int = 1) -> bytes | None:
    """An object's bytes; None only where S3 says there is none. Any other answer raises: never read as "nothing there"."""
    for k in range(tries):
        try:
            return _s3().get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except Exception as exc:
            if _missing(exc):
                return None
            if k + 1 == tries:
                raise
            log.warning("s3 %s not read (%s): trying again", key, _err(exc))
            _time.sleep(5 * 2 ** k)


def s3_put(key: str, body: bytes) -> None:
    _s3().put_object(Bucket=BUCKET, Key=key, Body=body)


def stop_switch(clock, head=None):
    """Why no new lay may go, or "". Only S3's "no such object" on every key clears it: an object there stops the rest of
    the run, any other answer stops until a clean read."""
    head = head or (lambda key: _s3().head_object(Bucket=BUCKET, Key=key))
    state = {"at": None, "why": "", "held": False}

    def why() -> str:
        now = clock()
        if state["held"] or (state["at"] and (now - state["at"]).total_seconds() < STOP_AGE):
            return state["why"]
        state["at"], state["why"] = now, ""
        for key in STOP_KEYS:
            try:
                head(key)
                state["why"], state["held"] = f"{key} is there", True
                break
            except Exception as exc:
                if not _missing(exc):
                    state["why"] = f"{key} could not be read ({_err(exc)}): taken as a stop"
        return state["why"]
    return why


def live_trader(raw: bytes | None) -> tuple[float, set]:
    """GBP the live trader has staked today and the horses it has backed, from its ledger (none yet: nothing). A "sync"
    line is a horse's whole position as Betfair held it: the larger of that and its backs. Raises on a ledger it
    cannot read."""
    if raw is None:
        return 0.0, set()
    led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
    if not {"event", "market_id", "selection_id", "matched"} <= set(led.columns):
        raise ValueError("not a ledger of the live trader's")
    backs, whole = {}, {}
    for r in led.itertuples():
        key, got = (str(r.market_id), r.selection_id), _num(r.matched) or 0.0
        if r.event == "back" and got > 0:
            backs[key] = backs.get(key, 0.0) + got
        elif r.event == "sync" and got > 0:
            whole[key] = max(whole.get(key, 0.0), got)
    held = {k: max(backs.get(k, 0.0), whole.get(k, 0.0)) for k in {**backs, **whole}}
    return sum(held.values()), {(m, int(s)) for m, s in held}


def ledger_bytes(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LEDGER_COLS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def s3_key(mode: str, day: date, name: str) -> str:
    return f"{PREFIX}/{mode}/{day:%Y-%m-%d}/{name}"


def read_ledger(mode: str, day: date) -> list[dict] | None:
    raw = s3_read(s3_key(mode, day, "ledger.csv"), tries=4)
    return None if raw is None else list(csv.DictReader(io.StringIO(raw.decode())))


# ------------------------------------------------------------------------------------------------- the race

def race_views(m, book, prices: dict) -> list[RunnerView]:
    return [RunnerView(selection_id=sid, name=m.runners.get(sid, str(sid)), model_price=prices.get((m.market_id, sid)),
                       back=q.back[0][0] if q.back else None, back_size=q.back[0][1] if q.back else 0.0,
                       lay=q.lay[0][0] if q.lay else None, last_traded=q.last_traded, status=q.status, traded=q.traded)
            for sid, q in book.runners.items() if q.status == "ACTIVE"]


def closing(views: list[RunnerView], model_path: str, n_draws: int):
    """The closing model's view of one whole race as the lay book was tested on it (research/arms/sessions.py
    ArmSession.closing: the model without volume, the same draws), the draws given as their mean, all the rule reads;
    None when a runner lacks a price."""
    if len(views) < 2 or any(not (v.model_price and v.model_price > 1) for v in views):
        return None
    fallback = [_market_price(v) for v in views]
    if any(p is None for p in fallback):
        return None
    back = np.array([v.back if (v.back and v.back > 1) else np.nan for v in views], float)
    lay = np.array([v.lay if (v.lay and v.lay > 1) else np.nan for v in views], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        market = np.where(np.isfinite(back), rb.market_now(back, lay), np.array(fallback, float))
    price = np.array([v.model_price for v in views], float)
    inputs = rb.closing_inputs(pd.DataFrame({"race": 0, "morningwap": market, "predicted_bfsp": price, "morning_vol": 0.0}))
    model = _closing_model(model_path)
    q_hat, sigma = model.predict(inputs, np.zeros(len(views), int)), model.sigma(inputs)
    rng = np.random.default_rng(sum(int(v.selection_id) for v in views) % (2 ** 32))
    draws = rb.closing_draws(q_hat, sigma, book=model.book, n_draws=n_draws, rng=rng)
    return market, price, q_hat, sigma, draws.mean(axis=0, keepdims=True)


def risk_kernel(cfg: dict, clock) -> RiskKernel:
    """The desk's limits on the strategy as registered, with this trader's own day, race and book age. Run as
    us/guard.py runs it (``paper=True``: every limit, none of the desk's stage and envelope): what lets a real order go
    here is the owner's switch."""
    entry = next((s for s in registry.load()[0] if s.id == LayBook.id), None)
    if entry is None:
        raise SystemExit(f"{LayBook.id} did not load from the registry: no order without its limits")
    limits = {**entry.limits, "max_day_loss": cfg["day_loss"], "max_market_exposure": cfg["market_liability"],
              "max_book_age_s": cfg["max_book_age_s"]}
    view = replace(entry, stage="retired" if entry.stage == "retired" else "paper", limits=limits)
    return RiskKernel([view], None, clock=lambda: clock().timestamp(), paper=True)


# ------------------------------------------------------------------------------------------------- the session

def _unanswered(status, error) -> bool:
    return status == "UNKNOWN" or "reply lost" in str(error or "")


def _view(it: Intent) -> dict:
    return dict(ev=round(it.expected_value, 4), best_lay=it.best_price, limit=it.price)


@dataclass
class Held:
    """One horse laid today: GBP laid, stake x price, GBP backed at the SP as Betfair confirmed it."""
    name: str = ""
    laid: float = 0.0
    cost: float = 0.0
    closed: float = 0.0
    unclear: datetime | None = None                  # when a back at the SP went without a clear answer
    refused: bool = False                            # its last back was refused by Betfair: known not to be placed

    @property
    def owed(self) -> float:
        return round(self.laid - self.closed, 2)

    @property
    def liability(self) -> float:
        return self.cost - self.laid


class LaySession:
    """One morning. ``x`` is LiveLays or PaperLays; ``live_ledger`` gives the live trader's ledger bytes (None: none
    yet) or raises; ``stopped`` says why no new lay may go, or ""; ``write`` keeps the ledger after every order."""

    def __init__(self, x, day: date, prices: dict, markets: list, cfg: dict, *, reserve: float, model: str,
                 draws: int = 20000, stop_before_off: int = 15, live_ledger=lambda: None, stopped=lambda: "",
                 write=lambda rows: None, clock=None):
        self.x, self.day, self.prices, self.cfg, self.mode = x, day, prices, cfg, x.mode
        self.markets = {m.market_id: m for m in markets}
        self.reserve, self.model, self.draws = float(reserve), model, draws
        self.ahead = timedelta(minutes=stop_before_off)
        self.live_ledger, self.stopped, self.write = live_ledger, stopped, write
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.open, self.until, self.last = (uk_time_on(day, cfg[k]) for k in ("from", "until", "close_until"))
        self.algo, self.kernel = LayBook(**cfg["params"]), risk_kernel(cfg, self.clock)
        self.held: dict[tuple, Held] = {}
        self.rows: list[dict] = []
        self.halt = ""                               # why no new lay for the rest of the run
        self.wait: datetime | None = None            # no new lay before then: one whose reply was lost may still show
        self.began = None                            # UK time of the first minute worked
        self.ended = False                           # a cancelled job: finish the order in hand, then stop
        self.listed = len(markets)                   # Betfair's win markets of the day, those left out counted (session)
        self.looked = 0                              # minutes in which the books were read for new lays
        self.why_not = ""                            # what kept the last minute from it
        self.stem = ""                               # the S3 names' suffix, when the day's ledger could not be read
        self.live_orders: tuple = (0.0, set())       # the live trader's stakes and horses on Betfair's record (live)
        self.synced = False                          # Betfair's record read by this run
        self.record: dict = {}                       # horse -> GBP laid less GBP backed at the SP on Betfair's record (live)
        self.room: float | None = None               # GBP of liability the account can carry for lays; None: not read
        self.why_room = ""
        self.short: dict = {}                        # this minute's lays the funds cut: horse -> GBP of liability
        self.funds = {"minutes": 0, "horses": set(), "lowest_room": None}
        self._said: set = set()
        self._closing: dict = {}

    # ---- the record
    def _row(self, event: str, key: tuple, **kw) -> dict:
        m, h = self.markets.get(key[0]), self.held.get(key)
        room = None if self.room is None else round(self.room, 2)
        return {"ts": self.clock().isoformat(timespec="seconds"), "mode": self.mode, "event": event, "market_id": key[0],
                "venue": m.venue if m else "", "off": m.start.astimezone(UK).strftime("%H:%M") if m else "",
                "selection_id": key[1], "runner": (m.runners.get(key[1]) if m else "") or (h.name if h else ""),
                "model_price": self.prices.get(key), "funds_room": room, **kw}

    def _keep(self, row: dict) -> None:
        self.rows.append(row)
        self.write(self.rows)

    def _once(self, event: str, key: tuple, error: str, **kw) -> None:
        """One ledger line a horse and reason, not one a minute."""
        if (event, key, error) not in self._said:
            self._said.add((event, key, error))
            self.rows.append(self._row(event, key, error=error, **kw))      # written with the minute (run)

    def _took(self, key: tuple, stake: float, price: float, name: str = "") -> None:
        """A lay matched: the position, the rule's own tallies and the limits' day."""
        h = self.held.setdefault(key, Held(name))
        h.laid, h.cost = h.laid + stake, h.cost + stake * price
        self.algo.on_fill(Intent(LayBook.id, *key, "LAY", price, stake, price, 0.0), stake, price)
        st, liability = self.kernel.state, stake * (price - 1.0)
        st.turnover[LayBook.id] += stake
        # backed at the SP, the lay wins nothing when its horse loses: no gain is counted against another's loss
        st.positions[LayBook.id].append(Position(*key, -liability, 0.0))
        if self.room is not None:
            self.room -= liability
        if st.funds_available is not None:
            st.funds_available -= liability

    def restore(self, rows: list[dict]) -> None:
        self.rows = list(rows)
        for r in rows:
            if r["event"] == "not_filled" and _unanswered(r.get("status"), r.get("error")):
                self.wait = datetime.fromisoformat(r["ts"]) + UNCLEAR
            if r["event"] not in ("lay", "sync", "close", "sync_close", "void", "close_failed"):
                continue
            at, key = datetime.fromisoformat(r["ts"]), (str(r["market_id"]), int(float(r["selection_id"])))
            if key[0] not in self.markets and r.get("off"):          # no longer in the catalogue: still ours to close
                self.markets[key[0]] = Market(key[0], r.get("venue") or "", "", uk_time_on(self.day, r["off"]),
                                              runners={key[1]: r.get("runner") or ""})
            self.began = self.began or at.astimezone(UK).strftime("%H:%M")
            if r["event"] in ("lay", "sync"):
                stake, price = float(r["matched"]), float(r["avg_price"])
                self._took(key, stake, price, r.get("runner") or "")
                self.held[key].unclear = at              # its back may have gone and not been noted: the next row says
                if self.mode == "paper":             # the offer it took is still taken
                    took = self.x.taken.setdefault(key, {})
                    took[price] = took.get(price, 0.0) + stake
            else:
                h, ok = self.held[key], r["event"] != "close_failed"
                h.closed += float(r["asked"]) if ok else 0.0
                h.unclear = at if r.get("status") == "UNKNOWN" else None

    def sync(self) -> bool:
        """Live: Betfair's own record of today's orders. What it holds under our references beyond our notes is taken
        up; the live trader's backs are read off it too. False when it could not be read. Paper has only its ledger."""
        read = getattr(self.x, "orders", None)
        if read is None:
            return True
        try:
            orders = read(list(self.markets)) if self.markets else []          # no market named: Betfair gives every one
        except Exception as exc:
            log.error("Betfair's record of the orders was not read (%s): no new lay this minute", _err(exc))
            return False
        self.x.note_orders(orders)                   # a reply lost later is never settled by one of these
        laid, closed, staked, backed, unsized, hand = {}, {}, 0.0, set(), set(), {}
        for o in orders:
            who, key = str(o.get("customerOrderRef") or ""), (str(o["marketId"]), int(o["selectionId"]))
            size = float(o.get("sizeMatched") or 0.0)
            if who.startswith(f"{LIVE_TRADER}{self.day:%m%d}") and o.get("side") == "BACK" and size > 0:
                staked, backed = staked + size, backed | {key}
            elif not who:                            # placed on Betfair's site: no reference. A hand lay takes a back off
                hand[key] = hand.get(key, 0.0) + (-size if o.get("side") == "LAY" else sp_stake(o)
                                                  if o.get("orderType") == "MARKET_ON_CLOSE" else size)
            elif not who.startswith(f"{REF}{self.day:%m%d}"):
                continue
            elif o.get("side") == "LAY" and size > 0:
                (s, c), asked = laid.get(key, (0.0, 0.0)), (o.get("priceSize") or {}).get("price")
                laid[key] = (s + size, c + size * (_num(o.get("averagePriceMatched")) or _num(asked)
                                                   or self.cfg["params"]["max_price"]))   # never at less than it risks
            elif o.get("side") == "BACK":
                got = sp_stake(o)
                closed[key] = closed.get(key, 0.0) + got
                if got <= 0 and not sp_gone(o):
                    unsized.add(key)
        for key, by_hand in hand.items():            # it closes a lay as ours would, up to what is owed: never backed again
            owed = laid.get(key, (0.0, 0.0))[0] - closed.get(key, 0.0)
            if owed > 0 and by_hand > 0 and key not in unsized:
                closed[key] = closed.get(key, 0.0) + min(owed, by_hand)
        first, self.synced = not self.synced, True
        self.live_orders = (staked, backed)
        self.record = {k: round(s - closed.get(k, 0.0), 2) for k, (s, _) in laid.items() if k not in unsized}
        for key, (stake, cost) in laid.items():
            more = round(stake - (self.held[key].laid if key in self.held else 0.0), 2)
            if more >= PENNY:
                had = self.held[key].cost if key in self.held else 0.0      # the price of what is missing, not of the whole
                price = min(max((cost - had) / more, 1.01), self.cfg["params"]["max_price"])
                self._took(key, more, price)
                if first:                            # an earlier run's: its back may be on its way to the record too
                    self.held[key].unclear = self.clock()
                log.warning("Taken up from Betfair: a lay of GBP%.2f at %.2f", more, price)
                self._keep(self._row("sync", key, matched=more, avg_price=round(price, 4),
                                     liability=round(more * (price - 1), 2), error="from Betfair's orders"))
        for key, stake in closed.items():
            h = self.held.get(key)
            more = round(stake - h.closed, 2) if h else 0.0
            if more >= PENNY:
                h.closed, h.unclear = h.closed + more, None
                self._keep(self._row("sync_close", key, asked=more, error="from Betfair's orders"))
        for key, over in self.over().items():
            self.halt = f"GBP{over:.2f} more backed at the SP than laid on {self.held[key].name or key}"
        for key in unsized & {k for k, h in self.held.items() if h.owed >= PENNY}:
            h = self.held[key]                       # there, and how much cannot be told: never backed a second time
            self.halt = f"Betfair lists a back at the SP on {h.name or key} without its size: taken as the whole GBP{h.owed:.2f}"
            self._keep(self._row("sync_close", key, asked=h.owed, error=self.halt))
            h.closed, h.unclear = h.laid, None
        return True

    # ---- the close
    def unclosed(self) -> list[tuple]:
        """The horses laid and not wholly backed at the SP, their race still ahead."""
        return [k for k, h in self.held.items() if h.owed >= DUST and self._ahead(k)]

    def _ahead(self, key: tuple) -> bool:
        return key[0] in self.markets and self.markets[key[0]].start > self.clock()

    def over(self) -> dict:
        """What is backed at the SP beyond the lay, the race still ahead: a back that landed twice."""
        return {k: -h.owed for k, h in self.held.items() if h.owed <= -DUST and self._ahead(k)}

    def gaps(self) -> dict:
        """What Betfair's record shows laid and not backed at the SP where our own notes hold it closed (live)."""
        owed = self.unclosed()
        return {k: v for k, v in self.record.items() if v >= DUST and k not in owed and self._ahead(k)}

    def close(self, key: tuple) -> None:
        """The back at the SP for what is laid and not yet backed. One refused is sent again next minute; one whose fate
        is unclear only once Betfair's record has had three minutes to show it and does not. A horse withdrawn since owes
        nothing: its lay is void."""
        h, now = self.held[key], self.clock()
        if h.owed < DUST or (h.unclear and now - h.unclear < UNCLEAR):
            return
        owed = h.owed
        f = self.x.back_at_bsp(*key, owed, ref(self.day, key[1], sp=True))
        void = "RUNNER_REMOVED" in str(f.error)
        ok = void or f.status in ("PENDING", "SUCCESS")
        h.closed, h.unclear = h.closed + (owed if ok else 0.0), (now if f.status == "UNKNOWN" else None)
        h.refused = f.status == "FAILURE"
        self._keep(self._row("void" if void else "close" if ok else "close_failed", key, asked=owed, bet_id=f.bet_id,
                             status=f.status, error=f.error))
        if not ok:
            log.error("NOT CLOSED: GBP%.2f laid on %s has no back at the SP (%s: %s); GBP%.2f stands to be lost if it wins",
                      owed, self.rows[-1]["runner"] or key, f.status, f.error, h.liability)

    def close_owed(self, refused_only: bool = False) -> None:
        for key in self.unclosed():
            if self.held[key].refused or not refused_only:
                self.close(key)

    def mend(self) -> bool:
        """Betfair's record taken up and every open lay backed. False when the record could not be read: then only the
        backs Betfair itself refused are sent, which a second cannot double."""
        read = self.sync()
        self.close_owed(refused_only=not read)
        return read

    # ---- the new lays
    def may_lay(self) -> bool:
        owed = self.unclosed()
        if not self.halt and len(owed) >= self.cfg["max_unclosed"]:
            self.halt = f"{len(owed)} lays without their back at the SP"
        why = "the job was cancelled" if self.ended else self.halt or self.stopped()
        if not why and self.waiting():
            why = f"a lay with no clear reply may still show on Betfair's record: none before {self.wait.astimezone(UK):%H:%M} UK"
        self.why_not = why
        if why and why not in self._said:
            self._said.add(why)
            log.error("No new lay: %s", why)
            self._keep({"ts": self.clock().isoformat(timespec="seconds"), "mode": self.mode, "event": "stopped",
                        "error": why})
        return not why

    def waiting(self) -> bool:
        return self.wait is not None and self.clock() < self.wait

    def live_backs(self) -> tuple[float, set] | None:
        """The live trader's stakes and horses so far, its ledger and (live) Betfair's record together; None: unread."""
        try:
            staked, backed = live_trader(self.live_ledger())
        except Exception as exc:
            log.error("The live trader's ledger was not read (%s): no new lay", _err(exc))
            return None
        return max(staked, self.live_orders[0]), backed | self.live_orders[1]

    def backs_need(self) -> float:
        """GBP the live trader may still want this morning: its day limit, or GBP live_reserve_per_runner for every runner
        priced today when that is less (what its backs have staked before 08:00, ledger lay-book-bank-1226)."""
        each = self.cfg["live_reserve_per_runner"]
        return self.reserve if each is None else min(self.reserve, each * len(self.prices))

    def account_room(self, staked: float) -> float | None:
        """GBP of liability the account can carry for lays: what it has available, or its room under the exposure limit
        if that is less, after what the live trader may still stake. The trader's stakes are read before the funds, so
        a back between the two readings lowers the room and never raises it."""
        f = self.x.funds() or {}
        has, risk, limit = (_num(f.get(k)) for k in ("available", "exposure", "exposure_limit"))
        if has is None or risk is None or not limit:
            return None
        kept = max(0.0, self.backs_need() - staked) + self.cfg["spare"]
        room = min(has, abs(limit) - abs(risk)) - kept
        self.why_room = (f"GBP{has:,.2f} available, GBP{abs(risk):,.2f} at risk under a limit of GBP{abs(limit):,.2f}, "
                         f"GBP{kept:,.2f} kept for the live trader and the small ones: GBP{room:,.2f} for lays")
        low = self.funds["lowest_room"]
        self.funds["lowest_room"] = round(room if low is None else min(low, room), 2)
        return room

    def step(self) -> None:
        self.began = self.began or self.clock().astimezone(UK).strftime("%H:%M")
        if not self.mend():
            self.why_not = "Betfair's record of the orders could not be read"
            return
        now = self.clock()
        if not self.open <= now <= self.until or not self.may_lay():
            return
        live = self.live_backs()
        if live is None:
            self.why_not = "the live trader's ledger could not be read"
            return
        self.room, self.short = self.account_room(live[0]), {}
        if self.mode == "live":
            if self.room is None:
                self.why_not = "the account's funds could not be read"
                log.error("No new lay this minute: %s", self.why_not)
                return
            self.kernel.state.funds_available = max(self.room, 0.0)
        priced = {mid for mid, _ in self.prices}
        ids = [mid for mid, m in self.markets.items() if mid in priced and m.start - now > self.ahead]
        read_at, books, wanted = self.clock(), self.x.books(ids) if ids else {}, []
        self.looked += 1
        for mid in ids:
            b = books.get(mid)
            if b is None or b.status != "OPEN" or b.inplay:
                continue
            view = MarketView(market=self.markets[mid], book=b, runners=race_views(self.markets[mid], b, self.prices),
                              now=now, closing_fn=lambda v, mid=mid: self._race(mid, v))
            wanted += self.algo.intents(view, [])
        wanted.sort(key=lambda it: -it.expected_value)
        for it in wanted:
            if not self.send(it, read_at):
                break
        if self.short:
            self.funds["minutes"] += 1
            self.funds["horses"] |= set(self.short)
            log.warning("FUNDS, not the market, %s %d lays this minute, GBP%.2f of liability (the account's figures go to "
                        "summary.json)", "stopped or cut" if self.mode == "live" else "would have stopped or cut (paper: laid "
                        "all the same)", len(self.short), sum(self.short.values()))

    def _race(self, mid: str, views: list):
        """The closing model on a race, worked out again only when a price in it has moved."""
        key = tuple((v.selection_id, v.back, v.lay, v.last_traded) for v in views)
        if self._closing.get(mid, (None,))[0] != key:
            self._closing[mid] = (key, closing(views, self.model, self.draws))
        return self._closing[mid][1]

    def size(self, it: Intent, read_at: datetime) -> Intent | None:
        """The order as it stands now: the rule's size after every earlier fill, cut to the race's and the horse's room and the limits.
        None: nothing to send."""
        key, smallest = (it.market_id, it.selection_id), self.cfg["params"]["min_stake"]
        it = self.algo.revise(it)
        if it is None or key in self.unclosed():
            return None                              # nothing wanted, or its last lay is not backed at the SP yet
        race = self.cfg["market_liability"] - sum(h.liability for k, h in self.held.items() if k[0] == key[0])
        # the rule sizes at the best lay and tops up by stake, so a price that moves could take a horse past its figure
        race = min(race, self.cfg["params"]["liability"] - (self.held[key].liability if key in self.held else 0.0))
        if it.liability() > race + 1e-9:
            it = replace(it, size=math.floor(max(race, 0.0) / (it.price - 1.0) * 100) / 100)
            if it.size < smallest:
                self._once("skipped", key, "the race's or the horse's liability is full", **_view(it))
                return None
        v = self.kernel.check(replace(it, book_age_s=(self.clock() - read_at).total_seconds()))
        if "the funds" in v.reason:
            self.short[key] = it.liability(it.size - v.size)
        if not v.ok:
            self._once("skipped", key, v.reason, asked=it.size, **_view(it))
            return None
        return replace(it, size=v.size)

    def send(self, it: Intent, read_at: datetime) -> bool:
        """One lay and its back at the SP. False: no more lays this minute."""
        if self.size(it, read_at) is None:
            return True
        # the last look: Betfair's record, the STOP objects and the live trader's horses as they stand now
        key, live = (it.market_id, it.selection_id), self.live_backs() if self.sync() and self.may_lay() else None
        if live is None:
            return False
        if key in live[1]:
            self._once("skipped", key, "the live trader has backed it", **_view(it))
            return True
        it = self.size(it, read_at)                  # the look may have taken up a lay
        if it is None:
            return True
        said, smallest = _view(it), self.cfg["params"]["min_stake"]
        self.kernel.state.note_sent(it, self.clock().timestamp())
        room = self.room
        f = self.x.lay(*key, it.price, it.size, ref(self.day, key[1]), min_fill=smallest)
        took = f.matched > 0
        self.rows.append(self._row("lay" if took else "not_filled", key, asked=it.size, matched=f.matched or None,
                                   avg_price=f.avg_price or None, bet_id=f.bet_id, status=f.status, error=f.error,
                                   liability=round(f.matched * (f.avg_price - 1), 2) if took else None, **said))
        if took:
            risk = f.matched * (f.avg_price - 1)
            if self.mode != "live" and room is not None and risk > max(room, 0.0):
                self.short[key] = risk - max(room, 0.0)
            self._took(key, f.matched, f.avg_price, self.rows[-1]["runner"])
            self.close(key)                          # backed at the SP before anything else is laid
        elif _short_of_funds(f.error):               # Betfair's own word, whatever our reading of the funds said
            self.short[key], self.why_room = it.liability(), f.error
            log.warning("Betfair refused a lay for want of funds (%s)", f.error)
        elif f.status == "UNKNOWN":
            self.halt = f"the state of the lay on {self.rows[-1]['runner'] or key} is unknown ({f.error})"
        if not took and _unanswered(f.status, f.error):      # not on the record in 15 s: it may still come, and need a back
            self.wait = self.clock() + UNCLEAR
        if not took:                                 # a lay is written with its back
            self.write(self.rows)
        return not _short_of_funds(f.error)

    # ---- the morning
    def full(self) -> bool:
        return self.cfg["params"]["day_liability"] - self.algo.day_liability_used < 1.0

    def finished(self) -> bool:
        now = self.clock()
        return self.ended or now >= self.last or (not self.unclosed() and not self.waiting()
                                                  and (now > self.until or self.full()))

    def run(self, sleep=None) -> None:
        errors, sleep = 0, sleep or _time.sleep
        while not self.finished():
            t, kept = self.clock(), len(self.rows)
            if t >= self.open:
                try:
                    self.step()
                    errors = 0
                except Exception as exc:             # one bad call must not end the morning, nor leave a lay unclosed
                    errors, self.why_not = errors + 1, f"the minute failed ({_err(exc)})"
                    log.exception("step failed (%d in a row): %s", errors, exc)
                    if errors >= 10:
                        self.halt = self.halt or f"{errors} failed steps in a row"
                if len(self.rows) != kept:
                    self.write(self.rows)
            due = max(self.open, t + timedelta(seconds=self.cfg["poll_seconds"]))
            while not self.finished() and self.clock() < due:
                sleep(max(0.01, min(1.0, (due - self.clock()).total_seconds())))
        self.write(self.rows)

    def summary(self) -> dict:
        lays = [h for h in self.held.values() if h.laid > 0]
        return {"day": str(self.day), "mode": self.mode, "horses": len(lays), "staked": round(sum(h.laid for h in lays), 2),
                "liability": round(sum(h.liability for h in lays), 2),
                "stopped": self.halt or ("" if self.full() else self.stopped()),
                "unclosed": [{"market_id": k[0], "selection_id": k[1], "runner": self.held[k].name, "owed": self.held[k].owed}
                             for k in self.unclosed()],
                "first_minute": self.began, "whole_window": self.full() or self.clock() > self.until,
                "minutes_looked": self.looked, "why_not": "" if self.looked else self.why_not,
                "funds_short": {"minutes": self.funds["minutes"], "horses": len(self.funds["horses"]),
                                "lowest_room": self.funds["lowest_room"], "why": self.why_room}}

    def faulty(self) -> bool:
        """Something other than a STOP object, the funds or the market kept new lays from going."""
        return bool(self.halt or (not self.looked and self.why_not
                                  and self.why_not not in {f"{k} is there" for k in STOP_KEYS}))


# ------------------------------------------------------------------------------------------------- the results

def closed_markets(data, mids: list[str]) -> tuple[dict, list]:
    """The closed books: (market, selection) -> (status, SP or None), and the non-runners as (market, selection,
    Betfair's reduction factor in %, when)."""
    runners, out = {}, []
    for i in range(0, len(mids), 10):
        for b in data._read("listMarketBook", {"marketIds": mids[i:i + 10], "priceProjection": {
                "priceData": ["SP_AVAILABLE", "SP_TRADED"]}}) or []:
            for r in b.get("runners") or []:
                key, sp = (str(b["marketId"]), int(r["selectionId"])), _num((r.get("sp") or {}).get("actualSP"))
                runners[key] = (r.get("status"), sp if sp and sp > 1 else None)
                if r.get("status") == "REMOVED":
                    out.append((*key, _num(r.get("adjustmentFactor")) or 0.0,
                                pd.to_datetime(r.get("removalDate"), utc=True, errors="coerce")))
    return runners, out


def price_file_sps(day: date) -> dict:
    """Betfair's price files for the day's racing (in S3 the next day): horse -> (status, SP), for a runner whose closed
    book carried none. A name twice on the day is left out."""
    from betfair_prices import normalise_horse
    from research.arms.core import price_files
    f = price_files(day, "win")
    if f.empty:
        return {}
    f = f.assign(horse=f["selection_name"].map(normalise_horse)).drop_duplicates("horse", keep=False)
    return {r.horse: ("WINNER" if r.win_lose == 1 else "LOSER", float(r.bsp)) for r in f.itertuples() if r.bsp > 1}


def horse_result(fills: list[tuple], backed: float, status: str | None, sp: float | None, heat: int = 1) -> dict:
    """One horse from its fills [(stake, price after the non-runners' cuts)] and the GBP backed at the SP. ``locked``:
    the lay closed evenly at the SP, stake x (1 - price / SP), the figure the tests read; ``pnl``: as the orders pay,
    one stake in ``heat`` on the winner in a dead heat and the rest lost, as Betfair settles it."""
    if status == "REMOVED":
        return {"result": status, "locked": 0.0, "pnl": 0.0}
    stake, cost = sum(s for s, _ in fills), sum(s * p for s, p in fills)
    out = {"result": status or "UNSETTLED", "bsp": sp, "settled_price": round(cost / stake, 4)}
    if status not in ("WINNER", "LOSER") or not sp:
        return {**out, "result": "UNSETTLED"}
    lost, won = stake - backed, backed * (sp - 1.0) - (cost - stake)
    pnl = (won + (heat - 1) * lost) / heat if status == "WINNER" else lost
    return {**out, "locked": round(stake - cost / sp, 2), "pnl": round(pnl, 2)}


def settle_paper(day: date, held: dict, data) -> dict:
    """``held``: (market, selection) -> {fills: [(ts, stake, price)], backed, runner}."""
    from betfair_prices import normalise_horse
    runners, removed = closed_markets(data, sorted({k[0] for k in held}))
    files, out = None, {}
    for key, h in held.items():
        status, sp = runners.get(key, (None, None))
        if status != "REMOVED" and (status not in ("WINNER", "LOSER") or not sp):
            files = price_file_sps(day) if files is None else files
            status, sp = files.get(normalise_horse(h["runner"]), (status, sp))
        fills = []
        for ts, stake, price in h["fills"]:
            cut = math.prod(1 - f / 100 for m, s, f, at in removed if m == key[0] and s != key[1] and at > pd.Timestamp(ts))
            fills.append((stake, max(1.01, price * cut)))
        heat = sum(m == key[0] and st == "WINNER" for (m, _), (st, _) in runners.items())
        out[key] = horse_result(fills, h["backed"], status, sp, max(heat, 1))
    return out


def settle_live(day: date, held: dict, data) -> dict:
    """What Betfair paid under our references (before commission); a horse with nothing settled is void when its book
    says it did not run, else unsettled."""
    runners, _ = closed_markets(data, sorted({k[0] for k in held}))
    bets, by_hand = {}, {}
    for o in data.cleared(sorted({k[0] for k in held})):
        who = str(o.get("customerOrderRef") or "")
        if not who or who.startswith(f"{REF}{day:%m%d}"):
            (bets if who else by_hand).setdefault((str(o["marketId"]), int(o["selectionId"])), []).append(o)
    out = {}
    for key in held:
        got, (status, sp) = bets.get(key, []), runners.get(key, (None, None))
        lays, backs = ([o for o in got if o.get("side") == s] for s in ("LAY", "BACK"))
        price, sp = _settled_price(lays), _settled_price(backs) or sp
        if not got or not price:
            out[key] = {"result": "REMOVED", "locked": 0.0, "pnl": 0.0} if status == "REMOVED" else {"result": "UNSETTLED"}
            continue
        stake = sum(float(o.get("sizeSettled") or 0) for o in lays)
        won = status == "WINNER" if status in ("WINNER", "LOSER") else sum(float(o.get("profit") or 0) for o in lays) < 0
        # what ran without a back, on Betfair's own word: ours, and what was backed by hand net of what was laid by hand
        size = lambda os, side: sum(float(o.get("sizeSettled") or 0) for o in os if o.get("side") == side)  # noqa: E731
        hand = max(0.0, size(by_hand.get(key, []), "BACK") - size(by_hand.get(key, []), "LAY"))
        out[key] = {"open": round(stake - size(backs, "BACK") - hand, 2),
                    "result": "WINNER" if won else "LOSER", "bsp": sp, "settled_price": round(price, 4),
                    "locked": round(stake * (1 - price / sp), 2) if sp else None,
                    "pnl": round(sum(float(o.get("profit") or 0) for o in got), 2)}
    return out


def after_commission(results: dict, field: str, rate: float) -> float:
    """GBP on the day after commission on each market's net winnings."""
    by: dict = {}
    for (mid, _), r in results.items():
        by[mid] = by.get(mid, 0.0) + (r.get(field) or 0.0)
    return round(sum(v - rate * max(v, 0.0) for v in by.values()), 2)


def settle(day: date, mode: str, data, cfg: dict) -> dict | None:
    raw, rows = s3_read(s3_key(mode, day, "summary.json"), tries=4), read_ledger(mode, day)
    summary = json.loads(raw) if raw else None
    if rows is None or ((summary or {}).get("settled") or {}).get("unsettled") == 0:
        # no ledger: its morning laid nothing, and the summary says why. Settled already: that run said what was wrong
        return {**summary, "again": True} if summary and rows is not None else summary
    rows, held = [r for r in rows if r["event"] != "settle"], {}
    for r in rows:
        if r["event"] in ("lay", "sync", "close", "sync_close"):
            h = held.setdefault((str(r["market_id"]), int(float(r["selection_id"]))),
                                {"fills": [], "backed": 0.0, "runner": r["runner"], "row": r})
            if r["event"] in ("lay", "sync"):
                h["fills"].append((r["ts"], float(r["matched"]), float(r["avg_price"])))
            else:
                h["backed"] += float(r["asked"])
    summary = summary or {"day": str(day), "mode": mode, "horses": len(held), **{k: round(sum(
        s * (p - 1.0 if k == "liability" else 1.0) for h in held.values() for _, s, p in h["fills"]), 2)
        for k in ("staked", "liability")}}           # the run was killed before it could write one
    results = (settle_live if mode == "live" else settle_paper)(day, held, data) if held else {}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for key, res in results.items():
        h = held[key]
        stake, cost = sum(s for _, s, _ in h["fills"]), sum(s * p for _, s, p in h["fills"])
        rows.append({**{c: h["row"].get(c) for c in ("mode", "market_id", "venue", "off", "selection_id", "runner",
                                                      "model_price")},
                     "ts": now, "event": "settle", "asked": round(h["backed"], 2), "matched": round(stake, 2),
                     "avg_price": round(cost / stake, 4), "liability": round(cost - stake, 2), **res})
    open_ = {k: results[k].get("open", round(sum(s for _, s, _ in h["fills"]) - h["backed"], 2)) for k, h in held.items()
             if mode == "live" and results[k]["result"] != "REMOVED"}
    open_ = {k: v for k, v in open_.items() if v >= DUST}
    for key, owed in open_.items():
        if results[key]["result"] != "UNSETTLED":
            alarm(f"RAN NOT CLOSED: GBP{owed:.2f} laid on {held[key]['runner'] or key} has no back on Betfair's record, "
                  f"and the race is settled ({results[key]['result']})")
            continue
        alarm(f"NOT CLOSED: GBP{owed:.2f} laid on {held[key]['runner'] or key} has no back at the SP in the ledger. Only a "
              "settle with LAY_BOOK_LIVE=yes can place it (a STOP object keeps new lays off meanwhile), or a hand")
    done = [r for r in results.values() if r["result"] in ("WINNER", "LOSER")]
    summary["settled"] = {
        "horses": len(done), "winners": sum(r["result"] == "WINNER" for r in done),
        "void": sum(r["result"] == "REMOVED" for r in results.values()),
        "unsettled": sum(r["result"] == "UNSETTLED" or r.get("locked") is None for r in results.values()),
        "not_closed": len(open_),
        "locked": round(sum(r.get("locked") or 0.0 for r in done), 2), "pnl": round(sum(r["pnl"] for r in done), 2),
        "locked_after_commission": after_commission(results, "locked", cfg["commission"]),
        "pnl_after_commission": after_commission(results, "pnl", cfg["commission"])}
    s3_put(s3_key(mode, day, "ledger.csv"), ledger_bytes(rows))
    s3_put(s3_key(mode, day, "summary.json"), json.dumps(summary, indent=2).encode())
    return summary


# ------------------------------------------------------------------------------------------------- what the owner sees

def alarm(text: str) -> None:
    """An error GitHub shows on the run."""
    print(f"::error::{text}", flush=True)


def tell(lines: list[str]) -> None:
    """Plain words to the log and to the run's own page on GitHub."""
    text = "\n".join(lines)
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as page:
            page.write(text + "\n\n")


def words(out: dict) -> list[str]:
    """A day's summary.json in plain words. The runs are public: no account balance, no horse's name."""
    real, day, r = out["mode"] == "live", date.fromisoformat(out["day"]), out.get("settled") or {}
    said = [f"### Lay book, {day:%A} {day.day} {day:%B %Y}: {'real orders' if real else 'on paper, no order sent'}"]
    if out.get("nothing"):
        said.append(f"- Nothing was laid: {out['nothing']}.")
    elif out.get("horses"):
        said.append(f"- {_n(out['horses'], 'horse')} laid for GBP{out['staked']:,.2f} of stakes, GBP{out['liability']:,.2f} of "
                    "liability, each to be backed at the Betfair SP for its own stake.")
    else:
        said.append("- No horse was laid.")
    if out.get("minutes_looked"):
        said.append(f"- At work from {out['first_minute']} UK, looking for lays in {_n(out['minutes_looked'], 'minute')}.")
    if out.get("why_not") or out.get("stopped"):
        said.append(f"- New lays stopped: {out.get('why_not') or out['stopped']}.")
    short = out.get("funds_short") or {}
    if short.get("minutes"):
        said.append(f"- The account's money, not the market, {'' if real else 'would have '}stopped or cut lays on "
                    f"{_n(short['horses'], 'horse')}, in {_n(short['minutes'], 'minute')}.")
    left = r.get("not_closed", len(out.get("unclosed") or []))
    if left:
        said.append(f"- **NOT CLOSED: {_n(left, 'lay')} without a back at the SP.** The red line on "
                    f"{'its first settle run' if out.get('again') else 'this run'} says which.")
    if r.get("horses") or r.get("void"):
        said.append(f"- Result after commission: {_gbp(r['locked_after_commission'])} with every lay closed evenly at the SP "
                    f"(the figure the tests read), {_gbp(r['pnl_after_commission'])} as the two orders pay. {r['horses']} ran, "
                    f"{r['winners']} won, {r['void']} did not run.")
    if r.get("unsettled"):
        said.append(f"- {r['unsettled']} not settled yet: read again at the next settle.")
    return said


def _n(k: int, what: str) -> str:
    return f"{k} {what}{'' if k == 1 else 's'}"


def _gbp(x: float) -> str:
    return f"{'-' if x < 0 else '+'}GBP{abs(x):,.2f}"


# ------------------------------------------------------------------------------------------------- the jobs

def sp_markets(data, day: date, countries) -> set:
    """The day's win markets Betfair bets at the SP: a lay in any other could never be closed there."""
    start, end = (f"{t:%Y-%m-%dT%H:%M:%SZ}" for t in uk_day_window(day))
    return {str(m["marketId"]) for m in data._read("listMarketCatalogue", {
        "filter": {"eventTypeIds": ["7"], "marketCountries": list(countries), "marketTypeCodes": ["WIN"], "bspOnly": True,
                   "marketStartTime": {"from": start, "to": end}}, "maxResults": 1000}) or []}


def day_prices(preds: pd.DataFrame, markets: list) -> dict:
    """(market, selection) -> our price, matched as the live trader matches them. The file's own date is always its day's,
    whatever card it was priced from (on 25 Dec 2026, a day with no racing, it held 723 runners): what keeps another day's
    card out is that its runners are not on the day's markets."""
    if not {"market_id", "selection_id"} <= set(preds.columns) or preds["market_id"].isna().any():
        preds = attach_ids(preds, markets)
    return {(str(r.market_id), int(r.selection_id)): float(r.predicted_bfsp)
            for r in preds.dropna(subset=["market_id", "selection_id"]).itertuples() if r.predicted_bfsp > 1}


def session(day: date, live: bool, prices: dict, cfg: dict, tcfg, now) -> LaySession:
    """The day's session on Betfair, taken up from its ledger. A live ledger S3 will not give is never written over: the
    day carries on from Betfair's record alone, under another name and with no new lay. Paper has nothing else: it
    raises."""
    mode, stem = "live" if live else "paper", ""
    try:
        rows = read_ledger(mode, day)
    except Exception:
        if not live:
            raise
        rows, stem = None, f"_unrestored_{now():%H%M%S}"
    x = (LiveLays if live else PaperLays)(BetfairData())
    x.login()
    local = Path("out") / PREFIX / f"ledger_{mode}_{day:%Y-%m-%d}{stem}.csv"
    local.parent.mkdir(parents=True, exist_ok=True)

    def write(got: list[dict]) -> None:
        body = ledger_bytes(got)
        for put in (lambda: s3_put(s3_key(mode, day, f"ledger{stem}.csv"), body), lambda: local.write_bytes(body)):
            try:
                put()
            except Exception as exc:                 # the next order writes it again; live, Betfair has the record too
                log.warning("The ledger was not written (%s)", _err(exc))
    at_sp, markets = sp_markets(x.data, day, tcfg.countries), x.markets(*uk_day_window(day), tcfg.countries)
    for m in markets:
        if m.market_id not in at_sp:
            log.warning("%s %s takes no bets at the SP: left out", m.venue, m.market_id)
    s = LaySession(x, day, prices, [m for m in markets if m.market_id in at_sp], cfg,
                   reserve=tcfg.limits.max_daily_turnover if cfg["live_reserve"] is None else cfg["live_reserve"],
                   model=tcfg.closing_model_novol, draws=tcfg.clv_draws, stop_before_off=tcfg.stop_before_off,
                   live_ledger=lambda: s3_read(f"trading/live/{day:%Y-%m-%d}/ledger.csv"), stopped=stop_switch(now),
                   write=write, clock=now)
    s.listed = len(markets)
    if stem:
        s.stem, s.halt = stem, "the day's ledger could not be read from S3"
    if rows:
        s.restore(rows)
        log.info("Taken up from the ledger: %d horses, GBP%.2f of liability", len(s.held), s.algo.day_liability_used)
    return s


def opened(*a) -> LaySession:
    """The session, tried five times a minute apart: a connection dropped at the start does not cost the morning. What
    Betfair itself refuses is never tried again: it locks an account, the live trader's too, after refused logins."""
    for left in range(4, -1, -1):
        try:
            return session(*a)
        except Exception as exc:
            if not left or isinstance(exc, BetfairAPIError):
                raise
            log.error("Not started (%s): tried again in a minute", _err(exc))
            _time.sleep(60)


def close_left(s: LaySession) -> bool:
    """Any lay without its back at the SP tried again, for a little over three minutes: an unclear back is sent again
    after three. False: Betfair's record was not read, so whether one is open is not known."""
    if not any(m.start > s.clock() for m in s.markets.values()):
        return True                                  # every race is off
    for k in range(11):
        if k:
            _time.sleep(20)
        read = s.mend()
        if s.ended or (read and not s.unclosed() and not s.waiting()):
            break
    if not read:
        alarm("Betfair's record of the day's orders was not read: whether every lay has its back is not known")
    return read


def get_ready(s: LaySession) -> str:
    """The closing model and the day's served prices read into the session; "" or why the morning cannot be worked. The
    prices are read as the window opens, not when the job starts (a file served again in between is the one the live
    trader reads), and looked for each minute to the window's end while they are missing or match nothing."""
    if not s.markets:
        return "Betfair takes no bets at the SP in any of the day's win markets"
    try:
        _closing_model(s.model)
    except Exception as exc:
        return f"the closing model could not be read ({_err(exc)})"
    said = ""
    while not s.ended:
        try:
            s.prices.update(day_prices(load_predictions(s.day, None), list(s.markets.values())))
            why = "" if s.prices else f"none of the runners in predictions/{s.day}.csv is on Betfair's {len(s.markets)} markets"
        except (Exception, SystemExit) as exc:
            why = f"no prices: predictions/{s.day}.csv could not be read ({_err(exc)})"
        if not why or s.clock() >= s.until:
            return why
        if why != said:
            log.warning("%s; looked for each minute to %s UK", why, s.cfg["until"])
            said = why
        _time.sleep(60)
        s.mend()                                     # what an earlier run left open does not wait for the prices
    return "the job was cancelled"


def finish(s: LaySession, nothing: str = "", red: bool = False) -> int:
    """The day's record to S3 and the morning in plain words on the run's page. 1: the owner has to look."""
    code = max(unclosed_code(s), int(red or s.faulty()))
    out = {**s.summary(), **({"nothing": nothing} if nothing else {})}
    try:
        if not nothing:                              # a ledger is a morning worked: the forward test counts them
            s3_put(s3_key(s.mode, s.day, f"ledger{s.stem}.csv"), ledger_bytes(s.rows))
        s3_put(s3_key(s.mode, s.day, f"summary{s.stem}.json"), json.dumps(out, indent=2).encode())
    except Exception as exc:
        alarm(f"The day's record was not written to S3 ({_err(exc)})")
        code = 1
    tell([*words(out), "- The result comes with tonight's settle run (23:05 UTC)." if s.held else ""])
    if red or s.faulty():
        alarm(f"The lay book's morning was not worked as it should be: {nothing or out['why_not'] or out['stopped']}")
    return code


def trade(day: date, live: bool) -> int:
    now = lambda: datetime.now(timezone.utc)  # noqa: E731
    cfg, tcfg = load_settings(), load_config(str(ROOT / "trading" / "config_live.json"), env={})
    first = uk_time_on(day, cfg["from"])
    if day != uk_today() or now() < first - EARLIEST:
        log.warning("Not the morning of %s, or hours before its window (%s UTC): nothing to do", day, f"{now():%d %b %H:%M}")
        return 0
    if not live and live_left(day):                  # said at once, and the run is red whatever paper goes on to do
        return max(1, trade_day(day, live, cfg, tcfg, now, first))
    return trade_day(day, live, cfg, tcfg, now, first)


def trade_day(day: date, live: bool, cfg: dict, tcfg, now, first) -> int:
    while now() < first - timedelta(minutes=1):
        _time.sleep(20)
    s = opened(day, live, {}, cfg, tcfg, now)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: setattr(s, "ended", True))
    s.mend()
    if now() > s.until or s.full():                  # an earlier run's day, or a start too late
        read = close_left(s)
        if s3_read(s3_key(s.mode, day, "summary.json"), tries=4) is not None:
            tell(["Nothing left to do: an earlier run of this morning has the day on its page."])
            return max(unclosed_code(s), int(not read))
        if s.rows or s.listed:                       # it was killed before its summary, or never ran
            late = "" if s.rows else f"no run was at work between {cfg['from']} and {cfg['until']} UK"
            return max(finish(s, late, red=bool(late)), int(not read))
    if not s.listed:
        return finish(s, "no UK or Irish racing today")
    why = get_ready(s)
    if why:
        close_left(s)
        return finish(s, why, red=True)
    log.info("%s %s: %d runners priced in %d markets, GBP%.0f of liability a day, GBP%.0f a race, GBP%.0f kept for the live "
             "trader", s.mode.capitalize(), day, len(s.prices), len(s.markets), cfg["params"]["day_liability"],
             cfg["market_liability"], s.backs_need())
    s.run()
    return finish(s)


def unclosed_code(s: LaySession) -> int:
    """1, and an error GitHub shows on the run, while a lay stands without its back at the SP, in our notes or on
    Betfair's own record, read again here (and once more after 20 s: a back just sent can be slow to show), or with
    more than its own."""
    read = s.sync()
    if not read or s.gaps():
        _time.sleep(20)
        read = s.sync()
    unread = not read and any(m.start > s.clock() for m in s.markets.values())
    if unread:                                       # a lay whose reply was lost could stand there unseen
        alarm("Betfair's record of the day's orders was not read at the end: whether every lay has its back is not known")
    left = {**s.gaps(), **{k: s.held[k].owed for k in s.unclosed()}}
    for key, owed in left.items():
        h = s.held[key]
        alarm(f"NOT CLOSED: GBP{owed:.2f} laid on {h.name or key} has no back at the SP"
              f"{'' if h.owed >= DUST else ' on Betfair (our notes hold one)'}; GBP{h.liability:.2f} is lost if it wins. "
              + ("Look at the account, then run the settle step again before its off, or back it by hand" if h.owed >= DUST
                 else "Look at the account and back it by hand before its off: the settle step will not send it again"))
    for key, more in s.over().items():
        alarm(f"BACKED TWICE: GBP{more:.2f} more at the SP than was laid on {s.held[key].name or key}, lost if it loses. "
              "Betfair cancels no back at the SP: only a lay of it, by hand, closes that")
    return 1 if left or unread or s.over() else 0


def live_left(day: date) -> bool:
    """On paper: whether the day's live ledger holds a lay without its back (the switch was turned off with one open)."""
    try:
        rows = read_ledger("live", day) or []
    except Exception as exc:
        alarm(f"The day's live ledger was not read ({_err(exc)}): whether a real lay stands open is not known")
        return True
    owed: dict = {}
    for r in rows:
        key = (str(r["market_id"]), str(r["selection_id"]))
        if r["event"] in ("lay", "sync"):
            owed[key] = owed.get(key, 0.0) + float(r["matched"])
        elif r["event"] in ("close", "sync_close", "void"):
            owed[key] = owed.get(key, 0.0) - float(r["asked"])
    left = sum(v >= DUST for v in owed.values())
    if left:
        alarm(f"NOT CLOSED: {_n(left, 'real lay')} without a back at the SP, and LAY_BOOK_LIVE is off, so nothing here can "
              "place it. Set it to yes and run the settle step before the off, or back it by hand")
    return bool(left)


def settle_days(day: date, days: int, live: bool) -> int:
    """The last days' results, paper and live, whichever ran, in plain words. With real orders allowed, first any lay of
    the day still without its back at the SP is tried again, if its race is ahead (this step run by hand before the off).
    Never while the trade step can still be at work on the day: it closes its own lays to 07:40 UK, and two at it would
    back twice."""
    cfg, code, back = load_settings(), 0, 0
    now = lambda: datetime.now(timezone.utc)  # noqa: E731
    if day == uk_today() and now() < uk_time_on(day, cfg["close_until"]):
        log.warning("Before %s UK the day is the trade step's: only the days before it are settled", cfg["close_until"])
        back = 1
    elif live and day == uk_today():
        s = opened(day, True, {}, cfg, load_config(str(ROOT / "trading" / "config_live.json"), env={}), now)
        read = close_left(s)
        code = max(unclosed_code(s), int(not read))
    data = BetfairData()
    data.login()
    for d in (day - timedelta(days=k) for k in range(back, days)):
        ran = 0
        for mode in ("paper", "live"):
            try:                                     # one day unread does not keep the others
                out = settle(d, mode, data, cfg)
            except Exception as exc:
                log.exception("%s %s not settled", mode, d)
                alarm(f"The {mode} day {d} was not settled ({_err(exc)}): the next settle reads it again")
                code = ran = 1
                continue
            if out:
                ran, code = 1, code or int(bool((out.get("settled") or {}).get("not_closed")) and not out.get("again"))
                tell(words(out))
        if not ran:
            tell([f"### Lay book, {d}: no run on record"])
    return code


def look(day: date, orders=None) -> int:
    """Read only: each order of the day under our references as Betfair lists it, and whether each lay has its back at the
    SP. 1 when one has not. Nothing is placed, written or taken up."""
    if orders is None:
        data = BetfairData()
        data.login()
        orders = listed(data.client)
    laid, closed = {}, {}
    for o in orders:
        if not str(o.get("customerOrderRef") or "").startswith(f"{REF}{day:%m%d}"):
            continue
        key = (str(o["marketId"]), int(o["selectionId"]))
        print({k: o.get(k) for k in ("marketId", "selectionId", "side", "orderType", "status", "persistenceType", "priceSize",
                                     "bspLiability", "averagePriceMatched", "sizeMatched", "sizeRemaining", "sizeLapsed",
                                     "sizeCancelled", "sizeVoided", "placedDate")})
        if o.get("side") == "LAY":
            laid[key] = laid.get(key, 0.0) + float(o.get("sizeMatched") or 0.0)
        else:
            closed[key] = closed.get(key, 0.0) + sp_stake(o)
    owed = {k: round(v - closed.get(k, 0.0), 2) for k, v in laid.items()}
    print(f"{_n(len(laid), 'horse')} laid for GBP{sum(laid.values()):,.2f}, backed at the SP for GBP{sum(closed.values()):,.2f}; "
          f"without its back: {({k: v for k, v in owed.items() if v >= DUST}) or 'none'}")
    return int(any(v >= DUST for v in owed.values()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--trade", action="store_true", help="the morning's lays, 05:15 to 07:30 UK")
    g.add_argument("--settle", action="store_true", help="the results of the day and the days before it")
    g.add_argument("--look", action="store_true", help="the day's orders under our references as Betfair lists them (read only)")
    ap.add_argument("--live", action="store_true", help="real orders (only with LAY_BOOK_LIVE=yes and the live key)")
    ap.add_argument("--date", default=None, help="UK racing day, YYYY-MM-DD (default today)")
    ap.add_argument("--days", type=int, default=3, help="--settle: this day and the ones before it")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    day = date.fromisoformat(a.date) if a.date else uk_today()
    live = a.live and live_allowed()
    if a.live and not live:
        log.warning("--live without LAY_BOOK_LIVE=yes and the live key: paper")
    key = os.environ.get("BETFAIR_LIVE_APP_KEY")
    if not live and key and os.environ.get("BETFAIR_APP_KEY") == key:
        log.error("Paper on the live key: it is for real orders only. Nothing is read")
        return 1
    try:
        if a.look:
            return look(day)
        return trade(day, live) if a.trade else settle_days(day, a.days, live)
    except Exception as exc:
        log.exception("not finished")
        alarm(f"The lay book's {'trade' if a.trade else 'settle'} step did not finish ({_err(exc)})"
              f"{'; whether every lay has its back is not known: look at the account' if live else ''}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

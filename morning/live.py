"""The morning models, live (the owner, 4 Nov 2026: "Create two live models; Steamers, Quick Returners. Set these up
and run to both win and place", then, asked: the place leg at the place SP has no edge in the research, so WIN only;
"Live now, half stakes"; and "leave the live trader horses out"). Spec: docs/morning_models_live.md.

Two models, each its own ledger, its own references and its own day limit:
  steamer       the CLEAN steamer model (frozen 4 Nov 2026, s3://$BUCKET/paper/morning_edges/model/): its predicted
                log(morning price / BSP) at or above its threshold (the training set's top 5%), 5+ runners
  quick_return  back within 1-4 days, flat / AW / hurdle / chase, 5+ runners
Selections come from the 06:00 card and earlier days only (morning/select.py), written before the trade by the
selection job (s3://$BUCKET/morning/selections/<day>.csv).

The live trader comes first:
  * NO ORDER BEFORE 10:00 UK (ENTRY_UK): the session does nothing at an earlier minute.
  * A horse the live trader has backed today (its ledger, s3://$BUCKET/trading/live/<day>/ledger.csv, read before
    every round of orders) is left alone: `skipped_live`.
  * Every order carries its own reference, "mes<mmdd><selection>" (steamer) or "meq<mmdd><selection>" (quick
    return), never the live trader's "ash<mmdd>": the live trader takes up only its own orders from Betfair's record
    (trading/session.py sync), so it never adopts, lays or settles these.

Staking (half the research's): to win GBP50 (stake = 50 / (price - 1)), GBP100 a bet at most, GBP1 at least (a
smaller stake is not placed), GBP2,000 staked a day per model. One order a selection, at 10:00 UK: a limit back,
FILL_OR_KILL, at the Betfair tick at or above 95% of the best back price, so it takes the best price and walks down
the ladder to 95% of it, and whatever is not matched at once is cancelled (nothing rests in the book). A selection
with no book at 10:00 is tried each minute to 10:15, then dropped. A race off within 2 minutes is not bet.

Real orders only with --live AND the repository variable MORNING_LIVE=yes; otherwise the same session runs on paper
against the live books (PaperExchange). The S3 object morning/STOP (or trading/STOP) stops new orders within a minute;
while S3 will not say whether one is there, or which horses the live trader has backed, no new order goes in (26 Dec
2026): it is asked again each minute to 10:15 UK. The lays that close matched backs, and the settling, go on either way.

A day with no racing: the selection job writes "no racing" and why in place of the selections; the trade job asks
Betfair first, and with no UK or Irish win market that day ends at once, green. Racing and no selections is an error
in both jobs (24 Dec 2026: the selection job had failed green, and the trade job waited 70 minutes for its file).

    python -m morning.live --select                  # the day's selections, from the 06:00 card (GitHub's runner)
    MORNING_LIVE=yes python -m morning.live --trade --live     # 10:00 UK (the morning runner, the live key)
    python -m morning.live --settle [--live]         # the evening: Betfair's record of the settled bets
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import json
import logging
import os
import sys
import time as _time
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "strat"))

log = logging.getLogger("morning.live")
UK = ZoneInfo("Europe/London")

ENTRY_UK = dtime(10, 0)          # no order before this, UK clock (the live trader's morning is its own)
RETRY_UNTIL_UK = dtime(10, 15)   # a selection with no book at 10:00 is tried each minute to here, then dropped
EARLIEST_START_UK = dtime(7, 30)  # a job started earlier than this waits for nothing: it is the wrong firing
TO_WIN = 50.0                    # half the research's GBP100 (the owner, 4 Nov 2026: "half stakes")
MAX_STAKE = 100.0
MIN_STAKE = 1.0                  # Betfair's smallest stake: a to-win stake under it is not placed
DAY_LIMIT = 2000.0               # staked a day, per model
WALK = 0.95                      # the limit: the tick at or above 95% of the best back price
MIN_AHEAD = timedelta(minutes=2)
COMMISSION = (0.02, 0.05)        # the desk's rate and the research's
MODELS = {"steamer": "mes", "quick_return": "meq"}   # model -> order reference prefix (never "ash")
ORDER = ("steamer", "quick_return")                  # a horse both select: the steamer's order first
# The exit (the owner, 16 Nov 2026, on research morning-exit-bsp-1116: "yes change these to live, trade out"): the
# steamer's back is laid at the Betfair SP for a liability equal to its winnings, as the live trader trades out
# (trading/session.py), so it pays nothing if the horse wins and stake x (price - BSP) / (BSP - 1) if it loses. The
# quick return too (the owner, 16 Nov 2026: "quick returners too"), though its edge runs past the BSP: trading out
# gave it GBP5,014 against GBP8,348 held in 2022-26 (research/strat/results_2026-11-16/morning_exit_liability_1116.txt)
EXIT = {"steamer": "trade", "quick_return": "trade"}
MIN_BSP_LIABILITY = 10.0         # the smallest lay at SP sent (trading/config.py min_bsp_liability): under it, held
PREFIX = "morning"
LIVE_TRADER_PREFIX = "ash"
STOP_KEYS = (f"{PREFIX}/STOP", "trading/STOP")
NO_RACING = b"no racing"         # what the day's selections file starts with on a day with no UK or Irish racing
CLOSED_DAYS = {(12, 24), (12, 25)}   # no racing in Britain or Ireland, any year (scripts/db_coverage.py NO_RACING)
#: S3's answers that mean "no such object"; any other error is not an answer (as auto_trade.py MISSING_CODES)
MISSING_CODES = {"404", "NoSuchKey", "NotFound"}
#: what is read between orders gives up within a minute: the library's own waits are a minute a try, and a refused lay
#: may be waiting to be sent again
S3_QUICK = {"connect_timeout": 3, "read_timeout": 10, "retries": {"mode": "standard", "total_max_attempts": 2}}
LEDGER_COLS = ["ts", "mode", "model", "event", "market_id", "venue", "off", "selection_id", "runner", "pred",
               "best_back", "limit", "asked", "matched", "avg_price", "bet_id", "status", "error", "result", "pnl",
               "bsp", "clv"]                   # bsp, clv: written at settle (clv = average price / BSP - 1)


def bucket() -> str:
    return os.environ.get("ULTRA_BETTING_S3_BUCKET") or os.environ.get("PRED_BUCKET") or "ashcroft"


def _s3(**config):
    import boto3
    if not config:
        return boto3.client("s3")
    from botocore.config import Config
    return boto3.client("s3", config=Config(**config))


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:160]}"


def s3_read(key: str) -> bytes | None:
    """The object, or None only where S3 says there is none; any other error is raised: it says nothing about the key
    (until 26 Dec 2026 a STOP that could not be read counted as not set). A key not there is a 404 to these credentials,
    not the 403 S3 gives a caller that may not list the bucket: lay-book.yml run 51913043916 (26 Dec, the same runner)
    laid only once S3 had said so of its three STOP keys, and live-trade.yml run 51516595069 (24 Dec) logs NoSuchKey."""
    try:
        return _s3(**S3_QUICK).get_object(Bucket=bucket(), Key=key)["Body"].read()
    except Exception as exc:
        code = ((getattr(exc, "response", None) or {}).get("Error") or {}).get("Code")
        if str(code) in MISSING_CODES:
            return None
        raise


def stop_set() -> bool:
    """Whether new orders are stopped: morning/STOP or trading/STOP is there. Raises where S3 will not say."""
    return any(s3_read(k) is not None for k in STOP_KEYS)


def s3_get(key: str) -> bytes | None:
    """The object, or None whatever the reason: only where nothing there and nothing read come to the same."""
    try:
        return _s3().get_object(Bucket=bucket(), Key=key)["Body"].read()
    except Exception:
        return None


def s3_put(key: str, body: bytes) -> None:
    """Gives up soon: the ledger is copied between a matched back and its lay at SP, and an S3 that hangs must not hold the
    lay up; the next copy has every row."""
    _s3(**S3_QUICK).put_object(Bucket=bucket(), Key=key, Body=body)


def _fail(why: str) -> None:
    """The run ends red, and says why on its own page."""
    print(f"::error::{why}", flush=True)
    raise SystemExit(1)


def uk_at(day: date, t: dtime) -> datetime:
    return datetime.combine(day, t, tzinfo=UK).astimezone(timezone.utc)


def uk_today(now: datetime | None = None) -> date:
    return (now or datetime.now(timezone.utc)).astimezone(UK).date()


def live_switch_on(env=None) -> bool:
    """The owner's switch for real orders: MORNING_LIVE=yes (a repository variable in the workflow)."""
    env = os.environ if env is None else env
    return str(env.get("MORNING_LIVE", "")).strip().lower() == "yes"


def ref(model: str, day: date, selection_id: int) -> str:
    return f"{MODELS[model]}{day:%m%d}{int(selection_id)}"[:32]


def ours(order: dict, model: str, day: date) -> bool:
    return str(order.get("customerOrderRef") or "").startswith(f"{MODELS[model]}{day:%m%d}")


def to_win_stake(price: float) -> float:
    """GBP50 to win at this price, at most GBP100; floored to the penny."""
    import math
    return math.floor(min(TO_WIN / (float(price) - 1.0), MAX_STAKE) * 100) / 100


def limit_price(best: float) -> float:
    from trading.exchange import tick_up
    return min(float(best), tick_up(float(best) * WALK))


def live_trader_backed(raw: bytes | None) -> set:
    """(market_id, selection_id) the live trader has matched a back on today, from its ledger; none where there is no
    ledger (raw is None). One that came and cannot be read raises: it does not say that no horse is backed."""
    if raw is None:
        return set()
    led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
    if missing := {"event", "market_id", "selection_id", "matched"} - set(led.columns):
        raise ValueError(f"the live trader's ledger came without {sorted(missing)}")
    b = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)]
    return {(str(m), int(s)) for m, s in zip(b["market_id"], b["selection_id"]) if pd.notna(s)}


class MorningSession:
    """One morning: the day's selections, one order each at 10:00 UK, the ledger. ``x`` is an exchange
    (trading.exchange.LiveExchange or PaperExchange, or a stand-in); ``live_ledger`` returns the live trader's ledger
    bytes; ``stopped`` says whether a STOP object is there; either raises where S3 will not say, and no new order goes
    in that minute; ``on_order`` writes the ledger after every order."""

    def __init__(self, x, day: date, selections: pd.DataFrame, markets: list, mode: str,
                 live_ledger=lambda: None, stopped=lambda: False, on_order=lambda rows: None):
        self.x, self.day, self.mode = x, day, mode
        self.markets = {m.market_id: m for m in markets}
        self.sel = selections
        self.live_ledger, self.stopped, self.on_order = live_ledger, stopped, on_order
        self.entry, self.retry_end = uk_at(day, ENTRY_UK), uk_at(day, RETRY_UNTIL_UK)
        self.ledger: list[dict] = []
        self.done: set = set()
        self.staked = {m: 0.0 for m in MODELS}
        self.hedge_due: list[tuple] = []                # (row, market_id, selection_id, liability): a lay to send again
        self.unread = ""                                # why the last round placed nothing new: S3 would not say

    def _row(self, t, r, event, **kw) -> dict:
        m = self.markets.get(str(r.market_id))
        off = m.start.astimezone(UK).strftime("%H:%M") if m else ""
        return {"ts": t.isoformat(), "mode": self.mode, "model": r.model, "event": event,
                "market_id": str(r.market_id), "venue": m.venue if m else "", "off": off,
                "selection_id": int(r.selection_id), "runner": getattr(r, "horse_name", ""),
                "pred": getattr(r, "pred", None), **kw}

    def finished(self, t: datetime) -> bool:
        return t > self.retry_end or (len(self.done) >= len(self.sel) and not self.hedge_due)

    def _trade_out(self, t, r, mid: str, sid: int, liability: float) -> None:
        """The back laid at the SP for ``liability`` (a market-on-close order, matched at the off). A lay Betfair refused is
        sent again next minute to 10:15 UK; one whose outcome cannot be told (UNKNOWN) never is, so it is never laid
        twice."""
        f = self.x.lay_at_bsp(mid, sid, liability, ref(r.model, self.day, sid))
        ok = f.status in ("PENDING", "SUCCESS")
        self.ledger.append(self._row(t, r, "trade_out" if ok else "trade_out_failed", asked=liability,
                                     bet_id=f.bet_id, status=f.status, error=f.error))
        if f.status == "FAILURE" and t < self.retry_end:
            self.hedge_due.append((r, mid, sid, liability))
        self.on_order(self.ledger)

    def step(self, t: datetime) -> None:
        """One minute. Nothing at all before 10:00 UK or after 10:15 UK."""
        if t < self.entry or t > self.retry_end:
            return
        due, self.hedge_due = self.hedge_due, []           # hedges first, STOP or not: a lay only takes risk off
        for r, mid, sid, liab in due:
            self._trade_out(t, r, mid, sid, liab)
        todo = [r for r in self.sel.itertuples(index=False) if (r.model, str(r.market_id), int(r.selection_id))
                not in self.done]
        if not todo:
            return
        try:
            stop = self.stopped()
            live = set() if stop else live_trader_backed(self.live_ledger())
        except Exception as exc:                          # not an answer: no new order until there is one (26 Dec 2026)
            self.unread = _err(exc)
            log.error("No new order this minute: S3 would not say whether a STOP object is there, or which horses the "
                      "live trader has backed (%s); asked again each minute to 10:15 UK", self.unread)
            return
        self.unread = ""
        if stop:
            for r in todo:
                self.done.add((r.model, str(r.market_id), int(r.selection_id)))
                self.ledger.append(self._row(t, r, "stopped"))
            self.on_order(self.ledger)
            return
        books = self.x.books(sorted({str(r.market_id) for r in todo}))
        todo.sort(key=lambda r: ORDER.index(r.model))
        for r in todo:
            mid, sid, key = str(r.market_id), int(r.selection_id), (r.model, str(r.market_id), int(r.selection_id))
            m = self.markets.get(mid)
            if m is None or m.start - t <= MIN_AHEAD:
                self.done.add(key)
                self.ledger.append(self._row(t, r, "too_late"))
                continue
            if (mid, sid) in live:
                self.done.add(key)
                self.ledger.append(self._row(t, r, "skipped_live"))
                continue
            b = books.get(mid)
            q = b.runners.get(sid) if b is not None else None
            if b is None or q is None or q.status != "ACTIVE" or not q.back or b.status != "OPEN" or b.inplay:
                if t >= self.retry_end:
                    self.done.add(key)
                    self.ledger.append(self._row(t, r, "no_book"))
                continue                                     # tried again next minute until 10:15
            self.done.add(key)
            best = float(q.back[0][0])
            stake = to_win_stake(best)
            lim = limit_price(best)
            room = DAY_LIMIT - self.staked[r.model]
            if stake < MIN_STAKE:
                self.ledger.append(self._row(t, r, "below_min", best_back=best, asked=stake))
                continue
            if stake > room:
                self.ledger.append(self._row(t, r, "day_limit", best_back=best, asked=stake))
                continue
            f = self.x.back(mid, sid, lim, stake, ref(r.model, self.day, sid), min_fill=MIN_STAKE)
            ok = f.status == "SUCCESS" and f.matched > 0
            self.staked[r.model] += float(f.matched) if ok else 0.0
            self.ledger.append(self._row(t, r, "back" if ok else "not_filled", best_back=best, limit=lim,
                                         asked=stake, matched=float(f.matched) if ok else 0.0,
                                         avg_price=float(f.avg_price) if ok else None, bet_id=f.bet_id,
                                         status=f.status, error=f.error))
            self.on_order(self.ledger)
            if ok and EXIT[r.model] == "trade":
                liab = math.floor(float(f.matched) * (float(f.avg_price) - 1.0) * 100 + 1e-9) / 100
                if liab < MIN_BSP_LIABILITY:
                    self.ledger.append(self._row(t, r, "held", asked=liab,
                                                 error=f"winnings under GBP{MIN_BSP_LIABILITY:.0f}: not laid"))
                    self.on_order(self.ledger)
                else:
                    self._trade_out(t, r, mid, sid, liab)


def run(session: MorningSession, now=lambda: datetime.now(timezone.utc), sleep=_time.sleep) -> list[dict]:
    """Wait for 10:00 UK, then a round each minute until every selection is done or 10:15 UK has passed."""
    while not session.finished(now()):
        t = now()
        if t < session.entry:
            sleep(min(60.0, max(1.0, (session.entry - t).total_seconds())))
            continue
        session.step(t)
        if not session.finished(now()):
            sleep(60.0)
    return session.ledger


# ------------------------------------------------------------------------------------------------- selection job

class NoRacing(Exception):
    """The day has no UK or Irish racing; the message says how that is known."""


def no_racing(day: date) -> str:
    """Why the day has no UK or Irish racing, or "" where nothing says so: 24 and 25 December never have any, though HRB
    still shows another day's card (25 Dec 2026: Boxing Day's, 33 selections)."""
    return f"never any on {day:%-d %B}" if (day.month, day.day) in CLOSED_DAYS else ""


def trader_found_none(day: date) -> str:
    """The live trader's word, asked only where there is no card: it reads Betfair's markets from 05:15 UK and, with none,
    has written its summary by now. With a card the selections are made whatever it says: the trade job asks Betfair."""
    try:
        s = json.loads(s3_get(f"trading/live/{day:%Y-%m-%d}/summary.json") or b"{}")
        return "the live trader found no UK or Irish market on Betfair" if s.get("markets") == 0 else ""
    except Exception as exc:  # noqa: BLE001 - not known: the day is taken as a racing day
        log.warning("The live trader's summary was not read (%s)", _err(exc))
        return ""


def select_day(day: date) -> pd.DataFrame:
    """The day's selections from the 06:00 card and the HRB database (horse_racing.db in the working directory)."""
    import lightgbm as lgb
    from morning import select as S
    from research.paper import morning_features as MF
    raw, meta = s3_get("paper/morning_edges/model/booster.txt"), s3_get("paper/morning_edges/model/meta.json")
    if raw is None or meta is None:
        raise SystemExit("the frozen steamer model is not in S3 (paper/morning_edges/model/)")
    booster, thr = lgb.Booster(model_str=raw.decode()), float(json.loads(meta)["threshold"])

    class Getter:
        def __call__(self, k):
            return s3_get(k)

        def ls(self, p):
            return [o["Key"] for o in _s3().list_objects_v2(Bucket=bucket(), Prefix=p).get("Contents", [])]
    card = S.read_card(Getter(), day.isoformat())
    if card is None:
        if why := trader_found_none(day):
            raise NoRacing(why)
        _fail(f"No selections: no 06:00 card for {day} in S3 (racecards/{day}_*.csv). If there is racing today the "
              "predictions job kept none: once it has, run the select step again before 10:00 UK. If there is none, "
              "nothing is needed: the trade job asks Betfair.")
    sel = S.select(S.history_with_card(MF.L.load(), card, day.isoformat()), day.isoformat(), booster, thr)
    log.info("%s: %d selections (%s), threshold %.4f", day, len(sel), sel.groupby("model").size().to_dict(), thr)
    return sel


# ------------------------------------------------------------------------------------------------- trade, settle

def _ledger_bytes(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LEDGER_COLS, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode()


def _key(mode: str, day: date, name: str) -> str:
    return f"{PREFIX}/{mode}/{day:%Y-%m-%d}/{name}"


def trade(day: date, live: bool, wait_for_selections: bool = True) -> list[dict]:
    from trading.exchange import BetfairData, LiveExchange, PaperExchange
    from trading.matching import attach_ids
    mode = "live" if live else "paper"
    now = datetime.now(timezone.utc)
    if now > uk_at(day, RETRY_UNTIL_UK):
        log.warning("Started after 10:15 UK: nothing to do today")
        return []
    if now < uk_at(day, EARLIEST_START_UK):
        log.warning("Started before 07:30 UK: not this firing")
        return []
    data = BetfairData()
    x = LiveExchange(data) if live else PaperExchange(data, bank=2 * DAY_LIMIT)
    x.login()
    start = datetime.combine(day, dtime(0, 0), tzinfo=UK).astimezone(timezone.utc)
    markets = x.markets(start, start + timedelta(days=1))
    if not markets:                                        # Betfair's own word, before any wait for the selections
        log.info("No racing: Betfair has no UK or Irish win market on %s. Nothing to do", day)
        return []
    key = f"{PREFIX}/selections/{day:%Y-%m-%d}.csv"
    raw = s3_get(key)
    while raw is None and wait_for_selections and datetime.now(timezone.utc) < uk_at(day, dtime(10, 10)):
        log.warning("The day's selections are not in S3 yet; waiting")
        _time.sleep(120)
        raw = s3_get(key)
    if raw is None or raw.startswith(NO_RACING):
        why = "the day's selections never came (the select step)" if raw is None else \
            f"the selection job wrote '{raw.decode().strip()}'"
        _fail(f"Nothing traded: Betfair has {len(markets)} UK and Irish win markets on {day} and {why}. Before 10:00 UK, "
              "run select again, then trade")
    sel = pd.read_csv(io.BytesIO(raw), dtype={"race_time": str})
    sel = attach_ids(sel, markets)
    unmatched = sel[sel["market_id"].isna()]
    if len(unmatched):
        log.warning("%d selections not found on Betfair: %s", len(unmatched),
                    unmatched[["model", "track", "race_time", "horse_name"]].to_dict("records")[:10])
        if len(unmatched) == len(sel):
            _fail(f"Nothing traded: none of the day's {len(sel)} selections is on Betfair's {len(markets)} UK and Irish "
                  "win markets, as when the card is another day's. Before 10:00 UK, run select again, then trade")
    sel = sel[sel["market_id"].notna()].copy()
    sel["selection_id"] = sel["selection_id"].astype("int64")
    log.info("%s %s: %d selections on Betfair (%s); to win GBP%.0f, at most GBP%.0f a bet, GBP%.0f a day a model",
             mode.capitalize(), day, len(sel), sel.groupby("model").size().to_dict(), TO_WIN, MAX_STAKE, DAY_LIMIT)
    local = Path("out/morning") / f"ledger_{mode}_{day:%Y-%m-%d}.csv"
    local.parent.mkdir(parents=True, exist_ok=True)

    def write(rows):
        body = _ledger_bytes(rows)
        local.write_bytes(body)
        try:
            s3_put(_key(mode, day, "ledger.csv"), body)
        except Exception as exc:                          # the local copy stands; the next order tries again
            log.warning("ledger copy to S3 failed: %s", exc)

    s = MorningSession(x, day, sel, markets, mode, on_order=write, stopped=stop_set,
                       live_ledger=lambda: s3_read(f"trading/live/{day:%Y-%m-%d}/ledger.csv"))
    rows = run(s)
    write(rows)
    ev = pd.DataFrame(rows)
    if len(ev):
        log.info("Done: %s", ev.groupby(["model", "event"]).size().to_dict())
        b = ev[ev["event"] == "back"]
        log.info("Matched GBP%.2f on %d bets (%s)", b["matched"].sum(), len(b),
                 b.groupby("model")["matched"].sum().round(2).to_dict())
    if s.unread:
        _fail("The last selections were not traded: S3 would not say whether a STOP object is there, or which horses "
              f"the live trader has backed, to 10:15 UK ({s.unread})")
    return rows


def settle(day: date, live: bool) -> dict:
    """Each back settled from Betfair's record of the settled bets (live), or from the closed books (paper):
    P&L before commission per bet, then per model the day's net and commission at 2% and 5% on net winnings."""
    from trading.exchange import BetfairData, LiveExchange, PaperExchange
    mode = "live" if live else "paper"
    raw = s3_get(_key(mode, day, "ledger.csv"))
    if raw is None:
        log.warning("No %s ledger for %s", mode, day)
        return {}
    led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str})
    bets = led[led["event"] == "back"].copy()
    data = BetfairData()
    x = LiveExchange(data) if live else PaperExchange(data)
    x.login()
    mids = sorted(bets["market_id"].astype(str).unique())
    pnl, result = {}, {}
    books = {}
    if mids:
        try:
            books = x.books(mids, with_sp=True)               # the result and the BSP of each runner backed
        except Exception as exc:  # noqa: BLE001  live: the P&L stands on Betfair's record without it
            log.warning("No closed books: %s", exc)
            if not live:
                raise
    sp, status = {}, {}
    for mid, q in books.items():
        for sid, rr in q.runners.items():
            status[(str(mid), int(sid))] = rr.status
            if getattr(rr, "bsp", None):
                sp[(str(mid), int(sid))] = float(rr.bsp)
    if live and mids:
        back = {}
        for o in x.cleared(mids):
            r = str(o.get("customerOrderRef") or "")
            if not any(r.startswith(f"{p}{day:%m%d}") for p in MODELS.values()):
                continue                                  # the live trader's bets, or the owner's own
            k = (str(o["marketId"]), int(o["selectionId"]), r[:3])
            pnl[k] = pnl.get(k, 0.0) + float(o.get("profit") or 0.0)   # the back and its lay at the SP, summed
            if o.get("side") == "BACK":
                back[k] = back.get(k, 0.0) + float(o.get("profit") or 0.0)
        for k in pnl:                                      # the closed book's word, else the back's own profit
            st = status.get(k[:2])
            result[k] = st if st in ("WINNER", "LOSER", "REMOVED") else ("WINNER" if back.get(k, 0.0) > 0 else "LOSER")
    elif mids:
        lays = led[led["event"] == "trade_out"]
        for b in bets.itertuples(index=False):
            st = status.get((str(b.market_id), int(b.selection_id)), "")
            k = (str(b.market_id), int(b.selection_id), MODELS[b.model])
            result[k] = st
            pnl[k] = (float(b.matched) * (float(b.avg_price) - 1) if st == "WINNER" else
                      -float(b.matched) if st == "LOSER" else 0.0)
            liab = pd.to_numeric(lays[(lays["model"] == b.model) & (lays["market_id"].astype(str) == str(b.market_id))
                                      & (lays["selection_id"].astype(int) == int(b.selection_id))]["asked"],
                                 errors="coerce").sum()
            bsp = sp.get(k[:2])
            if liab > 0 and st in ("WINNER", "LOSER") and bsp and bsp > 1:
                pnl[k] += -liab if st == "WINNER" else liab / (bsp - 1)
    led["result"] = led["result"].astype(object) if "result" in led.columns else None   # read back blank: floats
    out = []
    for i, b in bets.iterrows():
        k = (str(b.market_id), int(b.selection_id), MODELS[b.model])
        led.loc[i, "result"] = result.get(k, "UNSETTLED")
        led.loc[i, "pnl"] = round(pnl[k], 2) if k in pnl else None
        bsp = sp.get(k[:2])
        led.loc[i, "bsp"] = bsp
        avg = pd.to_numeric(b.get("avg_price"), errors="coerce")
        led.loc[i, "clv"] = round(float(avg) / bsp - 1, 4) if bsp and bsp > 1 and avg == avg and avg > 1 else None
    s3_put(_key(mode, day, "ledger.csv"), _ledger_bytes(led.to_dict("records")))
    summary = {"day": str(day), "mode": mode}
    for model in MODELS:
        b = led[(led["event"] == "back") & (led["model"] == model)]
        p = pd.to_numeric(b["pnl"], errors="coerce")
        e = (1 / pd.to_numeric(b["avg_price"], errors="coerce")).sum()
        wins = int((b["result"] == "WINNER").sum())
        net = float(p.sum())
        summary[model] = {"selections": int((led["model"] == model).sum()), "bets": int(len(b)),
                          "staked": round(float(b["matched"].sum()), 2), "wins": wins, "expected": round(float(e), 3),
                          "unsettled": int(p.isna().sum()), "net_before_commission": round(net, 2),
                          **{f"pnl_{int(c * 100)}pc": round(net - c * max(net, 0.0), 2) for c in COMMISSION},
                          "skipped_live": int(((led["model"] == model) & (led["event"] == "skipped_live")).sum())}
        out.append(summary[model])
    s3_put(_key(mode, day, "summary.json"), json.dumps(summary, indent=2).encode())
    log.info("Settled %s: %s", day, json.dumps(summary))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true", help="the day's selections from the 06:00 card, to S3")
    g.add_argument("--trade", action="store_true", help="the 10:00 UK orders")
    g.add_argument("--settle", action="store_true", help="settle the day's ledger")
    ap.add_argument("--live", action="store_true", help="real orders (only with MORNING_LIVE=yes)")
    ap.add_argument("--date", default=None, help="UK racing day, YYYY-MM-DD (default today)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    day = date.fromisoformat(a.date) if a.date else uk_today()
    live = bool(a.live)
    if live and not live_switch_on():
        log.warning("--live without MORNING_LIVE=yes: paper")
        live = False
    if a.select:
        key, why = f"{PREFIX}/selections/{day:%Y-%m-%d}.csv", no_racing(day)
        try:
            sel = None if why else select_day(day)
        except NoRacing as exc:
            why = str(exc)
        if why:
            s3_put(key, NO_RACING + f": {why}\n".encode())
            print(f"No racing on {day} ({why}): no selections")
            return 0
        buf = io.StringIO()
        sel.to_csv(buf, index=False)
        s3_put(key, buf.getvalue().encode())
        print(sel.to_string())
    elif a.trade:
        trade(day, live)
    else:
        settle(day, live)
    return 0


if __name__ == "__main__":
    sys.exit(main())

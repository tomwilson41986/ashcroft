"""The US contest picks on Betfair: GBP2 at the early price and GBP2 at the BSP on each pick (the owner, 2 Dec 2026:
"place betfair bets, small stakes £2 at early price and BFSP"; "automated today").

The picks are the day's contest lines (entry 1, entry 2, the model line), one row a horse a race, in
``us/picks/live/<YYYY-MM-DD>.csv`` if one was made by hand, else the day's Power Picks download (us/power_picks.py,
s3://$CAPTURE_BUCKET/sources/us/picks/<YYYY-MM-DD>.csv: entries 1 and 2) (track code, race, program, horse, lines). For each pick on a track Betfair lists:

  win     a back of STAKE in the WIN market at the price 2 minutes before the off (TAKE_MINUTES): the best back on
          the book from then, once it holds STAKE there, any part unmatched at the turn in play lapsed (persistence
          LAPSE, US review 7 Dec 2026 section 5; MARKET_ON_CLOSE until then, which took that part at the BSP with no cap);
  place   the same in the race's PLACE market, where Betfair has one.
With no early price holding STAKE by LATE_MINUTES before the off, the bet goes on at the BSP. No bet over 30-1: no
order is sent while the best back or Betfair's near SP is above MAX_EARLY_PRICE (cap_ok; the two together
from the US review of 7 Dec 2026, section 5).
(The owner, 3 Dec 2026: "only win bets and place bets please", "bet early price", "record BFSP"; until then GBP2 at
the early price and at the BSP in the WIN market.) Each settled bet's BSP is recorded by --settle.

Limits (fixed here; the owner's to change): STAKE a bet, at most two bets a pick, no money cap (MAX_DAY_STAKE None:
the day's ceiling is two bets a matched pick); no early back at a price over MAX_EARLY_PRICE (the owner, 25 Nov: "I don't want to bet 30-1 shots at all").
Every order carries its own reference (``usp-w-`` for the WIN bet, ``usp-p-`` for the PLACE bet, then the day as
MMDD and the selection: refs()), and Betfair's record of
orders under that reference is read before placing, so a pick is never bet twice, by a restart or a lost reply.
An order whose reply is lost is looked up under its reference (us/reconcile.py: current, then cleared orders, three
tries over 35 s): found, it is logged as Betfair holds it; absent, it is logged NOT PLACED and never sent again; either
way the night goes on. Only an order whose state the lookup cannot learn stops new bets for the day. The S3 objects
us/STOP and trading/STOP stop new bets. Real orders only with ``--live`` and US_LIVE=yes (us-bets.yml); otherwise every bet is logged, never sent.

Two switches, both off for live orders unless set (us/config.py; US review, 4 Dec 2026):
  US_ORDER_MODE=sp       the whole stake at the BSP (one MARKET_ON_CLOSE back 2 minutes out) in place of the taken
                         price. Unset or 'take': the orders above, unchanged.
  US_BETTOR_HARDEN=yes   a restart keeps every decision in the ledger (bet, refused, skipped), the catalogue is read
                         again every 300 s, and the loop runs until every pick's market is off. Unset: on for
                         paper, off for live.
In every mode each ledger line carries the best back (price, size) when the bet was decided and when the horse was
first seen inside 2 minutes, so the BSP and the taken price can be compared for the same picks (us-sp-vs-take-1205).

    python -m us.bettor --trade --until 03:30            # paper: what it would bet
    US_LIVE=yes python -m us.bettor --trade --live       # real orders (us-bets.yml, on the 'us' runner)
    python -m us.bettor --settle --date 2026-12-02       # Betfair's settled record of the day's bets
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import logging
import math
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from us import config
from us.reconcile import WAITS as RECONCILE_WAITS, reconcile

SYNC_WAITS = (5.0, 15.0, 35.0, 60.0, 120.0)   # seconds before each retry of one orders read: 6 tries, about 4 minutes
SYNC_BATCH = 40                   # picks a listCurrentOrders read: their WIN and PLACE market ids and their two references.
                                  # Every start-up read of 164 or more picks failed with ANGX-0006 (12, 18 and 19 Dec 2026:
                                  # 328 to 336 references in one request) while 105 picks (210 references) read cleanly

log = logging.getLogger(__name__)

STAKE = 2.0                       # GBP a bet (the owner, 5 Dec 2026: "Change stake to £2"; GBP5 3-4 Dec, GBP2 from 2 Dec)
MAX_DAY_STAKE = None              # no money cap (the owner, 3 Dec 2026: "no cap"); the day's ceiling is structural:
                                  # two bets a matched pick (Bettor.max_stake = 2 x STAKE x picks), so no loop can run on
MAX_EARLY_PRICE = 31.0            # no back over 30-1: the cap on the best back and the near SP (cap_ok)
REF_PREFIX = "usp-"
STOP_KEYS = ("us/STOP", "trading/STOP")
LEDGER_PREFIX = "us/bets"         # under the capture bucket: one JSON line a bet a day
PICKS_DIR = Path(__file__).with_name("picks") / "live"
POLL_SECONDS = 15                 # often enough to bet inside the last two minutes
PICKS_RETRY_SECONDS = 600         # with no picks file yet (HRN posted late: 6 Dec 2026), or to look for tracks added
                                  # to it since the start, the picks are read again this often
LATE_MINUTES = 1.0                # with no price holding STAKE by then, the bet goes on at the BSP
TAKE_MINUTES = 2.0                # the price is taken 2 minutes before the scheduled off (the owner, 4 Dec 2026: "Bet 2 mins
                                  # before the off"; 30 minutes from 3 Dec: us/review_day.py on 3 Dec's stream)
#: our track codes -> a word in Betfair's US venue or meeting name (Parx is 'Philadelphia' there)
TRACK_WORD = {"BEL": "belmont", "KEE": "keeneland", "SAR": "saratoga", "PRX": "philadelphia", "TAM": "tampa", "MNR": "mountaineer", "CT": "charles town", "PEN": "penn",
              "GP": "gulfstream", "AQU": "aqueduct", "TUP": "turf paradise", "DED": "delta", "LRL": "laurel",
              "CD": "churchill", "FG": "fair grounds", "SA": "santa anita", "DMR": "del mar", "WO": "woodbine",
              "OP": "oaklawn", "TP": "turfway", "EVD": "evangeline", "RP": "remington", "FL": "finger lakes",
              # the owner, 27 Dec 2026: "yes, add them to Betfair Bettor" (LRC is HRN's code for Los Alamitos' day meeting)
              "HOU": "houston", "ZIA": "zia park", "LRC": "alamitos"}
RACE_RE = re.compile(r"^\s*R(\d+)\b")


def key(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def refs(day: date, selection_id: int) -> dict:
    """The references of the day's two bets on a horse: ``usp-w-MMDD-<selection>`` for its WIN market bet and
    ``usp-p-MMDD-<selection>`` for its PLACE market bet (the owner, 3 Dec 2026: "only win bets and place bets please").
    A reference names the market and the horse only, not the price: in either order mode each bet is the take
    mode's LIMIT at the best back (or its BSP fallback) or the sp mode's MARKET_ON_CLOSE, under the same reference."""
    return {"win": f"{REF_PREFIX}w-{day:%m%d}-{selection_id}"[:32], "place": f"{REF_PREFIX}p-{day:%m%d}-{selection_id}"[:32]}


def mtype(m: dict) -> str:
    return str((m.get("description") or {}).get("marketType") or "WIN")


def load_picks(day: date, path: Path | None = None, store=None) -> pd.DataFrame | None:
    """The day's picks: a file given, else us/picks/live/<day>.csv in the repository (a hand-made override), else
    the Power Picks download's s3://$CAPTURE_BUCKET/sources/us/picks/<day>.csv (us/power_picks.py). None if none."""
    p = path or PICKS_DIR / f"{day:%Y-%m-%d}.csv"
    if p.exists():
        d = pd.read_csv(p, dtype={"program": str})
    elif store is not None and (raw := store.get(f"us/picks/{day:%Y-%m-%d}.csv")):
        import io
        d = pd.read_csv(io.BytesIO(raw), dtype={"program": str})
    else:
        return None
    need = {"track", "race", "program", "horse"}
    if not need <= set(d.columns):
        raise SystemExit(f"{p}: needs columns {sorted(need)}")
    return d.drop_duplicates(["track", "race", "program"]).reset_index(drop=True)


def merge_picks(old: pd.DataFrame, new: pd.DataFrame | None) -> pd.DataFrame | None:
    """The picks with any (track, race, program) of a later read added; None when the later read adds nothing. A pick
    already held is never changed or dropped by a later file."""
    if new is None or new.empty:
        return None
    k = ["track", "race", "program"]
    have = set(map(tuple, old[k].astype(str).values))
    extra = new[[tuple(x) not in have for x in new[k].astype(str).values]]
    if extra.empty:
        return None
    return pd.concat([old, extra], ignore_index=True)


def match_picks(picks: pd.DataFrame, catalogue: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each pick -> its WIN market and selection: the venue word, the race number in the market name, the cloth
    number, the name checked. Returns (matched, unmatched with the reason)."""
    found, missed = [], []
    for p in picks.itertuples(index=False):
        word = TRACK_WORD.get(str(p.track))
        if not word:
            missed.append({**p._asdict(), "why": "track not mapped"}); continue
        mk = [m for m in catalogue if mtype(m) == "WIN"
              and word in str((m.get("event") or {}).get("venue", "")).lower() + " " + str((m.get("event") or {}).get("name", "")).lower()
              and (RACE_RE.match(str(m.get("marketName", ""))) or [None, None])[1] == str(int(p.race))]
        if len(mk) != 1:
            missed.append({**p._asdict(), "why": f"{len(mk)} WIN markets for the race"}); continue
        m = mk[0]
        want = key(p.horse).rstrip("…")[:8]
        hits = [r for r in m.get("runners") or []
                if str((r.get("metadata") or {}).get("CLOTH_NUMBER") or "").lstrip("0") == str(p.program).lstrip("0")]
        if len(hits) != 1:
            hits = [r for r in m.get("runners") or [] if want and key(r.get("runnerName")).startswith(want)]
        if len(hits) != 1:
            missed.append({**p._asdict(), "why": "runner not found"}); continue
        r = hits[0]
        if want and not key(r.get("runnerName")).startswith(want[:5]):
            missed.append({**p._asdict(), "why": f"name disagrees ({r.get('runnerName')})"}); continue
        # its PLACE market: the same event and start; the horse's selection id is the same in both
        pl = [x for x in catalogue if mtype(x) == "PLACE" and (x.get("event") or {}).get("id") == (m.get("event") or {}).get("id")
              and x.get("marketStartTime") == m.get("marketStartTime")
              and any(int(y.get("selectionId", 0)) == int(r["selectionId"]) for y in x.get("runners") or [])]
        found.append({"track": p.track, "race": int(p.race), "program": str(p.program), "horse": p.horse,
                      "lines": getattr(p, "lines", ""), "market_id": m["marketId"], "off": m.get("marketStartTime"),
                      "place_market_id": pl[0]["marketId"] if len(pl) == 1 else None,
                      "selection_id": int(r["selectionId"]), "runner": r.get("runnerName")})
    return found, missed


def depth(q, book) -> dict:
    """Liquidity at the moment of a bet (the owner, 4 Dec 2026: "track liquidity and depth so we can make decisions
    on stake size later"): the money on the best back and lay, the back and lay money on the top three levels, the
    horse's and the market's money matched so far, and the time to the off."""
    bk, ly = list(q.back or [])[:3], list(q.lay or [])[:3]
    return {"bb_price": bk[0][0] if bk else None, "bb_size": round(bk[0][1], 2) if bk else None,
            "bl_price": ly[0][0] if ly else None, "bl_size": round(ly[0][1], 2) if ly else None,
            "back_depth3": round(sum(x[1] for x in bk), 2), "lay_depth3": round(sum(x[1] for x in ly), 2),
            "runner_matched": round(float(q.traded or 0), 2),
            "market_matched": getattr(book, "total_matched", None)}


#: a LIMIT back's persistence (US review, 7 Dec 2026, section 5: "Set LIMIT persistence to LAPSE"). With
#: MARKET_ON_CLOSE the part unmatched at the turn went to the BSP, which no order can cap from above (sp_instruction):
#: LAPSE cancels it at the turn in play, so a LIMIT never becomes an uncapped SP bet
LIMIT_PERSISTENCE = "LAPSE"


def _finite(x) -> float | None:
    """A price as a float; Betfair's "NaN" and "Infinity" projections, blanks and anything not a number, as None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def cap_ok(best_back, spn=None, cap: float = MAX_EARLY_PRICE) -> tuple[bool, str]:
    """The 30-1 cap at the decision: (ok, why). Not ok when the best back or Betfair's near SP (spn) is above ``cap``.
    The far SP was held too from 7 Dec 2026 (US review, section 5) and dropped on 24 Dec 2026 (the owner: "Drop far SP"):
    it prices the SP money alone, so in a thin market it can sit far over a horse's real price. It is still logged
    beside every bet (decision_spf). A price Betfair does not give (None, NaN, Infinity: no projection yet) is not
    known and does not refuse by itself; the best back is the one the caller must hold (the sp mode waits for one)."""
    for name, v in (("best back", best_back), ("near SP", spn)):
        f = _finite(v)
        if f is not None and f > cap:
            return False, f"{name} {f} over 30-1"
    return True, ""


def sp_projection(ex, market_ids: list[str]) -> dict:
    """Betfair's near and far SP for every runner of these markets: {market id: {selection id: (near, far)}}.
    Read-only (listMarketBook with SP_AVAILABLE, which carries the projection; weight 3 a market, 25 a call: under
    Betfair's 200; greyhound/book_record.py: "SP_PROJECTED" is no price-data type). Through the exchange's read-only
    BetfairData client; an exchange with none (a fixture), or a read that fails, gives {} and the cap is held on the
    best back alone for that pass, as before."""
    data = getattr(ex, "data", None)
    if data is None or not market_ids:
        return {}
    out: dict = {}
    try:
        for i in range(0, len(market_ids), 25):
            for m in data._read("listMarketBook", {"marketIds": list(market_ids[i:i + 25]),
                                                   "priceProjection": {"priceData": ["SP_AVAILABLE"]}}) or []:
                out[m["marketId"]] = {int(r["selectionId"]): (_finite((r.get("sp") or {}).get("nearPrice")),
                                                              _finite((r.get("sp") or {}).get("farPrice")))
                                      for r in m.get("runners") or []}
    except Exception as exc:
        log.warning("near and far SP not read (%s): the cap is held on the best back this pass", exc)
        return {}
    return out


def early_instruction(selection_id: int, price: float, ref: str) -> dict:
    return {"selectionId": int(selection_id), "handicap": 0, "side": "BACK", "orderType": "LIMIT",
            "customerOrderRef": ref, "limitOrder": {"size": STAKE, "price": float(price),
                                                     "persistenceType": LIMIT_PERSISTENCE}}


def bsp_instruction(selection_id: int, ref: str) -> dict:
    return {"selectionId": int(selection_id), "handicap": 0, "side": "BACK", "orderType": "MARKET_ON_CLOSE",
            "customerOrderRef": ref, "marketOnCloseOrder": {"liability": STAKE}}


def sp_instruction(selection_id: int, ref: str) -> dict:
    """The sp mode's order: a back of STAKE at the Betfair SP. UNVERIFIED LIVE.

    It is MARKET_ON_CLOSE, not the review's LIMIT_ON_CLOSE at 31.0. A back's limit on close is the lowest price it
    accepts ("LIMIT_ON_CLOSE back: filled at the BSP only if BSP >= the limit", research/strat100/
    strategies_a_market.py line 20; Betfair's own tutorial, betfair-datascientists.github.io/tutorials/
    bettingWithCSVFiles: "price = '3.20' (minimum back price)"), so a 31.0 limit would bet only the 30-1 shots the
    owner does not want and nothing else. No order type caps a back's BSP from above; the cap is held in Bettor.step.
    What the repository shows: the same body with side LAY is sent live (trading/exchange.py lay_at_bsp,
    {"marketOnCloseOrder": {"liability": ...}}), and bsp_instruction above has been this bettor's fallback since
    2 Dec 2026. What it does not show: a back of this type accepted by Betfair (all 117 bets of 3 Dec were LIMIT,
    us/review/bets_2026-12-03.csv), that 'liability' is the backer's stake, or the smallest SP back Betfair takes."""
    return bsp_instruction(selection_id, ref)


def refresh(found: list[dict], picks: pd.DataFrame, catalogue: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """The picks matched again on a catalogue read later: (found, missed, added). A pick already matched keeps its
    record (and what the bettor wrote on it), with the off time as Betfair has it now and a PLACE market listed
    since; a pick whose market is listed now is added; none is ever dropped."""
    now, missed = match_picks(picks, catalogue)
    have = {(p["market_id"], p["selection_id"]): p for p in found}
    added = []
    for n in now:
        old = have.get((n["market_id"], n["selection_id"]))
        if old is None:
            found.append(n)
            added.append(n)
            continue
        old["off"] = n.get("off") or old.get("off")
        if not old.get("place_market_id") and n.get("place_market_id"):
            old["place_market_id"] = n["place_market_id"]
    return found, missed, added


def day_ceiling(found: list[dict], bettor: "Bettor | None" = None, day: date | None = None) -> float:
    """The day's stake ceiling: MAX_DAY_STAKE if one is set, else two bets a matched pick (one where Betfair has no
    PLACE market for it). Given the bettor, the stake restored from the ledger for a reference that is not a bet of
    these picks (a pick since dropped from the picks file) is added: that money is in bettor.staked, and without it
    the ceiling would halt the day that many bets early."""
    if MAX_DAY_STAKE is not None:
        return MAX_DAY_STAKE
    base = STAKE * (len(found) + sum(1 for p in found if p.get("place_market_id")))
    if bettor is None:
        return base
    ours = {r[kind] for p in found for r in [refs(bettor.day, p["selection_id"])]
            for kind, mid in (("win", p["market_id"]), ("place", p.get("place_market_id"))) if mid}
    return base + sum(v for ref, v in bettor.restored.items() if ref not in ours)


def order_size(o: dict) -> float:
    """The stake of an order as Betfair's record holds it (listCurrentOrders): a LIMIT back's priceSize.size, a
    MARKET_ON_CLOSE back's bspLiability (the backer's stake). STAKE only when the record carries neither. Before 7 Dec
    2026 the sync wrote STAKE for every order, so a bet sent at an earlier stake (GBP5 on 3-4 Dec) was logged and
    counted at today's."""
    for v in ((o.get("priceSize") or {}).get("size"), o.get("bspLiability")):
        f = _finite(v)
        if f is not None and f > 0:
            return f
    return STAKE


def decided_status(status) -> str:
    """What a ledger line's status means for a restart: 'placed' (money on, or logged on paper), 'closed' (skipped or
    refused: not asked again), or '' (not a decision)."""
    s = str(status or "")
    if s.startswith(("SUCCESS", "PAPER", "UNKNOWN")):
        return "placed"
    return "closed" if s.startswith(("SKIPPED", "FAILURE", "NOT PLACED")) else ""


class Bettor:
    #: us/guard.Guard: every order through desk/risk.RiskKernel (main sets it; None sends as before, as in old tests)
    guard = None
    #: the store's get: each order's ledger line read back after it is written (main sets it)
    ledger_get = None
    ledger_breaks = 0
    #: the waits before each reconcile try of an order whose state placeOrders left unknown (us/reconcile.py)
    reconcile_waits = RECONCILE_WAITS
    #: the reconcile's sleep (None: time.sleep; tests set their own)
    sleep = None

    def __init__(self, ex, day: date, live: bool, put=None, stopped=lambda: False, max_stake: float | None = None,
                 mode: str | None = None, harden: bool = False, sp_reader=None):
        self.ex, self.day, self.live, self.put, self.stopped = ex, day, live, put, stopped
        self.sp_reader = sp_reader                    # market ids -> {mid: {sid: (near, far)}}; None: sp_projection
        self.mode = mode if mode is not None else config.order_mode()
        if self.mode not in config.ORDER_MODES:
            raise ValueError(f"order mode {self.mode!r}: must be one of {config.ORDER_MODES}")
        self.harden = bool(harden)
        self.first: dict[str, dict] = {}             # ref -> the best back when first seen inside TAKE_MINUTES
        self.over: set = set()                        # refs whose market is in play or closed, or whose horse is out
        self.max_stake = max_stake if max_stake is not None else (MAX_DAY_STAKE or float("inf"))
        self.placed: dict[str, dict] = {}            # ref -> the bet's record
        self.staked = 0.0
        self.halted = ""
        self.lines: list[str] = []
        self.logged: set = set()                      # refs already in the ledger
        self.restored: dict[str, float] = {}         # ref -> the stake of a bet restored from the ledger (hardened)
        self.seen_as: dict[str, dict] = {}           # ref -> why the last pass left a pick unbet (``unbet``; never read
                                                     # by a betting decision)

    def _record(self, rec: dict) -> None:
        self.lines.append(json.dumps(rec, default=str))
        self.logged.add(rec.get("ref"))
        if self.put is not None:
            try:
                self.put(f"{LEDGER_PREFIX}/{self.day:%Y-%m-%d}{'' if self.live else '_paper'}.jsonl",
                         ("\n".join(self.lines) + "\n").encode())
            except Exception as exc:
                log.warning("ledger not written (%s)", exc)

    def sync(self, picks: list[dict]) -> None:
        """Betfair's record of today's orders under our references: what is already bet is never bet again."""
        if not self.live or not picks:
            return
        got = []
        for i in range(0, len(picks), SYNC_BATCH):                 # a few small reads, not one large one (SYNC_BATCH)
            part = picks[i:i + SYNC_BATCH]
            mids = sorted({p["market_id"] for p in part} | {p["place_market_id"] for p in part if p.get("place_market_id")})
            want = [r for p in part for r in refs(self.day, p["selection_id"]).values()]
            got += self._orders_with_retry(mids, want)
        for o in got:
            ref = o.get("customerOrderRef")
            if ref and ref not in self.placed:
                size = order_size(o)
                self.placed[ref] = {"ref": ref, "from": "betfair record", "bet_id": o.get("betId"), "stake": size}
                self.staked += size
                if ref not in self.logged:                  # a bet of an earlier run the ledger lacks: kept in it
                    self._record({"time_utc": o.get("placedDate"), "kind": "win" if ref.startswith(f"{REF_PREFIX}w-") else "place",
                                  "ref": ref, "live": True, "stake": size, "order_type": o.get("orderType"),
                                  "price": None if o.get("orderType") == "MARKET_ON_CLOSE" else (o.get("priceSize") or {}).get("price"),
                                  "market_id": o.get("marketId"), "selection_id": o.get("selectionId"),
                                  "status": "SUCCESS (from Betfair's record)", "bet_id": o.get("betId")})

    def _orders_with_retry(self, mids: list, want: list) -> list:
        """listCurrentOrders, tried again after SYNC_WAITS on any error (12 Dec 2026: one 500 ANGX-0006 on the
        start-up read stopped the bettor for the night with 164 picks matched and none bet; 18 Dec 2026: four failures
        over 55 s did the same, so the waits now run to about 23 minutes). The read changes
        nothing on Betfair, so a retry is safe; if every try fails the error is raised as before, since no bet may go
        on before Betfair's record of what is already bet has been read."""
        sleep = self.sleep or time.sleep
        for i, wait in enumerate((0.0, *SYNC_WAITS)):
            if wait:
                sleep(wait)
            try:
                return self.ex.orders(mids, want)
            except Exception as exc:
                if i == len(SYNC_WAITS):
                    raise
                log.warning("listCurrentOrders failed (try %d of %d): %s; trying again in %.0f s",
                            i + 1, len(SYNC_WAITS) + 1, str(exc)[:200], SYNC_WAITS[i])
        return []

    def load(self, raw: bytes | None) -> None:
        """The day's ledger so far (an earlier run's): kept, never overwritten."""
        for x in (raw or b"").decode().splitlines():
            if x.strip():
                self.lines.append(x)
                try:
                    rec = json.loads(x)
                except ValueError:
                    continue
                ref = rec.get("ref")
                self.logged.add(ref)
                # hardened: every decision of an earlier run stands (a skipped or refused bet is not asked again, a
                # paper bet is not logged twice). Without it, as before: only Betfair's record is restored (sync)
                what = decided_status(rec.get("status")) if self.harden and ref else ""
                if ref and str(rec.get("status") or "").startswith("NOT PLACED"):
                    what = "closed"                 # reconciled absent: never sent again, hardened or not
                if what and ref not in self.placed:
                    self.placed[ref] = rec
                    if what == "placed":
                        self.restored[ref] = float(rec.get("stake") or STAKE)
                        self.staked += self.restored[ref]

    def _send(self, pick: dict, kind: str, instruction: dict, price: float | None, market_id: str | None = None) -> None:
        ref = instruction["customerOrderRef"]
        mid = market_id or pick["market_id"]
        rec = {"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": kind, "ref": ref,
               "live": self.live, "stake": STAKE, "price": price, **{k: pick[k] for k in
               ("track", "race", "program", "horse", "lines", "selection_id", "runner", "off")}, "market_id": mid,
               **(pick.get("_depth") or {}), **(pick.get("_decision") or {})}
        if self.staked + STAKE > self.max_stake + 1e-9:
            self.halted = "day stake reached"
            return
        it = None
        if self.guard is not None:                    # the risk kernel (us/guard.py): the owner's limits, unset binds nothing
            it = self.guard.order(mid, pick["selection_id"], price, pick.get("_decision"))
            v = self.guard.check(it)
            if not v.ok:
                if v.reason.startswith("stale book"):  # asked again on the next pass, on a fresh book
                    log.info("not sent %s: %s", ref, v.reason)
                    return
                rec["status"] = f"REFUSED (risk): {v.reason}"
                self.placed[ref] = rec                  # not asked again tonight
                self._record(rec)
                self._read_back(rec)
                return
        if not self.live:
            rec["status"] = "PAPER"
        else:
            reply = self.ex._place(mid, instruction, ref)
            if reply is None or reply.get("status") not in ("SUCCESS", "FAILURE"):
                # placed or not: Betfair's record under the reference decides (us/reconcile.py; 10 Dec 2026's
                # 500 ANGX-0006 halted the night on one lost reply). Never sent again under any result
                rc = reconcile(self.ex, mid, ref, waits=self.reconcile_waits, sleep=self.sleep or time.sleep)
                rec["reconcile"] = rc
                if rc["result"] == "found":
                    rec.update(status=f"SUCCESS (reconciled from Betfair's record: {rc['state']})",
                               bet_id=rc.get("bet_id"), matched=rc.get("size_matched"), avg_price=rc.get("avg_price"),
                               stake=rc.get("size") or STAKE)
                elif rc["result"] == "absent":
                    rec["status"] = (f"NOT PLACED (reconciled: absent from Betfair's current and cleared orders "
                                     f"after {rc['tries']} tries)")
                else:
                    rec["status"] = f"UNKNOWN (reconcile failed: {rc.get('why')})"
                    self.halted = f"order state unknown ({ref}): no new bets today (reconcile: {rc.get('why')})"
                (log.error if rc["result"] == "failed" else log.warning)(
                    "reconcile %s %s: %s after %d tries, %.0f s (%s)", mid, ref, rc["result"], rc["tries"],
                    rc["waited_s"], rc.get("state") or rc.get("why") or "no order under the reference")
            else:
                rep = (reply.get("instructionReports") or [{}])[0] or {}
                rec.update(status=reply.get("status"), bet_id=rep.get("betId"),
                           matched=rep.get("sizeMatched"), avg_price=rep.get("averagePriceMatched"),
                           error=rep.get("errorCode") or reply.get("errorCode"))
                if reply.get("status") == "FAILURE":
                    self._record(rec)
                    self.placed[ref] = rec                              # a refused bet is not retried
                    return
        # counted at its worst case whatever Betfair's record says: a bet found counts at the larger of the stake sent
        # and the size Betfair holds; one reconciled absent, or unknown, at the stake sent (so the day's exposure is
        # never under what may be on)
        counted = max(STAKE, _finite(rec.get("stake")) or 0.0)
        if it is not None:
            self.guard.sent(replace(it, size=counted) if counted > it.size else it)
        self.placed[ref] = rec
        self.staked += counted
        self._record(rec)
        self._read_back(rec)
        log.info("%s %s %s R%s #%s %s at %s: %s", "LIVE" if self.live else "PAPER", kind, pick["track"], pick["race"],
                 pick["program"], pick["runner"], price or "BSP", rec.get("status"))

    def _read_back(self, rec: dict) -> bool:
        """The ledger line just written, read back from the store (US review 7 Dec 2026, section 5: a ledger-write
        check). A line not found is logged and counted; with the owner's limits set (the guard armed) it also stops
        new bets, since the night's record is then not the ledger's."""
        if self.ledger_get is None or self.put is None:
            return True
        want = json.dumps(rec, default=str)
        try:
            raw = self.ledger_get(f"{LEDGER_PREFIX}/{self.day:%Y-%m-%d}{'' if self.live else '_paper'}.jsonl") or b""
            ok = want in raw.decode().splitlines()
        except Exception as exc:
            log.warning("ledger not read back (%s)", exc)
            ok = False
        if not ok:
            self.ledger_breaks += 1
            log.error("ledger line for %s not found on read-back (%d so far)", rec.get("ref"), self.ledger_breaks)
            if self.guard is not None and self.guard.armed:
                self.halted = f"ledger not confirmed ({rec.get('ref')}): no new bets today"
        return ok

    def _skip(self, pick: dict, kind: str, ref: str, mid: str, why: str) -> None:
        """A bet not made and not asked again, in the ledger with the book it was decided on."""
        self.placed[ref] = {"time_utc": (pick.get("_decision") or {}).get("decision_time_utc"), "ref": ref, "kind": kind,
                            "status": f"SKIPPED: {why}", "live": self.live,
                            **{k: pick.get(k) for k in ("track", "race", "program", "horse", "lines", "selection_id",
                                                        "runner", "off")}, "market_id": mid,
                            **(pick.get("_depth") or {}), **(pick.get("_decision") or {})}
        self._record(self.placed[ref])

    def _left(self, ref: str, why: str, mins: float, now: datetime) -> None:
        """Note why this pass left a pick alone. A pass well before the off, or after it, never hides what was seen at
        the time a bet could have been made."""
        old = self.seen_as.get(ref)
        if old is None or mins <= TAKE_MINUTES or old["mins_to_off"] > TAKE_MINUTES:
            if old is None or not (mins < 0 <= old["mins_to_off"] <= TAKE_MINUTES):
                self.seen_as[ref] = {"why": why, "mins_to_off": round(mins, 2), "at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")}

    def unbet(self, picks: list[dict]) -> list[dict]:
        """Every matched pick with no win bet on, and why (24 Dec 2026: on 23 Dec 31 of 71 matched picks were not bet and
        the log gave no reason, all 16 at Turfway among them). A decision in the ledger gives its own words; a pick
        never decided gives what the last pass near the off saw."""
        out = []
        for p in picks:
            ref = refs(self.day, p["selection_id"])["win"]
            rec = self.placed.get(ref)
            if rec is not None and not str(rec.get("status") or "").startswith(("SKIPPED", "REFUSED", "NOT PLACED", "FAILURE")):
                continue
            left = self.seen_as.get(ref) or {}
            why = str(rec.get("status")) if rec is not None else left.get("why") or "no pass read its market"
            out.append({k: p.get(k) for k in ("track", "race", "program", "horse", "lines", "off", "market_id")}
                       | {"why": why, "mins_to_off": left.get("mins_to_off"), "at_utc": left.get("at_utc")})
        return out

    def _decision(self, ref: str, bb, mins: float, now: datetime) -> dict:
        """The best back as a bet is decided, and as the horse was first seen inside TAKE_MINUTES (the price the take
        mode acts on): logged beside every pick in every mode, for the BSP against the taken price on the same picks."""
        t = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        seen = self.first.setdefault(ref, {"t2_time_utc": t, "t2_mins_to_off": round(mins, 2),
                                           "t2_bb_price": bb[0] if bb else None,
                                           "t2_bb_size": round(bb[1], 2) if bb else None})
        return {"order_mode": self.mode, "decision_time_utc": t, "decision_mins_to_off": round(mins, 2),
                "decision_bb_price": bb[0] if bb else None, "decision_bb_size": round(bb[1], 2) if bb else None, **seen}

    def finished(self, pick: dict) -> bool:
        """Nothing more to do on a pick: each of its bets is decided, or its market is off (hardened runs only)."""
        r = refs(self.day, pick["selection_id"])
        return all(r[kind] in self.placed or r[kind] in self.over
                   for kind, mid in (("win", pick["market_id"]), ("place", pick.get("place_market_id"))) if mid)

    def step(self, picks: list[dict], now: datetime) -> int:
        """One pass: every pick whose market is open and not yet off gets the bets it lacks. The number sent."""
        if self.halted or self.stopped():
            self.halted = self.halted or "STOP object"
            return 0
        todo = [p for p in picks if refs(self.day, p["selection_id"])["win"] not in self.placed
                or (p.get("place_market_id") and refs(self.day, p["selection_id"])["place"] not in self.placed)]
        if self.harden:                                   # a market seen off is not read again (self.over is empty otherwise)
            todo = [p for p in todo if not self.finished(p)]
        if not todo:
            return 0
        books = self.ex.books(sorted({p["market_id"] for p in todo} | {p["place_market_id"] for p in todo if p.get("place_market_id")}))
        # the near and far SP, read only for the markets with a pick inside TAKE_MINUTES (a bet may be decided there)
        due = sorted({mid for p in todo if _minutes_to(p.get("off"), now) <= TAKE_MINUTES
                      for mid in (p["market_id"], p.get("place_market_id")) if mid})
        sp = (self.sp_reader or (lambda mids: sp_projection(self.ex, mids)))(due) if due else {}
        sent = 0
        for p in todo:
            r = refs(self.day, p["selection_id"])
            for kind, mid in (("win", p["market_id"]), ("place", p.get("place_market_id"))):
                if not mid or r[kind] in self.placed:
                    continue
                b = books.get(mid)
                away = _minutes_to(p.get("off"), now)
                if self.harden and b is not None and (b.inplay or b.status == "CLOSED"):
                    self.over.add(r[kind])                      # the race is off: nothing more to decide here
                if b is None or b.inplay or b.status != "OPEN":
                    self._left(r[kind], "no book returned" if b is None else "market in play" if b.inplay
                               else f"market {b.status}", away, now)
                    continue
                q = b.runners.get(p["selection_id"])
                if self.harden and q is not None and q.status != "ACTIVE":
                    self.over.add(r[kind])                      # the horse is out
                if q is None or q.status != "ACTIVE":
                    self._left(r[kind], "horse not in the book" if q is None else f"horse {q.status}", away, now)
                    continue
                mins = away
                if mins > TAKE_MINUTES:                         # not yet: the price is taken from 2 minutes out
                    self._left(r[kind], "never seen inside 2 minutes of the off", mins, now)
                    continue
                bb = q.best_back
                p["_depth"] = depth(q, b)                     # the book as the bet goes on (stake sizing later)
                p["_decision"] = self._decision(r[kind], bb, mins, now)
                spn, spf = (sp.get(mid) or {}).get(p["selection_id"], (None, None))
                p["_decision"].update(decision_spn=spn, decision_spf=spf)
                ok, why = cap_ok(bb[0] if bb else None, spn)
                if not ok:                                      # no 30-1 shots: not bet, and not asked again
                    self._skip(p, kind, r[kind], mid, why)
                    continue
                if self.mode == "sp":
                    # the whole stake at the BSP. The cap cannot ride on the order (sp_instruction), so it is held
                    # above (cap_ok) against the best back, whatever money is on it, and the near SP where
                    # Betfair gives them; with no back price at all the bet waits,
                    # and at LATE_MINUTES is not made: nothing is bet that the cap was never checked against.
                    # take_would: what the take mode would have done on this book (the paired read's other arm)
                    if bb:
                        p["_decision"]["take_would"] = "limit at the best back" if bb[1] >= STAKE else "wait, then the BSP"
                        self._send(p, kind, sp_instruction(p["selection_id"], r[kind]), None, market_id=mid)
                        sent += 1
                    elif mins <= LATE_MINUTES:
                        self._skip(p, kind, r[kind], mid, "no back price to hold the 30-1 cap against")
                    if self.halted:
                        return sent
                    continue
                if bb and bb[1] >= STAKE:                       # the early price: the best back now, the rest lapses
                    self._send(p, kind, early_instruction(p["selection_id"], bb[0], r[kind]), bb[0], market_id=mid)
                    sent += 1
                elif mins <= LATE_MINUTES:  # no early price with GBP STAKE on it by the off
                    self._send(p, kind, bsp_instruction(p["selection_id"], r[kind]), None, market_id=mid)
                    sent += 1
                if r[kind] not in self.placed:
                    self._left(r[kind], "no money at the best back yet, or a stale book", mins, now)
                if self.halted:
                    return sent
        return sent


def _minutes_to(off, now: datetime) -> float:
    try:
        return (pd.Timestamp(off).to_pydatetime() - now).total_seconds() / 60
    except Exception:
        return float("inf")


def stream_markets(day: date) -> set:
    """Every US WIN market of the day in the stream recorder's catalogue (s3 betfair_stream/us/<day>/catalogue.json):
    the settle reads our cleared bets on all of them, so a bet the ledger lacks is still settled."""
    try:
        from betfair_recorder import bucket, s3_client
        raw = s3_client().get_object(Bucket=bucket(), Key=f"betfair_stream/us/{day:%Y-%m-%d}/catalogue.json")["Body"].read()
        return {m["market_id"] for m in json.loads(raw) if m.get("market_id") and m.get("type") in (None, "WIN", "PLACE")}
    except Exception as exc:
        log.warning("stream catalogue not read (%s): settling the ledger's markets only", exc)
        return set()


def loop_done(bettor: Bettor, found: list[dict], missed: list[dict], now: datetime) -> bool:
    """Whether the night's loop may end before --until.

    As it was (not hardened): when no undecided pick has a scheduled off still ahead - which can leave a late race.
    Hardened: only when every matched pick is decided or its market is in play or closed, and no pick is still
    waiting for Betfair to list its race (a pick at a track with no venue word can never match and does not hold the
    loop; any other unmatched pick holds it until --until)."""
    if not bettor.harden:
        return not [p for p in found if any(r not in bettor.placed for r in refs(bettor.day, p["selection_id"]).values())
                    and pd.Timestamp(p["off"]) > pd.Timestamp(now)]
    return all(bettor.finished(p) for p in found) and all(m.get("why") == "track not mapped" for m in missed)


DECISION_COLUMNS = ("order_mode", "decision_time_utc", "decision_mins_to_off", "decision_bb_price", "decision_bb_size",
                    "decision_spn", "decision_spf", "t2_time_utc", "t2_mins_to_off", "t2_bb_price", "t2_bb_size",
                    "take_would")


def take_observed(line: dict) -> bool:
    """Whether a ledger line holds the price the take mode bets at, seen on the book (the paired read
    us-sp-vs-take-1205 as amended 4 Dec 2026 uses these rows only): a take-mode bet sent as a LIMIT (its price), or
    an sp-mode bet whose first book inside TAKE_MINUTES held STAKE on the best back (the take mode would have bet
    there, at decision_bb_price). Not observed: an sp-mode line marked 'wait, then the BSP' - the take mode would
    have kept polling and usually taken a later best back that this ledger never saw - a take-mode bet that went to
    the BSP, a skipped or refused line."""
    if decided_status(line.get("status")) != "placed" or line.get("decision_bb_price") is None:
        return False
    if line.get("order_mode") == "take":
        return line.get("price") is not None
    return line.get("order_mode") == "sp" and line.get("take_would") == "limit at the best back"


def decision_rows(bets: list[dict], paper: list[dict], bsp: dict, cleared_by_ref: dict) -> list[dict]:
    """One row a ledger line (live, then paper): the bet, the book it was decided on, the horse's BSP, and for a live
    bet what Betfair matched and paid. The BSP is None where Betfair gave none (never filled in)."""
    out = []
    for ledger, lines in (("live", bets), ("paper", paper)):
        for x in lines:
            if not x.get("market_id"):
                continue
            c = (cleared_by_ref.get(x.get("ref")) or {}) if ledger == "live" else {}
            out.append({"ledger": ledger, **{k: x.get(k) for k in ("kind", "ref", "track", "race", "program", "horse",
                                                                    "market_id", "selection_id", "status", "stake", "price")},
                        **{k: x.get(k) for k in DECISION_COLUMNS}, "take_observed": take_observed(x),
                        "bsp": bsp.get((x.get("market_id"), int(x.get("selection_id") or 0))),
                        "price_matched": c.get("priceMatched"), "profit": c.get("profit")})
    return out


def stop_check(store) -> bool:
    for k in STOP_KEYS:
        try:
            if store.get(k):
                return True
        except Exception:
            continue
    return False


def main(argv=None) -> int:
    from betfair_recorder import read_catalogue, uk_time_on
    from sources.common import Store
    from trading.exchange import BetfairData, LiveExchange, PaperExchange
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trade", action="store_true")
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--if-unsettled", action="store_true", help="with --settle: nothing for a day settled already")
    ap.add_argument("--live", action="store_true", help="real orders (also needs US_LIVE=yes)")
    ap.add_argument("--date", default=None, help="the US racing day (default today, UK)")
    ap.add_argument("--until", default="04:30", help="UK time to stop (before 12:00: the next morning)")
    ap.add_argument("--picks", default=None)
    a = ap.parse_args(argv)
    from us.stream_record import stop_at, window
    day = date.fromisoformat(a.date) if a.date else datetime.now(timezone.utc).date()
    live = bool(a.live and os.getenv("US_LIVE") == "yes")
    if a.live and not live:
        log.warning("--live without US_LIVE=yes: paper only")
    mode, harden = config.order_mode(), config.harden(live)     # a mistyped switch stops here, before any order
    store = Store()
    data = BetfairData(source="us_bets")
    ex = LiveExchange(data) if live else PaperExchange(data)
    ex.login()
    if a.settle and a.if_unsettled and store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_settled.json") is not None:
        log.info("%s is settled already: its record is left as it is", day)
        return 0
    if a.settle:
        raw = store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}.jsonl") or b""
        bets = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
        mids = sorted({b["market_id"] for b in bets if b.get("market_id")} | stream_markets(day))
        cleared = [c for c in (data.cleared(mids) if mids else [])
                   if str(c.get("customerOrderRef", "")).startswith(REF_PREFIX)]
        # the BSP of every horse bet (the owner, 3 Dec 2026: "record BFSP"), beside the price each bet took
        bsp = {}
        for i in range(0, len(mids), 10):
            for mid, bk in (data.books(mids[i:i + 10], with_sp=True) or {}).items():
                for sid, q in bk.runners.items():
                    bsp[(mid, int(sid))] = q.bsp
        prof = {str(c.get("customerOrderRef")): c for c in cleared}
        rows = [{**{k: x.get(k) for k in ("kind", "ref", "track", "race", "program", "horse", "market_id", "selection_id",
                                          "price", "status", "matched", "avg_price")},
                 "bsp": bsp.get((x.get("market_id"), int(x.get("selection_id") or 0))),
                 "price_matched": (prof.get(x.get("ref")) or {}).get("priceMatched"),
                 "profit": (prof.get(x.get("ref")) or {}).get("profit")} for x in bets if x.get("market_id")]
        have = {x.get("ref") for x in bets}
        rows += [{"kind": "win" if str(c.get("customerOrderRef", "")).startswith(f"{REF_PREFIX}w-") else "place",
                  "ref": c.get("customerOrderRef"), "market_id": c.get("marketId"), "selection_id": c.get("selectionId"),
                  "price": c.get("priceRequested"), "status": "settled (not in the ledger)",
                  "bsp": bsp.get((c.get("marketId"), int(c.get("selectionId") or 0))),
                  "price_matched": c.get("priceMatched"), "profit": c.get("profit")}
                 for c in cleared if c.get("customerOrderRef") not in have]
        store.put(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_bets_bsp.csv", pd.DataFrame(rows).to_csv(index=False).encode())
        out = {"day": str(day), "bets_logged": len(bets), "settled": len(cleared),
               "profit_gbp": round(sum(float(c.get("profit") or 0) for c in cleared), 2),
               "by_kind": {k: round(sum(float(c.get("profit") or 0) for c in cleared
                                        if str(c.get("customerOrderRef", "")).startswith(f"{REF_PREFIX}{k[0]}-")), 2)
                           for k in ("win", "place")}}
        store.put(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_settled.json", json.dumps({**out, "cleared": cleared}, default=str).encode())
        print(json.dumps(out, indent=1))
        try:
            # the book each bet was decided on, beside its BSP: a new file, for the paired read us-sp-vs-take-1205
            # (the live ledger and, where a paper run wrote one, the paper ledger). Written last and never fatal: the
            # files above are as they were
            paper = [json.loads(x) for x in (store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_paper.jsonl") or b"").decode().splitlines()
                     if x.strip()]
            pmids = sorted({x["market_id"] for x in paper if x.get("market_id")} - set(mids))
            for i in range(0, len(pmids), 10):
                for mid, bk in (data.books(pmids[i:i + 10], with_sp=True) or {}).items():
                    for sid, q in bk.runners.items():
                        bsp[(mid, int(sid))] = q.bsp
            store.put(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_decisions_bsp.csv",
                      pd.DataFrame(decision_rows(bets, paper, bsp, prof)).to_csv(index=False).encode())
        except Exception as exc:
            log.warning("decisions file not written (%s)", exc)
        return 0
    until = stop_at(day, a.until)
    picks = load_picks(day, Path(a.picks) if a.picks else None, store)
    while picks is None and datetime.now(timezone.utc) + timedelta(seconds=PICKS_RETRY_SECONDS) < until:
        # 6 Dec 2026: HRN posted the day's PDFs after the 12:07 UTC download and the night bet nothing. Wait for the
        # next download (us-power-picks.yml runs through the evening) rather than stop.
        log.info("no picks for %s yet: reading again in %d s", day, PICKS_RETRY_SECONDS)
        time.sleep(PICKS_RETRY_SECONDS)
        picks = load_picks(day, Path(a.picks) if a.picks else None, store)
    if picks is None:
        print(json.dumps({"day": str(day), "picks": "no data found (no repository file, nothing in S3)"}))
        return 0
    start, end = window(day)
    cat = read_catalogue(data, start, end, ("WIN", "PLACE"), ("US",), event_type="7")
    found, missed = match_picks(picks, cat)
    log.info("catalogue: %s", dict(Counter(mtype(m) for m in cat)))
    try:                                              # every US market type Betfair lists today (read-only): where
        from betfair_recorder import census           # the place bets go if there is no PLACE market
        log.info("US market types today: %s", json.dumps(census(data, day, countries=("US",)), default=str)[:3000])
    except Exception as exc:
        log.warning("US census not read (%s)", exc)
    log.info("picks with a PLACE market: %d of %d", sum(1 for p in found if p.get("place_market_id")), len(found))
    log.info("picks %d: %d on Betfair, %d not (%s)", len(picks), len(found), len(missed),
             sorted({m["why"] for m in missed}))
    ceiling = day_ceiling(found)
    bettor = Bettor(ex, day, live, put=store.put, stopped=lambda: stop_check(store), max_stake=ceiling,
                    mode=mode, harden=harden)
    from us.guard import from_registry                # the risk kernel on every order (US review 7 Dec, PR B)
    bettor.guard, bettor.ledger_get = from_registry(STAKE, funds=ex.funds, live=live), store.get
    log.info("risk kernel: the owner's limits %s", bettor.guard.slots)
    log.info("stake GBP%.2f a bet; the day's ceiling GBP%.2f (two bets a pick)", STAKE, ceiling)
    log.info("order mode %s; hardening %s", mode, "on" if harden else "off")
    bettor.load(store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}{'' if live else '_paper'}.jsonl"))
    bettor.sync(found)
    log.info("risk kernel: %d bets already on today counted", bettor.guard.seed(bettor.lines, STAKE))
    if harden:                                        # with the ledger read: stake restored for a pick no longer in the
        bettor.max_stake = day_ceiling(found, bettor)  # picks file does not use up the ceiling of today's matches
    read_at = picks_at = time.monotonic()
    failed: Counter = Counter()                       # passes that failed, by error: said once each and in the summary
    while datetime.now(timezone.utc) < until and not bettor.halted:
        if not a.picks and time.monotonic() - picks_at >= PICKS_RETRY_SECONDS:
            picks_at = time.monotonic()               # a track posted late joins the night: picks are only ever added
            try:
                again = load_picks(day, None, store)
                new = merge_picks(picks, again)
                if new is not None:
                    picks = new
                    cat = read_catalogue(data, start, end, ("WIN", "PLACE"), ("US",), event_type="7")
                    found, missed, added = refresh(found, picks, cat)
                    log.info("picks read again: %d now, %d more on Betfair", len(picks), len(added))
                    if added:
                        bettor.sync(added)
                    bettor.max_stake = day_ceiling(found, bettor)
            except Exception as exc:
                log.warning("picks not read again (%s): the picks so far stand", exc)
        if harden and time.monotonic() - read_at >= config.CATALOGUE_REFRESH_SECONDS:
            read_at = time.monotonic()                # markets listed since the start, and post times moved
            try:
                cat = read_catalogue(data, start, end, ("WIN", "PLACE"), ("US",), event_type="7")
                found, missed, added = refresh(found, picks, cat)
                if added:
                    log.info("catalogue read again: %d more picks on Betfair (%d not)", len(added), len(missed))
                    bettor.sync(added)
                # the ceiling follows the matches after every read, not only when a pick is added: a PLACE market
                # listed since for a pick already matched is one more bet with no pick added
                bettor.max_stake = day_ceiling(found, bettor)
            except Exception as exc:
                log.warning("catalogue not read again (%s): the picks matched so far stand", exc)
        try:
            bettor.step(found, datetime.now(timezone.utc))
        except Exception as exc:                      # a failed read is retried next pass, never fatal
            log.warning("pass failed: %s", exc)
            failed[str(exc)[:120]] += 1
        if loop_done(bettor, found, missed, datetime.now(timezone.utc)):
            break
        time.sleep(POLL_SECONDS)
    left = bettor.unbet(found)
    for x in left:
        log.info("not bet %s R%s #%s %s: %s", x["track"], x["race"], x["program"], x["horse"], x["why"])
    try:
        store.put(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}{'' if live else '_paper'}_unbet.json", json.dumps(left, default=str).encode())
    except Exception as exc:
        log.warning("the unbet list was not written (%s)", exc)
    print(json.dumps({"day": str(day), "live": live, "order_mode": mode, "hardened": harden,
                      "not_bet": dict(Counter(re.sub(r"[0-9]+(\.[0-9]+)?", "N", x["why"]) for x in left)),
                      "failed_passes": dict(failed),
                      "picks": len(picks), "on_betfair": len(found),
                      "not_on_betfair": missed, "bets": len(bettor.placed), "staked": bettor.staked,
                      "halted": bettor.halted, "ledger_breaks": bettor.ledger_breaks}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

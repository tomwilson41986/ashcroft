"""The US contest picks on Betfair: GBP2 at the early price and GBP2 at the BSP on each pick (the owner, 2 Dec 2026:
"place betfair bets, small stakes £2 at early price and BFSP"; "automated today").

The picks are the day's contest lines (entry 1, entry 2, the model line), one row a horse a race, in
``us/picks/live/<YYYY-MM-DD>.csv`` if one was made by hand, else the day's Power Picks download (us/power_picks.py,
s3://$CAPTURE_BUCKET/sources/us/picks/<YYYY-MM-DD>.csv: entries 1 and 2) (track code, race, program, horse, lines). For each pick on a track Betfair lists:

  early   a back of GBP2 at the best back price on the book, placed once the book offers at least GBP2 there; any
          part not matched by the off is taken at the BSP (persistence MARKET_ON_CLOSE);
  bsp     a back of GBP2 at the BSP (MARKET_ON_CLOSE).

Limits (fixed here; the owner's to change): STAKE a bet, at most two bets a pick, no money cap (MAX_DAY_STAKE None:
the day's ceiling is two bets a matched pick); no early back at a price over MAX_EARLY_PRICE (the owner, 25 Nov: "I don't want to bet 30-1 shots at all").
Every order carries its own reference (``usp-e-``/``usp-s-``, the day, the selection), and Betfair's record of
orders under that reference is read before placing, so a pick is never bet twice, by a restart or a lost reply.
An order whose state cannot be learned stops new bets for the day. The S3 objects us/STOP and trading/STOP stop new
bets. Real orders only with ``--live`` and US_LIVE=yes (us-bets.yml); otherwise every bet is logged, never sent.

    python -m us.bettor --trade --until 03:30            # paper: what it would bet
    US_LIVE=yes python -m us.bettor --trade --live       # real orders (us-bets.yml, on the 'us' runner)
    python -m us.bettor --settle --date 2026-12-02       # Betfair's settled record of the day's bets
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

STAKE = 5.0                       # GBP a bet (the owner, 3 Dec 2026: "£5 per bet"; GBP2 from 2 Dec)
MAX_DAY_STAKE = None              # no money cap (the owner, 3 Dec 2026: "no cap"); the day's ceiling is structural:
                                  # two bets a matched pick (Bettor.max_stake = 2 x STAKE x picks), so no loop can run on
MAX_EARLY_PRICE = 31.0            # no early back over 30-1
REF_PREFIX = "usp-"
STOP_KEYS = ("us/STOP", "trading/STOP")
LEDGER_PREFIX = "us/bets"         # under the capture bucket: one JSON line a bet a day
PICKS_DIR = Path(__file__).with_name("picks") / "live"
POLL_SECONDS = 60
#: our track codes -> a word in Betfair's US venue or meeting name (Parx is 'Philadelphia' there)
TRACK_WORD = {"BEL": "belmont", "KEE": "keeneland", "SAR": "saratoga", "PRX": "philadelphia", "TAM": "tampa", "MNR": "mountaineer", "CT": "charles town", "PEN": "penn",
              "GP": "gulfstream", "AQU": "aqueduct", "TUP": "turf paradise", "DED": "delta", "LRL": "laurel",
              "CD": "churchill", "FG": "fair grounds", "SA": "santa anita", "DMR": "del mar", "WO": "woodbine",
              "OP": "oaklawn", "TP": "turfway", "EVD": "evangeline", "RP": "remington", "FL": "finger lakes"}
RACE_RE = re.compile(r"^\s*R(\d+)\b")


def key(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def refs(day: date, selection_id: int) -> dict:
    return {"early": f"{REF_PREFIX}e-{day:%m%d}-{selection_id}"[:32], "bsp": f"{REF_PREFIX}s-{day:%m%d}-{selection_id}"[:32]}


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


def match_picks(picks: pd.DataFrame, catalogue: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each pick -> its WIN market and selection: the venue word, the race number in the market name, the cloth
    number, the name checked. Returns (matched, unmatched with the reason)."""
    found, missed = [], []
    for p in picks.itertuples(index=False):
        word = TRACK_WORD.get(str(p.track))
        if not word:
            missed.append({**p._asdict(), "why": "track not mapped"}); continue
        mk = [m for m in catalogue
              if word in str((m.get("event") or {}).get("venue", "")).lower() + " " + str((m.get("event") or {}).get("name", "")).lower()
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
        found.append({"track": p.track, "race": int(p.race), "program": str(p.program), "horse": p.horse,
                      "lines": getattr(p, "lines", ""), "market_id": m["marketId"], "off": m.get("marketStartTime"),
                      "selection_id": int(r["selectionId"]), "runner": r.get("runnerName")})
    return found, missed


def early_instruction(selection_id: int, price: float, ref: str) -> dict:
    return {"selectionId": int(selection_id), "handicap": 0, "side": "BACK", "orderType": "LIMIT",
            "customerOrderRef": ref, "limitOrder": {"size": STAKE, "price": float(price),
                                                     "persistenceType": "MARKET_ON_CLOSE"}}


def bsp_instruction(selection_id: int, ref: str) -> dict:
    return {"selectionId": int(selection_id), "handicap": 0, "side": "BACK", "orderType": "MARKET_ON_CLOSE",
            "customerOrderRef": ref, "marketOnCloseOrder": {"liability": STAKE}}


class Bettor:
    def __init__(self, ex, day: date, live: bool, put=None, stopped=lambda: False, max_stake: float | None = None):
        self.ex, self.day, self.live, self.put, self.stopped = ex, day, live, put, stopped
        self.max_stake = max_stake if max_stake is not None else (MAX_DAY_STAKE or float("inf"))
        self.placed: dict[str, dict] = {}            # ref -> the bet's record
        self.staked = 0.0
        self.halted = ""
        self.lines: list[str] = []

    def _record(self, rec: dict) -> None:
        self.lines.append(json.dumps(rec, default=str))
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
        mids = sorted({p["market_id"] for p in picks})
        want = [r for p in picks for r in refs(self.day, p["selection_id"]).values()]
        for o in self.ex.orders(mids, want):
            ref = o.get("customerOrderRef")
            if ref and ref not in self.placed:
                self.placed[ref] = {"ref": ref, "from": "betfair record", "bet_id": o.get("betId")}
                self.staked += STAKE

    def _send(self, pick: dict, kind: str, instruction: dict, price: float | None) -> None:
        ref = instruction["customerOrderRef"]
        rec = {"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": kind, "ref": ref,
               "live": self.live, "stake": STAKE, "price": price, **{k: pick[k] for k in
               ("track", "race", "program", "horse", "lines", "market_id", "selection_id", "runner", "off")}}
        if self.staked + STAKE > self.max_stake + 1e-9:
            self.halted = "day stake reached"
            return
        if not self.live:
            rec["status"] = "PAPER"
        else:
            reply = self.ex._place(pick["market_id"], instruction, ref)
            if reply is None or reply.get("status") not in ("SUCCESS", "FAILURE"):
                got = self.ex.orders([pick["market_id"]], [ref])          # placed or not: Betfair's record decides
                if got:
                    rec.update(status="SUCCESS (confirmed from Betfair's record)", bet_id=got[0].get("betId"))
                else:
                    rec["status"] = "UNKNOWN"
                    self.halted = f"order state unknown ({ref}): no new bets today"
            else:
                rep = (reply.get("instructionReports") or [{}])[0] or {}
                rec.update(status=reply.get("status"), bet_id=rep.get("betId"),
                           matched=rep.get("sizeMatched"), avg_price=rep.get("averagePriceMatched"),
                           error=rep.get("errorCode") or reply.get("errorCode"))
                if reply.get("status") == "FAILURE":
                    self._record(rec)
                    self.placed[ref] = rec                              # a refused bet is not retried
                    return
        self.placed[ref] = rec
        self.staked += STAKE
        self._record(rec)
        log.info("%s %s %s R%s #%s %s at %s: %s", "LIVE" if self.live else "PAPER", kind, pick["track"], pick["race"],
                 pick["program"], pick["runner"], price or "BSP", rec.get("status"))

    def step(self, picks: list[dict], now: datetime) -> int:
        """One pass: every pick whose market is open and not yet off gets the bets it lacks. The number sent."""
        if self.halted or self.stopped():
            self.halted = self.halted or "STOP object"
            return 0
        todo = [p for p in picks if any(r not in self.placed for r in refs(self.day, p["selection_id"]).values())]
        if not todo:
            return 0
        books = self.ex.books(sorted({p["market_id"] for p in todo}))
        sent = 0
        for p in todo:
            b = books.get(p["market_id"])
            if b is None or b.inplay or b.status != "OPEN":
                continue
            q = b.runners.get(p["selection_id"])
            if q is None or q.status != "ACTIVE":
                continue
            r = refs(self.day, p["selection_id"])
            if r["bsp"] not in self.placed:
                self._send(p, "bsp", bsp_instruction(p["selection_id"], r["bsp"]), None)
                sent += 1
            bb = q.best_back
            if r["early"] not in self.placed and bb and bb[1] >= STAKE and bb[0] <= MAX_EARLY_PRICE:
                self._send(p, "early", early_instruction(p["selection_id"], bb[0], r["early"]), bb[0])
                sent += 1
            if self.halted:
                break
        return sent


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
    store = Store()
    data = BetfairData(source="us_bets")
    ex = LiveExchange(data) if live else PaperExchange(data)
    ex.login()
    if a.settle:
        raw = store.get(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}.jsonl") or b""
        bets = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
        mids = sorted({b["market_id"] for b in bets})
        cleared = [c for c in (data.cleared(mids) if mids else [])
                   if str(c.get("customerOrderRef", "")).startswith(REF_PREFIX)]
        out = {"day": str(day), "bets_logged": len(bets), "settled": len(cleared),
               "profit_gbp": round(sum(float(c.get("profit") or 0) for c in cleared), 2),
               "by_kind": {k: round(sum(float(c.get("profit") or 0) for c in cleared
                                        if str(c.get("customerOrderRef", "")).startswith(f"{REF_PREFIX}{k[0]}-")), 2)
                           for k in ("early", "sp")}}
        store.put(f"{LEDGER_PREFIX}/{day:%Y-%m-%d}_settled.json", json.dumps({**out, "cleared": cleared}, default=str).encode())
        print(json.dumps(out, indent=1))
        return 0
    picks = load_picks(day, Path(a.picks) if a.picks else None, store)
    if picks is None:
        print(json.dumps({"day": str(day), "picks": "no data found (no repository file, nothing in S3)"}))
        return 0
    start, end = window(day)
    cat = read_catalogue(data, start, end, ("WIN",), ("US",), event_type="7")
    found, missed = match_picks(picks, cat)
    log.info("picks %d: %d on Betfair, %d not (%s)", len(picks), len(found), len(missed),
             sorted({m["why"] for m in missed}))
    ceiling = MAX_DAY_STAKE if MAX_DAY_STAKE is not None else 2 * STAKE * len(found)
    bettor = Bettor(ex, day, live, put=store.put, stopped=lambda: stop_check(store), max_stake=ceiling)
    log.info("stake GBP%.2f a bet; the day's ceiling GBP%.2f (two bets a pick)", STAKE, ceiling)
    bettor.sync(found)
    until = stop_at(day, a.until)
    while datetime.now(timezone.utc) < until and not bettor.halted:
        try:
            bettor.step(found, datetime.now(timezone.utc))
        except Exception as exc:                      # a failed read is retried next pass, never fatal
            log.warning("pass failed: %s", exc)
        left = [p for p in found if any(r not in bettor.placed for r in refs(day, p["selection_id"]).values())
                and pd.Timestamp(p["off"]) > pd.Timestamp(datetime.now(timezone.utc))]
        if not left:
            break
        time.sleep(POLL_SECONDS)
    print(json.dumps({"day": str(day), "live": live, "picks": len(picks), "on_betfair": len(found),
                      "not_on_betfair": missed, "bets": len(bettor.placed), "staked": bettor.staked,
                      "halted": bettor.halted}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

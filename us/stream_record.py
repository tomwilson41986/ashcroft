"""Betfair's Exchange Stream for the US thoroughbred WIN and PLACE markets, recorded raw, for trading research.

The owner, 2 Dec 2026: "track markets in detail so we can evaluate trading strategies including back to lay". The
nightly price files cannot do it: their in-running low (IPMIN) is the 1001 placeholder on most US runners and the US
place files are empty (ledger us-picks-bsp-1202). The stream carries what a back-to-lay or any in-running test needs:
the whole ladder (EX_ALL_OFFERS), the money traded at each price (EX_TRADED), the last traded price, the market's
definition (in play, status, removals, the BSP and the result once settled) and the SP projections.

Read-only: it logs in, subscribes to market data and writes what arrives. The connection, the subscription loop and
the raw writer are the greyhound recorder's (greyhound/stream_record.py, unchanged). Nothing here can place or cancel
an order: the stream's order subscription is never sent, and BetfairData has no order call.

The choice of markets is this module's own (``Tape.pick``; the review of 4 Dec 2026, item 9). The horse recorder's
rule (research/horse_stream_record.not_yet_off) drops a market 15 minutes after its scheduled off, and a US race that
goes off late then loses its in-running tape, its BSP and its result. Here a market is kept until its definition is
CLOSED or ``HOLD_MINUTES`` (45) after the scheduled off, whichever comes first. A subscription still takes at most
``MAX_MARKETS``: the markets furthest from their off wait, and every one left out is logged and counted in the status.

``Tape`` wraps the writer and reads each line as it is written: the last definition of each market, the stream's
``initialClk`` and ``clk``, and the time between one connection's last line and the next connection. After a dropped
connection the same set of markets is asked for again with the two tokens, so Betfair sends what changed in the gap
and not only a fresh image (``--no-resume`` turns this off; a refused or dead resume falls back to a full image).
At the end one completeness line goes to ``.../completeness-<HHMMSS of the run's start, UTC>.json``: the share of
the markets on the tape whose last definition is CLOSED with a BSP and a winner, and the reconnect gaps. It counts
what this run saw; us/review_day.py counts the same from the whole day's parts.

What differs from the GB/IE horse recorder:
- the markets: horse racing (event type 7), WIN and PLACE, country US, from 14:00 UK on the US racing day to 06:00
  UK the next morning (US cards run from about 17:00 to 04:00 UK);
- every change as Betfair sends it (``conflateMs`` 0): in running a US race lasts one to two minutes;
- the catalogue (runner names, cloth numbers, trainer, jockey) saved beside the parts, so a pick joins its runner;
- to ``s3://$CAPTURE_BUCKET/betfair_stream/us/<day>/part-NNN.jsonl.gz`` and ``.../catalogue.json``; the state each
  minute to ``betfair_live/<day>/status_us_stream.json``;
- a second run on the same day starts its parts after those already in S3 (the writer counts local parts only, and an
  uploaded part is deleted locally, so without this a restart would write over part-000).

``--check-status`` reads the status file back and exits 1 if it is missing or stale, or if it shows a night with no
market data: no line, the catalogue never read, authentication refused on most connections, no market subscribed or
on the tape, or under half the catalogue on the tape (``status_problem``). us-stream.yml runs it after the recorder,
so a night that stopped early or recorded nothing does not finish green. The connection loop writes the connection
message and the authentication reply before it checks the reply and never stops for an error, so a line count above
zero and a clean exit do not show that a market was recorded.

A refused stream authentication makes the next connection log in again (``credentials_from``; at most once every
``RELOGIN_SECONDS``): a session that expires during the 15-hour night is replaced, where before the token was only
replaced when empty.

Where it runs: us-stream.yml, on a runner of its own (US_RUNNER), never the live trader's. It needs the live key
(Betfair opens the stream on no delayed key).

    BETFAIR_APP_KEY=<the live key> python -m us.stream_record --until 04:45
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from greyhound import stream_record as sr

log = logging.getLogger(__name__)

HORSE_RACING = "7"
PREFIX = "betfair_stream/us"
COUNTRIES = ("US",)
MARKET_TYPES = ("WIN", "PLACE")
CONFLATE_MS = 0
WINDOW_FROM = "14:00"            # UK, on the US racing day
WINDOW_TO = "06:00"              # UK, the next morning
UNTIL = "04:45"                  # UK, the next morning: stop before any morning job wants a machine
HOLD_MINUTES = 45.0              # a market stays subscribed this long after its scheduled off, unless CLOSED sooner
MAX_MARKETS = sr.MAX_MARKETS     # 190: under Betfair's default subscription limit of 200
STALE_SECONDS = 300.0            # the status is written each minute: older than this and the recorder had stopped
RELOGIN_SECONDS = 300.0          # after a refused stream authentication, at most one new login in this long
MIN_ON_TAPE = 0.5                # --check-status fails a night with under this share of the catalogue on the tape
MIN_AUTH_FAILURES = 3            # ... or with this many refused authentications that are over half the connections
GAPS_KEPT = 200                  # reconnect gaps listed in the completeness line (all are counted)
IDS_KEPT = 60                    # market ids listed under each heading of the completeness line (all are counted)
SETTLED = ("WINNER", "LOSER", "PLACED")
_PART = re.compile(r"part-(\d+)\.jsonl\.gz$")
_Z = "%Y-%m-%dT%H:%M:%SZ"


def window(day: date) -> tuple[datetime, datetime]:
    """The UTC span of a US racing day's markets: 14:00 UK that day to 06:00 UK the next."""
    from betfair_recorder import uk_time_on
    return uk_time_on(day, WINDOW_FROM), uk_time_on(day + timedelta(days=1), WINDOW_TO)


def stop_at(day: date, until: str) -> datetime:
    """``until`` is a UK time the next morning (before 12:00), or that evening (12:00 or later)."""
    from betfair_recorder import uk_time_on
    hh = int(until.split(":")[0])
    return uk_time_on(day + timedelta(days=1) if hh < 12 else day, until)


def catalogue_record(markets: list[dict]) -> list[dict]:
    """The catalogue fields a pick needs to find its runner: market, start, type, venue, race name, and each runner's
    selection id, name, cloth number, stall, jockey and trainer."""
    out = []
    for m in markets:
        ev = m.get("event") or {}
        runners = []
        for r in m.get("runners") or []:
            md = r.get("metadata") or {}
            runners.append({"selection_id": r.get("selectionId"), "name": r.get("runnerName"),
                            "cloth": md.get("CLOTH_NUMBER") or md.get("CLOTH_NUMBER_ALPHA"),
                            "stall": md.get("STALL_DRAW"), "jockey": md.get("JOCKEY_NAME"),
                            "trainer": md.get("TRAINER_NAME"), "sort": r.get("sortPriority")})
        out.append({"market_id": m.get("marketId"), "start": m.get("marketStartTime"),
                    "type": (m.get("description") or {}).get("marketType"), "market_name": m.get("marketName"),
                    "venue": ev.get("venue"), "event_name": ev.get("name"), "country": ev.get("countryCode"),
                    "runners": runners})
    return out


def market_state(defn: dict) -> dict:
    """What a market definition says of the tape's completeness: its status, type, whether any runner carries a BSP
    and whether any runner is the WINNER; the settled runners without a BSP are counted."""
    runners = defn.get("runners") or []
    settled = [r for r in runners if str(r.get("status")) in SETTLED]

    def has_bsp(r) -> bool:
        try:
            return float(r.get("bsp")) > 1.0
        except (TypeError, ValueError):
            return False

    return {"status": defn.get("status"), "type": defn.get("marketType"),
            "bsp": any(has_bsp(r) for r in runners), "winner": any(str(r.get("status")) == "WINNER" for r in runners),
            "settled_no_bsp": sum(1 for r in settled if not has_bsp(r))}


def completeness(states: dict, gaps: list[dict], catalogue_ids=None, left_out=()) -> dict:
    """The completeness line. ``states``: market id -> ``market_state`` of its last definition, for every market
    that reached the tape. A market is complete when that definition is CLOSED and carries a BSP and a winner."""
    def ok(v) -> bool:
        return v["status"] == "CLOSED" and v["bsp"] and v["winner"]

    def ids(cond) -> list[str]:
        return sorted(m for m, v in states.items() if cond(v))

    done = ids(ok)
    not_closed = ids(lambda v: v["status"] != "CLOSED")
    no_winner = ids(lambda v: v["status"] == "CLOSED" and not v["winner"])
    no_bsp = ids(lambda v: v["status"] == "CLOSED" and v["winner"] and not v["bsp"])
    by_type: dict = {}
    for v in states.values():
        t = by_type.setdefault(str(v["type"]), {"markets": 0, "complete": 0})
        t["markets"] += 1
        t["complete"] += int(bool(ok(v)))
    for t in by_type.values():
        t["share"] = round(t["complete"] / t["markets"], 4)
    secs = [g["seconds"] for g in gaps]
    out = {"markets_on_tape": len(states), "complete": len(done),
           "share_complete": round(len(done) / len(states), 4) if states else None, "by_type": by_type,
           "not_closed": len(not_closed), "closed_no_winner": len(no_winner), "closed_no_bsp": len(no_bsp),
           "settled_runners_no_bsp": sum(v["settled_no_bsp"] for v in states.values()),
           "not_closed_ids": not_closed[:IDS_KEPT], "closed_no_winner_ids": no_winner[:IDS_KEPT],
           "closed_no_bsp_ids": no_bsp[:IDS_KEPT],
           "left_out_of_a_subscription": len(set(left_out)), "left_out_ids": sorted(set(left_out))[:IDS_KEPT],
           "reconnect_gaps": {"count": len(gaps), "total_seconds": round(sum(secs), 1),
                              "max_seconds": round(max(secs), 1) if secs else 0.0,
                              "with_markets_open": sum(1 for g in gaps if g.get("markets_open")),
                              "gaps": gaps[:GAPS_KEPT]}}
    if catalogue_ids is not None:
        cat = {str(c) for c in catalogue_ids}
        missing = sorted(cat - set(states))
        out["catalogue_markets"] = len(cat)
        out["catalogue_never_on_tape"] = len(missing)
        out["catalogue_never_on_tape_ids"] = missing[:IDS_KEPT]
        out["share_of_catalogue_complete"] = round(len(set(done) & cat) / len(cat), 4) if cat else None
    return out


class Tape:
    """The writer, and what the lines written say: handed to ``greyhound.stream_record.run`` as its writer, with
    ``pick`` and ``subscribe`` as its market choice and subscription builder. Reading a line never stops the
    recording: a line that cannot be read is written all the same."""

    def __init__(self, writer, conflate_ms: int = CONFLATE_MS, resume: bool = True, hold_minutes: float = HOLD_MINUTES,
                 max_markets: int = MAX_MARKETS):
        self.writer, self.conflate_ms, self.resume = writer, conflate_ms, resume
        self.hold, self.max_markets = timedelta(minutes=hold_minutes), max_markets
        self.states: dict[str, dict] = {}            # market id -> market_state of its last definition
        self.closed: set[str] = set()
        self.offs: dict[str, datetime] = {}
        self.subscribed: set[str] = set()            # every market ever asked for
        self.left_out: list[str] = []                # wanted now, over the subscription limit
        self.left_out_ever: set[str] = set()
        self.initial_clk = self.clk = None
        self.sub_id = None
        self.last_ids: list[str] = []
        self.fresh = False                           # a new connection whose first subscription is not yet sent
        self.resume_pending = False                  # a resume was sent and no market message has answered it yet
        self.resumes = self.resumes_failed = self.unread = 0
        self.last_line: datetime | None = None
        self.connections = 0
        self.auth_refused = False                    # the last authentication was refused: log in before the next
        self.auth_failures = 0
        self.gaps: list[dict] = []

    # the writer's face, as greyhound.stream_record.run uses it
    @property
    def lines(self) -> int:
        return self.writer.lines

    @property
    def uploaded(self) -> list:
        return self.writer.uploaded

    def maybe_roll(self, force: bool = False) -> None:
        self.writer.maybe_roll(force=force)

    def write(self, received: datetime, line: str) -> None:
        self.writer.write(received, line)
        try:
            self._read(received, json.loads(line))
        except Exception as exc:                     # the line is on the tape; only the bookkeeping missed it
            self.unread += 1
            if self.unread <= 3:
                log.warning("stream line not read for the completeness count (%s)", exc)
        self.last_line = received

    def _open_markets(self, at: datetime) -> int:
        return sum(1 for m in self.last_ids if m not in self.closed and self.offs.get(m, at) >= at - self.hold)

    def _read(self, received: datetime, msg: dict) -> None:
        op = msg.get("op")
        if op == "connection":
            self.connections += 1
            if self.last_line is not None:
                self.gaps.append({"from_utc": self.last_line.strftime(_Z), "to_utc": received.strftime(_Z),
                                  "seconds": round((received - self.last_line).total_seconds(), 1),
                                  "markets_open": self._open_markets(self.last_line)})
            if self.resume_pending:                  # the resumed connection died unanswered: next time, a full image
                self._forget_clk(failed=True)
            self.fresh = True
        elif op == "status":
            if msg.get("statusCode") == "FAILURE" and self.fresh:      # before any subscription: the authentication
                self.auth_refused = True
                self.auth_failures += 1
            if msg.get("statusCode") == "FAILURE" and (self.resume_pending or msg.get("id") == self.sub_id):
                self._forget_clk(failed=self.resume_pending)
        elif op == "mcm":
            if self.sub_id is not None and msg.get("id") == self.sub_id:
                self.resume_pending = False
                if msg.get("initialClk"):
                    self.initial_clk = msg["initialClk"]
                if msg.get("clk"):
                    self.clk = msg["clk"]
            for mc in msg.get("mc") or []:
                d = mc.get("marketDefinition")
                if d and mc.get("id"):
                    mid = str(mc["id"])
                    self.states[mid] = market_state(d)
                    if d.get("status") == "CLOSED":
                        self.closed.add(mid)

    def _forget_clk(self, failed: bool = False) -> None:
        if failed:
            self.resumes_failed += 1
            log.warning("stream: the resume was not answered; the next subscription asks for a full image")
        self.initial_clk = self.clk = None
        self.resume_pending = False

    def pick(self, offs: dict, now: datetime) -> list[str]:
        """Every market not CLOSED whose scheduled off is ahead or at most ``hold`` behind, nearest first, at most
        ``max_markets``; what does not fit is logged, never dropped in silence."""
        self.offs = dict(offs)
        lo = now - self.hold
        want = [mid for _, mid in sorted((off, mid) for mid, off in offs.items()
                                         if off >= lo and mid not in self.closed)]
        keep, left = want[:self.max_markets], want[self.max_markets:]
        if left and left != self.left_out:
            log.warning("stream: %d markets over the subscription limit of %d wait their turn (nearest %s, off %s)",
                        len(left), self.max_markets, left[0], offs[left[0]].strftime(_Z))
        self.left_out = left
        self.left_out_ever.update(left)
        return keep

    def subscribe(self, ids: list[str], n: int) -> dict:
        """The subscription; after a reconnect to the same markets it carries the two tokens, so the stream resumes."""
        msg = sr.subscription(ids, n, conflate_ms=self.conflate_ms)
        again = self.resume and self.fresh and self.initial_clk and self.clk and list(ids) == self.last_ids
        if again:
            msg["initialClk"], msg["clk"] = self.initial_clk, self.clk
            self.resumes += 1
            self.resume_pending = True
        else:                                        # a new image follows, with tokens of its own
            self.initial_clk = self.clk = None
            self.resume_pending = False
        self.fresh = False
        self.sub_id, self.last_ids = n, list(ids)
        self.subscribed.update(ids)
        return msg

    def status_extra(self) -> dict:
        return {"closed": len(self.closed), "markets_on_tape": len(self.states), "left_out": len(self.left_out),
                "left_out_ever": len(self.left_out_ever), "reconnect_gaps": len(self.gaps),
                "resumes": self.resumes, "resumes_failed": self.resumes_failed, "lines_unread": self.unread}

    def completeness(self, catalogue_ids=None) -> dict:
        out = completeness(self.states, self.gaps, catalogue_ids, self.left_out_ever)
        never = sorted(self.subscribed - set(self.states))
        return {**out, "subscribed": len(self.subscribed), "subscribed_never_on_tape": len(never),
                "subscribed_never_on_tape_ids": never[:IDS_KEPT], "connections": self.connections,
                "resumes": self.resumes, "resumes_failed": self.resumes_failed, "lines_unread": self.unread}


def credentials_from(data, tape, clock=time.monotonic, every: float = RELOGIN_SECONDS):
    """The (app key, session token) the stream authenticates with. It logs in when there is no token, as the
    greyhound recorder does, and also after the stream refused the last authentication (an expired session), at most
    once every ``every`` seconds so a refusal that a new login does not cure is not a login every five seconds."""
    last: list = [None]

    def credentials():
        c = data.client
        again = tape.auth_refused and (last[0] is None or clock() - last[0] >= every)
        if again:
            log.warning("stream: the authentication was refused; logging in again")
            last[0] = clock()
        if again or not c.session_token:
            data.login()
            tape.auth_refused = False
        return c.app_key, c.session_token

    return credentials


def next_part(keys, local: int = 0) -> int:
    """The number the next part takes: after every part already in S3 for the day, and never under the local count."""
    nums = [int(m.group(1)) for m in (_PART.search(str(k)) for k in keys) if m]
    return max([local] + [n + 1 for n in nums])


def status_problem(status: dict | None, until: datetime, now: datetime, max_age: float = STALE_SECONDS) -> str | None:
    """Why the recorder's status file says the night was not recorded to ``until``, or None. The status is written
    each minute and once more as the recorder ends, so its time should be within ``max_age`` of now, or of ``until``
    once that has passed. A fresh file is not enough: the connection loop writes the connection message and the
    authentication reply before it checks the reply, and never stops for an error, so a night where every
    authentication is refused ends with lines above zero and exit status 0. So the file must also show market data:
    authentication not refused on most connections, a subscription sent, and at least ``MIN_ON_TAPE`` of the
    catalogue's markets on the tape. A night with no market and no error is a night with no US racing: no problem.
    A field the file does not carry (a status written before 4 Dec 2026) is not judged."""
    if not status:
        return "no status file: the recorder never wrote one"
    t = sr._utc(status.get("time_utc"))
    if t is None:
        return f"the status file carries no time ({status.get('time_utc')!r})"
    ref = min(now, until)
    age = (ref - t).total_seconds()
    if age > max_age:
        return (f"the status file is stale: last written {t.strftime(_Z)}, {age / 60:.0f} minutes before "
                f"{ref.strftime(_Z)}")
    def n(k) -> float:
        try:
            return float(status.get(k) or 0)
        except (TypeError, ValueError):
            return 0.0

    markets, last = n("markets"), str(status.get("last_error") or "")[:200]
    if markets and not n("lines"):
        return f"the status file shows {status['markets']} markets and no line recorded"
    if not markets and n("errors"):
        return (f"no market found and {int(n('errors'))} errors: the catalogue was never read (last error: {last})")
    if n("auth_failures") >= MIN_AUTH_FAILURES and 2 * n("auth_failures") > n("connects"):
        return (f"the stream refused the authentication on {int(n('auth_failures'))} of {int(n('connects'))} "
                f"connections (last error: {last})")
    if markets and "subscribed" in status and not n("subscribed"):
        return f"{int(markets)} markets in the catalogue and no subscription was ever sent (last error: {last})"
    if markets and "markets_on_tape" in status:
        share = n("markets_on_tape") / markets
        if share < MIN_ON_TAPE:
            return (f"{int(n('markets_on_tape'))} of {int(markets)} catalogue markets reached the tape "
                    f"({share:.0%}, under {MIN_ON_TAPE:.0%}; last error: {last})")
    return None


def main(argv=None) -> int:
    from betfair_recorder import PREFIX as BL, bucket, read_catalogue, s3_client, uk_today
    from trading.exchange import BetfairData
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--until", default=UNTIL, help="UK time to stop (before 12:00: the next morning)")
    ap.add_argument("--date", default=None, help="the US racing day, YYYY-MM-DD (default today, UK)")
    ap.add_argument("--conflate-ms", type=int, default=CONFLATE_MS)
    ap.add_argument("--no-resume", action="store_true",
                    help="after a reconnect ask for a full image, never a resume from the stored clk")
    ap.add_argument("--check-status", action="store_true",
                    help="record nothing: read the day's status file back and exit 1 if it is missing or stale, or shows a "
                         "night with no market data")
    a = ap.parse_args(argv)
    day = date.fromisoformat(a.date) if a.date else uk_today()
    s3 = s3_client()
    if a.check_status:                                      # S3 only: no Betfair login
        key = f"{BL}/{day:%Y-%m-%d}/status_us_stream.json"
        try:
            body = json.loads(s3.get_object(Bucket=bucket(), Key=key)["Body"].read())
        except Exception as exc:
            log.warning("status not read (%s)", exc)
            body = None
        why = status_problem(body, stop_at(day, a.until), datetime.now(timezone.utc))
        print(json.dumps({"status_key": key, "status": body, "problem": why}))
        return 1 if why else 0
    data = BetfairData(source="us_stream")                  # read-only: no order call exists on it
    data.login()
    start, end = window(day)

    def put(key: str, body: bytes) -> None:
        s3.put_object(Bucket=bucket(), Key=key, Body=body)

    seen: dict[str, dict] = {}

    def catalogue():
        got = read_catalogue(data, start, end, MARKET_TYPES, COUNTRIES, event_type=HORSE_RACING)
        new = [m for m in catalogue_record(got) if m["market_id"] and m["market_id"] not in seen]
        if new:
            seen.update({m["market_id"]: m for m in new})
            try:
                put(f"{PREFIX}/{day:%Y-%m-%d}/catalogue.json", json.dumps(list(seen.values())).encode())
            except Exception as exc:
                log.warning("catalogue not written (%s)", exc)
        return got

    root = Path(os.getenv("US_STREAM_DIR") or (Path.home() / ".ashcroft" / "us")) / "stream" / f"{day:%Y-%m-%d}"
    writer = sr.Writer(day, put=put, root=root, prefix=PREFIX, keep_local=False)
    try:                                                    # a second run on the day never writes over the first's parts
        held = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket(), Prefix=f"{PREFIX}/{day:%Y-%m-%d}/part-") for o in page.get("Contents", [])]
        writer.part = next_part(held, writer.part)
    except Exception as exc:
        log.warning("parts in S3 not listed (%s): numbering from %d", exc, writer.part)
    tape = Tape(writer, conflate_ms=a.conflate_ms, resume=not a.no_resume)
    credentials = credentials_from(data, tape)
    started = datetime.now(timezone.utc)

    def status(body: dict) -> None:
        try:
            put(f"{BL}/{day:%Y-%m-%d}/status_us_stream.json", json.dumps({**body, **tape.status_extra()}).encode())
        except Exception as exc:
            log.warning("stream status not written (%s)", exc)

    out: dict = {}
    try:
        out = sr.run(day, stop_at(day, a.until), credentials, catalogue, sr.Connection, tape, status=status,
                     pick=tape.pick, subscribe=tape.subscribe)
    finally:
        writer.maybe_roll(force=True)
        line = {"day": f"{day}", "started_utc": started.strftime(_Z),
                "written_utc": datetime.now(timezone.utc).strftime(_Z),
                **tape.completeness(catalogue_ids=list(seen))}
        try:                                                # one line a run: a second run on the day keeps the first's
            put(f"{PREFIX}/{day:%Y-%m-%d}/completeness-{started:%H%M%S}.json", json.dumps(line).encode())
        except Exception as exc:
            log.warning("completeness line not written (%s)", exc)
        print(json.dumps({"completeness": line}))
    print(json.dumps({**out, "catalogue_markets": len(seen)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

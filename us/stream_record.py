"""Betfair's Exchange Stream for the US thoroughbred WIN and PLACE markets, recorded raw, for trading research.

The owner, 2 Dec 2026: "track markets in detail so we can evaluate trading strategies including back to lay". The
nightly price files cannot do it: their in-running low (IPMIN) is the 1001 placeholder on most US runners and the US
place files are empty (ledger us-picks-bsp-1202). The stream carries what a back-to-lay or any in-running test needs:
the whole ladder (EX_ALL_OFFERS), the money traded at each price (EX_TRADED), the last traded price, the market's
definition (in play, status, removals, the BSP and the result once settled) and the SP projections.

Read-only: it logs in, subscribes to market data and writes what arrives. The connection, the subscription loop and
the raw writer are the greyhound recorder's (greyhound/stream_record.py, unchanged); the choice of markets is the
horse recorder's (research/horse_stream_record.not_yet_off, unchanged). Nothing here can place or cancel an order:
the stream's order subscription is never sent, and BetfairData has no order call.

What differs from the GB/IE horse recorder:
- the markets: horse racing (event type 7), WIN and PLACE, country US, from 14:00 UK on the US racing day to 06:00
  UK the next morning (US cards run from about 17:00 to 04:00 UK);
- every change as Betfair sends it (``conflateMs`` 0): in running a US race lasts one to two minutes;
- the catalogue (runner names, cloth numbers, trainer, jockey) saved beside the parts, so a pick joins its runner;
- to ``s3://$CAPTURE_BUCKET/betfair_stream/us/<day>/part-NNN.jsonl.gz`` and ``.../catalogue.json``; the state each
  minute to ``betfair_live/<day>/status_us_stream.json``.

Where it runs: us-stream.yml, on a runner of its own (US_RUNNER), never the live trader's. It needs the live key
(Betfair opens the stream on no delayed key).

    BETFAIR_APP_KEY=<the live key> python -m us.stream_record --until 04:45
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path

from greyhound import stream_record as sr
from research import horse_stream_record as hs

log = logging.getLogger(__name__)

HORSE_RACING = "7"
PREFIX = "betfair_stream/us"
COUNTRIES = ("US",)
MARKET_TYPES = ("WIN", "PLACE")
CONFLATE_MS = 0
WINDOW_FROM = "14:00"            # UK, on the US racing day
WINDOW_TO = "06:00"              # UK, the next morning
UNTIL = "04:45"                  # UK, the next morning: stop before any morning job wants a machine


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


def main(argv=None) -> int:
    from betfair_recorder import PREFIX as BL, bucket, read_catalogue, s3_client, uk_today
    from trading.exchange import BetfairData
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--until", default=UNTIL, help="UK time to stop (before 12:00: the next morning)")
    ap.add_argument("--date", default=None, help="the US racing day, YYYY-MM-DD (default today, UK)")
    ap.add_argument("--conflate-ms", type=int, default=CONFLATE_MS)
    a = ap.parse_args(argv)
    day = date.fromisoformat(a.date) if a.date else uk_today()
    data = BetfairData(source="us_stream")                  # read-only: no order call exists on it
    data.login()
    start, end = window(day)
    s3 = s3_client()

    def put(key: str, body: bytes) -> None:
        s3.put_object(Bucket=bucket(), Key=key, Body=body)

    def credentials():
        if not data.client.session_token:
            data.login()
        return data.client.app_key, data.client.session_token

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

    def status(body: dict) -> None:
        try:
            put(f"{BL}/{day:%Y-%m-%d}/status_us_stream.json", json.dumps(body).encode())
        except Exception as exc:
            log.warning("stream status not written (%s)", exc)

    root = Path(os.getenv("US_STREAM_DIR") or (Path.home() / ".ashcroft" / "us")) / "stream" / f"{day:%Y-%m-%d}"
    writer = sr.Writer(day, put=put, root=root, prefix=PREFIX, keep_local=False)
    try:
        out = sr.run(day, stop_at(day, a.until), credentials, catalogue, sr.Connection, writer, status=status,
                     pick=hs.not_yet_off, subscribe=hs.subscription(a.conflate_ms))
    finally:
        writer.maybe_roll(force=True)
    print(json.dumps({**out, "catalogue_markets": len(seen)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

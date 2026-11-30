"""Sportmonks' line-ups through the last two hours before each kick-off: the predicted eleven, the confirmed one, and
the minute the confirmed flag flips. Read-only; nothing is traded.

racing² football, 30 Nov 2026 (the owner: "register the line-up trader paper test"). The timing runs of 27-28 Nov
(``research/open_close/football_sportmonks_lineup_timing.py``) found Sportmonks has a predicted eleven 3 hours or
more before kick-off in the bigger leagues and the confirmed eleven, with its ``lineup-confirmed`` flag, a median
59 minutes before (69 in the Premier League, 64 in the Championship), against API-Football's 29. This records it
every day, for the line-up trader's paper test (``research/open_close/football_lineup_trial.py``,
``reports/preregistration_football_lineup_trader.md``).

Every minute, each match of the day in the plan's leagues (``sources.sportmonks.ALL_LEAGUES``) kicking off within
``LEAD_MIN`` minutes is read (``fixtures/multi``, up to 50 a call, ``include=lineups.player;metadata.type``). A
record is kept the first time a match is seen and whenever its eleven or its confirmed flag changes:
``sportmonks/lineup_watch/<UK day>.jsonl.gz`` (the whole day's records, rewritten every ``SAVE_EVERY_S``; safe to
rerun). The token is read from ``SPORTMONKS_API_TOKEN``, never written.

    python -m football.lineup_watch --until 23:30
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

UK = ZoneInfo("Europe/London")
PREFIX = "sportmonks/lineup_watch"
LEAD_MIN = 120.0
EVERY_S = 60
SAVE_EVERY_S = 300
STARTER_TYPE = 11


def starters(f: dict) -> list[dict]:
    """The starting players of one reply: team, Sportmonks player id, name, shirt number, position."""
    out = []
    for x in f.get("lineups") or []:
        if x.get("type_id") != STARTER_TYPE:
            continue
        p = x.get("player") or {}
        out.append({"team_id": x.get("team_id"), "player_id": x.get("player_id"),
                    "name": x.get("player_name") or p.get("display_name") or p.get("common_name") or p.get("name"),
                    "number": x.get("jersey_number"), "position_id": x.get("position_id")})
    return sorted(out, key=lambda r: (r["team_id"] or 0, r["player_id"] or 0))


def confirmed(f: dict) -> bool | None:
    for m in f.get("metadata") or []:
        code = (m.get("type") or {}).get("code") or (m.get("type") or {}).get("developer_name")
        if code == "lineup-confirmed":
            v = m.get("values", m.get("value"))
            return bool(v.get("confirmed")) if isinstance(v, dict) else bool(v)
    return None


class Watch:
    """The day's state, with the clock and the HTTP call injected (the tests' seam)."""

    def __init__(self, get, store, now=lambda: datetime.now(timezone.utc)):
        self.get, self.store, self.now = get, store, now
        self.fx: dict[int, dict] = {}
        self.last: dict[int, tuple] = {}
        self.records: list[dict] = []
        self.calls = 0

    def discover(self, day: str) -> int:
        from sources.sportmonks import BASE, PER_PAGE, league_groups
        n = 0
        for leagues in league_groups():
            page, more = 1, True
            while more:
                body = self.get(f"{BASE}/fixtures/date/{day}", {"include": "participants;league",
                                                                "filters": f"fixtureLeagues:{leagues}",
                                                                "per_page": PER_PAGE, "page": page})
                self.calls += 1
                for f in (body or {}).get("data") or []:
                    parts = {(p.get("meta") or {}).get("location"): p for p in f.get("participants") or []}
                    self.fx[f["id"]] = {"fixture_id": f["id"], "kickoff": int(f.get("starting_at_timestamp") or 0),
                                        "league": (f.get("league") or {}).get("name"),
                                        "home": (parts.get("home") or {}).get("name"),
                                        "away": (parts.get("away") or {}).get("name"),
                                        "home_id": (parts.get("home") or {}).get("id"),
                                        "away_id": (parts.get("away") or {}).get("id")}
                    n += 1
                more = bool(((body or {}).get("pagination") or {}).get("has_more"))
                page += 1
        return n

    def poll(self) -> int:
        """One minute's read of every match inside the lead; the records it adds."""
        from sources.sportmonks import BASE
        t = self.now()
        ts = t.timestamp()
        due = [i for i, f in self.fx.items() if 0 < f["kickoff"] - ts <= LEAD_MIN * 60]
        added = 0
        for k in range(0, len(due), 50):
            ids = due[k:k + 50]
            body = self.get(f"{BASE}/fixtures/multi/{','.join(str(i) for i in ids)}",
                            {"include": "lineups.player;metadata.type"})
            self.calls += 1
            for f in (body or {}).get("data") or []:
                i = f["id"]
                if i not in self.fx:
                    continue
                xi, conf = starters(f), confirmed(f)
                sig = (tuple((r["team_id"], r["player_id"]) for r in xi), conf)
                if self.last.get(i) == sig:
                    continue
                self.last[i] = sig
                self.records.append({**self.fx[i], "polled_utc": t.isoformat(timespec="seconds"),
                                     "minutes_before_ko": round((self.fx[i]["kickoff"] - ts) / 60, 1),
                                     "confirmed": conf, "starters": xi})
                added += 1
        return added

    def save(self, day: str) -> None:
        body = "\n".join(json.dumps(r) for r in self.records) + ("\n" if self.records else "")
        self.store.put(f"{PREFIX}/{day}.jsonl.gz", gzip.compress(body.encode()))


def run(get, store, until: datetime, now=lambda: datetime.now(timezone.utc), sleep=time.sleep) -> dict:
    w = Watch(get, store, now)
    day = now().astimezone(UK).date().isoformat()
    # a restart keeps the day's earlier records
    raw = store.get(f"{PREFIX}/{day}.jsonl.gz")
    if raw:
        w.records = [json.loads(x) for x in gzip.decompress(raw).decode().splitlines() if x.strip()]
        for r in w.records:
            w.last[r["fixture_id"]] = (tuple((p["team_id"], p["player_id"]) for p in r["starters"]), r["confirmed"])
    last_disc = last_save = None
    while now() < until:
        t = now()
        try:
            if last_disc is None or (t - last_disc) >= timedelta(hours=1):
                for d in {t.date().isoformat(), (t + timedelta(hours=3)).date().isoformat()}:
                    w.discover(d)
                last_disc = t
            w.poll()
            if last_save is None or (t - last_save).total_seconds() >= SAVE_EVERY_S:
                w.save(day)
                last_save = t
        except Exception as exc:                                   # a bad reply must not end the day's record
            log.warning("lineup_watch: step failed: %s", str(exc)[:300])
        sleep(EVERY_S)
    w.save(day)
    return {"day": day, "fixtures": len(w.fx), "records": len(w.records), "calls": w.calls,
            "confirmed": len({r["fixture_id"] for r in w.records if r["confirmed"]})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--until", default="23:30", help="UK time to stop, HH:MM")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store, env, get, session
    token = env("SPORTMONKS_API_TOKEN")
    if not token:
        print(json.dumps({"skipped": "SPORTMONKS_API_TOKEN is not set"}))
        return 0
    s = session()
    s.headers.update({"Authorization": token, "Accept": "application/json"})

    def fetch(url, params):
        r = get(s, url, params=params)
        return r.json() if r is not None else None
    h, m = (int(x) for x in a.until.split(":"))
    uk = datetime.now(UK)
    until = uk.replace(hour=h, minute=m, second=0, microsecond=0)
    if until <= uk:
        until += timedelta(days=1)
    out = run(fetch, Store(), until.astimezone(timezone.utc))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

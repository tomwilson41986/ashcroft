"""The HRN US entries and results feed, for the US BSP model (us/README.md; the owner, 2 Dec 2026: "it's the HRN feed,
build the BFSP model"). The same feed as winchell_ea_ratings contests/mlfeed/feed.py (copied here, parser in
us/hrn_parse.py), its database kept in S3 (sources/us/hrn/morning_lines.sqlite) rather than in a repository, since this
one is public.

Source: https://entries.horseracingnation.com/entries-results/<track-slug>/<YYYY-MM-DD> (public pages; robots.txt
allows general user agents). One request every 3 s. HRN's terms of use have not been reviewed.

    python -m us.hrn_feed --s3 run --kind morning                      # today's cards (US Eastern date)
    python -m us.hrn_feed --s3 run --kind evening --date 2026-12-01    # that day's results
    python -m us.hrn_feed --s3 backfill --start 2026-01-01 --end 2026-11-30 --max-minutes 300
"""
import argparse, datetime as dt, re, sqlite3, sys, time, zlib
import os
from pathlib import Path

from us.hrn_parse import SLUG2CODE, parse_html

BASE = "https://entries.horseracingnation.com"
UA = "racing2-morning-lines/0.1 (scheduled data pipeline; 1 request per 3s)"
DEFAULT_DB = Path(os.getenv("US_HRN_DB") or (Path.home() / ".ashcroft" / "us" / "morning_lines.sqlite"))
S3_KEY = "us/hrn/morning_lines.sqlite"           # under the Store's sources/ prefix
# Fallback only; the day's track list is discovered from the HRN index page. Slugs marked * are
# confirmed working (fetched 17 Nov 2026); the rest are unconfirmed guesses and are skipped on 404.
FALLBACK_SLUGS = ["parx-racing*", "mahoning-valley*", "mountaineer*", "tampa-bay-downs", "charles-town",
                  "penn-national", "delta-downs", "gulfstream-park*", "aqueduct", "churchill-downs",
                  "fair-grounds", "del-mar*", "laurel-park*", "zia-park*", "finger-lakes*", "woodbine*"]

#: a page that came back with no card is asked again on a later run, up to this many times in all, by what came back:
#: an HTTP 404 is HRN's own "no such page" and is asked once; a 200 with no entries twice (a card not yet posted, or
#: a layout the parser missed); any other status (429, 5xx, 403: the request failed, the card may exist) four times
ATTEMPTS = {"404": 1, "200": 2, "other": 4}
#: inside one run, a request that failed or came back 429 or 5xx is tried once more after this many seconds
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_PAUSE = 20
ET = "America/New_York"

SCHEMA = """
create table if not exists pages (slug text, race_date text, kind text, fetched_at_utc text, url text,
  http_status int, body_zlib blob, attempts int, primary key (slug, race_date, kind));
create table if not exists entries (slug text, track_code text, race_date text, kind text, race int,
  program text, pp text, horse text, sire text, trainer text, jockey text, ml_text text, ml_decimal real,
  scratched int, also_eligible int, status_note text, last_speed text, fetched_at_utc text, source_url text,
  primary key (slug, race_date, kind, race, program, horse));
create table if not exists results (slug text, track_code text, race_date text, race int, finish text,
  program text, horse text, speed text, win real, place real, show real, fetched_at_utc text, source_url text);
create table if not exists exotics (slug text, track_code text, race_date text, race int, pool text,
  finish text, payout_2 real, total_pool real, fetched_at_utc text, source_url text);
"""
PAGE_COLS = "(slug, race_date, kind, fetched_at_utc, url, http_status, body_zlib, attempts)"


def et_today(now=None) -> str:
    """Today's date at the US tracks' Eastern clock (America/New_York, daylight saving included)."""
    from zoneinfo import ZoneInfo
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.astimezone(ZoneInfo(ET)).strftime("%Y-%m-%d")


def ml_decimal(txt):
    m = re.match(r"\s*(\d+)\s*[/-]\s*(\d+)", txt or "")
    return round(int(m.group(1)) / int(m.group(2)) + 1, 4) if m else None


def connect(db):
    db = Path(db); db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db); con.executescript(SCHEMA)
    if "attempts" not in {r[1] for r in con.execute("pragma table_info(pages)")}:
        # a database written before 4 Dec 2026: its rows keep attempts NULL, which marks them (see ``settled``)
        con.execute("alter table pages add column attempts int"); con.commit()
    return con


def _attempts(con, slug, date, kind) -> int:
    row = con.execute("select attempts from pages where slug=? and race_date=? and kind=?", (slug, date, kind)).fetchone()
    return int(row[0] or 0) if row else 0


def _held(con, slug, date, kind) -> int:
    return con.execute("select count(*) from entries where slug=? and race_date=? and kind=?", (slug, date, kind)).fetchone()[0]


def store(con, slug, date, kind, html, url, status, fetched):
    """Parse and store one fetched page. A page with no entries never replaces a card already held for the same
    track, day and kind (a later fetch that comes back empty must not erase the morning's card)."""
    entries, results, exotics = parse_html(html, slug, date, url)
    if not entries and _held(con, slug, date, kind):
        return 0, 0, 0
    n = _attempts(con, slug, date, kind) + 1
    con.execute("delete from pages where slug=? and race_date=? and kind=?", (slug, date, kind))
    con.execute(f"insert into pages {PAGE_COLS} values (?,?,?,?,?,?,?,?)",
                (slug, date, kind, fetched, url, status, zlib.compress(html.encode()), n))
    con.execute("delete from entries where slug=? and race_date=? and kind=?", (slug, date, kind))
    con.executemany("insert or replace into entries values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
        (slug, e["track_code"], date, kind, e["race"], e["program"], e["pp"], e["horse"], e["sire"], e["trainer"],
         e["jockey"], e["ml"], ml_decimal(e["ml"]), int(e["scratched"]), int(e["also_eligible"]), e["status_note"],
         # last_speed on a page fetched after the race is that race's figure, so only the morning value is kept
         str(e["last_speed"]) if kind == "morning" else "", fetched, url) for e in entries])
    if kind == "evening":
        con.execute("delete from results where slug=? and race_date=?", (slug, date))
        con.execute("delete from exotics where slug=? and race_date=?", (slug, date))
        con.executemany("insert into results values (?,?,?,?,?,?,?,?,?,?,?,?,?)", [
            (slug, r["track_code"], date, r["race"], str(r["finish"]), r["program"], r["horse"], str(r["speed"]),
             r["win"], r["place"], r["show"], fetched, url) for r in results])
        con.executemany("insert into exotics values (?,?,?,?,?,?,?,?,?,?)", [
            (slug, x["track_code"], date, x["race"], x["pool"], x["finish"], x["payout_2"], x["total_pool"], fetched, url)
            for x in exotics])
    con.commit()
    return len(entries), len({e["race"] for e in entries}), len(results)


def record_miss(con, slug, date, kind, url, status, fetched, body=""):
    """A request that came back with no page: stored with the status HRN gave (never rewritten as a 404) and the
    count of times asked. A card already held for the track, day and kind is left as it is."""
    if _held(con, slug, date, kind):
        return
    n = _attempts(con, slug, date, kind) + 1
    con.execute("delete from pages where slug=? and race_date=? and kind=?", (slug, date, kind))
    con.execute(f"insert into pages {PAGE_COLS} values (?,?,?,?,?,?,?,?)",
                (slug, date, kind, fetched, url, int(status), zlib.compress((body or "").encode()) if body else b"", n))
    con.commit()


def get(session, url, pause=RETRY_PAUSE, sleep=time.sleep):
    """One page: (status, text), or (None, the error) when the request itself failed. A failed request and a 429
    or 5xx answer are tried once more after ``pause`` seconds."""
    import requests
    out = (None, "")
    for attempt in (1, 2):
        try:
            r = session.get(url, timeout=30)
            out = (r.status_code, r.text)
            if r.status_code not in RETRY_STATUS:
                return out
        except requests.RequestException as e:
            out = (None, str(e))
        if attempt == 1:
            sleep(pause)
    return out


def settled(row, has_entries: bool, refetch_legacy: bool = False) -> bool:
    """Is this track-day's evening page done with, so the backfill does not ask for it again?

    ``row`` is the page's (http_status, attempts), or None when none is stored. A card held is done. A page stored
    before 4 Dec 2026 has attempts NULL: its 404 was written for ANY miss (a real 404, a 5xx, a page with no entries),
    with an empty body, so what HRN answered is not known; it is left alone unless ``refetch_legacy`` asks for it
    again. From 4 Dec 2026 the status is the one HRN gave, and a miss is asked again up to ATTEMPTS times."""
    if has_entries:
        return True
    if row is None:
        return False
    status, attempts = row
    if attempts is None:
        return not refetch_legacy
    limit = ATTEMPTS.get(str(status), ATTEMPTS["other"])
    return int(attempts) >= limit


def discover(session, date):
    r = session.get(f"{BASE}/", timeout=30)
    slugs = sorted(set(re.findall(r"/entries-results/([a-z0-9-]+)/" + re.escape(date), r.text)))
    return slugs or [s.rstrip("*") for s in FALLBACK_SLUGS]


def run(args):
    import requests
    date = args.date or et_today()
    s = requests.Session(); s.headers["User-Agent"] = UA
    slugs = args.tracks.split(",") if args.tracks else discover(s, date)
    con = connect(args.db); ok = 0
    for slug in slugs:
        time.sleep(3)
        url = f"{BASE}/entries-results/{slug}/{date}"
        status, text = get(s, url)
        fetched = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if status is None:
            print(f"{slug}: request failed ({text})"); continue
        if status != 200:
            record_miss(con, slug, date, args.kind, url, status, fetched, text)
            print(f"{slug}: HTTP {status}, stored as that status, no card"); continue
        held = _held(con, slug, date, args.kind)
        n, races, nres = store(con, slug, date, args.kind, text, url, status, fetched)
        if n == 0:
            print(f"{slug}: no entries on page" + (f" (the {held} rows already held are kept)" if held else "")); continue
        ok += 1
        print(f"{slug} {date} {args.kind}: {races} races, {n} runners, {nres} result rows")
    print(f"done: {ok}/{len(slugs)} tracks stored in {args.db}")
    return 0 if ok else 1


def backfill(args, session=None, sleep=time.sleep):
    """Past cards: each day's evening page (entries with the morning line, results, payouts) for every track in
    SLUG2CODE, skipping what is settled (``settled``); stops at --max-minutes. last_speed is not kept from these
    pages. Every answer is stored with its own HTTP status and the number of times asked."""
    if session is None:
        import requests
        session = requests.Session(); session.headers["User-Agent"] = UA
    con = connect(args.db)
    have = {(a, b) for a, b in con.execute("select distinct slug, race_date from entries where kind='evening'")}
    pages = {(a, b): (c, d) for a, b, c, d in
             con.execute("select slug, race_date, http_status, attempts from pages where kind='evening'")}
    refetch = bool(getattr(args, "refetch_legacy", False))
    d0, d1 = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    stop = time.time() + 60 * args.max_minutes
    got = failed = 0
    miss: dict = {}
    day = d1
    while day >= d0 and time.time() < stop:
        date = day.isoformat()
        for slug in sorted(SLUG2CODE):
            if settled(pages.get((slug, date)), (slug, date) in have, refetch) or time.time() >= stop:
                continue
            sleep(3)
            url = f"{BASE}/entries-results/{slug}/{date}"
            status, text = get(session, url, sleep=sleep)
            if status is None:                            # nothing came back: nothing is stored, asked again next run
                failed += 1
                continue
            fetched = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            n = 0
            if status == 200:
                n, _, _ = store(con, slug, date, "evening", text, url, 200, fetched)
            else:
                record_miss(con, slug, date, "evening", url, status, fetched, text)
            if n == 0:
                miss[status] = miss.get(status, 0) + 1
            else:
                got += 1
        day -= dt.timedelta(days=1)
    by = ", ".join(f"HTTP {k}: {v}" for k, v in sorted(miss.items())) or "none"
    print(f"backfill {args.start}..{args.end}: {got} cards stored; pages with no card by status ({by}); "
          f"{failed} requests failed; reached {day + dt.timedelta(days=1)}")
    return 0


def s3_sync(direction, db):
    """Pull the feed database from S3 before a run (nothing there yet is fine), push it back after."""
    from sources.common import Store
    st = Store()
    if direction == "pull":
        try:
            raw = st.get(S3_KEY)
        except Exception:
            raw = None
        if raw:
            Path(db).parent.mkdir(parents=True, exist_ok=True)
            Path(db).write_bytes(raw)
            print(f"pulled {st.where(S3_KEY)} ({len(raw)} bytes)")
        else:
            print(f"no database at {st.where(S3_KEY)} yet: starting a new one")
    else:
        st.put(S3_KEY, Path(db).read_bytes())
        print(f"pushed {st.where(S3_KEY)}")


def load_file(args):
    con = connect(args.db); html = Path(args.file).read_text(errors="replace")
    fetched = dt.datetime.fromtimestamp(Path(args.file).stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = f"{BASE}/entries-results/{args.slug}/{args.date}"
    print(store(con, args.slug, args.date, args.kind, html, url, 200, fetched))


def status(args):
    con = connect(args.db)
    for row in con.execute("""select race_date, kind, count(distinct slug), count(distinct slug||race), count(*),
                              sum(ml_decimal is null), sum(scratched) from entries group by 1,2 order by 1,2"""):
        print("date %s %-7s tracks %d races %d runners %d no-ML %d scratched %d" % row)
    for row in con.execute("select race_date, count(distinct slug||race), count(*) from results group by 1 order by 1"):
        print("results %s races %d rows %d" % row)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlfeed")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--kind", choices=["morning", "evening"], required=True)
    r.add_argument("--date"); r.add_argument("--tracks")
    f = sub.add_parser("load-file"); f.add_argument("file"); f.add_argument("--slug", required=True)
    f.add_argument("--date", required=True); f.add_argument("--kind", choices=["morning", "evening"], required=True)
    sub.add_parser("status")
    b = sub.add_parser("backfill"); b.add_argument("--start", required=True); b.add_argument("--end", required=True)
    b.add_argument("--max-minutes", type=float, default=300)
    b.add_argument("--refetch-legacy", action="store_true",
                   help="ask again for the misses stored before 4 Dec 2026 (written as 404 whatever HRN answered)")
    ap.add_argument("--s3", action="store_true", help="pull the database from S3 first and push it back after")
    a = ap.parse_args(argv)
    if a.s3:
        s3_sync("pull", a.db)
    rc = {"run": run, "load-file": load_file, "status": status, "backfill": backfill}[a.cmd](a) or 0
    if a.s3 and a.cmd in ("run", "backfill"):
        s3_sync("push", a.db)
    return rc


if __name__ == "__main__":
    sys.exit(main())

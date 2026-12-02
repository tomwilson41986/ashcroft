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

SCHEMA = """
create table if not exists pages (slug text, race_date text, kind text, fetched_at_utc text, url text,
  http_status int, body_zlib blob, primary key (slug, race_date, kind));
create table if not exists entries (slug text, track_code text, race_date text, kind text, race int,
  program text, pp text, horse text, sire text, trainer text, jockey text, ml_text text, ml_decimal real,
  scratched int, also_eligible int, status_note text, last_speed text, fetched_at_utc text, source_url text,
  primary key (slug, race_date, kind, race, program, horse));
create table if not exists results (slug text, track_code text, race_date text, race int, finish text,
  program text, horse text, speed text, win real, place real, show real, fetched_at_utc text, source_url text);
create table if not exists exotics (slug text, track_code text, race_date text, race int, pool text,
  finish text, payout_2 real, total_pool real, fetched_at_utc text, source_url text);
"""


def ml_decimal(txt):
    m = re.match(r"\s*(\d+)\s*[/-]\s*(\d+)", txt or "")
    return round(int(m.group(1)) / int(m.group(2)) + 1, 4) if m else None


def connect(db):
    db = Path(db); db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db); con.executescript(SCHEMA); return con


def store(con, slug, date, kind, html, url, status, fetched):
    entries, results, exotics = parse_html(html, slug, date, url)
    con.execute("delete from pages where slug=? and race_date=? and kind=?", (slug, date, kind))
    con.execute("insert into pages values (?,?,?,?,?,?,?)", (slug, date, kind, fetched, url, status, zlib.compress(html.encode())))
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


def discover(session, date):
    r = session.get(f"{BASE}/", timeout=30)
    slugs = sorted(set(re.findall(r"/entries-results/([a-z0-9-]+)/" + re.escape(date), r.text)))
    return slugs or [s.rstrip("*") for s in FALLBACK_SLUGS]


def run(args):
    import requests
    date = args.date or dt.datetime.now(dt.timezone.utc).astimezone(dt.timezone(dt.timedelta(hours=-5))).strftime("%Y-%m-%d")
    s = requests.Session(); s.headers["User-Agent"] = UA
    slugs = args.tracks.split(",") if args.tracks else discover(s, date)
    con = connect(args.db); ok = 0
    for slug in slugs:
        time.sleep(3)
        url = f"{BASE}/entries-results/{slug}/{date}"
        try:
            r = s.get(url, timeout=30)
        except requests.RequestException as e:
            print(f"{slug}: request failed ({e})"); continue
        if r.status_code != 200:
            print(f"{slug}: HTTP {r.status_code}, skipped"); continue
        fetched = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        n, races, nres = store(con, slug, date, args.kind, r.text, url, r.status_code, fetched)
        if n == 0:
            print(f"{slug}: no entries on page"); continue
        ok += 1
        print(f"{slug} {date} {args.kind}: {races} races, {n} runners, {nres} result rows")
    print(f"done: {ok}/{len(slugs)} tracks stored in {args.db}")
    return 0 if ok else 1


def backfill(args):
    """Past cards: each day's evening page (entries with the morning line, results, payouts) for every track in
    SLUG2CODE, skipping pages already stored; stops at --max-minutes. last_speed is not kept from these pages."""
    import requests
    s = requests.Session(); s.headers["User-Agent"] = UA
    con = connect(args.db)
    have = {(a, b) for a, b in con.execute("select slug, race_date from pages where kind='evening' and http_status=200")}
    seen404 = {(a, b) for a, b in con.execute("select slug, race_date from pages where kind='evening' and http_status!=200")}
    d0, d1 = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    stop = time.time() + 60 * args.max_minutes
    got = miss = 0
    day = d1
    while day >= d0 and time.time() < stop:
        date = day.isoformat()
        for slug in sorted(SLUG2CODE):
            if (slug, date) in have or (slug, date) in seen404 or time.time() >= stop:
                continue
            time.sleep(3)
            url = f"{BASE}/entries-results/{slug}/{date}"
            try:
                r = s.get(url, timeout=30)
            except requests.RequestException:
                continue
            fetched = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            n = 0
            if r.status_code == 200:
                n, _, _ = store(con, slug, date, "evening", r.text, url, 200, fetched)
            if n == 0:                                    # no card that day: remembered so it is not asked again
                con.execute("delete from pages where slug=? and race_date=? and kind='evening'", (slug, date))
                con.execute("insert into pages values (?,?,?,?,?,?,?)", (slug, date, "evening", fetched, url, 404, b""))
                con.commit(); miss += 1
            else:
                got += 1
        day -= dt.timedelta(days=1)
    print(f"backfill {args.start}..{args.end}: {got} cards stored, {miss} days with no card; reached {day + dt.timedelta(days=1)}")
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

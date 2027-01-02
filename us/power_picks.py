"""HRN Power Picks, downloaded each day: the track PDFs and the daily reports, parsed, and the contest entries built
(the owner, 3 Dec 2026: "set up the automatic HRN Power Picks download").

HRN posts each day's PDFs at about 02:00 UTC the day before, at public addresses:

    https://production-picks-uploads.s3.amazonaws.com/uploads/<YYYY>/<MM>/<TRACK>_<YYYY-MM-DD>.pdf
    .../Horses-to-Single-<date>.pdf, Pace-<date>.pdf, First-Time-Power-Ratings-<date>.pdf, Post-Position-Bias-<date>.pdf

<YYYY>/<MM> is the month HRN posted the file, not the month of the race: the cards of 1 Jan 2027 were posted on 31 Dec
under 2026/12. So on the first days of a month a file not in its own month's folder is looked for in the month before.

For each day asked (default today and tomorrow, US Eastern), every track code in TRACKS is tried (a 403 or 404 is
a track not racing or not covered), each PDF found is kept in S3 (sources/us/power_picks/raw/<date>/) and the track
PDFs parsed (us/power_picks_parse.py). The entries follow winchell_ea_ratings' rules (fixed 17-18 Nov 2026):

    entry 1 (B)  HRN's rank 1 if its lead (rank-2 score less rank-1 score; low is best) is 11 or more, else rank 2
    entry 2 (D)  rank 1 if the lead is 21 or more, else the best-ranked top-4 pick at 4-1 to 10-1, else rank 1

and the day's picks file for the US bettor (us/bettor.py), one row a horse a race with the lines that play it, goes to
sources/us/picks/<date>.csv. The model line (winchell_ea_ratings' build_model_line.py) is not built here.

A day's stored picks are never made smaller by a later run (US review, 4 Dec 2026, item 6): a track whose PDF this
run did not get, could not read or found unusable keeps the rows already stored, and the report says which it was -
"not posted" (HRN answers 403 or 404), "fetch failed" (no answer, another status, or not a PDF), "parse failed",
"file unusable" (the title's date is not the file's). A race without ranks 1 to 4 is left out and listed.

    python -m us.power_picks                      # today and tomorrow (ET)
    python -m us.power_picks --date 2026-12-03
    python -m us.power_picks --dry-run            # fetch and parse, write nothing, say what would change in S3
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

log = logging.getLogger(__name__)

BASE = "https://production-picks-uploads.s3.amazonaws.com/uploads"
UA = "racing2-power-picks/0.1 (daily download; 1 request a second)"
#: track codes HRN may post (a code with no file that day is skipped)
TRACKS = ["AQU", "BEL", "BTP", "CD", "CNL", "CT", "DED", "DEL", "DMR", "ELP", "EVD", "EVA", "FG", "FL", "FON", "GG",
          "GP", "HAW", "HOU", "IND", "KD", "KEE", "LA", "LAD", "LRC", "LRL", "LS", "MNR", "MTH", "MVR", "OP", "PEN", "PID",
          "PRX", "RP", "SA", "SAR", "SUN", "TAM", "TDN", "TP", "TUP", "WO", "ZIA", "CBY", "EMD", "AP", "ALB", "RUI"]
REPORTS = ["Horses-to-Single", "Pace", "First-Time-Power-Ratings", "Post-Position-Bias"]
RAW_PREFIX = "us/power_picks/raw"
PICKS_PREFIX = "us/picks"
PARSED_PREFIX = "us/power_picks/parsed"


def frac(ml: str) -> float | None:
    """A morning line as odds to one: '9/2' 4.5, 'Even' 1.0, blank or unread None."""
    t = str(ml or "").strip()
    if re.fullmatch(r"(?i)evens?|evs", t):
        return 1.0
    m = re.match(r"\s*(\d+)\s*[/-]\s*(\d+)", t)
    return int(m.group(1)) / int(m.group(2)) if m and int(m.group(2)) else None


def entries(rows: list[dict]) -> list[dict]:
    """One track's parsed picks (all races) -> one row a race: entry 1 (B), entry 2 (D) and their alternates.
    A race that does not hold ranks 1, 2, 3 and 4 once each gives no entry (unusable() says why): the rules read the
    ranks by position, so with a rank missing they would play another horse as HRN's first or second."""
    by = {}
    for p in rows:
        by.setdefault(int(p["race"]), []).append(p)
    out = []
    for race in sorted(by):
        ps = sorted(by[race], key=lambda p: int(p["pick_rank"]))
        if [int(p["pick_rank"]) for p in ps] != [1, 2, 3, 4]:
            continue
        lead = int(ps[1]["score"]) - int(ps[0]["score"])
        b = ps[0] if lead >= 11 else ps[1]
        d = ps[0] if lead >= 21 else next((p for p in ps if (frac(p["ml"]) or 0) >= 4 and (frac(p["ml"]) or 99) <= 10), ps[0])
        alt = lambda x: ps[1] if x is ps[0] else ps[0]
        out.append({"race": race, "post_et": ps[0].get("post_time_et"), "hrn_lead": lead, "entry1": b, "entry1_alt": alt(b),
                    "entry2": d, "entry2_alt": alt(d)})
    return out


def picks_rows(track: str, day: str, ents: list[dict]) -> list[dict]:
    """The bettor's rows: one a horse a race, with the lines that play it."""
    rows = []
    for e in ents:
        lines: dict[tuple, list] = {}
        for k in ("entry1", "entry2"):
            p = e[k]
            lines.setdefault((str(p["program"]), p["horse"], p["ml"]), []).append(k)
        for (prog, horse, ml), ls in lines.items():
            rows.append({"date": day, "track": track, "race": e["race"], "post_et": e["post_et"], "program": prog,
                         "horse": horse, "ml": ml, "lines": "+".join(ls), "hrn_lead": e["hrn_lead"]})
    return rows


def unusable(rows: list[dict]) -> dict:
    """{race: why} for the races of one track's parsed rows that entries() leaves out."""
    by = {}
    for p in rows:
        by.setdefault(int(p["race"]), []).append(int(p["pick_rank"]))
    return {race: f"ranks {sorted(r)} (needs 1, 2, 3, 4 once each)" for race, r in sorted(by.items()) if sorted(r) != [1, 2, 3, 4]}


NOT_POSTED, FETCH_FAILED = "not posted", "fetch failed"


def fetch_why(session, url: str, tries: int = 2, pause: float = 2.0) -> tuple[bytes | None, str]:
    """(the PDF, '') or (None, why): 'not posted' when HRN answers 403 or 404 (its bucket's answer for a file that is
    not there), 'fetch failed: ...' for anything else - no answer, another status, a body that is not a PDF. A failed
    fetch is tried once more; a file not posted is not."""
    why = FETCH_FAILED
    for n in range(tries):
        try:
            r = session.get(url, timeout=60)
        except Exception as exc:
            log.warning("%s: %s", url, exc)
            why = f"{FETCH_FAILED}: {type(exc).__name__}"
        else:
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                return r.content, ""
            if r.status_code in (403, 404):
                return None, NOT_POSTED
            why = f"{FETCH_FAILED}: status {r.status_code}" + (", not a PDF" if r.status_code == 200 else "")
        if n + 1 < tries:
            time.sleep(pause)
    return None, why


#: days into a month on which a file may still be in the month before's folder (HRN posts one to two days ahead)
MONTH_START_DAYS = 3


def folders(day: date) -> list[str]:
    """The <YYYY>/<MM> folders a race day's files may be in: its own month's, then the month before's at its start."""
    own = [f"{day:%Y/%m}"]
    return own + [f"{day.replace(day=1) - timedelta(days=1):%Y/%m}"] if day.day <= MONTH_START_DAYS else own


def fetch_posted(session, day: date, name: str, tries: int = 2, pause: float = 2.0, gap: float = 0.0) -> tuple[bytes | None, str]:
    """fetch_why over folders(day), ``gap`` seconds apart. A failed fetch in any folder is told as failed, never as
    not posted."""
    failed = ""
    for n, f in enumerate(folders(day)):
        if n:
            time.sleep(gap)
        raw, why = fetch_why(session, f"{BASE}/{f}/{name}", tries=tries, pause=pause)
        if raw is not None:
            return raw, ""
        failed = failed or (why if why != NOT_POSTED else "")
    return None, failed or NOT_POSTED


def fetch(session, url: str) -> bytes | None:
    return fetch_why(session, url, tries=1)[0]


def merge(stored: bytes | None, fresh: list[dict], tracks_fresh: set, column: str) -> tuple[pd.DataFrame, dict]:
    """A day's stored rows with this run's: every track this run produced rows for is replaced by them, every other
    track keeps what is stored. Returns (the table to store, {track: rows kept from the store})."""
    new = pd.DataFrame(fresh)
    old = pd.DataFrame()
    if stored:
        try:
            old = pd.read_csv(io.BytesIO(stored), dtype=str, keep_default_na=False)
        except Exception as exc:
            log.warning("stored %s table not read (%s): written from this run alone", column, exc)
    if old.empty or column not in old.columns:
        return new, {}
    keep = old[~old[column].isin(sorted(tracks_fresh))]
    if keep.empty:
        return new, {}
    kept = {str(k): int(v) for k, v in keep.groupby(column, sort=True).size().items()}
    if new.empty:
        return keep.reset_index(drop=True), kept
    # this run's rows as the store would hold them (text, a missing value blank), so the two halves are alike
    new = pd.read_csv(io.BytesIO(new.to_csv(index=False).encode()), dtype=str, keep_default_na=False)
    both = pd.concat([new, keep], ignore_index=True)
    order = {c: i for i, c in enumerate(TRACKS)}
    both["_o"] = both[column].map(lambda c: order.get(c, len(order)))
    return both.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True), kept


def first_seen(rows: list[dict], stored: bytes | None, now: str) -> list[dict]:
    """fetched_at_utc on each parsed row: the stamp the day's stored table already holds for the same file name and
    sha256, else ``now``. HRN's files are downloaded again after the races (the 02:37 UTC run takes yesterday's
    too), so the store's own object time says nothing about when we first held a file; this column does. The same
    bytes downloaded again keep their first stamp; new bytes under the same name take the time of this run.
    us/panel.py uses a card only when this stamp is before its first post. The picks file is not touched."""
    seen: dict = {}
    if stored:
        try:
            old = pd.read_csv(io.BytesIO(stored), dtype=str, keep_default_na=False)
        except Exception:
            old = pd.DataFrame()
        if {"file", "file_sha256_16", "fetched_at_utc"} <= set(old.columns):
            for f, h, t in old[["file", "file_sha256_16", "fetched_at_utc"]].itertuples(index=False):
                if t:
                    seen[(f, h)] = min(t, seen.get((f, h), t))
    return [{**r, "fetched_at_utc": seen.get((r.get("file"), r.get("file_sha256_16")), now)} for r in rows]


def run_day(day: date, store, session, pause: float = 1.0, dry_run: bool = False, now: str | None = None) -> dict:
    from us.power_picks_parse import check, parse_track
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ds = day.isoformat()
    rep = {"date": ds, "tracks": {}, "not_posted": [], "fetch_failed": {}, "unusable_races": {}, "reports": {}, "picks": 0}
    put = (lambda k, v: None) if dry_run else store.put
    tmp = Path(tempfile.mkdtemp())
    all_rows, parsed, got_picks, got_parsed = [], [], set(), set()
    for code in TRACKS:
        name = f"{code}_{ds}.pdf"
        time.sleep(pause)
        raw, why = fetch_posted(session, day, name, pause=max(pause, 0.0) * 2, gap=pause)
        if raw is None:
            if why == NOT_POSTED:
                rep["not_posted"].append(code)
            else:
                rep["fetch_failed"][code] = why
            continue
        put(f"{RAW_PREFIX}/{ds}/{name}", raw)
        (tmp / name).write_bytes(raw)
        try:
            rows = parse_track(tmp / name)
        except Exception as exc:                              # one unreadable PDF never stops the day
            rep["tracks"][code] = f"parse failed: {str(exc)[:120]}"
            continue
        bad = check(rows)
        if bad["file"]:                                       # another day's picks under this day's name: none used
            rep["tracks"][code] = f"file unusable: {bad['file']}"
            continue
        if bad["races"]:
            rep["unusable_races"][code] = {str(k): v for k, v in bad["races"].items()}
        parsed += rows
        ents = entries(rows)
        pr = picks_rows(code, ds, ents)
        all_rows += pr
        if rows:
            got_parsed.add(code)
        if pr:
            got_picks.add(code)
        rep["tracks"][code] = {"races": len(ents), "picks": len(pr), "rows_parsed": len(rows),
                               "races_unusable": len(bad["races"])}
    for r in REPORTS:
        name = f"{r}-{ds}.pdf"
        time.sleep(pause)
        raw, why = fetch_posted(session, day, name, tries=1, gap=pause)
        rep["reports"][r] = bool(raw) or why
        if raw:
            put(f"{RAW_PREFIX}/{ds}/{name}", raw)
    # a track this run has nothing for keeps what an earlier run stored: a later run never makes the day smaller
    try:
        old_parsed, old_picks = store.get(f"{PARSED_PREFIX}/{ds}.csv"), store.get(f"{PICKS_PREFIX}/{ds}.csv")
    except Exception as exc:                                  # what is stored is not known: it is not written over
        rep.update(picks_this_run=len(all_rows), store=f"stored picks not read ({str(exc)[:120]}): nothing written over")
        return rep
    parsed_out, kept_parsed = merge(old_parsed, first_seen(parsed, old_parsed, now), got_parsed, "track_code")
    picks_out, kept = merge(old_picks, all_rows, got_picks, "track")
    new_parsed = parsed_out.to_csv(index=False).encode() if len(parsed_out) else None
    new_picks = picks_out.to_csv(index=False).encode() if len(picks_out) else None
    if new_parsed:
        put(f"{PARSED_PREFIX}/{ds}.csv", new_parsed)
    if new_picks:
        put(f"{PICKS_PREFIX}/{ds}.csv", new_picks)
    rep["picks"] = len(picks_out)
    rep["picks_this_run"] = len(all_rows)
    rep["kept_from_store"] = kept
    rep["against_store"] = against_store(old_picks, new_picks)
    if dry_run:
        rep["dry_run"] = "nothing written"
    return rep


def against_store(old: bytes | None, new: bytes | None) -> dict:
    """What a run changes in a day's stored picks: the rows (track, race, program, lines) only in the store and only
    in this run's table. Both empty with 'same_bytes' true is a run that changes nothing."""
    def rows(raw):
        if not raw:
            return set()
        d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
        return {tuple(str(x) for x in r) for r in d[["track", "race", "program", "lines"]].itertuples(index=False)}
    try:
        a, b = rows(old), rows(new)
    except Exception as exc:
        return {"error": str(exc)[:120]}
    return {"stored_rows": len(a), "run_rows": len(b), "same_bytes": bool(old) and old == new,
            "only_in_store": sorted(a - b)[:50], "only_in_run": sorted(b - a)[:50],
            "n_only_in_store": len(a - b), "n_only_in_run": len(b - a)}


def main(argv=None) -> int:
    import requests

    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", action="append", help="YYYY-MM-DD (repeatable); default today and tomorrow, ET")
    ap.add_argument("--dry-run", action="store_true", help="fetch and parse, write nothing to S3; report what would change")
    a = ap.parse_args(argv)
    et = datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).date()
    days = [date.fromisoformat(x) for x in a.date] if a.date else [et, et + timedelta(days=1)]
    s = requests.Session()
    s.headers["User-Agent"] = UA
    store = Store()
    out = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "days": [run_day(d, store, s, dry_run=a.dry_run) for d in days]}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

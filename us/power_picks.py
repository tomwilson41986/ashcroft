"""HRN Power Picks, downloaded each day: the track PDFs and the daily reports, parsed, and the contest entries built
(the owner, 3 Dec 2026: "set up the automatic HRN Power Picks download").

HRN posts each day's PDFs at about 02:00 UTC the day before, at public addresses:

    https://production-picks-uploads.s3.amazonaws.com/uploads/<YYYY>/<MM>/<TRACK>_<YYYY-MM-DD>.pdf
    .../Horses-to-Single-<date>.pdf, Pace-<date>.pdf, First-Time-Power-Ratings-<date>.pdf, Post-Position-Bias-<date>.pdf

For each day asked (default today and tomorrow, US Eastern), every track code in TRACKS is tried (a 403 or 404 is
a track not racing or not covered), each PDF found is kept in S3 (sources/us/power_picks/raw/<date>/) and the track
PDFs parsed (us/power_picks_parse.py). The entries follow winchell_ea_ratings' rules (fixed 17-18 Nov 2026):

    entry 1 (B)  HRN's rank 1 if its lead (rank-2 score less rank-1 score; low is best) is 11 or more, else rank 2
    entry 2 (D)  rank 1 if the lead is 21 or more, else the best-ranked top-4 pick at 4-1 to 10-1, else rank 1

and the day's picks file for the US bettor (us/bettor.py), one row a horse a race with the lines that play it, goes to
sources/us/picks/<date>.csv. The model line (winchell_ea_ratings' build_model_line.py) is not built here.

    python -m us.power_picks                      # today and tomorrow (ET)
    python -m us.power_picks --date 2026-12-03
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
          "GP", "HAW", "HOU", "IND", "KD", "KEE", "LA", "LAD", "LRL", "LS", "MNR", "MTH", "MVR", "OP", "PEN", "PID",
          "PRX", "RP", "SA", "SAR", "SUN", "TAM", "TDN", "TP", "TUP", "WO", "ZIA", "CBY", "EMD", "AP", "ALB", "RUI"]
REPORTS = ["Horses-to-Single", "Pace", "First-Time-Power-Ratings", "Post-Position-Bias"]
RAW_PREFIX = "us/power_picks/raw"
PICKS_PREFIX = "us/picks"
PARSED_PREFIX = "us/power_picks/parsed"


def frac(ml: str) -> float | None:
    m = re.match(r"\s*(\d+)\s*[/-]\s*(\d+)", str(ml or ""))
    return int(m.group(1)) / int(m.group(2)) if m else None


def entries(rows: list[dict]) -> list[dict]:
    """One track's parsed picks (all races) -> one row a race: entry 1 (B), entry 2 (D) and their alternates."""
    by = {}
    for p in rows:
        by.setdefault(int(p["race"]), []).append(p)
    out = []
    for race in sorted(by):
        ps = sorted(by[race], key=lambda p: int(p["pick_rank"]))
        if len(ps) < 2:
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


def fetch(session, url: str) -> bytes | None:
    try:
        r = session.get(url, timeout=60)
    except Exception as exc:
        log.warning("%s: %s", url, exc)
        return None
    return r.content if r.status_code == 200 and r.content[:4] == b"%PDF" else None


def run_day(day: date, store, session, pause: float = 1.0) -> dict:
    from us.power_picks_parse import parse_track
    ds = day.isoformat()
    rep = {"date": ds, "tracks": {}, "reports": {}, "picks": 0}
    tmp = Path(tempfile.mkdtemp())
    all_rows, parsed = [], []
    for code in TRACKS:
        name = f"{code}_{ds}.pdf"
        time.sleep(pause)
        raw = fetch(session, f"{BASE}/{day:%Y/%m}/{name}")
        if raw is None:
            continue
        store.put(f"{RAW_PREFIX}/{ds}/{name}", raw)
        (tmp / name).write_bytes(raw)
        try:
            rows = parse_track(tmp / name)
        except Exception as exc:                              # one unreadable PDF never stops the day
            rep["tracks"][code] = f"parse failed: {str(exc)[:120]}"
            continue
        parsed += rows
        ents = entries(rows)
        pr = picks_rows(code, ds, ents)
        all_rows += pr
        rep["tracks"][code] = {"races": len(ents), "picks": len(pr), "rows_parsed": len(rows)}
    for r in REPORTS:
        name = f"{r}-{ds}.pdf"
        time.sleep(pause)
        raw = fetch(session, f"{BASE}/{day:%Y/%m}/{name}")
        rep["reports"][r] = bool(raw)
        if raw:
            store.put(f"{RAW_PREFIX}/{ds}/{name}", raw)
    if parsed:
        store.put(f"{PARSED_PREFIX}/{ds}.csv", pd.DataFrame(parsed).to_csv(index=False).encode())
    if all_rows:
        store.put(f"{PICKS_PREFIX}/{ds}.csv", pd.DataFrame(all_rows).to_csv(index=False).encode())
    rep["picks"] = len(all_rows)
    return rep


def main(argv=None) -> int:
    import requests

    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", action="append", help="YYYY-MM-DD (repeatable); default today and tomorrow, ET")
    a = ap.parse_args(argv)
    et = datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).date()
    days = [date.fromisoformat(x) for x in a.date] if a.date else [et, et + timedelta(days=1)]
    s = requests.Session()
    s.headers["User-Agent"] = UA
    store = Store()
    out = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "days": [run_day(d, store, s) for d in days]}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

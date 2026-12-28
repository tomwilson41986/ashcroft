"""The GB greyhound PLACE markets' last traded prices before the off, from Betfair's BASIC stream files (read-only).

The greyhound price files carry no PPWAP (research/greyhound/sp_lay_place_short.py runs 49908569752, 49909449012), and
betfair_historic.py's tables hold the last traded price at 60, 15 and 1 minute out only. The live SP lay is placed at
about 10 minutes out, so this reads the raw stream files the owner's download put in S3 (sources/betfair_imports.json:
BASIC, Jan-Sep 2026; ``betfair_historic/raw/greyhound_racing/BASIC/<year>/<Mon>/<day>/<event>/<market>.bz2``) for the
GB PLACE markets betfair_historic.py's table lists, and keeps each runner's last traded price standing at 15, 10, 5
and 1 minute before the scheduled off (the last trade before the mark, as betfair_historic._MarketState reads it),
the close (the last before in play), the BSP and the result.

Output: one row a runner a market, with the race's UK date, off time (Europe/London), canonical track and trap, the
key research/greyhound/sp_lay_place_short.py joins on. Nothing reaches Betfair.

``--market-type WIN`` reads the GB WIN markets the same way (win_marks.parquet): the sizing price of the equal-risk
test, research/greyhound/sp_lay_equal_risk.py (ledger greyhound-sp-lay-equal-risk-1217). PLACE is the default.
"""
from __future__ import annotations

import argparse
import bz2
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

MARKS = {"t_15": 15, "t_10": 10, "t_5": 5, "t_1": 1}
RAW = "betfair_historic/raw/greyhound_racing/"
MARKET_FILE = re.compile(r"/(1\.\d+)\.bz2$")


def _ts(ms) -> datetime:
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)


def _iso(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def parse(raw: bytes, marks: dict = MARKS) -> list[dict]:
    """A stream file -> one row a runner of each market in it: the last traded price at each mark, the close, the
    BSP, the result. The price standing at a mark is the last one traded before it (a message at or after the mark
    is applied after the snapshot)."""
    text = bz2.decompress(raw) if raw[:3] == b"BZh" else raw
    st: dict[str, dict] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        pt = _ts(msg.get("pt", 0))
        for mc in msg.get("mc") or []:
            mid = mc.get("id")
            if mid is None:
                continue
            s = st.setdefault(mid, {"defn": {}, "now": {}, "pre": {}, "marks": {k: {} for k in marks},
                                    "pending": sorted(marks.items(), key=lambda kv: -kv[1]), "off": None, "ip": None})
            if s["off"] is not None and s["ip"] is None:
                while s["pending"] and pt >= s["off"] - timedelta(minutes=s["pending"][0][1]):
                    s["marks"][s["pending"][0][0]] = dict(s["now"])
                    s["pending"].pop(0)
            d = mc.get("marketDefinition")
            if d:
                s["defn"] = d
                s["off"] = _iso(d.get("marketTime")) or s["off"]
                if d.get("inPlay") and s["ip"] is None:
                    s["ip"] = pt
            for rc in mc.get("rc") or []:
                if "ltp" in rc:
                    sid = int(rc["id"])
                    s["now"][sid] = float(rc["ltp"])
                    if s["ip"] is None:
                        s["pre"][sid] = float(rc["ltp"])
    rows = []
    for mid, s in st.items():
        d = s["defn"]
        for r in d.get("runners") or []:
            sid = int(r.get("id"))
            row = {"market_id": mid, "market_type": d.get("marketType"), "country": d.get("countryCode"),
                   "venue": d.get("venue"), "market_time": d.get("marketTime"),
                   "number_of_winners": d.get("numberOfWinners"), "selection_id": sid, "runner_name": r.get("name"),
                   "runner_status": r.get("status"), "bsp": r.get("bsp"), "ltp_close": s["pre"].get(sid)}
            for k in marks:
                row[f"ltp_{k}"] = s["marks"][k].get(sid)
            rows.append(row)
    return rows


def keyed(df: pd.DataFrame) -> pd.DataFrame:
    """The join key: UK date and off time (Europe/London), canonical track, trap from the runner name ("1. Name")."""
    from greyhound.data import canonical_track
    t = pd.to_datetime(df.market_time, utc=True, errors="coerce").dt.tz_convert("Europe/London")
    u = pd.Series(df.venue.dropna().astype(str).unique())
    trap = pd.to_numeric(df.runner_name.astype(str).str.extract(r"^\s*(\d+)\.")[0], errors="coerce")
    return df.assign(race_date=t.dt.strftime("%Y-%m-%d"), race_time=t.dt.strftime("%H:%M"),
                     track=df.venue.astype(str).map(dict(zip(u, canonical_track(u)))), trap=trap)


_STORE = None


def _one(key: str) -> list[dict] | None:
    global _STORE
    if _STORE is None:
        from sources.common import Store
        _STORE = Store()
    try:
        raw = _STORE.get(key)
        return parse(raw) if raw else None
    except Exception:
        return None


MARKET_TYPES = ("PLACE", "WIN")


def place_markets(store, year: int = 2026, market_type: str = "PLACE") -> set[str]:
    """The GB market ids of ``market_type`` (PLACE or WIN) betfair_historic.py's table lists for ``year``."""
    t = store.get_parquet(f"betfair_historic/markets_greyhound_racing_{year}.parquet")
    if t is None or not len(t):
        return set()
    t = t[(t.country == "GB") & (t.market_type == market_type)]
    return set(t.market_id.astype(str).unique())


def run(store, years=(2026,), workers: int = 8, market_type: str = "PLACE") -> tuple[pd.DataFrame, dict]:
    if market_type not in MARKET_TYPES:
        raise ValueError(f"market_type {market_type!r}: one of {MARKET_TYPES}")
    ids = set()
    for y in years:
        ids |= place_markets(store, y, market_type)
    keys = [k for k in store.listing(RAW) if (m := MARKET_FILE.search(k)) and m.group(1) in ids]
    notes = {"market_type": market_type, f"gb_{market_type.lower()}_markets_in_table": len(ids),
             "raw_files_matched": len(keys)}
    log.info("%s", notes)
    rows, bad = [], 0
    with ProcessPoolExecutor(workers) as ex:
        for got in ex.map(_one, keys, chunksize=64):
            if got is None:
                bad += 1
            else:
                rows += [r for r in got if r["market_type"] == market_type and r["country"] == "GB"]
    df = keyed(pd.DataFrame(rows)) if rows else pd.DataFrame()
    notes.update({"unreadable": bad, "runner_rows": int(len(df))})
    if len(df):
        notes["markets"] = int(df.market_id.nunique())
        notes["date_range"] = [str(df.race_date.min()), str(df.race_date.max())]
        for c in ("ltp_t_15", "ltp_t_10", "ltp_t_5", "ltp_t_1", "ltp_close", "bsp"):
            notes[f"{c}_share"] = round(float((pd.to_numeric(df[c], errors="coerce") > 1).mean()), 4)
        notes["no_trap"] = int(df.trap.isna().sum())
    return df, notes


def main(argv=None) -> int:
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", default="2026")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--market-type", default="PLACE", choices=MARKET_TYPES,
                    help="PLACE (place_marks.parquet, the default) or WIN (win_marks.parquet)")
    ap.add_argument("--out", default="out/stream_place_marks")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, notes = run(Store(), tuple(int(y) for y in a.years.split(",")), a.workers, a.market_type)
    name = a.market_type.lower()
    df.to_parquet(out / f"{name}_marks.parquet", index=False)
    (out / f"{name}_marks.json").write_text(json.dumps(notes, indent=1))
    print(json.dumps(notes, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

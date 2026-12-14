"""
Betfair historic price files: download, load, and match to race_results.

Source: https://promo.betfair.com/betfairsp/prices — one CSV per country,
market and day, named ``dwbfprices{uk|ire}{win|place}{DDMMYYYY}.csv``.
Each row is one runner in one market with the full pre-off and in-play
price history compressed into a handful of numbers:

    BSP              Betfair Starting Price
    PPWAP            pre-play (pre-off) volume-weighted average price
    MORNINGWAP       morning volume-weighted average price
    PPMAX / PPMIN    highest / lowest price traded pre-off
    IPMAX / IPMIN    highest / lowest price traded in-play
    MORNINGTRADEDVOL, PPTRADEDVOL, IPTRADEDVOL   volumes (GBP)

These give the market's *movement* (morning -> pre-off -> BSP), its
*confidence* (volumes) and — via IPMIN — how close a beaten horse came to
winning, which is hidden form that finishing position does not show.

The site geo-blocks non-UK/IE IPs ("Betfair Restricted ... Region: US",
HTTP 403), which covers GitHub-hosted runners, Colab VMs and this agent's
containers. Fetch from a UK/IE machine, or set BETFAIR_PROXY (or --proxy)
to a UK/IE HTTP(S) proxy. ``--dir`` ingests per-day files fetched by other
means; ``--combined FILE`` ingests the single-file-per-market output of the
Colab notebook (betfair_sp_prices_to_drive.ipynb, cell 9), which carries the
day file name in a SOURCE_FILE column.

Usage:
    python betfair_prices.py --fetch --from 2024-01-01 --to 2024-01-31   # download to data/betfair_raw/
    python betfair_prices.py --load                                        # parse + upsert every file in the raw dir
    python betfair_prices.py --match --from 2024-01-01                     # link rows to race_results
    python betfair_prices.py --fetch --days 3 --load --match               # nightly: last 3 days
    python betfair_prices.py --report                                      # coverage + unmatched course hints
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://promo.betfair.com/betfairsp/prices"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DB = str(SCRIPT_DIR / "horse_racing.db")
RAW_DIR = SCRIPT_DIR / "data" / "betfair_raw"
COUNTRIES = ("uk", "ire")
MARKETS = ("win", "place")

RAW_COLUMNS = ["EVENT_ID", "MENU_HINT", "EVENT_NAME", "EVENT_DT", "SELECTION_ID", "SELECTION_NAME",
               "WIN_LOSE", "BSP", "PPWAP", "MORNINGWAP", "PPMAX", "PPMIN", "IPMAX", "IPMIN",
               "MORNINGTRADEDVOL", "PPTRADEDVOL", "IPTRADEDVOL"]

# Betfair MENU_HINT course abbreviations -> race_results.track (lower-case).
# Best effort; anything not listed falls back to prefix matching against the
# tracks present in the database and is reported by --report.
BF_COURSE_MAP = {
    "kemp": "kempton", "wolv": "wolverhampton", "ling": "lingfield", "newc": "newcastle",
    "sthl": "southwell", "chelm": "chelmsford", "chelmsford": "chelmsford", "ascot": "ascot",
    "newm": "newmarket", "york": "york", "donc": "doncaster", "newb": "newbury", "hayd": "haydock",
    "good": "goodwood", "ches": "chester", "epsm": "epsom", "epsom": "epsom", "sand": "sandown",
    "wind": "windsor", "leic": "leicester", "thsk": "thirsk", "thirsk": "thirsk", "pont": "pontefract",
    "bev": "beverley", "ripon": "ripon", "redc": "redcar", "catt": "catterick", "muss": "musselburgh",
    "haml": "hamilton", "ayr": "ayr", "brig": "brighton", "bath": "bath", "yarm": "yarmouth",
    "salis": "salisbury", "nott": "nottingham", "carl": "carlisle", "ffos": "ffos las", "ffosl": "ffos las",
    "chep": "chepstow", "warw": "warwick", "curr": "curragh", "leop": "leopardstown", "dund": "dundalk",
    "naas": "naas", "gowr": "gowran park", "cork": "cork", "galw": "galway", "tipp": "tipperary",
    "fair": "fairyhouse", "navan": "navan", "kill": "killarney", "bell": "bellewstown", "lim": "limerick",
    "sligo": "sligo", "ball": "ballinrobe", "rosc": "roscommon", "list": "listowel", "downp": "downpatrick",
    "droyal": "down royal", "wex": "wexford", "clon": "clonmel", "thur": "thurles", "punch": "punchestown",
    "layt": "laytown", "worc": "worcester", "sedg": "sedgefield", "uttox": "uttoxeter", "font": "fontwell",
    "plump": "plumpton", "hunt": "huntingdon", "kels": "kelso", "hex": "hexham", "perth": "perth",
    "cart": "cartmel", "bang": "bangor-on-dee", "ludl": "ludlow", "strat": "stratford", "tntn": "taunton",
    "taun": "taunton", "wcnt": "wincanton", "winc": "wincanton", "exet": "exeter", "chel": "cheltenham",
    "aint": "aintree", "mras": "market rasen", "faken": "fakenham", "towc": "towcester", "weth": "wetherby",
    "newt": "newton abbot", "ntab": "newton abbot", "here": "hereford",
    "royalascot": "ascot",           # Betfair names the June meeting in full (1,268 runners in 2026)
}


# ---------------------------------------------------------------------------
# Naming / normalisation
# ---------------------------------------------------------------------------

def file_name(country: str, market: str, d: date) -> str:
    return f"dwbfprices{country}{market}{d.strftime('%d%m%Y')}.csv"


def parse_file_name(name: str) -> tuple[str, str, date] | None:
    m = re.match(r"dwbfprices(uk|ire)(win|place)(\d{2})(\d{2})(\d{4})\.csv$", Path(name).name)
    if not m:
        return None
    return m.group(1), m.group(2), date(int(m.group(5)), int(m.group(4)), int(m.group(3)))


def normalise_horse(name) -> str:
    """'1. Casts Tasha (IRE)' -> 'caststasha'."""
    s = str(name or "").lower()
    s = re.sub(r"^\d+\.\s*", "", s)
    s = re.sub(r"\s*\([a-z]{2,3}\)\s*$", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


#: one course under two names: Betfair's venue against the card's and the results table's track
TRACK_ALIASES = {
    "bangorondee": "bangor",         # Betfair: "Bangor-on-Dee"; HRB: "Bangor" (no Bangor runner was matched, so
}                                    # none was traded, until 11 Nov 2026)


def normalise_track(name) -> str:
    s = str(name or "").lower()
    s = re.sub(r"\(.*?\)", "", s)  # "newmarket (july)" -> "newmarket"
    s = re.sub(r"[^a-z]", "", s)
    return TRACK_ALIASES.get(s, s)


def course_from_hint(menu_hint: str, db_tracks_norm: dict[str, str] | None = None) -> str | None:
    """'GB / Kemp 12th Mar' -> 'kempton' (or the matching DB track name)."""
    if not menu_hint:
        return None
    body = menu_hint.split("/", 1)[-1].strip()
    abbrev = re.split(r"\s+\d", body, 1)[0].strip().lower()
    key = re.sub(r"[^a-z]", "", abbrev)
    canon = BF_COURSE_MAP.get(key)
    if canon is None and db_tracks_norm:
        for tn, original in db_tracks_norm.items():
            if len(key) >= 3 and (tn.startswith(key) or key.startswith(tn)):
                return original
        return None
    if canon is None:
        return None
    if db_tracks_norm:
        cn = normalise_track(canon)
        for tn, original in db_tracks_norm.items():
            if tn == cn or tn.startswith(cn) or cn.startswith(tn):
                return original
    return canon


def db_time_to_24h(t) -> str | None:
    """race_results.race_time like '1.00.' / '2.30' / '12.15' -> 'HH:MM' (UK racing: <10 means pm)."""
    m = re.match(r"^\s*(\d{1,2})[.:](\d{2})", str(t or ""))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h < 10:
        h += 12
    return f"{h:02d}:{mi:02d}"


def utc_iso_to_uk_hhmm(ts) -> str | None:
    """Betfair's ISO marketStartTime -> UK wall-clock 'HH:MM'.

    The exchange reports UTC ('2026-07-04T13:30:00.000Z'); a racecard says
    2.30. From late March to late October those are the same race an hour
    apart, so comparing them directly drops every summer meeting -- which is
    what the snapshot join did: it fed the ISO string to `db_time_to_24h`,
    whose pattern does not match it, and joined on None.
    """
    from datetime import datetime, timezone
    t = str(ts or "").strip()
    if not t:
        return None
    try:
        dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        dt = dt.astimezone(ZoneInfo("Europe/London"))
    except Exception:                                  # pragma: no cover - no tzdata
        log.warning("no Europe/London zone available; reading market times as UTC")
    return dt.strftime("%H:%M")


def race_time_to_24h(t) -> str | None:
    """Whichever of the two forms a race time arrives in."""
    s = str(t or "").strip()
    return utc_iso_to_uk_hhmm(s) if ("T" in s and "-" in s) else db_time_to_24h(s)


def bf_event_time(event_dt) -> tuple[str | None, str | None]:
    """'12-03-2026 14:30' -> ('2026-03-12', '14:30')."""
    m = re.match(r"^\s*(\d{2})-(\d{2})-(\d{4})\s+(\d{2}):(\d{2})", str(event_dt or ""))
    if not m:
        return None, None
    return f"{m.group(3)}-{m.group(2)}-{m.group(1)}", f"{m.group(4)}:{m.group(5)}"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def make_session(proxy: str | None = None) -> requests.Session:
    """Session with a browser UA and an optional UK/IE proxy (arg or BETFAIR_PROXY env)."""
    s = requests.Session()
    s.headers.setdefault("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")
    proxy = proxy or os.getenv("BETFAIR_PROXY")
    if proxy:
        s.proxies.update({"http": proxy, "https": proxy})
    return s


def _geo_block_reason(text: str) -> str | None:
    if "Restricted" in text and "Betfair" in text:
        m = re.search(r"Region:\s*([A-Z]{2})", text)
        return f"geo-blocked (Betfair Restricted, region {m.group(1) if m else '?'})"
    return None


def download_day(d: date, dest: Path = RAW_DIR, countries=COUNTRIES, markets=MARKETS,
                 session: requests.Session | None = None, retries: int = 3, sleep: float = 1.0,
                 skip_existing: bool = True) -> dict:
    """Fetch the four files for one day. Returns {file: status}."""
    dest.mkdir(parents=True, exist_ok=True)
    s = session or make_session()
    status = {}
    for c in countries:
        for m in markets:
            fn = file_name(c, m, d)
            path = dest / fn
            if skip_existing and path.exists() and path.stat().st_size > 200:
                status[fn] = "exists"
                continue
            url = f"{BASE_URL}/{fn}"
            for attempt in range(retries):
                try:
                    r = s.get(url, timeout=30)
                except requests.RequestException as exc:
                    log.warning("%s: %s (attempt %d)", fn, exc, attempt + 1)
                    time.sleep(sleep * (attempt + 1))
                    continue
                if r.status_code == 200 and r.text.lstrip().upper().startswith("EVENT_ID"):
                    path.write_text(r.text, encoding="utf-8")
                    status[fn] = "downloaded"
                    break
                if r.status_code == 403:
                    status[fn] = "blocked_403"
                    log.error("%s: HTTP 403 — %s. Fetch from a UK/IE machine or set BETFAIR_PROXY; then --dir / --combined.",
                              fn, _geo_block_reason(r.text) or "promo.betfair.com refuses this host")
                    break
                if r.status_code == 404:
                    status[fn] = "missing_404"
                    break
                status[fn] = f"http_{r.status_code}"
                time.sleep(sleep * (attempt + 1))
            else:
                status.setdefault(fn, "failed")
            time.sleep(sleep)
    return status


# ---------------------------------------------------------------------------
# Parse + load
# ---------------------------------------------------------------------------

def parse_file(path: str | Path) -> pd.DataFrame:
    """Parse one Betfair price CSV into a typed frame with country/market/date."""
    meta = parse_file_name(Path(path).name)
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except UnicodeDecodeError:                           # older files write some names in latin-1
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="latin-1")
    df.columns = [c.strip().upper() for c in df.columns]
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    out = pd.DataFrame({
        "event_id": pd.to_numeric(df["EVENT_ID"], errors="coerce").astype("Int64"),
        "menu_hint": df["MENU_HINT"].str.strip(),
        "event_name": df["EVENT_NAME"].str.strip(),
        "event_dt": df["EVENT_DT"].str.strip(),
        "selection_id": pd.to_numeric(df["SELECTION_ID"], errors="coerce").astype("Int64"),
        "selection_name": df["SELECTION_NAME"].str.strip(),
        "win_lose": pd.to_numeric(df["WIN_LOSE"], errors="coerce"),
    })
    for src, dst in [("BSP", "bsp"), ("PPWAP", "ppwap"), ("MORNINGWAP", "morningwap"), ("PPMAX", "ppmax"),
                     ("PPMIN", "ppmin"), ("IPMAX", "ipmax"), ("IPMIN", "ipmin"), ("MORNINGTRADEDVOL", "morning_vol"),
                     ("PPTRADEDVOL", "pp_vol"), ("IPTRADEDVOL", "ip_vol")]:
        out[dst] = pd.to_numeric(df[src], errors="coerce")
    dates_times = out["event_dt"].map(bf_event_time)
    out["race_date"] = [d for d, _ in dates_times]
    out["race_time"] = [t for _, t in dates_times]
    out["horse_norm"] = out["selection_name"].map(normalise_horse)
    if meta:
        out["country"], out["market_type"], file_date = meta
        out["race_date"] = out["race_date"].fillna(file_date.isoformat())
    else:
        out["country"], out["market_type"] = "unknown", "win"
    out["source_file"] = Path(path).name
    return out


def parse_combined(path: str | Path) -> pd.DataFrame:
    """Parse the notebook's _combined_<market>.csv (per-day rows stacked, SOURCE_FILE column)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip().upper() for c in df.columns]
    if "SOURCE_FILE" not in df.columns:
        raise ValueError("combined file needs a SOURCE_FILE column (notebook cell 9 adds it)")
    frames = []
    for src, part in df.groupby("SOURCE_FILE"):
        meta = parse_file_name(str(src))
        if not meta:
            log.warning("skip rows from unrecognised source %s", src); continue
        tmp = part.drop(columns=["SOURCE_FILE"]).to_csv(index=False)
        frames.append(parse_file_text(tmp, str(src)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_file_text(text: str, name: str) -> pd.DataFrame:
    """parse_file for in-memory CSV text with a day-file name."""
    import io as _io
    tmp = Path(RAW_DIR) / "_tmp_parse.csv"
    df = pd.read_csv(_io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip().upper() for c in df.columns]
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    out = pd.DataFrame({
        "event_id": pd.to_numeric(df["EVENT_ID"], errors="coerce").astype("Int64"),
        "menu_hint": df["MENU_HINT"].str.strip(), "event_name": df["EVENT_NAME"].str.strip(), "event_dt": df["EVENT_DT"].str.strip(),
        "selection_id": pd.to_numeric(df["SELECTION_ID"], errors="coerce").astype("Int64"),
        "selection_name": df["SELECTION_NAME"].str.strip(), "win_lose": pd.to_numeric(df["WIN_LOSE"], errors="coerce"),
    })
    for src, dst in [("BSP", "bsp"), ("PPWAP", "ppwap"), ("MORNINGWAP", "morningwap"), ("PPMAX", "ppmax"), ("PPMIN", "ppmin"),
                     ("IPMAX", "ipmax"), ("IPMIN", "ipmin"), ("MORNINGTRADEDVOL", "morning_vol"), ("PPTRADEDVOL", "pp_vol"), ("IPTRADEDVOL", "ip_vol")]:
        out[dst] = pd.to_numeric(df[src], errors="coerce")
    dates_times = out["event_dt"].map(bf_event_time)
    out["race_date"] = [d for d, _ in dates_times]; out["race_time"] = [t for _, t in dates_times]
    out["horse_norm"] = out["selection_name"].map(normalise_horse)
    meta = parse_file_name(name)
    if meta:
        out["country"], out["market_type"], file_date = meta
        out["race_date"] = out["race_date"].fillna(file_date.isoformat())
    else:
        out["country"], out["market_type"] = "unknown", "win"
    out["source_file"] = name
    return out


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS betfair_prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            country TEXT, market_type TEXT NOT NULL, race_date TEXT, race_time TEXT,
            event_id INTEGER, menu_hint TEXT, event_name TEXT, event_dt TEXT,
            track_bf TEXT, selection_id INTEGER, selection_name TEXT, horse_norm TEXT,
            win_lose REAL, bsp REAL, ppwap REAL, morningwap REAL, ppmax REAL, ppmin REAL,
            ipmax REAL, ipmin REAL, morning_vol REAL, pp_vol REAL, ip_vol REAL,
            race_results_id INTEGER, source_file TEXT,
            loaded_at TEXT DEFAULT (datetime('now')),
            UNIQUE(event_id, selection_id, market_type)
        );
        CREATE INDEX IF NOT EXISTS idx_bfp_date ON betfair_prices(race_date);
        CREATE INDEX IF NOT EXISTS idx_bfp_rr ON betfair_prices(race_results_id);
        CREATE INDEX IF NOT EXISTS idx_bfp_horse ON betfair_prices(horse_norm);
        -- every day file loaded, with its rows or why it gave none, so the nightly load never takes it again
        CREATE TABLE IF NOT EXISTS betfair_prices_files (
            source_file TEXT PRIMARY KEY, rows INTEGER, status TEXT,
            loaded_at TEXT DEFAULT (datetime('now'))
        );
    """)
    conn.commit()


LOAD_COLS = ["country", "market_type", "race_date", "race_time", "event_id", "menu_hint", "event_name", "event_dt",
             "track_bf", "selection_id", "selection_name", "horse_norm", "win_lose", "bsp", "ppwap", "morningwap",
             "ppmax", "ppmin", "ipmax", "ipmin", "morning_vol", "pp_vol", "ip_vol", "source_file"]


def _upsert(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    df = df.copy(); df["track_bf"] = df["menu_hint"].map(lambda h: course_from_hint(h) or "")
    rows = df[LOAD_COLS].astype(object).where(df[LOAD_COLS].notna(), None).values.tolist()
    conn.executemany(f"INSERT OR REPLACE INTO betfair_prices ({', '.join(LOAD_COLS)}) VALUES ({', '.join('?' * len(LOAD_COLS))})", rows)
    return len(rows)


def load_combined(paths, db_path: str = DEFAULT_DB) -> dict:
    """Load one or more notebook _combined_<market>.csv files."""
    conn = sqlite3.connect(db_path); ensure_table(conn)
    n = 0
    for p in paths:
        n += _upsert(conn, parse_combined(p))
    conn.commit(); conn.close()
    log.info("loaded %d rows from %d combined files", n, len(list(paths)))
    return {"files": len(list(paths)), "rows": n}


def load_files(paths, db_path: str = DEFAULT_DB) -> dict:
    """Parse and upsert files into betfair_prices. Returns counts."""
    conn = sqlite3.connect(db_path)
    ensure_table(conn)
    n_rows = n_files = 0
    cols = LOAD_COLS
    noted = "INSERT OR REPLACE INTO betfair_prices_files (source_file, rows, status) VALUES (?, ?, ?)"
    for p in paths:
        try:
            df = parse_file(p)
        except Exception as exc:
            log.warning("skip %s: %s", p, exc)
            conn.execute(noted, (Path(p).name, 0, f"skipped: {exc}"[:300]))
            conn.commit()
            continue
        df["track_bf"] = df["menu_hint"].map(lambda h: course_from_hint(h) or "")
        rows = df[cols].astype(object).where(df[cols].notna(), None).values.tolist()
        conn.executemany(
            f"INSERT OR REPLACE INTO betfair_prices ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows)
        conn.execute(noted, (Path(p).name, len(rows), "loaded"))
        conn.commit()                                   # file by file: a long backfill cut short keeps what it loaded
        n_rows += len(rows); n_files += 1
    conn.commit(); conn.close()
    log.info("loaded %d rows from %d files", n_rows, n_files)
    return {"files": n_files, "rows": n_rows}


# ---------------------------------------------------------------------------
# Match to race_results
# ---------------------------------------------------------------------------

def match_to_results(db_path: str = DEFAULT_DB, date_from: str | None = None, date_to: str | None = None) -> dict:
    """Link betfair_prices rows to race_results by (date, track, time, horse).

    Fallbacks: (date, track, horse) then (date, horse) when unique. Sets
    race_results_id; returns match statistics and unmatched course hints.
    """
    conn = sqlite3.connect(db_path)
    ensure_table(conn)
    where, params = [], []
    if date_from:
        where.append("race_date >= ?"); params.append(date_from)
    if date_to:
        where.append("race_date <= ?"); params.append(date_to)
    w = (" WHERE " + " AND ".join(where)) if where else ""
    rr = pd.read_sql_query(f"SELECT id, race_date, race_time, track, horse_name FROM race_results{w}", conn, params=params)
    bf = pd.read_sql_query(f"SELECT id, race_date, race_time, menu_hint, horse_norm, market_type FROM betfair_prices{w}", conn, params=params)
    if rr.empty or bf.empty:
        conn.close()
        return {"matched": 0, "total": int(len(bf)), "rate": 0.0, "unmatched_hints": []}

    tracks_norm = {normalise_track(t): t for t in rr["track"].dropna().unique()}
    rr["track_n"] = rr["track"].map(normalise_track)
    rr["time24"] = rr["race_time"].map(db_time_to_24h)
    rr["horse_n"] = rr["horse_name"].map(normalise_horse)
    bf["track_db"] = bf["menu_hint"].map(lambda h: course_from_hint(h, tracks_norm))
    bf["track_n"] = bf["track_db"].map(normalise_track)
    bf["horse_n"] = bf["horse_norm"]

    key_full = rr.drop_duplicates(["race_date", "track_n", "time24", "horse_n"]).set_index(["race_date", "track_n", "time24", "horse_n"])["id"]
    k3 = rr.groupby(["race_date", "track_n", "horse_n"])["id"].agg(["first", "size"])
    key_track = k3[k3["size"] == 1]["first"]
    k2 = rr.groupby(["race_date", "horse_n"])["id"].agg(["first", "size"])
    key_day = k2[k2["size"] == 1]["first"]

    idx_full = pd.MultiIndex.from_frame(bf[["race_date", "track_n", "race_time", "horse_n"]].rename(columns={"race_time": "time24"}))
    m1 = key_full.reindex(idx_full).values
    idx_track = pd.MultiIndex.from_frame(bf[["race_date", "track_n", "horse_n"]])
    m2 = key_track.reindex(idx_track).values
    idx_day = pd.MultiIndex.from_frame(bf[["race_date", "horse_n"]])
    m3 = key_day.reindex(idx_day).values
    matched = pd.Series(m1).fillna(pd.Series(m2)).fillna(pd.Series(m3))
    bf["race_results_id"] = matched.values
    how = pd.Series(["full"] * len(bf))
    how[pd.isna(m1) & ~pd.isna(m2)] = "track"; how[pd.isna(m1) & pd.isna(m2) & ~pd.isna(m3)] = "day"; how[matched.isna()] = "none"

    upd = bf.dropna(subset=["race_results_id"])
    conn.executemany("UPDATE betfair_prices SET race_results_id = ? WHERE id = ?",
                     [(int(r), int(i)) for r, i in zip(upd["race_results_id"], upd["id"])])
    conn.commit(); conn.close()
    unmatched_hints = (bf.loc[bf["track_db"].isna(), "menu_hint"].str.replace(r"\s+\d.*$", "", regex=True)
                       .value_counts().head(30).to_dict())
    stats = {"total": int(len(bf)), "matched": int(len(upd)), "rate": float(len(upd) / len(bf)),
             "by_method": how.value_counts().to_dict(), "unmatched_hints": unmatched_hints}
    log.info("matched %d/%d (%.1f%%) %s", stats["matched"], stats["total"], 100 * stats["rate"], stats["by_method"])
    return stats


def fill_results_bsp(db_path: str = DEFAULT_DB, date_from: str | None = None, date_to: str | None = None) -> dict:
    """race_results.BFSP from Betfair's own price files where the results lack it (NULL, 0 or 1 and below): the WIN
    market's BSP of each matched row (match_to_results first). A value already there is never overwritten: the models
    were trained on the results' BFSP as loaded; where the two differ by more than 2% it is counted, not changed.
    Replaces the nightly login to Betfair from GitHub's runners (betfair_sync.py --bsp), which Betfair refuses (403)."""
    conn = sqlite3.connect(db_path)
    ensure_table(conn)
    where, params = ["p.market_type = 'win'", "p.bsp > 1", "p.race_results_id IS NOT NULL"], []
    if date_from:
        where.append("p.race_date >= ?"); params.append(date_from)
    if date_to:
        where.append("p.race_date <= ?"); params.append(date_to)
    q = (f"SELECT r.id AS id, r.BFSP AS have, p.bsp AS bsp FROM betfair_prices p JOIN race_results r "
         f"ON r.id = p.race_results_id WHERE {' AND '.join(where)}")
    df = pd.read_sql_query(q, conn, params=params).drop_duplicates("id")
    have = pd.to_numeric(df["have"], errors="coerce")
    missing = have.isna() | (have <= 1)
    both = ~missing
    differ = both & ((have[both] / df.loc[both, "bsp"] - 1).abs() > 0.02).reindex(df.index, fill_value=False)
    conn.executemany("UPDATE race_results SET BFSP = ? WHERE id = ?",
                     [(float(b), int(i)) for b, i in zip(df.loc[missing, "bsp"], df.loc[missing, "id"])])
    conn.commit(); conn.close()
    stats = {"matched_win_rows": int(len(df)), "filled": int(missing.sum()), "already_had": int(both.sum()),
             "differ_over_2pc": int(differ.sum())}
    log.info("results BSP from the price files %s..%s: %s", date_from, date_to, stats)
    return stats


def coverage_report(db_path: str = DEFAULT_DB) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    ensure_table(conn)
    q = """
        SELECT substr(race_date, 1, 7) AS month, market_type,
               COUNT(*) AS rows_loaded, SUM(race_results_id IS NOT NULL) AS matched,
               ROUND(100.0 * SUM(race_results_id IS NOT NULL) / COUNT(*), 1) AS match_pct
        FROM betfair_prices GROUP BY 1, 2 ORDER BY 1, 2
    """
    df = pd.read_sql_query(q, conn); conn.close()
    return df


# ---------------------------------------------------------------------------
# The raw archive in S3: the UK server fetches (the site refuses GitHub's runners), the nightly job loads
# ---------------------------------------------------------------------------

S3_PREFIX = "betfair_prices_raw"


def _capture():
    from betfair_recorder import bucket, s3_client
    return s3_client(), bucket()


# ---------------------------------------------------------------------------
# Every file Betfair publishes, all markets (the owner's ask, 1 Oct 2026): the listing, archived slowly
# ---------------------------------------------------------------------------

LISTED_RE = re.compile(r"dwbf([a-z0-9]+?)(\d{8})\.csv", re.I)
#: the markets the models read (UK and Irish horse racing, win and place); the archive takes these first
CORE_MARKETS = ("ukwin", "ukplace", "irewin", "ireplace")
#: the first day the nightly load takes (daily-results.yml): the archive fetches from here before anything older
ARCHIVE_FIRST_FROM = date(2018, 1, 1)


def parse_listed_name(name) -> tuple[str, date] | None:
    """Any of Betfair's price file names -> (market, day): 'dwbfpricesukwin14092026.csv' -> ('ukwin', 14 Sep 2026).
    A name without the 'prices' stem keeps its own ('dwbfgreyhoundwin...' -> 'greyhoundwin')."""
    m = LISTED_RE.fullmatch(Path(str(name)).name)
    if not m:
        return None
    try:
        day = datetime.strptime(m.group(2), "%d%m%Y").date()
    except ValueError:
        return None
    raw = m.group(1).lower()
    return (raw[len("prices"):] if raw.startswith("prices") and len(raw) > len("prices") else raw), day


def list_published(session: requests.Session | None = None, timeout: int = 60) -> list[dict]:
    """Every file Betfair lists at promo.betfair.com/betfairsp/prices, newest first: name, url, market and day."""
    from urllib.parse import urljoin
    s = session or make_session()
    r = s.get(BASE_URL, timeout=timeout)
    blocked = _geo_block_reason(r.text[:5000])
    if r.status_code == 403 or (blocked and ".csv" not in r.text):
        raise RuntimeError(f"promo.betfair.com refused this host (HTTP {r.status_code}{', ' + blocked if blocked else ''})")
    r.raise_for_status()
    urls: dict[str, str] = {}
    for href in re.findall(r'href=["\']([^"\']+?\.csv)["\']', r.text, flags=re.I):
        full = urljoin(BASE_URL + "/", href)
        urls[full.rsplit("/", 1)[-1]] = full
    if not urls:                                         # the names in the page, without links
        for m in LISTED_RE.finditer(r.text):
            urls[m.group(0)] = f"{BASE_URL}/{m.group(0)}"
    files = []
    for name, url in urls.items():
        meta = parse_listed_name(name)
        if meta:
            files.append({"name": name, "url": url, "market": meta[0], "day": meta[1]})
    files.sort(key=lambda f: (f["day"], f["name"]), reverse=True)
    return files


def archive_index(s3, bucket: str) -> dict[str, dict]:
    """Every file in the S3 archive by name: its size and, where S3 gives it, its ETag (the MD5 of a file put whole)."""
    out, token = {}, None
    while True:
        kw = {"Bucket": bucket, "Prefix": f"{S3_PREFIX}/"}
        if token:
            kw["ContinuationToken"] = token
        page = s3.list_objects_v2(**kw)
        for o in page.get("Contents", []) or []:
            out[o["Key"].rsplit("/", 1)[-1]] = {"size": int(o.get("Size") or 0),
                                                 "etag": str(o.get("ETag") or "").strip('"')}
        if not page.get("IsTruncated"):
            return out
        token = page.get("NextContinuationToken")


def _same_file(held: dict | None, content: bytes) -> bool:
    if not held:
        return False
    etag = held.get("etag") or ""
    if etag and "-" not in etag:                         # a file put whole: its ETag is its MD5
        import hashlib
        return hashlib.md5(content).hexdigest() == etag
    return held.get("size") == len(content)


def _fetch_listed(url: str, session, retries: int = 3, backoff: float = 10.0, sleep=time.sleep) -> tuple[str, bytes | None]:
    """One listed file: ('ok', content), ('missing', None) on a 404, ('blocked', None) on a 403 or when the site keeps
    asking us to slow down (429), else ('failed', None). An HTML page in place of a file (Betfair's block page) is
    never a file."""
    for attempt in range(retries):
        last = attempt == retries - 1
        try:
            r = session.get(url, timeout=60)
        except requests.RequestException as exc:
            log.warning("%s: %s (attempt %d)", url, exc, attempt + 1)
            if not last:
                sleep(backoff * (attempt + 1))
            continue
        if r.status_code == 200:
            if r.content[:512].lstrip().startswith(b"<"):
                return "failed", None
            return "ok", r.content
        if r.status_code == 404:
            return "missing", None
        if r.status_code == 403:
            return "blocked", None
        if r.status_code == 429:                         # slow down: wait as long as it asks, a minute at least
            if last:
                return "blocked", None
            wait = str((getattr(r, "headers", None) or {}).get("Retry-After", ""))
            sleep(max(60.0, float(wait) if wait.isdigit() else 0.0))
            continue
        if not last:
            sleep(backoff * (attempt + 1))
    return "failed", None


def archive_published(s3=None, bucket: str | None = None, session=None, markets=None, date_from: date | None = None,
                      date_to: date | None = None, refresh_days: int = 7, max_minutes: float | None = None,
                      pause: float = 1.5, clock=time.monotonic, sleep=time.sleep, only_prefix=None,
                      skip_prefix=None) -> dict:
    """Every price file Betfair publishes, all markets, into the S3 archive (betfair_prices_raw/<name>), slowly: one
    file at a time with a pause between, so the server never presses Betfair's site.

    A file the archive lacks is fetched; so is each of the last `refresh_days` days (Betfair rewrites recent files),
    stored again only when it has changed. The recent days go first, then the UK and Irish racing files from 2018
    (what the nightly load reads), then the other markets from 2018, then everything older, each newest first, so a
    run that stops at `max_minutes` has the files that matter most and the next run takes up the rest. A 403 (the site refusing the host), the site asking again and again to slow down, or
    S3 refusing five files running stops the run at once.

    ``only_prefix`` / ``skip_prefix``: keep only, or leave out, the markets whose name starts with one of these
    (e.g. "greyhound"), so each sport's files are archived from its own runner (the owner, 3 Nov 2026)."""
    if s3 is None or bucket is None:
        s3, bucket = _capture()
    s = session or make_session()
    listed = list_published(s)
    newest = max((f["day"] for f in listed), default=None)      # the last week is Betfair's, not the backfill's
    if markets:
        wanted = {str(m).strip().lower() for m in markets}
        listed = [f for f in listed if f["market"] in wanted]
    if only_prefix:
        keep = tuple(str(x).strip().lower() for x in only_prefix)
        listed = [f for f in listed if f["market"].startswith(keep)]
    if skip_prefix:
        drop = tuple(str(x).strip().lower() for x in skip_prefix)
        listed = [f for f in listed if not f["market"].startswith(drop)]
    if date_from:
        listed = [f for f in listed if f["day"] >= date_from]
    if date_to:
        listed = [f for f in listed if f["day"] <= date_to]
    have = archive_index(s3, bucket)
    fresh = newest - timedelta(days=refresh_days) if newest and refresh_days > 0 else None
    recent = lambda f: fresh is not None and f["day"] >= fresh          # noqa: E731
    todo = [f for f in listed if f["name"] not in have or recent(f)]
    todo.sort(key=lambda f: (0 if recent(f) else 3 if f["day"] < ARCHIVE_FIRST_FROM
                             else 1 if f["market"] in CORE_MARKETS else 2, -f["day"].toordinal(), f["name"]))
    counts = {"listed": len(listed), "markets": len({f["market"] for f in listed}),
              "in_archive": sum(1 for f in listed if f["name"] in have), "to_fetch": len(todo),
              "stored": 0, "unchanged": 0, "missing": 0, "failed": 0, "left": 0}
    log.info("Betfair lists %d files in %d markets, %s to %s; %d in the archive; %d to fetch", counts["listed"],
             counts["markets"], min((f["day"] for f in listed), default=None),
             max((f["day"] for f in listed), default=None), counts["in_archive"], len(todo))
    deadline = clock() + 60.0 * max_minutes if max_minutes else None
    put_errors = 0
    for i, f in enumerate(todo):
        if deadline is not None and clock() >= deadline:
            counts["left"] = len(todo) - i
            log.info("time is up: %d files left for the next run", counts["left"])
            break
        status, content = _fetch_listed(f["url"], s, sleep=sleep)
        if status == "blocked":
            counts["failed"] += 1
            counts["left"] = len(todo) - i - 1
            log.error("promo.betfair.com refused %s (HTTP 403, or 429 again and again): stopping; the next run takes "
                      "up the rest", f["name"])
            break
        if status == "missing":
            counts["missing"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif _same_file(have.get(f["name"]), content):
            counts["unchanged"] += 1
        else:
            try:
                s3.put_object(Bucket=bucket, Key=f"{S3_PREFIX}/{f['name']}", Body=content)
                counts["stored"] += 1
                put_errors = 0
            except Exception as exc:                     # boto3 has tried again already
                counts["failed"] += 1
                put_errors += 1
                log.warning("%s not stored in S3: %s", f["name"], exc)
                if put_errors >= 5:
                    counts["left"] = len(todo) - i - 1
                    log.error("S3 refused five files running: stopping; the next run takes up the rest")
                    break
        if (i + 1) % 500 == 0:
            log.info("%d of %d: %s", i + 1, len(todo), {k: counts[k] for k in ("stored", "unchanged", "missing", "failed")})
        if i + 1 < len(todo):
            sleep(pause)
    log.info("Betfair's price files, all markets, archived to s3://%s/%s/: %s", bucket, S3_PREFIX, counts)
    return counts


def push_s3(raw: Path, d_from: date | None = None, d_to: date | None = None, s3=None, bucket: str | None = None) -> dict:
    """Archive the day files in ``raw`` (within the dates, when given) to s3://<bucket>/betfair_prices_raw/, leaving
    any already there at the same size."""
    if s3 is None or bucket is None:
        s3, bucket = _capture()
    counts = {"uploaded": 0, "present": 0}
    for p in sorted(Path(raw).glob("dwbfprices*.csv")):
        meta = parse_file_name(p.name)
        if not meta or (d_from and not (d_from <= meta[2] <= (d_to or meta[2]))):
            continue
        key = f"{S3_PREFIX}/{p.name}"
        try:
            if int(s3.head_object(Bucket=bucket, Key=key).get("ContentLength", -1)) == p.stat().st_size:
                counts["present"] += 1
                continue
        except Exception:                                   # not there yet
            pass
        s3.put_object(Bucket=bucket, Key=key, Body=p.read_bytes())
        counts["uploaded"] += 1
    log.info("archived to s3://%s/%s/: %s", bucket, S3_PREFIX, counts)
    return counts


def pull_s3(raw: Path, db_path: str | None = None, s3=None, bucket: str | None = None, load_from: date | None = None,
            max_files: int | None = None, refresh_days: int = 7) -> list[Path]:
    """Fetch into ``raw`` the archived UK and Irish racing files (win and place) the database has not loaded (by
    source_file), from ``load_from`` on; and each of the last ``refresh_days`` days again, which Betfair rewrites. The
    recent days first, then newest first, at most ``max_files``: a long backfill loads over several nights. The
    archive's other markets stay in S3, raw."""
    if s3 is None or bucket is None:
        s3, bucket = _capture()
    loaded: set[str] = set()
    if db_path and Path(db_path).exists():
        conn = sqlite3.connect(db_path)
        ensure_table(conn)
        loaded = {r[0] for r in conn.execute("SELECT DISTINCT source_file FROM betfair_prices") if r[0]}
        loaded |= {r[0] for r in conn.execute("SELECT source_file FROM betfair_prices_files") if r[0]}
        conn.close()
    held = []
    for name, info in archive_index(s3, bucket).items():
        meta = parse_file_name(name)
        if meta and not (load_from and meta[2] < load_from):
            held.append((meta[2], name, info["size"]))
    newest = max((d for d, _, _ in held), default=None)
    fresh = newest - timedelta(days=refresh_days) if newest and refresh_days > 0 else None
    todo = [h for h in held if h[1] not in loaded or (fresh is not None and h[0] >= fresh)]
    todo.sort(key=lambda h: (fresh is not None and h[0] >= fresh, h[0], h[1]), reverse=True)
    left = max(0, len(todo) - max_files) if max_files else 0
    if max_files:
        todo = todo[:max_files]
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    out = []
    for _, name, size in todo:
        path = raw / name
        if not path.exists() or path.stat().st_size != size:
            path.write_bytes(s3.get_object(Bucket=bucket, Key=f"{S3_PREFIX}/{name}")["Body"].read())
        out.append(path)
    log.info("pulled %d archived day files to load (%d already in the database; %d left for later nights)",
             len(out), len(loaded), left)
    return sorted(out)


def match_days(paths, db_path: str | None = None, since: date | None = None) -> list[date]:
    """The race days a load must match: each file's date and the day before it (a day file holds the racing of the
    day before its name; the load replaces its rows, which clears their match), and with a database, every day since
    ``since`` that still has unmatched rows (the days earlier loads left unmatched, 23 Sep - 1 Oct)."""
    days: set[date] = set()
    for p in paths:
        if m := parse_file_name(Path(p).name):
            days.update((m[2] - timedelta(days=1), m[2]))
    if db_path and since:
        conn = sqlite3.connect(db_path)
        try:
            ensure_table(conn)
            rows = conn.execute("SELECT DISTINCT race_date FROM betfair_prices WHERE race_results_id IS NULL "
                                "AND race_date >= ?", (since.isoformat(),)).fetchall()
        finally:
            conn.close()
        for (d,) in rows:
            try:
                days.add(date.fromisoformat(str(d)[:10]))
            except ValueError:
                continue
    return sorted(days)


def day_runs(days, gap: int = 3) -> list[tuple[date, date]]:
    """The days as runs of near-consecutive days, so a load of recent days and of an old month is matched as two
    spans, not as the years between them."""
    runs: list[list[date]] = []
    for d in sorted(set(days)):
        if runs and (d - runs[-1][1]).days <= gap:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return [(a, b) for a, b in runs]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _daterange(a: date, b: date):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Betfair historic price files: fetch / load / match")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--dir", default=str(RAW_DIR), help="raw CSV directory (default data/betfair_raw)")
    ap.add_argument("--fetch", action="store_true", help="download files for the date range")
    ap.add_argument("--load", action="store_true", help="parse + upsert files in --dir into betfair_prices")
    ap.add_argument("--match", action="store_true", help="link betfair_prices rows to race_results")
    ap.add_argument("--report", action="store_true", help="print monthly coverage")
    ap.add_argument("--fill-bsp", action="store_true",
                    help="race_results.BFSP from the matched WIN rows where the results lack it (never overwrites)")
    ap.add_argument("--from", dest="date_from", default=None)
    ap.add_argument("--to", dest="date_to", default=None)
    ap.add_argument("--days", type=int, default=None, help="last N days (alternative to --from/--to)")
    ap.add_argument("--countries", default="uk,ire")
    ap.add_argument("--markets", default="win,place")
    ap.add_argument("--proxy", default=None, help="UK/IE HTTP(S) proxy URL (or set BETFAIR_PROXY)")
    ap.add_argument("--combined", nargs="*", default=None, help="notebook _combined_<market>.csv file(s) to load")
    ap.add_argument("--push-s3", action="store_true",
                    help="archive the day files in --dir to s3://$CAPTURE_BUCKET/betfair_prices_raw/ (the UK server)")
    ap.add_argument("--pull-s3", action="store_true",
                    help="fetch the archived day files not yet in --db; with --load, load (and --match) just those")
    ap.add_argument("--load-from", default=None,
                    help="--pull-s3: the first day to load (YYYY-MM-DD); older files stay in S3, raw")
    ap.add_argument("--max-files", type=int, default=None,
                    help="--pull-s3: at most this many files a run, the recent days first (a backfill loads over nights)")
    ap.add_argument("--archive", action="store_true",
                    help="every file Betfair lists, all markets, to s3://$CAPTURE_BUCKET/betfair_prices_raw/ (the UK "
                         "server): what the archive lacks and the last --refresh-days days, one file at a time")
    ap.add_argument("--market", default=None, help="--archive: only these markets, e.g. ukwin,ukplace (default all)")
    ap.add_argument("--market-prefix", default=None,
                    help="--archive: only the markets whose name starts with one of these, e.g. greyhound")
    ap.add_argument("--skip-market-prefix", default=None,
                    help="--archive: leave out the markets whose name starts with one of these, e.g. greyhound")
    ap.add_argument("--refresh-days", type=int, default=7,
                    help="--archive / --pull-s3: fetch the last N days again (Betfair rewrites recent files)")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="--archive: take no new file after this many minutes; the next run takes up the rest")
    ap.add_argument("--pause", type=float, default=1.5, help="--archive: seconds between files (be slow with the site)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.days:
        d_to = date.today() - timedelta(days=1)
        d_from = d_to - timedelta(days=args.days - 1)
    else:
        d_from = datetime.strptime(args.date_from, "%Y-%m-%d").date() if args.date_from else None
        d_to = datetime.strptime(args.date_to, "%Y-%m-%d").date() if args.date_to else (date.today() - timedelta(days=1))
    raw = Path(args.dir)

    if args.fetch:
        if d_from is None:
            ap.error("--fetch needs --from or --days")
        sess = make_session(args.proxy)
        summary: dict[str, int] = {}
        for d in _daterange(d_from, d_to):
            st = download_day(d, raw, tuple(args.countries.split(",")), tuple(args.markets.split(",")), session=sess)
            for v in st.values():
                summary[v] = summary.get(v, 0) + 1
            if "blocked_403" in st.values():
                log.error("Stopping fetch: host is blocked (403). Use --dir with files fetched elsewhere.")
                break
        log.info("fetch summary: %s", summary)

    if args.push_s3:
        push_s3(raw, d_from, d_to)

    if args.archive:
        day = lambda v: datetime.strptime(v, "%Y-%m-%d").date() if v else None      # noqa: E731
        markets = [m for m in (args.market or "").split(",") if m.strip()] or None
        sess = make_session(args.proxy)
        print("archive:", archive_published(session=sess, markets=markets, date_from=day(args.date_from),
                                            date_to=day(args.date_to), refresh_days=args.refresh_days,
                                            max_minutes=args.max_minutes, pause=args.pause,
                                            only_prefix=[x for x in (args.market_prefix or "").split(",") if x.strip()],
                                            skip_prefix=[x for x in (args.skip_market_prefix or "").split(",")
                                                         if x.strip()]))

    pulled = None
    if args.pull_s3:
        load_from = datetime.strptime(args.load_from, "%Y-%m-%d").date() if args.load_from else None
        pulled = pull_s3(raw, args.db, load_from=load_from, max_files=args.max_files, refresh_days=args.refresh_days)
    runs = None
    if pulled is not None:                                  # match over the days just pulled, run by run
        runs = day_runs(match_days(pulled, args.db, date.today() - timedelta(days=60)))

    if args.combined:
        print("combined load:", load_combined(args.combined, args.db))

    if args.load:
        if pulled is not None:
            paths = pulled
        else:
            paths = sorted(p for p in raw.glob("dwbfprices*.csv"))
            if d_from:
                paths = [p for p in paths if (m := parse_file_name(p.name)) and d_from <= m[2] <= d_to]
        load_files(paths, args.db)

    if args.match and (pulled is None or pulled):
        spans = [(a.isoformat(), b.isoformat()) for a, b in runs] if runs is not None else \
            [(d_from.isoformat() if d_from else None, d_to.isoformat() if d_to else None)]
        for a, b in spans:
            stats = match_to_results(args.db, a, b)
            print(f"matched {a} to {b}: {stats['matched']}/{stats['total']} ({100 * stats['rate']:.1f}%) "
                  f"by {stats.get('by_method')}")
            if stats["unmatched_hints"]:
                print("unmatched course hints (add to BF_COURSE_MAP):", stats["unmatched_hints"])

    if args.fill_bsp:
        print("results BSP filled:", fill_results_bsp(args.db, d_from.isoformat() if d_from else None,
                                                      d_to.isoformat() if d_to else None))

    if args.report:
        print(coverage_report(args.db).to_string(index=False))

    if not any([args.fetch, args.load, args.match, args.report, args.combined, args.push_s3, args.pull_s3,
                args.archive, args.fill_bsp]):
        ap.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

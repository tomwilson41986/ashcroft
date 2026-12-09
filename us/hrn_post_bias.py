"""HRN's Post Position Bias reports as a source: one row a (report day, track, distance, surface, post).

The rows are winchell_ea_ratings contests/data/parsed/hrn_post_bias.csv (contests/scripts/parse_hrn_reports.py over
HRN's Post-Position-Bias-YYYY-MM-DD.pdf), copied unchanged into us/block_inputs/hrn_post_bias.csv.gz by
``python -m us.hrn_post_bias --export <that csv>``. The report for day D prints, for each race of D, the track's
record by post at that distance and surface: starts, win %, impact % and win % over the last 25 races.

THE DATE. A report is named by the race day it is for (D). We treat it as known only from D + 1: a block reads a row
only when its date is strictly before the race day (us/feature_cache.py), so the report of D never feeds a race of D.

THE DISTANCE. The parser's race-list group is lazy, so a line listing several races ('2, 5 6 Furlongs') keeps the
first race and leaves the rest in front of the distance ('5 6 Furlongs'). The distance is read from the END of the
text: an optional 'N Yards', the unit, an optional fraction and the whole number before it; whatever is left in front
is the spilled race list and is dropped. '1 Mile 70 Yards' -> 1673.4 m; '5 7 1/2 Furlongs' -> 7.5 f = 1508.8 m.
A text that does not read this way gives NaN, never a guess.

    python -m us.hrn_post_bias --export <winchell_ea_ratings>/contests/data/parsed/hrn_post_bias.csv
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from us import config

REPO_COPY = Path(__file__).resolve().parent / "block_inputs" / "hrn_post_bias.csv.gz"
RAW_COLUMNS = ["date", "track", "race", "distance", "surface", "post", "starts", "win_pct", "impact_pct",
               "win_pct_last25", "file"]
#: the report's surface words -> us/hrn_header.py's surfaces (dirt, turf, synthetic)
SURFACES = {"dirt": "dirt", "turf": "turf", "inner turf": "turf", "synth": "synthetic", "all weather": "synthetic"}
DIST_RE = re.compile(r"(?:^|\s)(\d+)(?:\s+(\d+)/(\d+))?\s+(furlongs?|miles?)(?:\s+(\d+)\s+yards)?\s*$", re.I)
YARDS_RE = re.compile(r"(?:^|\s)(\d+)\s+yards\s*$", re.I)


def distance_m(text) -> float:
    """'6 1/2 Furlongs' 1307.6, '1 1/16 Miles' 1709.9, '1 Mile 70 Yards' 1673.4, '5 7 1/2 Furlongs' 1508.8 (the 5 is
    a spilled race number), '2 Furlongs' 402.3; anything else NaN."""
    s = " ".join(str(text or "").split())
    m = DIST_RE.search(s)
    if not m:
        y = YARDS_RE.search(s)
        return round(int(y.group(1)) * config.YARD_M, 1) if y else np.nan
    whole = int(m.group(1))
    frac = int(m.group(2)) / int(m.group(3)) if m.group(2) else 0.0
    unit = config.FURLONG_M if m.group(4).lower().startswith("furlong") else config.MILE_M
    extra = int(m.group(5)) * config.YARD_M if m.group(5) else 0.0
    return round((whole + frac) * unit + extra, 1)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The parsed rows -> one row a (date, track, distance_m, surface, post); the report of what was dropped."""
    d = raw.copy()
    rep = {"rows_in": int(len(d))}
    d["date"] = d["date"].astype(str).str[:10]
    d["track"] = d["track"].astype(str).str.upper().str.strip()
    d["distance_m"] = d["distance"].map(distance_m)
    d["surface"] = d["surface"].astype(str).str.strip().str.lower().map(SURFACES)
    for c in ("post", "starts", "win_pct", "impact_pct", "win_pct_last25"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    bad = d["distance_m"].isna() | d["surface"].isna() | d["post"].isna()
    rep["dropped_unread_distance_surface_or_post"] = int(bad.sum())
    d = d[~bad]
    key = ["date", "track", "distance_m", "surface", "post"]
    # the same (track, distance, surface) is printed once a race: identical lines; a key printed with two different
    # records is dropped whole, not picked from
    cols = key + ["starts", "win_pct", "impact_pct", "win_pct_last25"]
    u = d[cols].drop_duplicates()
    clash = u.duplicated(key, keep=False)
    rep["keys_with_two_records_dropped"] = int(u.loc[clash, key].drop_duplicates().shape[0])
    out = u[~clash].sort_values(key).reset_index(drop=True)
    rep["rows_out"] = int(len(out))
    rep["repeat_lines_merged"] = int(len(d) - len(u))
    rep["dates"] = [out["date"].min(), out["date"].max()] if len(out) else None
    rep["tracks"] = int(out["track"].nunique())
    return out, rep


def load(arg: str) -> pd.DataFrame:
    """'s3' or 'repo': the copy in this repository (no S3 key holds these reports); else a CSV path."""
    p = REPO_COPY if arg in ("s3", "repo") else Path(arg)
    if not p.exists():
        raise SystemExit(f"no data found: {p}")
    return clean(pd.read_csv(p, dtype=str, keep_default_na=False))[0]


def export(src: str, dst: Path = REPO_COPY) -> dict:
    """The parsed CSV copied unchanged (rows sorted, gzip without a timestamp: a rerun writes the same bytes)."""
    raw = pd.read_csv(src, dtype=str, keep_default_na=False)
    missing = [c for c in RAW_COLUMNS if c not in raw]
    if missing:
        raise SystemExit(f"{src}: columns missing {missing}")
    raw = raw[RAW_COLUMNS].sort_values(["date", "track", "race", "post"], key=lambda s: (
        pd.to_numeric(s, errors="coerce") if s.name in ("race", "post") else s), kind="stable")
    buf = io.StringIO()
    raw.to_csv(buf, index=False, lineterminator="\n")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    return clean(raw)[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, help="winchell_ea_ratings contests/data/parsed/hrn_post_bias.csv")
    a = ap.parse_args(argv)
    print(json.dumps(export(a.export), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

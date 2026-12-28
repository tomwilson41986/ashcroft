"""The surface of each race: all-weather, turf flat or jumps (the owner, 14 Dec 2026: "Southwell isn't always all
weather. Some tracks have both turf, jumps and all weather. We need to find a way to identify this.").

A course name does not say the surface: Southwell, Kempton, Lingfield and Newcastle each race on the all-weather and
on turf (jumps at all four, turf flat at Lingfield and Newcastle). The race says it, in this order:

  1. the race type: a chase, hurdle or National Hunt flat race is jumps (always on turf in Britain and Ireland);
  2. the surface the results or card record ('AW', 'Polytrack', 'Tapeta', 'Fibresand', 'Standard', or 'Turf');
  3. the track as written ('Southwell (AW)', 'Lingfield AW');
  4. the going: the all-weather is described Standard, Standard to Slow/Fast or Slow, turf Good, Soft, Firm, Heavy or
     Yielding (the same rule the live card uses, model/card_enrich.is_aw_going);
  5. a course with no turf flat racing: a flat race at Wolverhampton, Chelmsford City, Dundalk or Kempton is
     all-weather (model/aw_member.AW_ONLY).
Anything else is 'unknown', never guessed from the course alone.

For the live trader's ledger, which carries only the venue and the off: the race is joined to race_results by day,
course and UK time (`ledger_surface`); a race not yet in race_results falls back to the day's predictions file, whose
aw_factor (from 8 Dec 2026), joined by course and time (the file's market ids can be empty), is not 1 exactly where the served model read the race as all-weather (model/aw_member).
Research only: nothing in the live trader or the served model imports this.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

AW, TURF, JUMPS, UNKNOWN = "aw", "turf_flat", "jumps", "unknown"
NO_TURF_FLAT = ("wolverhampton", "chelmsfordcity", "chelmsford", "dundalk", "kempton")
_JUMPS = re.compile(r"chase|hurdle|\bhrd\b|\bchs\b|nh flat|n\.h\. flat|national hunt flat|bumper|\bnhf\b", re.I)
_AW_SURF = re.compile(r"\baw\b|a\.w\.|all[- ]?weather|polytrack|tapeta|fibresand|standard|\bsand\b", re.I)
_TURF_SURF = re.compile(r"\bturf\b|\bgrass\b", re.I)
_AW_GOING = re.compile(r"standard|\bslow\b", re.I)
_TURF_GOING = re.compile(r"good|soft|firm|heavy|yielding", re.I)


def norm_track(s: pd.Series) -> pd.Series:
    """'Southwell (AW)', 'Lingfield AW', 'Chelmsford City' -> 'southwell', 'lingfield', 'chelmsfordcity'."""
    t = s.fillna("").astype(str).str.lower().str.replace(r"\(.*?\)|\baw\b|all[- ]weather", "", regex=True)
    return t.str.replace(r"[^a-z]", "", regex=True)


def _text(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].fillna("").astype(str) if col in df.columns else pd.Series("", index=df.index)


def classify(df: pd.DataFrame) -> pd.Series:
    """'aw' / 'turf_flat' / 'jumps' / 'unknown' a row, from race_type, surface_type, track and going_description
    (any of them may be missing)."""
    rt, sf, tk, go = (_text(df, c) for c in ("race_type", "surface_type", "track", "going_description"))
    name = _text(df, "race_name")
    jumps = rt.str.contains(_JUMPS) | (rt.str.strip().eq("") & name.str.contains(_JUMPS))
    track_aw = tk.str.contains(r"\(aw\)|\baw\b|all[- ]weather", case=False, regex=True)
    out = np.select(
        [jumps,
         sf.str.contains(_AW_SURF), sf.str.contains(_TURF_SURF),
         track_aw,
         go.str.contains(_AW_GOING), go.str.contains(_TURF_GOING),
         norm_track(tk).isin(NO_TURF_FLAT)],
        [JUMPS, AW, TURF, AW, AW, TURF, AW], default=UNKNOWN)
    return pd.Series(out, index=df.index)


def hhmm(v) -> str:
    """Any of 1:35, 1.35, 13:35, 13:35:00, 2026-12-01 13:35:00 -> '1:35' (12-hour, as the cards write it)."""
    s = str(v).strip()
    m = re.search(r"(\d{1,2})[:.](\d{2})(?!\d*-)", s[-8:] if " " in s else s)
    if not m:
        return s
    return f"{int(m.group(1)) % 12 or 12}:{int(m.group(2)):02d}"


def race_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row a race (day, k_trk, k_time) with its surface, from race_results rows."""
    r = results.copy()
    r["surface"] = classify(r)
    r["day"] = r["race_date"].astype(str).str[:10]
    r["k_trk"], r["k_time"] = norm_track(r["track"]), r["race_time"].map(hhmm)
    rank = {JUMPS: 0, AW: 1, TURF: 2, UNKNOWN: 3}       # a race's rows agree; if not, the most specific wins
    r["_r"] = r["surface"].map(rank)
    return (r.sort_values("_r").drop_duplicates(["day", "k_trk", "k_time"])[["day", "k_trk", "k_time", "surface"]]
            .reset_index(drop=True))


def ledger_surface(ledger: pd.DataFrame, races: pd.DataFrame, predictions: pd.DataFrame | None = None,
                   day: str | None = None) -> pd.Series:
    """The surface of each ledger row (venue, off in UTC): from `races` (race_table) by day, course and UK time;
    for a race not found there, 'aw' where the day's predictions carry an aw_factor other than 1 for its market
    (the served model's reading), 'not_aw' where they carry 1, else 'unknown'."""
    off = pd.to_datetime(ledger["off"], utc=True, errors="coerce", format="mixed").dt.tz_convert("Europe/London")
    k = pd.DataFrame({"day": day if day is not None else off.dt.strftime("%Y-%m-%d"),
                      "k_trk": norm_track(ledger["venue"]), "k_time": off.dt.strftime("%H:%M").map(hhmm)},
                     index=ledger.index)
    out = k.merge(races, on=["day", "k_trk", "k_time"], how="left")["surface"].to_numpy(dtype=object)
    if predictions is not None and "aw_factor" in predictions.columns and {"venue", "race_time"} <= set(predictions):
        p = pd.DataFrame({"k_trk": norm_track(predictions["venue"]), "k_time": predictions["race_time"].map(hhmm),
                          "f": pd.to_numeric(predictions["aw_factor"], errors="coerce")}).dropna(subset=["f"])
        p["fb"] = np.where(p["f"] != 1.0, AW, "not_aw")
        p = p.sort_values("fb").drop_duplicates(["k_trk", "k_time"])            # 'aw' sorts first: any runner corrected
        fb = k.merge(p[["k_trk", "k_time", "fb"]], on=["k_trk", "k_time"], how="left")["fb"].to_numpy(dtype=object)
        miss = pd.isna(out) | (out == UNKNOWN)
        out = np.where(miss & pd.notna(fb), fb, out)
    return pd.Series(np.where(pd.isna(out), UNKNOWN, out), index=ledger.index)


def frame_surface(f: pd.DataFrame, db: str = "horse_racing.db", predictions_for=None) -> pd.Series:
    """The surface of every row of a multi-day frame of ledger rows (columns day, venue, off): race_results read once
    from `db` for the frame's days, then `ledger_surface` day by day; `predictions_for(day)` returns that day's
    predictions frame (or None) for the races race_results does not hold yet."""
    import os
    import sqlite3
    days = sorted(f["day"].astype(str).unique())
    races = pd.DataFrame(columns=["day", "k_trk", "k_time", "surface"])
    if days and os.path.exists(db):
        con = sqlite3.connect(f"file:{os.path.abspath(db)}?mode=ro", uri=True)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
            use = [c for c in ("race_date", "track", "race_time", "race_type", "race_name", "surface_type",
                               "going_description") if c in cols]
            res = pd.read_sql_query(f"SELECT DISTINCT {', '.join(use)} FROM race_results WHERE race_date >= ? "
                                    "AND race_date <= ?", con, params=(days[0], days[-1]))
        finally:
            con.close()
        races = race_table(res)
    out = pd.Series(UNKNOWN, index=f.index, dtype=object)
    for day, g in f.groupby(f["day"].astype(str)):
        preds = predictions_for(day) if predictions_for is not None else None
        out.loc[g.index] = ledger_surface(g, races, preds, day=day).to_numpy()
    return out

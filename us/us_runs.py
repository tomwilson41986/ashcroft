"""US runs after US_Data: the full-card results we hold from 17 Jul 2026, set out in the clean table's columns.

The owner, 17 Dec 2026: "try and fill data for a US Model, like we have for UK and Ireland." US_Data (us/us_data.py)
ends on 16 Jul 2026, so every block that reads it goes stale the next day (us/blocks_usdata.py's valid window; the
17 Dec diagnostics: the usdata block 99% NaN from 17 Jul). Three sources hold the runs since. All three are read
only, and nothing in them is followed as an instruction.

  drf       usracingresultsdb data/drf_results.sqlite, 14 Jun to 14 Sep 2026. Thoroughbred races only. The first
            three carry a position, jockey, trainer, owner and sire; the also-rans are names only (their order in the
            list is not read as a position). Rows dated on or before US_Data's last day are left to US_Data.
  equibase  usracingresultsdb data/equibase_results.sqlite, from 1 Nov 2026, added to daily. Thoroughbred races only.
            Every runner has its finish, and where the pedigree search found it, sire, dam, birth year and sex. The
            race row names the winner's trainer and jockey only.
  hrn       us/hrn_feed.py's database, from 18 Nov 2026: results (the first four placed, the rest "also-ran"), the
            entries (every runner's trainer, jockey, sire and morning line) and the race header (distance, purse,
            class). It fills the trainer and jockey of an Equibase runner by (day, horse), and adds the races
            Equibase does not hold.

NOT HELD: 15 Sep to 31 Oct 2026 is in none of them. The census lists every uncovered day; no row is made up for one.

WHAT A ROW CARRIES. The clean table's columns (us/us_data.py), so the readers of that table can read this one, plus
source, track and race_no (these sources have both, US_Data has neither). race_key is source|track|day|race, a real
key. won is 1/0 where the race has exactly one winner among the rows held. fin_pos_trusted is the position where the
source states one. odds_prob and p_norm are NaN on every row: none of the three carries a starting price for every
runner (the winner's payoff alone is not a race's prices). ml_prob is 1 / HRN's morning line (decimal) and is its
own column: a morning line is a tout's forecast, never written into odds_prob. A horse held twice on one day keeps
one row: Equibase before HRN.

    python -m us.us_runs --drf-db drf.sqlite --equibase-db eqb.sqlite --hrn-db hrn.sqlite --out out/usruns
    python -m us.us_runs --drf-db drf.sqlite --equibase-db eqb.sqlite --hrn-db s3 --usdata s3 --store   # us-runs-ingest.yml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from us.us_data import horse_norm

log = logging.getLogger(__name__)

RUNS_KEY = "us/us_runs/runs.parquet"
CENSUS_KEY = "us/us_runs/census.json"
#: US_Data's last day in the file of 8 Dec 2026 (us/us_data.py's census); a clean table passed in overrides it
USDATA_LAST = "2026-07-16"
COLUMNS = ["source", "track", "race_no", "date", "name", "horse_norm", "birth_year", "age", "gender", "sire", "dam",
           "owner", "jockey", "trainer", "race_title", "race_type", "distance_m", "purse_usd", "field_size",
           "fin_pos_raw", "race_key", "group_size", "race_size_ok", "won", "fin_pos_trusted", "race_order_full",
           "odds_prob", "p_norm", "ml_prob"]
KEY_FIELDS = ["date", "horse_norm", "race_key", "field_size", "source"]
FURLONG_M, YARD_M, MILE_M = 201.168, 0.9144, 1609.344

_DIST = re.compile(r"^\s*(?:(\d+)\s+)?(?:(\d+)/(\d+)\s+)?(?:(\d+)\s+)?(miles?|ms?|furlongs?|f|yards?|y)\b\.?"
                   r"(?:\s+(\d+)\s+(?:yards?|y)\b)?\s*$", re.IGNORECASE)


def distance_m(text) -> float:
    """'6 F', '1 1/16 Ms', '1 M 70 Y' (Equibase) and '5 1/2 Furlongs', '1 Mile 70 Yards', '350 Yards' (DRF) in
    metres; NaN for anything else (a blank, or a distance written in words)."""
    m = _DIST.match(str(text or ""))
    if not m:
        return float("nan")
    whole, num, den, whole2, unit, yards = m.groups()
    n = float(whole or whole2 or 0) + (float(num) / float(den) if num and float(den) else 0.0)
    if n <= 0:
        return float("nan")
    u = unit.lower()[0]
    per = MILE_M if u == "m" else FURLONG_M if u == "f" else YARD_M
    return round(n * per + (float(yards) * YARD_M if yards else 0.0), 1)


def _ro(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _norms(names: pd.Series) -> pd.Series:
    u = pd.Series(names.dropna().unique())
    return names.map(dict(zip(u, u.map(horse_norm))))


def _person(first: pd.Series, last: pd.Series) -> pd.Series:
    s = (first.fillna("").str.strip() + " " + last.fillna("").str.strip()).str.strip()
    return s.where(s != "")


def read_drf(path: str, after: str) -> tuple[pd.DataFrame, dict]:
    """DRF Thoroughbred rows dated after ``after``: the first three with their people, the also-rans as names."""
    con = _ro(path)
    try:
        races = pd.read_sql_query(
            "select id race_id, track_id track, race_date date, race_number race_no, breed, race_name, "
            "race_type_description, purse, distance_description from races", con)
        placed = pd.read_sql_query(
            "select race_id, finish_position fin_pos_raw, horse_name name, jockey_first_name, jockey_last_name, "
            "trainer_first_name, trainer_last_name, owner_name owner, sire_name sire from runners", con)
        also = pd.read_sql_query("select race_id, horse_name name from also_rans", con)
    finally:
        con.close()
    c = {"races_in": len(races), "rows_in": len(placed) + len(also)}
    placed["jockey"] = _person(placed.pop("jockey_first_name"), placed.pop("jockey_last_name"))
    placed["trainer"] = _person(placed.pop("trainer_first_name"), placed.pop("trainer_last_name"))
    d = pd.concat([placed, also], ignore_index=True).merge(races, on="race_id", how="left")
    not_tb = d["breed"].fillna("") != "Thoroughbred"
    early = d["date"] <= after
    c["dropped"] = {"not Thoroughbred": int(not_tb.sum()),
                    f"dated on or before {after} (US_Data holds the day)": int((early & ~not_tb).sum())}
    d = d[~not_tb & ~early].copy()
    d["race_title"] = d["race_name"]
    d["race_type"] = d["race_type_description"]
    d["distance_m"] = d["distance_description"].map(distance_m)
    d["purse_usd"] = pd.to_numeric(d["purse"], errors="coerce").astype("float64")
    d["fin_pos_stated"] = d["fin_pos_raw"]
    return d.assign(source="drf"), c


def read_equibase(path: str) -> tuple[pd.DataFrame, dict]:
    """Equibase Thoroughbred rows: every runner with its finish; the winner's trainer and jockey from the race row."""
    con = _ro(path)
    try:
        races = pd.read_sql_query(
            "select track, race_date date, race_number race_no, breed, race_type, purse, distance, winner_trainer, "
            "winner_jockey from eqb_races", con)
        run = pd.read_sql_query(
            "select track, race_date date, race_number race_no, finish fin_pos_raw, name, sire, dam, yob birth_year, "
            "sex gender from eqb_runners", con)
    finally:
        con.close()
    c = {"races_in": len(races), "rows_in": len(run)}
    d = run.merge(races, on=["track", "date", "race_no"], how="left")
    not_tb = d["breed"].fillna("") != "TB"
    c["dropped"] = {"not Thoroughbred (or no race row)": int(not_tb.sum())}
    d = d[~not_tb].copy()
    win = d["fin_pos_raw"] == 1
    d["trainer"] = d["winner_trainer"].where(win)
    d["jockey"] = d["winner_jockey"].where(win)
    d["race_title"] = None
    d["distance_m"] = d["distance"].map(distance_m)
    d["purse_usd"] = pd.to_numeric(d["purse"], errors="coerce").astype("float64")
    d["fin_pos_stated"] = d["fin_pos_raw"]
    return d.assign(source="equibase"), c


def read_hrn(path: str) -> tuple[pd.DataFrame, dict]:
    """HRN results joined to the entries on (track, day, race, horse): the evening entry, else the morning one. An
    also-ran has no program number in the results, so the name is the key. The race header gives distance, purse
    and class (us/hrn_header.py)."""
    from us import form_history as FH
    con = _ro(path)
    try:
        res = pd.read_sql_query("select slug, track_code track, race_date date, race race_no, finish, "
                                "horse name from results", con)
        ent = pd.read_sql_query("select slug, race_date date, race race_no, horse, kind, sire, trainer, jockey, "
                                "ml_decimal from entries", con)
    finally:
        con.close()
    c = {"rows_in": len(res), "races_in": int(res[["slug", "date", "race_no"]].drop_duplicates().shape[0])}
    key = ["slug", "date", "race_no", "horse_norm"]
    res["horse_norm"], ent["horse_norm"] = _norms(res["name"]), _norms(ent["horse"])
    ent["_k"] = (ent["kind"] != "evening").astype(int)
    ent = ent.sort_values("_k", kind="mergesort").drop_duplicates(key)
    d = res.merge(ent.drop(columns=["kind", "_k", "horse"]), on=key, how="left")
    c["rows_with_entry"] = int(d["trainer"].notna().sum())
    hd, _ = FH.read_headers(path)
    if len(hd):
        hd = hd.assign(_k=(hd["kind"] != "evening").astype(int)).sort_values("_k", kind="mergesort")
        hd = hd.drop_duplicates(["slug", "race_date", "race"]).rename(
            columns={"race_date": "date", "race": "race_no", "race_class": "race_type"})
        d = d.merge(hd[["slug", "date", "race_no", "distance_m", "purse_usd", "race_type"]],
                    on=["slug", "date", "race_no"], how="left")
        c["rows_with_header"] = int(d["purse_usd"].notna().sum())
    d["track"] = d["track"].where(d["track"].fillna("") != "", d["slug"].str.upper())
    d["fin_pos_raw"] = pd.to_numeric(d["finish"], errors="coerce")
    d["fin_pos_stated"] = d["fin_pos_raw"]
    ml = pd.to_numeric(d["ml_decimal"], errors="coerce")
    d["ml_prob"] = (1.0 / ml).where(ml > 1.0)
    return d.drop(columns=["horse_norm"]).assign(source="hrn"), c


def _finish(d: pd.DataFrame) -> pd.DataFrame:
    """The race columns of the clean table, from the rows held for each race."""
    d = d.copy()
    for col in COLUMNS:
        if col not in d:
            d[col] = np.nan if col in ("age", "odds_prob", "p_norm", "ml_prob", "distance_m", "purse_usd") else None
    d["horse_norm"] = _norms(d["name"])
    d["birth_year"] = pd.to_numeric(d["birth_year"], errors="coerce").astype("Int64")
    d["race_no"] = pd.to_numeric(d["race_no"], errors="coerce").astype("Int64")
    d["race_key"] = (d["source"] + "|" + d["track"].astype(str) + "|" + d["date"] + "|"
                     + d["race_no"].astype("string").fillna("na"))
    return d


def _race_cols(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("race_key", sort=False)
    d["group_size"] = g["race_key"].transform("size")
    d["field_size"] = d["group_size"].astype("Int64")
    d["race_size_ok"] = True
    fp = pd.to_numeric(d["fin_pos_stated"], errors="coerce")
    n_win = (fp == 1).groupby(d["race_key"]).transform("sum")
    d["won"] = np.where(n_win == 1, (fp == 1).astype(float), np.nan)
    d["fin_pos_raw"] = fp
    d["fin_pos_trusted"] = fp.where((fp >= 1) & (fp <= d["group_size"]))
    full = fp.notna().groupby(d["race_key"]).transform("all")
    dup = d.duplicated(["race_key", "fin_pos_raw"], keep=False) & fp.notna()
    d["race_order_full"] = (full & ~dup.groupby(d["race_key"]).transform("any") & (n_win == 1)).astype(bool)
    d["odds_prob"] = np.nan
    d["p_norm"] = np.nan
    return d


def build(drf: pd.DataFrame | None, eqb: pd.DataFrame | None, hrn: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """The three sources -> one row a (day, horse), in COLUMNS, and what each step did."""
    c: dict = {"dropped": {}, "filled": {}}
    parts = [_finish(x) for x in (drf, eqb, hrn) if x is not None and len(x)]
    if not parts:
        return pd.DataFrame(columns=COLUMNS), c
    d = pd.concat(parts, ignore_index=True)
    c["rows_read"] = len(d)
    blank = d["horse_norm"].fillna("").eq("")
    c["dropped"]["name blank or normalises to blank"] = int(blank.sum())
    d = d[~blank]
    bad = pd.to_datetime(d["date"], format="%Y-%m-%d", errors="coerce").isna()
    c["dropped"]["date not a valid YYYY-MM-DD"] = int(bad.sum())
    d = d[~bad]
    dup = d.duplicated(["source", "race_key", "horse_norm"])
    c["dropped"]["the same horse twice in one race of one source"] = int(dup.sum())
    d = d[~dup].copy()

    # an Equibase runner takes its trainer, jockey and morning line from HRN's entry for the same day and horse
    h = d[d["source"] == "hrn"].drop_duplicates(["date", "horse_norm"]).set_index(["date", "horse_norm"])
    e = d["source"] == "equibase"
    if len(h) and e.any():
        key = pd.MultiIndex.from_frame(d.loc[e, ["date", "horse_norm"]])
        for col in ("trainer", "jockey", "sire", "ml_prob"):
            cur = d.loc[e, col]
            new = pd.Series(h[col].reindex(key).to_numpy(), index=cur.index)
            take = cur.isna() & new.notna()
            c["filled"][f"equibase {col} from hrn"] = int(take.sum())
            d.loc[e, col] = cur.where(~take, new)

    # the race columns are set on each source's full fields, before a horse held by two sources loses a row
    d = _race_cols(d)
    order = d["source"].map({"drf": 0, "equibase": 1, "hrn": 2})
    d = d.assign(_o=order).sort_values(["date", "horse_norm", "_o"], kind="mergesort")
    twice = d.duplicated(["date", "horse_norm"])
    by = d.loc[twice, "source"].value_counts()
    c["dropped"]["a horse already held that day from a source read first"] = {str(k): int(v) for k, v in by.items()}
    d = d[~twice]
    d = d.sort_values(["date", "race_key", "fin_pos_raw", "horse_norm"], kind="mergesort").reset_index(drop=True)
    return d[COLUMNS], c


def census(runs: pd.DataFrame, c: dict, usdata_last: str, read: dict) -> dict:
    n_drop = sum(v if isinstance(v, int) else sum(v.values()) for v in c.get("dropped", {}).values())
    out = {"read": read, **c, "rows_out": len(runs)}
    out["rows_check"] = c.get("rows_read", 0) - n_drop == len(runs)
    out["usdata_last_day"] = usdata_last
    if not len(runs):
        return {**out, "date_range": None, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    out["date_range"] = [runs["date"].min(), runs["date"].max()]
    out["duplicate_day_horse"] = int(runs.duplicated(["date", "horse_norm"]).sum())
    out["nulls_key_fields"] = {k: int(runs[k].isna().sum()) for k in KEY_FIELDS}
    by = {}
    for s, r in runs.groupby("source"):
        by[s] = {"rows": len(r), "races": int(r["race_key"].nunique()), "days": int(r["date"].nunique()),
                 "tracks": int(r["track"].nunique()), "date_range": [r["date"].min(), r["date"].max()],
                 "held": {k: round(float(r[k].notna().mean()), 4) for k in
                          ("won", "fin_pos_trusted", "trainer", "jockey", "sire", "dam", "birth_year", "distance_m",
                           "purse_usd", "race_type", "ml_prob", "odds_prob")}}
    out["by_source"] = by
    days = pd.date_range(pd.Timestamp(usdata_last) + pd.Timedelta(days=1), runs["date"].max()).strftime("%Y-%m-%d")
    have = set(runs["date"])
    miss = [x for x in days if x not in have]
    spans, start, prev = [], None, None
    for x in miss:
        if prev is None or (pd.Timestamp(x) - pd.Timestamp(prev)).days != 1:
            if start is not None:
                spans.append([start, prev])
            start = x
        prev = x
    if start is not None:
        spans.append([start, prev])
    out["days_since_usdata"] = {"days": len(days), "with_runs": len(days) - len(miss), "without_runs": len(miss),
                                "spans_without_runs": spans}
    out["built_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def coverage(runs: pd.DataFrame, targets: pd.DataFrame, date_col: str = "meeting_date",
             name_col: str = "horse_norm", after: str = "") -> dict:
    """Of the target runners on days after ``after``, the share with a run held strictly before their day."""
    t = pd.DataFrame({"day": targets[date_col].astype(str).str[:10], "horse_norm": targets[name_col].astype(str)})
    t = t[t["day"] > after].drop_duplicates()
    first = runs.groupby("horse_norm")["date"].min().rename("first")
    t = t.join(first, on="horse_norm")
    t["held"] = t["first"].notna() & (t["first"] < t["day"])
    per = t.groupby("day")["held"].agg(["size", "sum"])
    return {"runners": len(t), "with_an_earlier_run": int(t["held"].sum()),
            "share": round(float(t["held"].mean()), 4) if len(t) else None,
            "by_day": {d: {"runners": int(r["size"]), "with_an_earlier_run": int(r["sum"])} for d, r in per.iterrows()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drf-db", default="none", help="usracingresultsdb data/drf_results.sqlite, or 'none'")
    ap.add_argument("--equibase-db", default="none", help="usracingresultsdb data/equibase_results.sqlite, or 'none'")
    ap.add_argument("--hrn-db", default="none", help="'s3', a local HRN sqlite, or 'none'")
    ap.add_argument("--usdata", default="none", help="'s3' or a local clean.parquet: its last day is the cut")
    ap.add_argument("--targets", default="none", help="'s3' (the BSP targets) or a parquet of runners (meeting_date, horse or "
                                                      "horse_norm): "
                                                      "the share with an earlier run held goes in the census")
    ap.add_argument("--out", default="", help="a local folder for runs.parquet and census.json")
    ap.add_argument("--store", action="store_true", help=f"write sources/{RUNS_KEY} and sources/{CENSUS_KEY}")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.out and not a.store:
        raise SystemExit("say where: --out <folder> and/or --store")
    last = USDATA_LAST
    if a.usdata != "none":
        from us.starters import _parquet
        from us.us_data import CLEAN_KEY
        last = str(_parquet(a.usdata, CLEAN_KEY)["date"].max())
    read, parts = {}, {}
    if a.hrn_db == "s3":
        import tempfile

        from us import hrn_join
        a.hrn_db = tempfile.mkstemp(suffix=".sqlite")[1]
        if not hrn_join.fetch_db(a.hrn_db):
            raise SystemExit("no data found: the HRN database is not in the store")
    for name, path, fn in (("drf", a.drf_db, lambda p: read_drf(p, last)), ("equibase", a.equibase_db, read_equibase),
                           ("hrn", a.hrn_db, read_hrn)):
        if path == "none":
            read[name] = "no data found: not given"
            parts[name] = None
            continue
        parts[name], read[name] = fn(path)
    runs, c = build(parts["drf"], parts["equibase"], parts["hrn"])
    cen = census(runs, c, last, read)
    if a.targets != "none":
        from us import config
        from us.starters import _parquet
        t = _parquet(a.targets, config.TARGETS_KEY)
        if "horse_norm" not in t:
            t = t.assign(horse_norm=_norms(t["horse"]))
        cen["targets"] = coverage(runs, t, after=last)
    text = json.dumps(cen, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        runs.to_parquet(Path(a.out) / "runs.parquet", index=False)
        (Path(a.out) / "census.json").write_text(text)
    if a.store:
        from sources.common import Store
        s = Store()
        s.put_parquet(RUNS_KEY, runs)
        s.put(CENSUS_KEY, text.encode())
        cen["written"] = [s.where(RUNS_KEY), s.where(CENSUS_KEY)]
        text = json.dumps(cen, indent=1, default=str)
    print(text)
    return 0 if cen["rows_check"] and cen.get("duplicate_day_horse", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

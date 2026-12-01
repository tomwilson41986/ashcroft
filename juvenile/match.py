"""Sale lots to runners: the lots that were this horse, and only those public before its race.

A lot is this runner when the dam, the foaling year and, where both name one, the sire agree (the key
Abiqb93/HorseRacesBackend sales/runners.mjs `runnerSales` uses: a horse usually sells before it has a name,
and a race result and a catalogue both give its dam, sire and age). The foaling year is the race's year less
the horse's age (exact for a Northern-hemisphere two-year-old, foaled in the January-to-July before).

Ambiguity is dropped, never guessed: when the lots of one dam and foaling year name more than one sire (two
mares of one name, or a store's mistake) and the runner's sire does not pick one out, the runner gets no lots
and is counted as ambiguous in the coverage report.

Leak rule: a lot enters a race only when it was public before the race day (juvenile.calendar.availability:
the first day of the month after the sale's latest month, or 1 January after the sale year if the sale is
not in the calendar).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.calendar import availability
from juvenile.sources.sale_lots import dam_key

STAGE = {"foal": 0, "yearling": 1, "2yo": 2, "hit": 3}


def runner_keys(runners: pd.DataFrame) -> pd.DataFrame:
    """dam_key, sire_key and foaled for each runner row (index kept)."""
    year = pd.to_datetime(runners["race_date"], errors="coerce").dt.year
    age = pd.to_numeric(runners["horse_age"], errors="coerce")
    return pd.DataFrame({"dam_key": runners["dam"].map(dam_key),
                         "sire_key": runners["stallion"].map(dam_key),
                         "foaled": (year - age).astype("float"),
                         "race_date": pd.to_datetime(runners["race_date"], errors="coerce")}, index=runners.index)


def prepare_lots(lots: pd.DataFrame) -> pd.DataFrame:
    """The lots that say something about a horse before it races, with their calendar dates."""
    keep = lots[lots["status"].isin(["sold", "rna", "unsold", "sold_private"]) & lots["type"].isin(list(STAGE))].copy()
    keep["sire_key"] = keep["sire"].map(dam_key)
    keep = keep.join(availability(keep))
    return keep


def match(runners: pd.DataFrame, lots: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Long table: one row per (runner row, lot) public before the race, with `row` the runner's index.
    Returns it with the match counts."""
    rk = runner_keys(runners)
    lp = prepare_lots(lots)
    lp = lp.dropna(subset=["foaled"])
    lp["foaled"] = lp["foaled"].astype(float)

    # Sires per (dam, foaled): more than one named sire is a clash.
    named = lp[lp["sire_key"] != ""]
    n_sires = named.groupby(["dam_key", "foaled"])["sire_key"].nunique().rename("n_sires")
    lp = lp.join(n_sires, on=["dam_key", "foaled"])
    lp["n_sires"] = lp["n_sires"].fillna(0)

    q = rk.rename_axis("row").reset_index()
    m = q.merge(lp, on=["dam_key", "foaled"], how="inner", suffixes=("_r", ""))
    sire_ok = (m["sire_key"] == "") | (m["sire_key_r"] == "") | (m["sire_key"] == m["sire_key_r"])
    # A clash is resolved only by the runner's own sire matching the lot's.
    clash = m["n_sires"] > 1
    ok = np.where(clash, (m["sire_key_r"] != "") & (m["sire_key"] == m["sire_key_r"]), sire_ok)
    # Ambiguous: a clash the runner cannot settle because the card names no sire. A runner whose sire is
    # neither of the clashing ones is simply another foal, unmatched rather than ambiguous.
    ambiguous_rows = set(m.loc[clash & (m["sire_key_r"] == ""), "row"])
    m = m[ok.astype(bool)]
    before = m["available_from"] <= m["race_date"]
    out = m[before].drop(columns=["sire_key_r", "n_sires"]).reset_index(drop=True)

    with_dam = rk["dam_key"] != ""
    counts = {"runner_rows": int(len(rk)), "rows_with_dam": int(with_dam.sum()),
              "rows_with_any_lot": int(m["row"].nunique()),
              "rows_with_lot_before_race": int(out["row"].nunique()),
              "rows_ambiguous_dropped": int(len(ambiguous_rows)),
              "lots_in": int(len(lots)), "lots_usable": int(len(lp)),
              "lot_rows_hidden_until_public": int((~before).sum())}
    return out, counts


def coverage(runners: pd.DataFrame, matched: pd.DataFrame, counts: dict) -> dict:
    """Match rate by season and by sale stage: rows in, rows matched, nulls in key fields."""
    yr = pd.to_datetime(runners["race_date"], errors="coerce").dt.year
    hit = pd.Series(runners.index.isin(matched["row"].unique()), index=runners.index)
    by_year = {int(y): {"rows": int((yr == y).sum()), "matched": int(hit[yr == y].sum())}
               for y in sorted(yr.dropna().unique())}
    stage = matched.groupby("type")["row"].nunique().to_dict() if len(matched) else {}
    return {**counts,
            "null_dam": int((runners["dam"].fillna("").astype(str).str.strip() == "").sum()),
            "null_sire": int((runners["stallion"].fillna("").astype(str).str.strip() == "").sum()),
            "date_min": None if runners.empty else str(pd.to_datetime(runners["race_date"]).min().date()),
            "date_max": None if runners.empty else str(pd.to_datetime(runners["race_date"]).max().date()),
            "by_year": by_year, "rows_by_stage": {str(k): int(v) for k, v in stage.items()}}


def two_year_old_runners(db_path: str, from_date: str = "2015-01-01") -> pd.DataFrame:
    import sqlite3
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(
            "SELECT race_date, race_time, track, horse_name, horse_age, dam, stallion, trainer FROM race_results "
            "WHERE CAST(horse_age AS INTEGER) = 2 AND race_date >= ?", con, params=(from_date,))
    finally:
        con.close()


def main(argv=None) -> int:
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser(description="Match sale lots to UK/IE two-year-old runners; write coverage.")
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--lots", default="data/juvenile/sale_lots.parquet")
    ap.add_argument("--from-date", default="2015-01-01")
    ap.add_argument("--out", default="data/juvenile/runner_lots.parquet")
    ap.add_argument("--report", default="reports/juvenile/sales_coverage.json")
    a = ap.parse_args(argv)
    runners = two_year_old_runners(a.db, a.from_date)
    matched, counts = match(runners, pd.read_parquet(a.lots))
    key = runners[["race_date", "race_time", "track", "horse_name"]]
    # `matched` already carries race_date (runner_keys); join only what it lacks
    matched = matched.join(key[["race_time", "track", "horse_name"]], on="row")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    matched.to_parquet(a.out, index=False)
    rep = {"db": a.db, "lots": a.lots, "duplicate_runner_rows": int(key.duplicated().sum()),
           **coverage(runners, matched, counts)}
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    with open(a.report, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

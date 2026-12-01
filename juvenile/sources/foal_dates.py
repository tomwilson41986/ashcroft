"""Every horse's foaling date, from the Timeform results feed in the historic database (blandford_results.foaling_date,
2021 on), keyed by normalised name and foaling year (2yo model: the age in days at the race).

A foaling date is a fixed fact of the horse (its passport), printed on the card, so reading it from any row of the
feed, a later one included, carries no news about a race. Results fields of the feed are never read here. A name and
foaling year that the feed gives two different dates is ambiguous: dropped and counted, never guessed.

The table is Timeform's data and this repository is public: it goes to S3 (s3://$S3_BUCKET/juvenile/foal_dates.parquet),
never to a commit or an artifact. The summary carries counts only.

    python -m juvenile.sources.foal_dates --db horse_racing.db --out data/juvenile/foal_dates.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3

import pandas as pd

from betfair_prices import normalise_horse


def read_feed(db: str) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        have = {r[1] for r in con.execute("PRAGMA table_info(blandford_results)")}
        if "foaling_date" not in have:
            raise SystemExit("blandford_results has no foaling_date column: no data found")
        return pd.read_sql_query("SELECT horse_name, foaling_date FROM blandford_results", con)


def build(feed: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep = {"rows_in": int(len(feed))}
    f = feed.copy()
    # the feed writes "2021-03-01T00:00:00Z" (tests/test_blandford.py); the day is the first ten characters
    f["foaling_date"] = pd.to_datetime(f["foaling_date"].astype("string").str[:10], format="%Y-%m-%d", errors="coerce")
    f["horse_norm"] = f["horse_name"].map(normalise_horse)
    rep["null_date"] = int(f["foaling_date"].isna().sum())
    rep["null_name"] = int((f["horse_norm"] == "").sum())
    f = f[f["foaling_date"].notna() & (f["horse_norm"] != "")]
    f["foal_year"] = f["foaling_date"].dt.year.astype(int)
    u = f.drop_duplicates(["horse_norm", "foal_year", "foaling_date"])
    n = u.groupby(["horse_norm", "foal_year"])["foaling_date"].transform("size")
    rep["ambiguous_dropped"] = int(u.loc[n > 1, ["horse_norm", "foal_year"]].drop_duplicates().shape[0])
    out = u[n == 1][["horse_norm", "foal_year", "foaling_date"]].sort_values(["horse_norm", "foal_year"])
    out = out.reset_index(drop=True)
    rep.update({"horses": int(len(out)), "duplicates": int(out.duplicated(["horse_norm", "foal_year"]).sum()),
                "foal_years": [int(out["foal_year"].min()), int(out["foal_year"].max())] if len(out) else None,
                "by_foal_year": {str(k): int(v) for k, v in out["foal_year"].value_counts().sort_index().items()},
                "foal_month_share": {str(k): round(float(v), 4) for k, v in
                                     out["foaling_date"].dt.month.value_counts(normalize=True).sort_index().items()}})
    return out, rep


def coverage(db: str, table: pd.DataFrame, from_date: str = "2015-01-01") -> dict:
    """2yo runner rows of race_results with a foaling date, by season."""
    with sqlite3.connect(db) as con:
        r = pd.read_sql_query("SELECT race_date, horse_name, horse_age FROM race_results WHERE CAST(horse_age AS INTEGER) = 2 "
                              "AND race_date >= ?", con, params=(from_date,))
    r["horse_norm"] = r["horse_name"].map(normalise_horse)
    r["foal_year"] = pd.to_datetime(r["race_date"], errors="coerce").dt.year - 2
    m = r.merge(table[["horse_norm", "foal_year"]].assign(hit=1), on=["horse_norm", "foal_year"], how="left")
    by = m.groupby(m["foal_year"] + 2)["hit"].agg(lambda s: s.notna().mean())
    return {"runner_rows": int(len(m)), "with_date": int(m["hit"].notna().sum()),
            "share_by_season": {str(int(k)): round(float(v), 4) for k, v in by.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--out", default=os.path.join("data", "juvenile", "foal_dates.parquet"))
    ap.add_argument("--summary", default=os.path.join("reports", "juvenile", "foal_dates_summary.json"))
    a = ap.parse_args(argv)
    table, rep = build(read_feed(a.db))
    rep["coverage_2yo"] = coverage(a.db, table)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    table.to_parquet(a.out, index=False)
    os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
    with open(a.summary, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

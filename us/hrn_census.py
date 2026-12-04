"""A census of the HRN archive (s3 sources/us/hrn/morning_lines.sqlite): what is held, counted. Zero trials.

US review, 4 Dec 2026, roadmap item 6 ("first step: count S3 evening pages where scratched runners keep ml_text, by
year") and item 7's coverage table. Counts only: pages, rows, shares of rows carrying a field, dates. Nothing here
sets a feature against a price or a result (no BSP, no finishing position, no payout is read as an outcome); the one
use of the results table is to count which listed runners appear in it at all, to measure how many non-runners an
evening page leaves unmarked.

    python -m us.hrn_census --out out/hrn_census              # S3 in (read-only), CSV and JSON out
    python -m us.hrn_census --db local.sqlite --no-targets    # a local database

Tables written:
  pages_by_slug_month.csv   slug x month: morning and evening pages (HTTP 200, with entries, other status), result
                            track-days, entries and result rows, result rows with a speed figure
  entries_by_year_kind.csv  year x page kind: rows, share with a printed line (ml_text), scratch-marked rows and the
                            share of them that still carry a line, also-eligibles
  results_by_year.csv       year: result rows, rows that are placed finishers, share with a speed figure
  pages_by_status.csv       page kind x HTTP status: pages, pages with an empty body
  morning_vs_evening.csv    month: track-days holding both a morning and an evening page; runners on both, on one only;
                            the share of runners on both whose ml_text is identical
  evening_unmarked.csv      year: on evening pages, in races that have result rows: listed runners, scratch-marked,
                            and not marked yet absent from the results rows
  targets_tracks.csv        Betfair's US track names in the BSP targets with rows and first and last day, beside the
                            HRN slug us/hrn_track_map.csv gives each (blank: none; NOT IN THE MAP: unknown name)
  track_slug_overlap.csv    Betfair track x HRN slug: runner names the two share on the same day (the evidence for each
                            row of us/hrn_track_map.csv; names and days only)
  join_report.json          us/hrn_join.join's coverage report by year, track and track-day (names and dates only)
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _name(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _share(a, b):
    return round(float(a) / float(b), 4) if b else None


def pages_by_slug_month(con) -> pd.DataFrame:
    p = pd.read_sql_query(
        "select slug, substr(race_date, 1, 7) month, "
        "sum(kind = 'morning' and http_status = 200) morning_pages_200, "
        "sum(kind = 'morning' and http_status != 200) morning_pages_other, "
        "sum(kind = 'evening' and http_status = 200) evening_pages_200, "
        "sum(kind = 'evening' and http_status != 200) evening_pages_other "
        "from pages group by 1, 2", con)
    e = pd.read_sql_query(
        "select slug, substr(race_date, 1, 7) month, "
        "count(distinct case when kind = 'morning' then race_date end) morning_pages_with_entries, "
        "count(distinct case when kind = 'evening' then race_date end) evening_pages_with_entries, "
        "sum(kind = 'morning') entries_rows_morning, sum(kind = 'evening') entries_rows_evening "
        "from entries group by 1, 2", con)
    r = pd.read_sql_query(
        "select slug, substr(race_date, 1, 7) month, count(distinct race_date) results_track_days, "
        "count(*) results_rows, sum(speed != '') results_rows_with_speed from results group by 1, 2", con)
    out = p.merge(e, on=["slug", "month"], how="outer").merge(r, on=["slug", "month"], how="outer")
    return out.fillna(0).astype({c: int for c in out.columns if c not in ("slug", "month")}).sort_values(["slug", "month"])


def entries_by_year_kind(con) -> pd.DataFrame:
    d = pd.read_sql_query(
        "select substr(race_date, 1, 4) year, kind, count(*) rows, "
        "count(distinct slug || '|' || race_date) track_days, "
        "sum(trim(coalesce(ml_text, '')) != '') rows_with_ml_text, "
        "sum(scratched = 1) scratched_rows, "
        "sum(scratched = 1 and trim(coalesce(ml_text, '')) != '') scratched_rows_with_ml_text, "
        "sum(also_eligible = 1) also_eligible_rows, "
        "sum(also_eligible = 1 and trim(coalesce(ml_text, '')) != '') also_eligible_rows_with_ml_text, "
        "count(distinct case when scratched = 1 then slug || '|' || race_date end) track_days_with_a_scratch_mark "
        "from entries group by 1, 2 order by 1, 2", con)
    d["share_with_ml_text"] = [_share(a, b) for a, b in zip(d["rows_with_ml_text"], d["rows"])]
    d["share_scratched_with_ml_text"] = [_share(a, b) for a, b in zip(d["scratched_rows_with_ml_text"], d["scratched_rows"])]
    d["share_track_days_with_a_scratch_mark"] = [_share(a, b) for a, b in
                                                 zip(d["track_days_with_a_scratch_mark"], d["track_days"])]
    return d


def results_by_year(con) -> pd.DataFrame:
    d = pd.read_sql_query(
        "select substr(race_date, 1, 4) year, count(*) rows, count(distinct slug || '|' || race_date) track_days, "
        "sum(finish != 'also-ran') placed_rows, sum(speed != '') rows_with_speed, "
        "sum(finish != 'also-ran' and speed != '') placed_rows_with_speed from results group by 1 order by 1", con)
    d["share_with_speed"] = [_share(a, b) for a, b in zip(d["rows_with_speed"], d["rows"])]
    d["share_placed_with_speed"] = [_share(a, b) for a, b in zip(d["placed_rows_with_speed"], d["placed_rows"])]
    return d


def pages_by_status(con) -> pd.DataFrame:
    return pd.read_sql_query(
        "select kind, http_status, count(*) pages, sum(length(body_zlib) = 0) empty_body, min(race_date) first_day, "
        "max(race_date) last_day from pages group by 1, 2 order by 1, 2", con)


def morning_vs_evening(con) -> tuple[pd.DataFrame, dict]:
    """Track-days holding entries from both page kinds: is the printed line the same on both?"""
    both = pd.read_sql_query(
        "select slug, race_date from entries group by 1, 2 having count(distinct kind) = 2", con)
    cols = ["month", "track_days_both", "runners_on_both", "morning_only", "evening_only", "ml_text_identical",
            "both_have_a_line", "both_have_a_line_identical", "share_identical", "share_identical_where_both_have_a_line"]
    if both.empty:
        return pd.DataFrame(columns=cols), {"track_days_both": 0}
    e = pd.read_sql_query("select slug, race_date, kind, race, horse, trim(coalesce(ml_text, '')) ml_text, scratched "
                          "from entries where slug || '|' || race_date in "
                          "(select slug || '|' || race_date from entries group by 1 having count(distinct kind) = 2)", con)
    e["hn"] = e["horse"].map(_name)
    k = ["slug", "race_date", "race", "hn"]
    m = e[e["kind"] == "morning"].drop_duplicates(k)
    v = e[e["kind"] == "evening"].drop_duplicates(k)
    j = m.merge(v, on=k, how="outer", suffixes=("_m", "_e"), indicator=True)
    j["month"] = j["race_date"].str[:7]
    j["td"] = j["slug"] + "|" + j["race_date"]
    b = j["_merge"] == "both"
    j["same"] = b & (j["ml_text_m"] == j["ml_text_e"])
    j["lined"] = b & (j["ml_text_m"] != "") & (j["ml_text_e"] != "")
    j["lined_same"] = j["lined"] & j["same"]

    def row(g: pd.DataFrame) -> dict:
        nb = int((g["_merge"] == "both").sum())
        return {"track_days_both": int(g["td"].nunique()), "runners_on_both": nb,
                "morning_only": int((g["_merge"] == "left_only").sum()),
                "evening_only": int((g["_merge"] == "right_only").sum()),
                "ml_text_identical": int(g["same"].sum()), "both_have_a_line": int(g["lined"].sum()),
                "both_have_a_line_identical": int(g["lined_same"].sum()),
                "share_identical": _share(g["same"].sum(), nb),
                "share_identical_where_both_have_a_line": _share(g["lined_same"].sum(), g["lined"].sum())}

    table = pd.DataFrame([{"month": mth, **row(g)} for mth, g in j.groupby("month")])[cols]
    total = row(j)
    # where the two differ: which side is blank, and the scratch marks beside it
    d = j[b & ~j["same"]]
    total["differ"] = {"morning_blank_evening_line": int(((d["ml_text_m"] == "") & (d["ml_text_e"] != "")).sum()),
                       "morning_line_evening_blank": int(((d["ml_text_m"] != "") & (d["ml_text_e"] == "")).sum()),
                       "two_different_lines": int(((d["ml_text_m"] != "") & (d["ml_text_e"] != "")).sum()),
                       "of_them_scratch_marked_on_the_morning_page": int((d["scratched_m"] == 1).sum()),
                       "of_them_scratch_marked_on_the_evening_page": int((d["scratched_e"] == 1).sum())}
    return table, total


def evening_unmarked(con) -> pd.DataFrame:
    """Evening pages, races with result rows: listed runners, the scratch-marked, and those not marked yet absent from
    the results rows (the placed finishers and the 'also rans' line). A count of marking, not of results."""
    e = pd.read_sql_query("select slug, race_date, race, horse, scratched, also_eligible, "
                          "trim(coalesce(ml_text, '')) ml_text from entries where kind = 'evening'", con)
    r = pd.read_sql_query("select distinct slug, race_date, race, horse from results", con)
    cols = ["year", "races_with_results", "listed", "scratch_marked", "not_marked_not_in_results",
            "not_marked_not_in_results_with_ml_text", "share_listed_not_marked_not_in_results"]
    if e.empty or r.empty:
        return pd.DataFrame(columns=cols)
    e["hn"], r["hn"] = e["horse"].map(_name), r["horse"].map(_name)
    k = ["slug", "race_date", "race"]
    e = e.merge(r[k].drop_duplicates().assign(has_results=1), on=k, how="inner")
    e = e.merge(r[k + ["hn"]].drop_duplicates().assign(ran=1), on=k + ["hn"], how="left")
    e["year"] = e["race_date"].str[:4]
    e["gone"] = (e["scratched"].fillna(0) == 0) & e["ran"].isna()
    rows = []
    for y, g in e.groupby("year"):
        rows.append({"year": y, "races_with_results": int(g.drop_duplicates(k).shape[0]), "listed": int(len(g)),
                     "scratch_marked": int((g["scratched"] == 1).sum()),
                     "not_marked_not_in_results": int(g["gone"].sum()),
                     "not_marked_not_in_results_with_ml_text": int((g["gone"] & (g["ml_text"] != "")).sum()),
                     "share_listed_not_marked_not_in_results": _share(g["gone"].sum(), len(g))})
    return pd.DataFrame(rows)[cols]


def date_ranges(con) -> dict:
    out = {}
    for kind, a, b, n in con.execute("select kind, min(race_date), max(race_date), count(distinct race_date) "
                                     "from entries group by 1"):
        out[f"entries_{kind}"] = {"first": a, "last": b, "days": n}
    a, b, n = con.execute("select min(race_date), max(race_date), count(distinct race_date) from results").fetchone()
    out["results"] = {"first": a, "last": b, "days": n}
    for kind, a, b, n in con.execute("select kind, min(race_date), max(race_date), count(*) from pages group by 1"):
        out[f"pages_{kind}"] = {"first": a, "last": b, "pages": n}
    return out


def census(db_path: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {"pages_by_slug_month": pages_by_slug_month(con), "entries_by_year_kind": entries_by_year_kind(con),
                  "results_by_year": results_by_year(con), "pages_by_status": pages_by_status(con),
                  "evening_unmarked": evening_unmarked(con)}
        tables["morning_vs_evening"], mve = morning_vs_evening(con)
        rows = {t: int(con.execute(f"select count(*) from {t}").fetchone()[0])
                for t in ("pages", "entries", "results", "exotics")}
        rep = {"database_bytes": Path(db_path).stat().st_size, "table_rows": rows, "date_ranges": date_ranges(con),
               "slugs_held": int(con.execute("select count(distinct slug) from pages").fetchone()[0]),
               "morning_vs_evening_all": mve}
    finally:
        con.close()
    return rep, tables


def targets_tracks(t: pd.DataFrame, track_map: dict[str, str]) -> pd.DataFrame:
    """Betfair's track names in the targets (names, row counts and days only)."""
    g = t.groupby("track")
    out = pd.DataFrame({"rows": g.size(), "rows_with_bsp": g["bsp"].apply(lambda s: int((s > 1).sum())),
                        "markets": g["market_id"].nunique(), "days": g["meeting_date"].nunique(),
                        "first_day": g["meeting_date"].min(), "last_day": g["meeting_date"].max()}).reset_index()
    out["hrn_slug"] = out["track"].map(lambda x: track_map.get(str(x).strip().lower(), "NOT IN THE MAP"))
    return out.sort_values("rows", ascending=False)


def track_slug_overlap(t: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """Every (Betfair track, HRN slug) pair sharing a runner name on the same day, with how many and on how many days,
    beside each side's own rows on the days HRN holds. ``e`` is us.hrn_join.load_entries' declared card."""
    a = t[["track", "meeting_date", "horse_norm"]].drop_duplicates()
    a = a[a["meeting_date"].isin(set(e["race_date"]))]
    b = e[["slug", "race_date", "horse_norm"]].drop_duplicates().rename(columns={"race_date": "meeting_date"})
    j = a.merge(b, on=["meeting_date", "horse_norm"], how="inner")
    cols = ["track", "slug", "shared_names", "shared_days", "betfair_names_on_those_days", "share_of_betfair_names"]
    if j.empty:
        return pd.DataFrame(columns=cols)
    g = j.groupby(["track", "slug"])
    out = pd.DataFrame({"shared_names": g.size(), "shared_days": g["meeting_date"].nunique()}).reset_index()
    days = j[["track", "slug", "meeting_date"]].drop_duplicates().merge(
        a.groupby(["track", "meeting_date"]).size().rename("n").reset_index(), on=["track", "meeting_date"])
    out = out.merge(days.groupby(["track", "slug"])["n"].sum().rename("betfair_names_on_those_days").reset_index(),
                    on=["track", "slug"])
    out["share_of_betfair_names"] = (out["shared_names"] / out["betfair_names_on_those_days"]).round(4)
    return out.sort_values(["track", "shared_names"], ascending=[True, False])[cols]


def fetch(path: str) -> int | None:
    """The feed database from S3 to ``path`` (streamed to disk, read-only on S3); its size in bytes, None if absent."""
    from sources.common import PREFIX, Store
    from us.hrn_feed import S3_KEY
    st = Store()
    key = f"{PREFIX}/{S3_KEY}"
    try:
        size = int(st.s3.head_object(Bucket=st.bucket, Key=key)["ContentLength"])
    except Exception as exc:
        if "404" in str(exc) or "NoSuchKey" in str(exc) or "Not Found" in str(exc):
            return None
        raise
    st.s3.download_file(st.bucket, key, path)
    return size


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", help="a local feed database in place of the S3 copy")
    ap.add_argument("--out", default="out/hrn_census")
    ap.add_argument("--no-targets", action="store_true", help="skip the BSP targets (track names, the join report)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "trials": 0}
    db = args.db
    if not db:
        db = tempfile.mkstemp(suffix=".sqlite")[1]
        size = fetch(db)
        if size is None:
            rep["hrn"] = "no data found in S3"
            print(json.dumps(rep, indent=1))
            return 1
        rep["s3_object_bytes"] = size
    got, tables = census(db)
    rep.update(got)
    if not args.no_targets:
        from sources.common import Store
        from us import config
        from us.hrn_join import join, load_entries, load_track_map
        t = Store().get_parquet(config.TARGETS_KEY)
        tmap = load_track_map()
        tables["targets_tracks"] = targets_tracks(t, tmap)
        rep["targets"] = {"rows": int(len(t)), "tracks": int(t["track"].nunique()),
                          "first_day": str(t["meeting_date"].min()), "last_day": str(t["meeting_date"].max())}
        e = load_entries(db)
        tables["track_slug_overlap"] = track_slug_overlap(t[t["bsp"] > 1], e)
        _, jr = join(t.loc[t["bsp"] > 1, ["market_id", "selection_id", "track", "meeting_date", "race_no", "horse_norm"]],
                     e, tmap)
        (out / "join_report.json").write_text(json.dumps(jr, indent=1, default=str))
        rep["join"] = {k: v for k, v in jr.items() if k not in ("by_track", "by_year")}
        rep["join_by_year"] = jr["by_year"]
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    rep["tables"] = {name: int(len(df)) for name, df in tables.items()}
    (out / "census.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

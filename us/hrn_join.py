"""HRN cards joined to the US BSP targets: each Betfair runner's morning line (us/hrn_feed.py's database in S3).

A runner joins on the race day, the track (us/hrn_track_map.csv: Betfair's track name, exactly, -> HRN slug), the race
number and the horse's name (normalised as betfair_prices.normalise_horse).

The features are for a MORNING forecast, so they read only what the card printed when the entries were drawn (US
review, 4 Dec 2026, items 13, 14, 16):

  - the printed morning line (``ml_text``), never the page's scratch marks. A runner's line is taken from whichever
    page of the day prints it (the morning page first, else the evening page): a page that marks a runner scratched
    blanks its line, so the union of the day's pages is the fullest list of what was printed;
  - its chance normalised over EVERY runner the card lists with a line: later scratches and also-eligibles included;
  - its rank and centre in that declared field, and the declared field's size;
  - only in a race where EVERY listed runner has a printed line on some page of the day. A page that marks a runner
    scratched blanks its line, and a blank cannot be told from a line never printed, so in a race with a blank the
    book would depend on who was scratched after the morning: there every morning-line feature is left empty (NaN)
    and the race is counted in the join report. ``ml_line_share`` and ``ml_missing`` are kept as report columns and
    are no longer features (with those races out they are constants);
  - also-eligibles are kept: one that drew in has a BSP and joins like any other runner.

``race_scratched`` (the count of the page's scratch marks, known only after the morning) is no longer a feature.
The M0 part of M2 is unchanged and still counts the final field (au/features.py 'field' and the within-race ranks):
item 19 of the review is not done here.

    python -m us.hrn_join          # the join's report: rows matched by year, track and track-day (S3 in, nothing written)
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: Betfair's track name (sources/us/bsp_targets.parquet 'track', lower-cased) -> HRN slug: an explicit table, frozen
#: before the registered M2 read (ledger us-bsp-m2-hrn-1202). A blank slug is a Betfair track the HRN feed does not
#: fetch; a track not in the file at all is new and is listed in the join report.
TRACK_MAP = Path(__file__).resolve().parent / "hrn_track_map.csv"
HRN_FEATURES = ["ml_lp", "ml_rank", "ml_c_lp", "ml_book", "ml_listed", "ml_vs_hist"]
#: the line features emptied in a race where a listed runner has no printed line on any page
LINE_COLUMNS = ("ml_book", "ml_p", "ml_lp", "ml_rank", "ml_c_lp")
#: the page's own after-the-morning marks: never features (the check is in ml_features)
HRN_FORBIDDEN = {"scratched", "race_scratched", "status_note", "last_speed"}
KEY = ["slug", "race_date", "race"]


def norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


def line_decimal(txt) -> float:
    """The printed morning line as decimal odds: '5/2' 3.5, '8-5' 2.6, 'Even' 2.0; anything else (blank, 'SCR') NaN."""
    s = str(txt or "").strip().lower()
    if s in ("even", "evens", "evs", "ev"):
        return 2.0
    m = re.match(r"^(\d+)\s*[/-]\s*(\d+)$", s)
    if not m or int(m.group(2)) == 0:
        return np.nan
    return round(int(m.group(1)) / int(m.group(2)) + 1, 4)


def load_track_map(path=TRACK_MAP) -> dict[str, str]:
    """{Betfair track name, lower-cased: HRN slug or ''}. A name written twice is an error, never a silent choice."""
    out: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(ln for ln in f if not ln.startswith("#")):
            name = (row.get("betfair_track") or "").strip().lower()
            if not name:
                continue
            if name in out:
                raise ValueError(f"{path}: Betfair track {name!r} is written twice")
            out[name] = (row.get("hrn_slug") or "").strip()
    return out


def read_entries(db_path: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query("select slug, race_date, kind, race, program, horse, ml_text, scratched, "
                                 "also_eligible from entries", con)
    finally:
        con.close()


def declared(raw: pd.DataFrame) -> pd.DataFrame:
    """The entries table (one row a runner a page kind) -> one row a runner a race: the declared card.

    Every runner either page of the day lists is kept, scratch marks and also-eligibles included. The line is the
    morning page's where it prints one, else the evening page's; ``ml_pages_disagree`` marks a runner whose two pages
    print different lines (counted in the join report: the line is then not a fixed, printed-once figure)."""
    e = raw.copy()
    e["ml_text"] = e["ml_text"].fillna("").astype(str).str.strip()
    e["horse_norm"] = e["horse"].map(norm)
    e = e[e["horse_norm"] != ""]
    k = KEY + ["horse_norm"]
    e["has"] = pd.to_numeric(e["ml_text"].map(line_decimal), errors="coerce").notna().astype(int)
    e["morning"] = (e["kind"] == "morning").astype(int)
    lines = e[e["has"] == 1].groupby(k)["ml_text"].nunique()
    e = e.sort_values(k + ["has", "morning"], ascending=[True] * len(k) + [False, False], kind="mergesort")
    g = e.groupby(k, sort=False)
    out = g.agg(horse=("horse", "first"), program=("program", "first"), ml_text=("ml_text", "first"),
                ml_from=("kind", "first"), also_eligible=("also_eligible", "max"),
                pages=("kind", "nunique")).reset_index()
    out["also_eligible"] = out["also_eligible"].fillna(0).astype(int)
    out["ml_pages_disagree"] = (out.set_index(k).index.map(lines).to_numpy() > 1) if len(out) else False
    return out


def load_entries(db_path: str) -> pd.DataFrame:
    """One row a runner a race: the declared card (see ``declared``)."""
    return declared(read_entries(db_path))


def ml_features(e: pd.DataFrame, complete_only: bool = True) -> pd.DataFrame:
    """The morning line as the model reads it, within each race of the HRN card: every listed runner in the book.

    ``ml_complete`` says every listed runner of the race has a printed line. With ``complete_only`` (the model's
    reading) the line features of the other races are NaN: a blank there may be a line the page took away with a
    scratch mark, so the book over the lines left is not a morning figure."""
    e = e.copy()
    if "ml_text" not in e and "ml_decimal" in e:               # a table built without the printed text
        dec = pd.to_numeric(e["ml_decimal"], errors="coerce")
    else:
        dec = pd.to_numeric(e["ml_text"].map(line_decimal), errors="coerce").astype(float)   # float on an empty table too
    e["ml_inv"] = np.where(dec > 1, 1.0 / dec.where(dec > 1), np.nan)
    g = e.groupby(KEY)
    e["ml_listed"] = g["ml_inv"].transform("size").astype(float)
    e["ml_line_share"] = g["ml_inv"].transform("count") / e["ml_listed"]
    e["ml_book"] = g["ml_inv"].transform("sum")
    e["ml_p"] = e["ml_inv"] / e["ml_book"].replace(0, np.nan)
    e["ml_lp"] = np.log(e["ml_p"])
    e["ml_rank"] = e.groupby(KEY)["ml_lp"].rank(ascending=False, pct=True)
    e["ml_c_lp"] = e["ml_lp"] - e.groupby(KEY)["ml_lp"].transform("mean")
    e["ml_missing"] = e["ml_p"].isna().astype(float)
    e["ml_complete"] = e["ml_line_share"] == 1.0
    if complete_only:
        e.loc[~e["ml_complete"], list(LINE_COLUMNS)] = np.nan
    bad = HRN_FORBIDDEN & set(HRN_FEATURES)
    if bad:
        raise AssertionError(f"an after-the-morning mark in the HRN features: {bad}")
    return e


def incomplete_races(run: pd.DataFrame) -> dict:
    """Counts of the card's races holding a listed runner with no printed line (``run`` from ml_features): the races
    whose line features are left empty. HRN's side only: no price or result is read."""
    if "ml_complete" not in run or not len(run):
        return {"hrn_races": 0, "hrn_races_with_a_missing_line": 0, "hrn_runners_in_those_races": 0}
    g = run.groupby(KEY)["ml_complete"].first()
    year = g.index.get_level_values("race_date").astype(str).str[:4]
    return {"hrn_races": int(len(g)), "hrn_races_with_a_missing_line": int((~g).sum()),
            "hrn_runners_in_those_races": int((~run["ml_complete"]).sum()),
            "hrn_races_by_year": {str(k): {"races": int(len(v)), "with_a_missing_line": int((~v).sum())}
                                  for k, v in g.groupby(year)}}


def join(t: pd.DataFrame, e: pd.DataFrame, track_map: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Add the HRN features to the targets (or features) table ``t``; rows HRN did not cover keep NaN.

    The row order and count of ``t`` are kept. The report counts coverage by TRACK-DAY (a Betfair track on a day HRN
    holds a card for that track), and names every Betfair track the map does not know."""
    tmap = load_track_map() if track_map is None else {str(k).strip().lower(): v for k, v in track_map.items()}
    run = ml_features(e)
    t = t.reset_index(drop=True)
    tl = t["track"].astype(str).str.strip().str.lower()
    t["hrn_slug"] = tl.map(lambda x: tmap.get(x) or None)
    r = run.rename(columns={"slug": "hrn_slug", "race_date": "meeting_date", "race": "race_no"})
    r = r.drop_duplicates(["hrn_slug", "meeting_date", "race_no", "horse_norm"])
    t["race_no"] = pd.to_numeric(t["race_no"], errors="coerce")
    r["race_no"] = pd.to_numeric(r["race_no"], errors="coerce")
    extra = [c for c in ("also_eligible", "ml_from", "ml_pages_disagree", "ml_complete", "ml_line_share", "ml_missing")
             if c in r and c not in HRN_FEATURES]
    feats = [c for c in HRN_FEATURES if c in r]
    cols = ["hrn_slug", "meeting_date", "race_no", "horse_norm"] + feats
    hrn = r[cols + extra].rename(columns={c: f"hrn_{c}" for c in extra}).assign(hrn_row=1.0)
    out = t.merge(hrn, on=["hrn_slug", "meeting_date", "race_no", "horse_norm"], how="left")
    if len(out) != len(t):
        raise AssertionError(f"the join changed the row count: {len(t)} -> {len(out)}")
    if "h_mean3_lp" in out:
        out["ml_vs_hist"] = out["ml_lp"] - out["h_mean3_lp"]

    days = set(r["hrn_slug"].astype(str) + "|" + r["meeting_date"].astype(str))
    covered = (out["hrn_slug"].fillna("?").astype(str) + "|" + out["meeting_date"].astype(str)).isin(days)
    found = out["hrn_row"].notna()                               # the runner is on the HRN card
    m = out["ml_lp"].notna()                                     # ... and has a line, in a race with every line
    year = out["meeting_date"].astype(str).str[:4]
    known = out["track"].astype(str).str.strip().str.lower().isin(set(tmap))
    w = pd.DataFrame({"track": out["track"].astype(str), "year": year, "mapped": out["hrn_slug"].notna(),
                      "covered": covered, "found": found, "lined": m,
                      "td": out["track"].astype(str) + "|" + out["meeting_date"].astype(str)})

    def table(by: str) -> pd.DataFrame:
        g = w.groupby(by)
        return pd.DataFrame({"rows": g.size(), "track_days": g["td"].nunique(),
                             "mapped_track_days": w[w["mapped"]].groupby(by)["td"].nunique(),
                             "covered_track_days": w[w["covered"]].groupby(by)["td"].nunique(),
                             "mapped_rows": g["mapped"].sum(), "covered_rows": g["covered"].sum(),
                             "on_card": g["found"].sum(), "with_line": g["lined"].sum()}).fillna(0).astype(int)

    by_track, by_year = table("track"), table("year")
    by_track["hrn_slug"] = by_track.index.map(lambda x: tmap.get(str(x).strip().lower(), "NOT IN THE MAP"))
    ae = out.get("hrn_also_eligible")
    rep = {"hrn_runners": int(len(run)), "hrn_track_days": int(len(days)),
           "hrn_days": int(run["race_date"].nunique()) if len(run) else 0,
           "hrn_runners_no_line": int(run["ml_missing"].sum()),
           **incomplete_races(run),
           "on_card_in_a_race_with_a_missing_line": (int((out["hrn_ml_complete"] == False).sum())  # noqa: E712
                                                     if "hrn_ml_complete" in out else None),
           "hrn_runners_pages_disagree": int(run["ml_pages_disagree"].sum()) if "ml_pages_disagree" in run else None,
           "hrn_line_from": run["ml_from"].value_counts().to_dict() if "ml_from" in run else None,
           "targets_rows": int(len(t)), "matched": int(m.sum()), "on_card": int(found.sum()),
           "on_card_also_eligible": int((ae == 1).sum()) if ae is not None else None,
           "covered_track_days": int(w.loc[covered, "td"].nunique()), "covered_track_days_rows": int(covered.sum()),
           "match_rate_on_covered": round(float(m[covered].mean()), 4) if covered.any() else None,
           "on_card_rate_on_covered": round(float(found[covered].mean()), 4) if covered.any() else None,
           "tracks_not_in_the_map": {str(k): int(v) for k, v in
                                     out.loc[~known, "track"].value_counts().items()},
           "tracks_in_the_map_without_a_slug": {str(k): int(v) for k, v in
                                                out.loc[known & out["hrn_slug"].isna(), "track"].value_counts().items()},
           "slugs_in_the_map_never_held": sorted({v for v in tmap.values() if v} - set(r["hrn_slug"])),
           "matched_by_year": {str(k): int(v) for k, v in out[m].groupby(year[m]).size().items()},
           "by_year": {str(k): {c: int(v) for c, v in row.items()} for k, row in by_year.iterrows()},
           "by_track": {str(k): {c: (v if c == "hrn_slug" else int(v)) for c, v in row.items()}
                        for k, row in by_track.sort_values("rows", ascending=False).iterrows()}}
    return out, rep


def fetch_db(path: str) -> bool:
    from sources.common import Store
    from us.hrn_feed import S3_KEY
    raw = Store().get(S3_KEY)
    if not raw:
        return False
    Path(path).write_bytes(raw)
    return True


def main() -> int:
    import tempfile

    from sources.common import Store
    from us import config
    path = tempfile.mkstemp(suffix=".sqlite")[1]
    if not fetch_db(path):
        print(json.dumps({"hrn": "no data found in S3 yet"}))
        return 1
    t = Store().get_parquet(config.TARGETS_KEY)
    _, rep = join(t[t["bsp"] > 1], load_entries(path))
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""HRN cards joined to the US BSP targets: each Betfair runner's morning line (us/hrn_feed.py's database in S3).

A runner joins on the race day, the track (HRN slug -> a word of Betfair's meeting name), the race number and the
horse's name (normalised as betfair_prices.normalise_horse). The morning line becomes the features the US BSP model's
M2 reads: its chance normalised over the race's non-scratched runners, its rank and centre in the race, how many
were scratched, and whether the horse had a morning line at all. The morning line is set before the day's betting
opens, so none of it reads the race.

    python -m us.hrn_join          # the join's report: rows matched by year and track (S3 in, nothing written)
"""

from __future__ import annotations

import json
import sqlite3
import sys

import numpy as np
import pandas as pd

#: HRN slug -> a word that names the track in Betfair's US meeting names (Parx is 'Philadelphia' there)
TRACK_WORD = {"parx-racing": "philadelphia", "mountaineer": "mountaineer", "charles-town": "charles town",
              "gulfstream-park": "gulfstream", "santa-anita": "santa anita", "tampa-bay-downs": "tampa",
              "turf-paradise": "turf paradise", "turfway-park": "turfway", "delta-downs": "delta downs",
              "evangeline-downs": "evangeline", "remington-park": "remington", "penn-national": "penn national",
              "finger-lakes": "finger lakes", "woodbine": "woodbine", "laurel-park": "laurel",
              "horseshoe-indianapolis": "indianapolis", "churchill-downs": "churchill", "oaklawn-park": "oaklawn",
              "delaware-park": "delaware", "aqueduct": "aqueduct", "fair-grounds": "fair grounds",
              "presque-isle-downs": "presque isle", "saratoga": "saratoga", "del-mar": "del mar",
              "belmont-park": "belmont", "zia-park": "zia", "keeneland": "keeneland", "monmouth-park": "monmouth",
              "ellis-park": "ellis", "kentucky-downs": "kentucky downs", "colonial-downs": "colonial",
              "mahoning-valley": "mahoning"}
HRN_FEATURES = ["ml_lp", "ml_rank", "ml_c_lp", "ml_book", "ml_missing", "race_scratched", "ml_vs_hist"]


def norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


def load_entries(db_path: str) -> pd.DataFrame:
    """One row a runner a race: the latest page's morning line (an evening page if held, else the morning page)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    e = pd.read_sql_query("select slug, race_date, kind, race, program, horse, ml_decimal, scratched, also_eligible "
                          "from entries", con)
    e["k"] = (e["kind"] == "evening").astype(int)
    e = e.sort_values("k").drop_duplicates(["slug", "race_date", "race", "horse"], keep="last")
    e = e[e["also_eligible"].fillna(0) == 0].copy()
    e["horse_norm"] = e["horse"].map(norm)
    return e


def ml_features(e: pd.DataFrame) -> pd.DataFrame:
    """The morning line as the model reads it, within each race of the HRN card (scratched runners left out)."""
    e = e.copy()
    key = ["slug", "race_date", "race"]
    e["race_scratched"] = e.groupby(key)["scratched"].transform("sum")
    run = e[e["scratched"].fillna(0) == 0].copy()
    inv = np.where(run["ml_decimal"] > 1, 1.0 / run["ml_decimal"], np.nan)
    run["ml_inv"] = inv
    run["ml_book"] = run.groupby(key)["ml_inv"].transform("sum")
    run["ml_p"] = run["ml_inv"] / run["ml_book"]
    run["ml_lp"] = np.log(run["ml_p"])
    run["ml_rank"] = run.groupby(key)["ml_lp"].rank(ascending=False, pct=True)
    run["ml_c_lp"] = run["ml_lp"] - run.groupby(key)["ml_lp"].transform("mean")
    run["ml_missing"] = run["ml_p"].isna().astype(float)
    return run


def join(t: pd.DataFrame, e: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add the HRN features to the targets (or features) table ``t``; rows HRN did not cover keep NaN."""
    run = ml_features(e)
    run["word"] = run["slug"].map(TRACK_WORD)
    t = t.copy()
    tl = t["track"].str.lower()
    t["hrn_slug"] = None
    for slug, word in TRACK_WORD.items():
        t.loc[tl.str.contains(word, regex=False), "hrn_slug"] = slug
    r = run.rename(columns={"slug": "hrn_slug", "race_date": "meeting_date", "race": "race_no"})
    r = r.drop_duplicates(["hrn_slug", "meeting_date", "race_no", "horse_norm"])
    t["race_no"] = pd.to_numeric(t["race_no"], errors="coerce")
    r["race_no"] = pd.to_numeric(r["race_no"], errors="coerce")
    cols = ["hrn_slug", "meeting_date", "race_no", "horse_norm"] + [c for c in HRN_FEATURES if c in r]
    out = t.merge(r[cols], on=["hrn_slug", "meeting_date", "race_no", "horse_norm"], how="left")
    if "h_mean3_lp" in out:
        out["ml_vs_hist"] = out["ml_lp"] - out["h_mean3_lp"]
    covered = out["hrn_slug"].notna() & out["meeting_date"].isin(set(r["meeting_date"]))
    m = out["ml_lp"].notna()
    rep = {"hrn_runners": int(len(run)), "hrn_days": int(run["race_date"].nunique()),
           "targets_rows": int(len(t)), "matched": int(m.sum()),
           "covered_track_days_rows": int(covered.sum()),
           "match_rate_on_covered": round(float(m[covered].mean()), 4) if covered.any() else None,
           "matched_by_year": out[m].groupby(out["meeting_date"].str[:4]).size().to_dict(),
           "matched_by_track": out[m].groupby("track").size().sort_values(ascending=False).head(25).to_dict()}
    return out, rep


def fetch_db(path: str) -> bool:
    from pathlib import Path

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

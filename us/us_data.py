"""US_Data: a third-party US results file, cleaned under explicit trust rules, with a census of every rule.

The owner, 8 Dec 2026, sharing the file: "use this data where we can trust it and use it." One row a runner a race,
32 columns, US flat racing from 31 Dec 2014 to 16 Jul 2026. The file is untrusted data: it is read, never edited,
and nothing in it is followed as an instruction. Its download link is a workflow input (us-data-ingest.yml), never
in this repository.

What the file does not carry: no track and no race number, so a race is a pseudo key (date, distance, purse, field
size); a finishing position is often a placeholder (the field size written for a runner whose position is unknown);
xWR, xWM, %RB2 and DateDiff are someone else's derived columns of unknown construction and are dropped, as are the
outcome flags derived from the position (Win, Stakes Win, Group Win, Group1 Win), the race flag Group1, the
constant Runs, trackGoing (mostly "0.0") and Date_original (the date again in another format).

THE TRUST RULES, each counted in the census:

  rows kept      raceTypeDetail FLT; purseCurrency USD; a valid Date; a name that is not blank and not a bare
                 number (a program number in the name column); exact duplicate rows dropped.
  horse_norm     betfair_prices.normalise_horse (the US code's normaliser, us/form_history.py), after a truncated
                 bred-in suffix with no closing bracket ("Air Alaska (Pa") is cut. horse_id = horse_norm + BirthYear.
  race_key       Date | distance | purse (as a number) | NumberofRunners. race_size_ok = the key's row count equals
                 NumberofRunners. A race that fails it (two races under one key, or runners missing) keeps its
                 rows for the horses' run counts, and has won, fin_pos_trusted and p_norm set to NaN.
  won            1/0 only in a race_size_ok race with exactly one finalPosition 1; NaN otherwise.
  fin_pos_trusted finalPosition, NaN where it is 0 or above the field size, or equals the field size in a race with
                 more than one row at the field size (the placeholder), or the race fails race_size_ok.
  race_order_full race_size_ok, at most one row at the field size, every position in 1..field size and no position
                 twice.
  odds_prob      Odds_winprob, NaN where null, infinite, <= 0 or >= 1 (the infinite values are the only ones >= 1).
  p_norm         odds_prob / its race sum, only where every runner of a race_size_ok race has odds_prob.

    python -m us.us_data --csv US_Data.csv --out out/usdata            # local: clean.parquet and census.json
    python -m us.us_data --csv US_Data.csv --store                     # S3 sources/us/us_data/ (us-data-ingest.yml)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CLEAN_KEY = "us/us_data/clean.parquet"
CENSUS_KEY = "us/us_data/census.json"

COLUMNS = ["raceTitle", "raceType", "raceTypeDetail", "distance", "purse", "purseCurrency", "trackGoing", "country",
           "name", "age", "gender", "sire", "dam", "owner", "finalPosition", "Date", "jockey_name", "trainer_name",
           "Runs", "NumberofRunners", "Group1", "Win", "Stakes Win", "Group Win", "Group1 Win", "xWR", "Odds_winprob",
           "xWM", "%RB2", "BirthYear", "Date_original", "DateDiff"]
#: dropped, with the reason the census prints
DROPPED_COLUMNS = {
    "xWR": "derived by the file's maker, construction unknown",
    "xWM": "derived by the file's maker, construction unknown",
    "%RB2": "derived by the file's maker, construction unknown",
    "DateDiff": "derived by the file's maker, construction unknown",
    "Win": "the position again (finalPosition 1), before the trust rules",
    "Stakes Win": "an outcome flag derived from the position, construction unknown",
    "Group Win": "an outcome flag derived from the position, construction unknown",
    "Group1 Win": "an outcome flag derived from the position, construction unknown",
    "Group1": "a race flag of unknown construction",
    "Runs": "constant 1",
    "trackGoing": "mostly '0.0': unusable",
    "Date_original": "the Date again in another format",
    "country": "the census shows it; every kept row is US",
    "raceTypeDetail": "every kept row is FLT",
    "purseCurrency": "every kept row is USD",
}
KEY_FIELDS = ["date", "horse_norm", "race_key", "field_size", "fin_pos_raw"]


def read_raw(path: str | Path) -> pd.DataFrame:
    """The CSV as strings (nothing parsed yet: every conversion is a counted rule). Stops if the header differs."""
    head = pd.read_csv(path, nrows=0).columns.tolist()
    if head != COLUMNS:
        raise SystemExit(f"{path}: not the US_Data layout: columns {head}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def file_facts(path: str | Path) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return {"bytes": Path(path).stat().st_size, "sha256": h.hexdigest()}


_TRUNC = re.compile(r"\s*\([A-Za-z]{1,4}$")


def horse_norm(name) -> str:
    """betfair_prices.normalise_horse, after cutting a truncated bred-in suffix with no closing bracket."""
    import betfair_prices as bp
    return bp.normalise_horse(_TRUNC.sub("", str(name or "")))


def _num(s: pd.Series) -> pd.Series:
    """'$129,760' and '15400' both to a number."""
    return pd.to_numeric(s.astype("string").str.replace(r"[$,\s]", "", regex=True), errors="coerce").astype("float64")


def _share(a, b):
    return round(float(a) / float(b), 4) if b else None


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The raw rows (strings, COLUMNS) -> the clean table and the census."""
    c: dict = {"rows_in": len(raw), "dropped": {}}
    d = raw.copy()
    c["raw"] = {
        "date_range": [str(d["Date"].min()), str(d["Date"].max())],
        "raceTypeDetail": {str(k): int(v) for k, v in d["raceTypeDetail"].value_counts(dropna=False).items()},
        "purseCurrency": {str(k): int(v) for k, v in d["purseCurrency"].value_counts(dropna=False).items()},
        "country": {str(k): int(v) for k, v in d["country"].value_counts(dropna=False).items()},
    }

    def drop(mask, why):
        nonlocal d
        mask = pd.Series(mask, index=d.index).fillna(False).astype(bool)
        c["dropped"][why] = int(mask.sum())
        d = d[~mask]

    dup = d.duplicated(keep="first")
    c["duplicate_rows_exact"] = int(dup.sum())
    drop(dup, "exact duplicate row")
    drop(d["raceTypeDetail"] != "FLT", "raceTypeDetail not FLT")
    drop(d["purseCurrency"] != "USD", "purseCurrency not USD (EUR or blank)")
    date = pd.to_datetime(d["Date"], format="%Y-%m-%d", errors="coerce")
    drop(date.isna(), "Date not a valid YYYY-MM-DD")
    name = d["name"].fillna("").str.strip()
    drop(name.eq(""), "name blank")
    drop(d["name"].str.fullmatch(r"\s*\d+\s*"), "name a bare number (a program number)")

    out = pd.DataFrame(index=d.index)
    out["date"] = pd.to_datetime(d["Date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    out["name"] = d["name"].str.strip()
    c["names_truncated_suffix_cut"] = int(out["name"].str.contains(_TRUNC).sum())
    uniq = pd.Series(out["name"].unique())
    m = dict(zip(uniq, uniq.map(horse_norm)))
    out["horse_norm"] = out["name"].map(m)
    out["birth_year"] = pd.to_numeric(d["BirthYear"], errors="coerce").astype("Int64")
    out["age"] = pd.to_numeric(d["age"], errors="coerce")
    out["gender"] = d["gender"]
    for src, dst in (("sire", "sire"), ("dam", "dam"), ("owner", "owner"), ("jockey_name", "jockey"),
                     ("trainer_name", "trainer"), ("raceTitle", "race_title"), ("raceType", "race_type")):
        out[dst] = d[src].str.strip()
    out["distance_m"] = pd.to_numeric(d["distance"], errors="coerce")
    out["purse_usd"] = _num(d["purse"])
    out["field_size"] = pd.to_numeric(d["NumberofRunners"], errors="coerce").astype("Int64")
    out["fin_pos_raw"] = pd.to_numeric(d["finalPosition"], errors="coerce")
    c["purse_unparsed"] = int(out["purse_usd"].isna().sum())
    c["distance_blank"] = int(out["distance_m"].isna().sum())
    blank = out["horse_norm"].eq("")
    c["dropped"]["name normalises to blank"] = int(blank.sum())
    out = out[~blank]

    # race_key: the pseudo key; a blank distance or purse is part of the key as written
    dist_k = out["distance_m"].map(lambda v: "na" if pd.isna(v) else f"{v:g}")
    purse_k = out["purse_usd"].map(lambda v: "na" if pd.isna(v) else f"{v:g}")
    out["race_key"] = out["date"] + "|" + dist_k + "|" + purse_k + "|" + out["field_size"].astype("string").fillna("na")
    g = out.groupby("race_key", sort=False)
    out["group_size"] = g["race_key"].transform("size")
    out["race_size_ok"] = out["group_size"].astype("Int64").eq(out["field_size"]).fillna(False).astype(bool)

    fp, fs = out["fin_pos_raw"], out["field_size"].astype(float)
    at_fs = (fp == fs)
    n_at_fs = at_fs.groupby(out["race_key"]).transform("sum")
    n_win = (fp == 1).groupby(out["race_key"]).transform("sum")
    in_range = (fp >= 1) & (fp <= fs)
    all_in_range = in_range.groupby(out["race_key"]).transform("all")
    dup_pos = out.duplicated(["race_key", "fin_pos_raw"]).groupby(out["race_key"]).transform("any")
    one_winner = (n_win == 1) & out["race_size_ok"]
    out["won"] = np.where(one_winner, (fp == 1).astype(float), np.nan)
    placeholder = at_fs & (n_at_fs > 1)
    trusted = in_range & ~placeholder & out["race_size_ok"]
    out["fin_pos_trusted"] = fp.where(trusted)
    out["race_order_full"] = (out["race_size_ok"] & (n_at_fs <= 1) & all_in_range & ~dup_pos).astype(bool)

    odds = pd.to_numeric(d.loc[out.index, "Odds_winprob"], errors="coerce")
    c["odds_prob"] = {"null": int(odds.isna().sum()), "infinite": int(np.isinf(odds).sum()),
                      "le_0": int((odds <= 0).sum()), "ge_1_finite": int((np.isfinite(odds) & (odds >= 1)).sum())}
    odds = odds.where(np.isfinite(odds) & (odds > 0) & (odds < 1))
    out["odds_prob"] = odds
    full_odds = odds.notna().groupby(out["race_key"]).transform("all") & out["race_size_ok"]
    tot = odds.groupby(out["race_key"]).transform("sum")
    out["p_norm"] = (odds / tot).where(full_odds)
    n_placeholder, n_out_of_range = int(placeholder.sum()), int((~in_range).sum())
    out = out.sort_values(["date", "race_key", "fin_pos_raw", "horse_norm"], kind="mergesort").reset_index(drop=True)

    # census
    c["rows_out"] = len(out)
    c["rows_check"] = c["rows_in"] - sum(c["dropped"].values()) == c["rows_out"]
    c["date_range"] = [out["date"].min(), out["date"].max()] if len(out) else None
    c["nulls_key_fields"] = {k: int(out[k].isna().sum()) for k in KEY_FIELDS}
    c["nulls_other"] = {k: int(out[k].isna().sum()) for k in ("birth_year", "sire", "dam", "owner", "jockey",
                                                              "trainer", "distance_m", "purse_usd", "odds_prob")}
    c["duplicate_race_key_horse"] = int(out.duplicated(["race_key", "horse_norm"]).sum())
    c["horse_twice_same_day"] = int(out.duplicated(["date", "horse_norm"]).sum())
    c["horse_ids"] = int(out[["horse_norm", "birth_year"]].drop_duplicates().shape[0])
    c["names_with_two_birth_years"] = int((out.groupby("horse_norm")["birth_year"].nunique() > 1).sum())
    c["columns_dropped"] = DROPPED_COLUMNS
    races = out.drop_duplicates("race_key")[["race_key", "date", "race_size_ok", "race_order_full"]].copy()
    races["one_winner"] = races["race_key"].map(out["won"].notna().groupby(out["race_key"]).all())
    by_year = {}
    races["year"] = races["date"].str[:4]
    yr_races = dict(list(races.groupby("year")))
    for y, r in out.assign(year=out["date"].str[:4]).groupby("year"):
        rc = yr_races[y]
        by_year[y] = {
            "rows": len(r), "races": len(rc),
            "race_size_ok": _share(rc["race_size_ok"].sum(), len(rc)),
            "trusted_one_winner": _share(rc["one_winner"].sum(), len(rc)),
            "full_order": _share(rc["race_order_full"].sum(), len(rc)),
            "rows_won_known": _share(r["won"].notna().sum(), len(r)),
            "rows_fin_pos_trusted": _share(r["fin_pos_trusted"].notna().sum(), len(r)),
            "rows_pos_eq_field_size": _share((r["fin_pos_raw"] == r["field_size"].astype(float)).sum(), len(r)),
            "rows_p_norm": _share(r["p_norm"].notna().sum(), len(r)),
        }
    c["by_year"] = by_year
    c["races"] = {"total": len(races), "race_size_ok": int(races["race_size_ok"].sum()),
                  "trusted_one_winner": int(races["one_winner"].sum()), "full_order": int(races["race_order_full"].sum())}
    c["rows_trust"] = {"won_known": int(out["won"].notna().sum()), "wins": int((out["won"] == 1).sum()),
                       "fin_pos_trusted": int(out["fin_pos_trusted"].notna().sum()),
                       "placeholder_rows": n_placeholder,
                       "pos_0_or_above_field": n_out_of_range,
                       "odds_prob": int(out["odds_prob"].notna().sum()), "p_norm": int(out["p_norm"].notna().sum())}
    c["built_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out, c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True, help="the US_Data CSV (read-only)")
    ap.add_argument("--out", default="", help="a local folder for clean.parquet and census.json")
    ap.add_argument("--store", action="store_true", help=f"write to the store: sources/{CLEAN_KEY}, sources/{CENSUS_KEY}")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.out and not a.store:
        raise SystemExit("say where: --out <folder> and/or --store")
    facts = file_facts(a.csv)
    t, census = clean(read_raw(a.csv))
    census = {"source": {"file": Path(a.csv).name, **facts}, **census}
    text = json.dumps(census, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        t.to_parquet(Path(a.out) / "clean.parquet", index=False)
        (Path(a.out) / "census.json").write_text(text)
    if a.store:
        from sources.common import Store
        s = Store()
        s.put_parquet(CLEAN_KEY, t)
        s.put(CENSUS_KEY, text.encode())
        census["written"] = [s.where(CLEAN_KEY), s.where(CENSUS_KEY)]
        text = json.dumps(census, indent=1, default=str)
    print(text)
    return 0 if census["rows_check"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Breeze-up times, from the owner's breeze benchmark sheet (tomwilson41986/yearlingsales,
data/breezeups/breeze_benchmark_sheet.csv: every catalogued breezer at the European breeze-ups, 2015 on), for the
2yo model's breeze block (model/blocks/juv_breeze.py).

The sheet is private and this repository is public: juvenile-research.yml reads it with the YEARLINGSALES_TOKEN
secret (read-only) and this module writes the cleaned table to S3 (s3://$S3_BUCKET/juvenile/breeze.parquet), never
to a commit or an artifact. The summary carries counts only.

A breezer is keyed as the sale lots are (juvenile/match.py): normalised dam, sire and foaling year (the breeze-up
year less two). A dam and foaling year that name two sires are dropped and counted, never guessed; a horse breezed
at two sales keeps both.

When a breeze became public: the sheet names a sale by a code (ARQ, CRA, GNS, ...), not a date. Each code is
read against the sales store: the breeze-up lots (type 2yo) of the same dam, foaling year and year give the
sale's name, the sale calendar (juvenile/calendar.py) its latest month, and the code's public date is the first
day of the month after the latest month any of its matched lots names. A code no lot names, or whose sale the
calendar does not know, is dropped: no date is guessed. The times are published on the breeze day, before the
sale, so the sale's month end is a late bound.

Times are seconds; DIFF/M columns are the horse's figure less its sale's median that year (negative = faster
for a time, longer for a stride). Prices are in the sale's own currency, so they are read only within a sale and
year (their percentile).

    python -m juvenile.sources.breeze --sheet breeze_benchmark_sheet.csv --lots data/juvenile/sale_lots.parquet \\
        --out data/juvenile/breeze.parquet
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from juvenile.calendar import rule_for
from juvenile.lot_rows import party
from juvenile.sources.sale_lots import dam_key

COLUMNS = {"OVERALL TIME": "overall", "OVERALL DIFF/M": "overall_d", "1F": "f1", "1F DIFF/M": "f1_d", "2F": "f2",
           "2F DIFF/M": "f2_d", "G/O": "go", "GO DIFF/M": "go_d", "SL 1F": "sl1f", "SL GO": "slgo",
           "SL 1F Diff/M": "sl1f_d", "SL GO Diff / M": "slgo_d", "2yoPrice": "price_local"}


def clean(sheet: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep = {"rows_in": int(len(sheet))}
    t = pd.DataFrame({"year": pd.to_numeric(sheet["YEAR"], errors="coerce"),
                      "code": sheet["SALE"].astype(str).str.strip().str.upper(),
                      "lot": pd.to_numeric(sheet["LOT"], errors="coerce"),
                      "sex": sheet["SEX"].astype(str).str.strip().str.upper().str[:1],
                      "sire_key": sheet["SIRE"].map(dam_key), "dam_key": sheet["DAM"].map(dam_key),
                      "consignor": sheet["CONSIGNOR"].map(party)})
    for src, dst in COLUMNS.items():
        t[dst] = pd.to_numeric(sheet[src], errors="coerce") if src in sheet.columns else np.nan
    t.loc[t["price_local"] <= 0, "price_local"] = np.nan
    t["foaled"] = t["year"] - 2
    rep["null_dam"] = int((t["dam_key"] == "").sum())
    rep["null_year"] = int(t["year"].isna().sum())
    t = t[(t["dam_key"] != "") & t["year"].notna()]
    # one dam and foaling year naming two sires is two horses or a mistake: dropped. The same horse breezed at
    # two sales keeps both rows; the block reads the latest public before each race.
    key = ["dam_key", "foaled"]
    named = t[t["sire_key"] != ""]
    clash = named.groupby(key)["sire_key"].nunique()
    clash = clash[clash > 1].index
    bad = t.set_index(key).index.isin(clash)
    rep["sire_clash_keys_dropped"] = int(len(clash))
    t = t[~bad].copy()
    rep["horses_breezed_twice"] = int((t.groupby(key + ["sire_key"]).size() > 1).sum())
    dup = t.duplicated(key + ["sire_key", "code", "year"], keep=False)
    rep["duplicate_rows_dropped"] = int(dup.sum())
    t = t[~dup].copy()
    # percentiles within the sale and year (1 = the fastest time, the longest stride, the dearest price)
    g = t.groupby(["code", "year"])
    for c, asc in (("overall", False), ("f1", False), ("sl1f", True), ("price_local", True)):
        t[f"{c}_pct"] = g[c].rank(pct=True, ascending=asc)
    rep["rows_kept"] = int(len(t))
    rep["with_time"] = int(t["overall"].notna().sum())
    rep["with_stride"] = int(t["sl1f"].notna().sum())
    return t, rep


def code_dates(t: pd.DataFrame, lots: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Each code's public date per year, read from the breeze-up lots of the same horses (see the module notes)."""
    lp = lots[lots["type"] == "2yo"].copy()
    lp["foaled"] = pd.to_numeric(lp["foaled"], errors="coerce")
    lp["year"] = pd.to_numeric(lp["year"], errors="coerce")
    lp["month_hi"] = lp["sale"].map(lambda s: (rule_for(s).month_hi if rule_for(s) else np.nan))
    m = t[["code", "year", "dam_key", "foaled"]].merge(lp[["dam_key", "foaled", "year", "sale", "month_hi"]],
                                                       on=["dam_key", "foaled", "year"], how="inner")
    names = {c: g["sale"].value_counts().head(3).to_dict() for c, g in m.groupby("code")}
    month = m.groupby("code")["month_hi"].max()
    rep = {"codes": sorted(t["code"].unique().tolist()), "matched_lots_by_code": m.groupby("code").size().to_dict(),
           "sale_names_by_code": names, "latest_month_by_code": {k: (None if pd.isna(v) else int(v))
                                                                  for k, v in month.items()}}
    t = t.copy()
    mh = t["code"].map(month)
    ok = mh.notna()
    rep["codes_dropped_no_date"] = sorted(set(t.loc[~ok, "code"]))
    rep["rows_dropped_no_date"] = int((~ok).sum())
    t = t[ok].copy()
    t["public_from"] = pd.to_datetime(pd.DataFrame({"year": t["year"].astype(int),
                                                    "month": t["code"].map(month).astype(int), "day": 1})
                                      ) + pd.offsets.MonthBegin(1)
    return t, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--lots", required=True)
    ap.add_argument("--out", default=os.path.join("data", "juvenile", "breeze.parquet"))
    ap.add_argument("--summary", default=os.path.join("reports", "juvenile", "breeze_summary.json"))
    a = ap.parse_args(argv)
    t, rep = clean(pd.read_csv(a.sheet, low_memory=False))
    lots = pd.read_csv(a.lots) if a.lots.endswith(".csv") else pd.read_parquet(a.lots)
    t, rep_d = code_dates(t, lots)
    rep.update(rep_d)
    rep["rows_out"] = int(len(t))
    rep["years"] = {str(int(k)): int(v) for k, v in t["year"].value_counts().sort_index().items()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t.to_parquet(a.out, index=False)
    os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
    with open(a.summary, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

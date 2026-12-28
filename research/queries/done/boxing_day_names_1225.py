"""boxing-day-names-1225 (read-only): how many of Boxing Day's races does the card already stored (25 December, 03:17 UTC: horseracebase.com shows the 26th's card on a day
without racing) give the page's date for a name (card-race-facts-1225)? The card alone: no result, no price."""
import io
import sys

import pandas as pd

sys.path.insert(0, ".")
from research.strat100 import data_b  # noqa: E402

pd.set_option("display.width", 200, "display.max_rows", 200)
keys = sorted(k for k in data_b._ls("racecards/2026-12-25_") if k.endswith(".csv"))
if not keys:
    raise SystemExit("no data found: no stored card")
d = pd.read_csv(io.BytesIO(data_b._get(keys[0])), dtype={"race_time": str}, low_memory=False)
r = d.groupby(["track", "race_time"], sort=False).agg(name=("race_name", "first"), distance=("race_distance", "first"), race_class=("race_class", "first"), runners=("horse_name", "size")).reset_index()
lost = r["name"].astype(str).str.fullmatch(r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\s+\d{1,2}(st|nd|rd|th)\s+\w+\s+\d{4}") | r["name"].isna()
long = r["distance"].astype(str).str.match(r"\s*(1m7|[2-4]m)")
print(f"{keys[0]}: {len(r)} races, {len(d)} runners at {r['track'].nunique()} courses; names lost in {int(lost.sum())} races, {int(r.loc[lost, 'runners'].sum())} runners; "
      f"{int((lost & long).sum())} of them over 1m7f or more")
print(r[lost].to_string(index=False))
print("\nraces and lost names by course\n" + r.assign(lost=lost).groupby("track")["lost"].agg(["size", "sum"]).to_string())

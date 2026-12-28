"""Stand-in starter rows from US_Data clean (real US races, 2023-01-01 to 2026-07-16): the tote odds chance stands in
for the BSP (bsp = 1 / odds_prob). Not the BSP: figures here only show the pipeline runs on real rows."""
import sys, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
d = pd.read_parquet(src, columns=["date","name","horse_norm","race_key","distance_m","race_type","won","odds_prob","race_order_full"])
d = d[(d["date"] >= "2023-01-01") & d["odds_prob"].gt(0)]
keys = d["race_key"].drop_duplicates()
keys = keys[pd.util.hash_pandas_object(keys, index=False) % 4 == 0]          # a fixed quarter of the races
d = d[d["race_key"].isin(set(keys))]
one = d.groupby("race_key")["won"].transform("sum") == 1
d = d[one].copy()
d["market_id"] = d["race_key"]
d["selection_id"] = d.groupby("race_key").cumcount() + 1
d["meeting_date"] = d["date"].astype(str)
d["off_uk"] = d["meeting_date"] + " 20:00"
d["track"] = "US_Data"
d["race_no"] = 1
d["horse"] = d["name"]
d["race_family"] = d["race_type"].fillna("x").astype(str)
d["bsp"] = 1.0 / d["odds_prob"]
cols = ["market_id","selection_id","meeting_date","off_uk","track","race_no","horse","horse_norm","distance_m","race_family","bsp","won"]
d[cols].to_parquet(out, index=False)
print(len(d), d["market_id"].nunique(), d["meeting_date"].min(), d["meeting_date"].max())

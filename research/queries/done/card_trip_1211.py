"""card-trip-1211 (read-only, diagnostic): the runners whose trip was missing on the 06:00 card (10 Dec: 31 runners
with dist_furlongs NaN, serving checks). Reads the racecard CSVs the predict job saved to s3://ashcroft/racecards/
and prints, for each race with a missing trip, the raw distance text the card carried and its race header fields."""
from __future__ import annotations

import io
import os

import boto3
import pandas as pd

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
keys = []
for day in ("2026-12-0", "2026-12-1"):
    for o in s3.list_objects_v2(Bucket=bucket, Prefix=f"racecards/{day}").get("Contents", []):
        keys.append(o["Key"])
print(f"{len(keys)} racecard files: {keys[-12:]}")
for k in sorted(keys)[-12:]:
    d = pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=k)["Body"].read()))
    dist = pd.to_numeric(d.get("dist_furlongs"), errors="coerce") if "dist_furlongs" in d else pd.Series(float("nan"), index=d.index)
    miss = d[dist.isna()]
    print(f"\n== {k}: {len(d)} runners, trip missing on {len(miss)}; columns {list(d.columns)[:40]}")
    if len(miss):
        cols = [c for c in ("race_time", "track", "race_name", "race_type", "race_class", "race_distance", "dist_furlongs",
                            "going_description", "surface_type", "number_of_runners") if c in d.columns]
        print(miss[cols].drop_duplicates().to_string(index=False))
        ok = d[dist.notna()]
        if "race_distance" in d.columns:
            print("   distance texts that parsed, a sample:", ok["race_distance"].dropna().astype(str).unique()[:25].tolist())

"""The first day priced and traded with the miss memory in the served price (serve-miss-memory-1224; 26 Dec 2026; read-only).
Counts and prices against prices only, no result: whether predicted_bfsp differs from predicted_bfsp_pre_memory, by how much, and
whether a race's name was lost in the stored card (CARD_RACE_NAMES). No shadow file is opened."""
import io
import os

import boto3
import numpy as np
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
for prefix in ("predictions", "predictions_evening"):
    p = pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=f"{prefix}/2026-12-26.csv")["Body"].read()), low_memory=False)
    c = [x for x in p.columns if x.startswith(("predicted", "aw_", "miss", "memory"))]
    print(f"{prefix}/2026-12-26.csv: {len(p)} runners, {p['venue'].nunique() if 'venue' in p else '?'} courses {sorted(p['venue'].dropna().unique()) if 'venue' in p else ''}; columns {c}")
    if "predicted_bfsp_pre_memory" in p:
        a, b = pd.to_numeric(p["predicted_bfsp"], errors="coerce"), pd.to_numeric(p["predicted_bfsp_pre_memory"], errors="coerce")
        m = np.log(a / b)
        print(f"  the price with the memory against the one before it: differs on {(m.abs() > 1e-6).sum()} of {m.notna().sum()}; |log| median {m.abs().median():.3f}, 90th {m.abs().quantile(.9):.3f}, largest {m.abs().max():.3f}; mean {m.mean():+.4f}")
ks = [o for o in s3.list_objects_v2(Bucket=bucket, Prefix="racecards/2026-12-26_").get("Contents", []) if o["Key"].endswith(".csv")]
for o in sorted(ks, key=lambda o: o["LastModified"]):
    c = pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()), dtype=str)
    if "race_name" in c:
        r = c.drop_duplicates([x for x in ("track", "race_time") if x in c])
        n = r["race_name"].fillna("")
        dated = int(n.str.contains(r"\d{1,2}(?:st|nd|rd|th)? \w+ 20\d\d").sum())
        print(f"{o['Key']} written {o['LastModified']:%H:%M} UTC: {len(r)} races, {int(n.eq('').sum())} with no name, {dated} with a date in it")

"""The two races of 26 Dec 2026's stored card whose name holds a date (done/price_memory_1226.py counted them): real names or a
date in place of one? Names of races only (read-only)."""
import io
import os

import boto3
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
c = pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key="racecards/2026-12-26_0314.csv")["Body"].read()), dtype=str).drop_duplicates(["track", "race_time"])
hit = c["race_name"].fillna("").str.contains(r"\d{1,2}(?:st|nd|rd|th)? \w+ 20\d\d")
for r in c[hit].itertuples():
    print(r.track, r.race_time, "|", r.race_name)
print("eight others, for the form:")
for r in c[~hit].head(8).itertuples():
    print(r.track, r.race_time, "|", r.race_name)

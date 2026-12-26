"""Today's served prices for one meeting, for the owner (26 Dec 2026: "What are our model prices for kempton today ?"). Read-only; no result is read."""
import io
import os

import boto3
import pandas as pd

DAY, TRACK = "2026-12-26", "kempton"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
o = s3.get_object(Bucket=os.environ.get("PRED_BUCKET") or "ashcroft", Key=f"predictions/{DAY}.csv")
d = pd.read_csv(io.BytesIO(o["Body"].read()), dtype={"race_time": str})
print(f"predictions/{DAY}.csv written {o['LastModified']:%d %b %H:%M} UTC: {len(d)} runners; columns {list(d.columns)}")
d = d[d["track"].astype(str).str.lower().str.contains(TRACK)]
print(f"{TRACK}: {len(d)} runners in {d['race_time'].nunique()} races")
keep = [c for c in ("race_time", "race_name", "horse_name", "predicted_bfsp", "predicted_bfsp_pre_memory", "win_probability", "predicted_rank") if c in d]
for t, g in d.groupby("race_time", sort=True):
    print(f"\n== {t} {g['race_name'].iloc[0] if 'race_name' in g else ''} ({len(g)} runners, book {(1 / g['predicted_bfsp']).sum():.3f})")
    print(g.sort_values("predicted_bfsp")[[c for c in keep if c not in ("race_time", "race_name")]].round(3).to_csv(index=False, sep="|"))

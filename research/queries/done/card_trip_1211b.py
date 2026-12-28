"""card-trip-1211b (read-only, diagnostic): every racecard trip parses (card_trip_1211), so where did 10 Dec's 31
runners lose dist_furlongs? Reads predictions/<day>.csv (the served output, dist_furlongs in its columns) for 1-11 Dec
and prints the races whose dist_furlongs is missing, beside the card's race_distance for the same race."""
from __future__ import annotations

import io
import os

import boto3
import pandas as pd

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
pd.set_option("display.width", 250)


def get(key):
    try:
        return pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))
    except Exception as e:  # noqa: BLE001
        print(f"   {key}: no data found ({e.__class__.__name__})")
        return None


cards = {o["Key"][10:20]: o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix="racecards/2026-12").get("Contents", [])}
for d in range(1, 12):
    day = f"2026-12-{d:02d}"
    p = get(f"predictions/{day}.csv")
    if p is None:
        continue
    miss = p[pd.to_numeric(p["dist_furlongs"], errors="coerce").isna()]
    print(f"\n== {day}: {len(p)} runners, dist_furlongs missing on {len(miss)}")
    if not len(miss):
        continue
    g = miss.groupby(["race_time", "track", "race_type"], dropna=False).size().rename("missing").reset_index()
    allr = p.groupby(["race_time", "track"]).size().rename("runners").reset_index()
    g = g.merge(allr, on=["race_time", "track"], how="left")
    c = get(cards[day]) if day in cards else None
    if c is not None:
        c = c.groupby(["race_time", "track"])[["race_distance", "race_name"]].first().reset_index()
        c["race_time"] = c["race_time"].astype(str)
        g["race_time"] = g["race_time"].astype(str)
        g = g.merge(c, on=["race_time", "track"], how="left")
    print(g.to_string(index=False))
    print("   tracks in predictions:", sorted(p["track"].astype(str).unique().tolist()))
    if c is not None:
        print("   tracks on the card:   ", sorted(c["track"].astype(str).unique().tolist()))

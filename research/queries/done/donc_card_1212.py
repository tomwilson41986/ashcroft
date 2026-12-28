"""donc-card-1212 (read-only, diagnostic): the trader logged 'No Betfair market for 55 priced runners, by course:
{'Doncaster': 55}' on 12 Dec 2026. Was Doncaster on Betfair that day, and were the card's Doncaster runners that day's?"""
import gzip
import io
import os
import sqlite3

import boto3
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"


def csv(key):
    try:
        return pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))
    except Exception as exc:
        print(key, "no data found:", exc)
        return None


p12, p11 = csv("predictions/2026-12-12.csv"), csv("predictions/2026-12-11.csv")
for name, p in (("12 Dec", p12), ("11 Dec", p11)):
    if p is None:
        continue
    print(f"== predictions {name}: {len(p)} runners; by venue:", p.groupby("venue").size().to_dict())
    d = p[p["venue"].astype(str).str.contains("Donc", case=False)]
    print("   Doncaster races:", d.groupby("race_time").size().to_dict(),
          "market_id present:", int(d["market_id"].notna().sum()) if "market_id" in d else "no column")
if p12 is not None and p11 is not None:
    a = set(p12.loc[p12.venue.str.contains("Donc", case=False), "runner_name"])
    b = set(p11.loc[p11.venue.str.contains("Donc", case=False), "runner_name"])
    print("   Doncaster runners on both days' cards:", len(a & b), "of", len(a), sorted(a)[:12])
led = csv("trading/live/2026-12-12/ledger.csv")
if led is not None:
    print("== trader ledger 12 Dec, markets by venue:", led.groupby("venue")["market_id"].nunique().to_dict())
for prefix in ("betfair_live/2026-12-12/", "racecards/2026-12-12"):
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [o["Key"] for o in page.get("Contents", [])]
    print(f"== {prefix}: {len(keys)} objects", keys[:15])
    for k in keys:
        if prefix.startswith("racecards"):
            c = csv(k)
            if c is not None:
                v = "track" if "track" in c else "venue"
                print("  ", k, c.groupby(v).size().to_dict())
            continue
        if "catalogue" in k or "markets" in k:
            body = s3.get_object(Bucket=bucket, Key=k)["Body"].read()
            if k.endswith(".gz"):
                body = gzip.decompress(body)
            t = body.decode("utf-8", "replace")
            print("  ", k, "mentions of Doncaster:", t.count("Doncaster"), "of Lingfield:", t.count("Lingfield"))
conn = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
for day in ("2026-12-11", "2026-12-12"):
    print(day, "race_results Doncaster:", conn.execute(
        "SELECT race_time, COUNT(*) FROM race_results WHERE race_date=? AND track LIKE '%Donc%' GROUP BY 1",
        (day,)).fetchall() or "no data found")
    print(day, "betfair_live_markets WIN venues:", conn.execute(
        """SELECT venue, COUNT(DISTINCT market_id) FROM betfair_live_markets WHERE substr(market_start_utc,1,10)=?
           AND market_type='WIN' GROUP BY 1""", (day,)).fetchall() or "no data found")

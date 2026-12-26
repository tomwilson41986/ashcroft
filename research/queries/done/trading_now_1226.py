"""How the live trader's Boxing Day morning went, from its own ledger: counts, stakes and errors. Read-only; no result and no SP is read."""
import io
import os

import boto3
import pandas as pd

DAY = "2026-12-26"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
B = os.environ.get("PRED_BUCKET") or "ashcroft"
o = s3.get_object(Bucket=B, Key=f"trading/live/{DAY}/ledger.csv")
d = pd.read_csv(io.BytesIO(o["Body"].read()), low_memory=False)
print(f"trading/live/{DAY}/ledger.csv written {o['LastModified']:%H:%M} UTC: {len(d)} rows; columns {list(d.columns)}")
ev = d["event"].astype(str)
print(d.groupby([ev, d["status"].astype(str) if "status" in d else ev]).size().to_string())
m = pd.to_numeric(d.get("matched"), errors="coerce").fillna(0)
b = d[(ev == "back") & (m > 0)].assign(m=m)
key = [c for c in ("market_id", "selection_id") if c in d]
print(f"\nbacks matched {len(b)} on {b.drop_duplicates(key).shape[0]} horses in {b['market_id'].nunique()} markets, GBP{b['m'].sum():,.2f} staked")
if "ts" in b or "time" in b or "at" in b:
    c = next(x for x in ("ts", "time", "at") if x in b)
    h = pd.to_datetime(b[c], utc=True, errors="coerce").dt.tz_convert("Europe/London").dt.hour
    print("by hour UK: " + "; ".join(f"{k:02.0f}: GBP{v:,.0f}" for k, v in b.groupby(h)["m"].sum().items()))
l = d[ev.str.contains("lay")]
print(f"lays at the SP: {len(l)} rows on {l.drop_duplicates(key).shape[0]} horses")
print("horses backed with no lay row: ", len(set(map(tuple, b[key].astype(str).values)) - set(map(tuple, l[key].astype(str).values))))
if "error" in d:
    e = d["error"].dropna().astype(str)
    print("errors:", e[e.str.len() > 0].str.slice(0, 90).value_counts().head(8).to_string() or "none")

"""The lay book's first live morning, 27 Dec 2026 (read-only): its own ledger as it stands. Does every lay have its back at the SP?
And how the live trader's day began (counts and stakes). No account amount is printed: the page is public."""
import io
import json
import os
from datetime import datetime, timezone

import boto3
import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket, DAY = os.environ.get("PRED_BUCKET") or "ashcroft", "2026-12-27"
print("read at", f"{datetime.now(timezone.utc):%H:%M:%S} UTC")
for mode in ("live", "paper"):
    ks = s3.list_objects_v2(Bucket=bucket, Prefix=f"laybook/{mode}/{DAY}/").get("Contents", [])
    print(f"laybook/{mode}/{DAY}/:", [(o["Key"].rsplit("/", 1)[1], o["Size"], f"{o['LastModified']:%H:%M:%S}") for o in ks] or "nothing there")
    for o in ks:
        raw = s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()
        if o["Key"].endswith(".csv"):
            d = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
            for c in ("asked", "matched", "liability", "avg_price"):
                d[c] = pd.to_numeric(d.get(c), errors="coerce")
            print(d.groupby(["event", d["status"].astype(str)]).agg(rows=("event", "size"), asked=("asked", "sum"), matched=("matched", "sum"), liability=("liability", "sum")).round(2).to_string())
            lays, backs = d[d["event"].isin(["lay", "sync"])], d[d["event"].isin(["close", "sync_close", "void"])]
            k = ["market_id", "selection_id"]
            both = pd.concat([lays.groupby(k)["matched"].sum().rename("laid"), lays.groupby(k)["liability"].sum().rename("liability"), backs.groupby(k)["asked"].sum().rename("backed_at_sp")], axis=1).fillna(0.0)
            both["open"] = (both["laid"] - both["backed_at_sp"]).round(2)
            print(f"{len(both)} horses laid, GBP{both['laid'].sum():,.2f} of stakes, GBP{both['liability'].sum():,.2f} of liability; with no back at the SP or a part of one: {int((both['open'].abs() >= 0.02).sum())}")
            print(both.round(2).to_string())
            err = d[d.get("error", pd.Series("", index=d.index)).fillna("").astype(str).ne("")]
            print("errors:", err[["ts", "event", "status", "error"]].tail(10).to_dict("records") if len(err) else "none")
        elif o["Key"].endswith("summary.json"):
            j = json.loads(raw)
            print("summary, the counts alone:", {a: b for a, b in j.items() if a in ("mode", "live", "stopped", "horses", "lays", "laid", "liability", "ended", "unclosed", "first", "last")})
raw = s3.get_object(Bucket=bucket, Key=f"trading/live/{DAY}/ledger.csv")["Body"].read()
t = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
t["matched"] = pd.to_numeric(t["matched"], errors="coerce")
print("the live trader:", t.groupby(["event", t["status"].astype(str)]).agg(rows=("event", "size"), matched=("matched", "sum")).round(2).to_string())
b = t[t["event"].eq("back") & (t["matched"] > 0)]
print(f"{b.groupby(['market_id', 'selection_id']).ngroups} horses backed, GBP{b['matched'].sum():,.2f}, first {b['ts'].min()}, last {b['ts'].max()}")
print("held or skipped, by reason:", t[t["event"].eq("skip")]["reason"].astype(str).str.slice(0, 60).value_counts().head(8).to_dict())

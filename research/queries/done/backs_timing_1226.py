"""How fast the live trader's money goes on, and what it still stakes after: to share one bank with the lay book (the owner, 26 Dec 2026: "Just work with the money we have"). Read-only; stakes and times alone, no result and no SP is read."""
import io
import os
from datetime import date, timedelta

import boto3
import numpy as np
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
B = os.environ.get("PRED_BUCKET") or "ashcroft"
rows, day, MIN = [], date(2026, 11, 5), (5, 10, 15, 20, 25, 30, 45, 60)            # 5 Nov: new bets to 10:00 UK from then on
while day <= date(2026, 12, 26):
    try:
        d = pd.read_csv(io.BytesIO(s3.get_object(Bucket=B, Key=f"trading/live/{day}/ledger.csv")["Body"].read()), low_memory=False)
        d["t"] = pd.to_datetime(d["ts"], utc=True, errors="coerce", format="mixed")
        m = pd.to_numeric(d["matched"], errors="coerce").fillna(0)
        b = d[(d["event"] == "back") & (m > 0)].assign(m=m)
        if len(b):
            first, tot = b["t"].min(), b["m"].sum()
            after = (b["t"] - first).dt.total_seconds() / 60
            short = d["error"].astype(str).str.contains("funds are short|INSUFFICIENT", case=False)
            rows.append({"day": day, "first": first.tz_convert("Europe/London").strftime("%H:%M"), "staked": tot, **{f"by{k}": b["m"][after <= k].sum() / tot for k in MIN},
                         **{f"left{k}": b["m"][after > k].sum() for k in (15, 20, 30)}, "horses_short": d[short].drop_duplicates(["market_id", "selection_id"]).shape[0], "rows_short": int(short.sum())})
    except Exception as exc:  # noqa: BLE001
        print(f"  {day}: no ledger ({type(exc).__name__})")
    day += timedelta(days=1)
t = pd.DataFrame(rows)
print(f"\n{len(t)} days with backs. GBP staked a day: mean {t.staked.mean():,.0f}, middle {t.staked.median():,.0f}, tenth to ninetieth {t.staked.quantile(.1):,.0f} to {t.staked.quantile(.9):,.0f}, most {t.staked.max():,.0f}")
print("share of the day's money on, minutes after the first bet: " + "; ".join(f"{k}: {t[f'by{k}'].mean():.0%} (worst day {t[f'by{k}'].min():.0%})" for k in MIN))
for k in (15, 20, 30):
    print(f"GBP still to go on after {k} minutes: middle {t[f'left{k}'].median():,.0f}, ninetieth {t[f'left{k}'].quantile(.9):,.0f}, most {t[f'left{k}'].max():,.0f}")
print("days the funds ran short:\n" + (t[t.rows_short > 0][["day", "first", "staked", "horses_short", "rows_short"]].round(0).to_string(index=False) or "none"))
print("\nlast 14:\n" + t.tail(14)[["day", "first", "staked", "by15", "by20", "by30", "left20", "horses_short"]].round(2).to_string(index=False))

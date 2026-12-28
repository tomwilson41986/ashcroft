"""What the live trader stakes before 08:00 UK against the size of the day's card, so that the lay book can keep back that and no more. Read-only: stakes, times and counts, and for the days to 21 Dec
2026 the value over the SP of the money by hour (after cuts, as every report has it); nothing of a later day but its stakes."""
import io
import os
from datetime import date, timedelta

import boto3
import numpy as np
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
B, UK = os.environ.get("PRED_BUCKET") or "ashcroft", "Europe/London"
get = lambda k: pd.read_csv(io.BytesIO(s3.get_object(Bucket=B, Key=k)["Body"].read()), low_memory=False)  # noqa: E731
rows, val, day = [], [], date(2026, 11, 5)
while day <= date(2026, 12, 26):
    try:
        d, p = get(f"trading/live/{day}/ledger.csv"), get(f"predictions/{day}.csv")
    except Exception:  # noqa: BLE001
        day += timedelta(days=1)
        continue
    d["t"], d["m"], d["a"] = pd.to_datetime(d["ts"], utc=True, errors="coerce", format="mixed").dt.tz_convert(UK), pd.to_numeric(d["matched"], errors="coerce").fillna(0), pd.to_numeric(d["avg_price"], errors="coerce")
    b = d[(d["event"] == "back") & (d["m"] > 0)].copy()
    if len(b):
        h = b["t"].dt.hour + b["t"].dt.minute / 60
        rows.append({"day": day, "runners": len(p), "races": p["market_id"].nunique(), "all": b["m"].sum(), **{f"to{x}": b["m"][h < x].sum() for x in (6, 7, 8, 9)}})
        if day <= date(2026, 12, 21):                                       # the settled value: only days already read
            K = ["market_id", "selection_id"]
            s = d[d["event"] == "settle"].drop_duplicates(K, keep="last").set_index(K)
            g = b.groupby(K).apply(lambda x: (x["m"] * x["a"]).sum() / x["m"].sum(), include_groups=False)
            x = b.drop(columns=["bsp"], errors="ignore").assign(h=h).join(g.rename("mean"), on=K).join(s[["bsp", "avg_price"]].rename(columns={"avg_price": "cut"}), on=K)
            x[["bsp", "cut"]] = x[["bsp", "cut"]].apply(pd.to_numeric, errors="coerce")
            x["ev"] = x["m"] * (x["a"] * (x["cut"].fillna(x["mean"]) / x["mean"]) / x["bsp"] - 1)
            val.append(x.dropna(subset=["ev"])[["h", "m", "ev"]].assign(day=day))
    day += timedelta(days=1)
t, v = pd.DataFrame(rows), pd.concat(val)
print(f"{len(t)} days; runners priced: middle {t.runners.median():.0f}, tenth to ninetieth {t.runners.quantile(.1):.0f} to {t.runners.quantile(.9):.0f}")
for x in ("to6", "to7", "to8", "to9", "all"):
    r = t[x] / t["runners"]
    print(f"{x:4s} GBP middle {t[x].median():,.0f}, ninetieth {t[x].quantile(.9):,.0f}; a priced runner: middle {r.median():.2f}, 80th {r.quantile(.8):.2f}, 90th {r.quantile(.9):.2f}, most {r.max():.2f}; correlation with runners {t[x].corr(t.runners):.2f}")
v["part"] = pd.cut(v["h"], [0, 6, 7, 8, 9, 24], right=False, labels=["to 06:00", "06", "07", "08", "09 on"])
g, rng = v.groupby(["day", "part"], observed=False)[["m", "ev"]].sum().reset_index(), np.random.default_rng(7)
print("\nvalue over the SP after cuts, by hour, to 21 December:")
for k, q in g.groupby("part", observed=False):
    a = q[["m", "ev"]].to_numpy(float)
    i = rng.integers(0, len(a), (4000, len(a)))
    z = a[i, 1].sum(1) / a[i, 0].sum(1)
    print(f"   {k:9s} GBP{a[:, 0].mean():7,.0f} a day {a[:, 1].sum() / a[:, 0].sum():+.2%} ({np.quantile(z, .05):+.2%} to {np.quantile(z, .95):+.2%})")
for bank in (3500,):
    for f in (4, 5, 6, 7, 8):
        keep = np.minimum(4000, f * t["runners"])
        room = np.clip(bank - 150 - keep, 0, 1000)
        over = np.clip(t["all"] + room + 150 - bank, 0, room)
        early = np.clip(t["to8"] + room + 150 - bank, 0, room)
        print(f"bank {bank}, keep GBP{f} a runner: lays middle {room.median():.0f}, mean {room.mean():.0f}, none on {int((room < 100).sum())} of {len(t)} days; backs pushed out GBP{over.mean():.0f} a day, {early.mean():.0f} of it from before 08:00 ({int((early > 0).sum())} days)")

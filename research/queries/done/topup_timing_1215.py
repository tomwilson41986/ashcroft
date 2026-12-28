"""When does the last top-up land? (the owner, 15 Dec 2026: "check when the last top-up lands"; ledger topup-timing-1215).

Read-only and descriptive. The live trader's own ledgers, s3 trading/live/<day>/ledger.csv, 22 Nov-14 Dec 2026 (the cap
of 3 top-ups, 4 fills a horse, from 22 Nov). Each filled back of a horse is numbered in time order (1 = the first back,
2-4 the top-ups). For every fill: the UK time, the minutes before the off, and its CLV at Betfair's settled price
(the horse's settled price over its average matched price, as the live summary reads it; the outcome is execution
quality, so CLV against the BSP, not a form outcome). Tables:
1. fills and money by fill number and UK hour;
2. CLV by fill number, before 08:00 UK and from 08:00;
3. the last top-up of horses that reached the cap: its UK time, minutes to the off, CLV; before 08:00 against from 08:00;
4. by day: the share of money from 08:00 and its CLV against the money before;
with 90% intervals by race day (bootstrap, seed 7, 10,000 draws).
"""
import io
import os

import boto3
import numpy as np
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
pd.set_option("display.width", 250)
K = ["market_id", "selection_id"]
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-11-22", "2026-12-14")]
rng = np.random.default_rng(7)


def ledger(day):
    try:
        raw = s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/ledger.csv")["Body"].read()
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)


rows = []
for day in DAYS:
    led = ledger(day)
    if led.empty:
        print(f"{day}: no data found")
        continue
    for c in ("matched", "avg_price", "bsp", "selection_id"):
        led[c] = pd.to_numeric(led[c], errors="coerce")
    led["t"] = pd.to_datetime(led.ts, utc=True, errors="coerce")
    led["off_t"] = pd.to_datetime(led["off"], utc=True, errors="coerce", format="mixed")
    st = led[led.event == "settle"].sort_values("t").drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price"]] \
        .rename(columns={"avg_price": "P", "bsp": "B"})
    b = led[(led.event == "back") & (led.matched > 0)].sort_values("t").copy()
    if b.empty:
        continue
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum"), n=("matched", "size")).reset_index()
    hm["Pm"] = hm.sxp / hm.m
    b = b.drop(columns=["result", "bsp"]).merge(hm[K + ["Pm", "n"]], on=K).merge(st, on=K, how="left")
    ok = b.result.isin(["WINNER", "LOSER"]) & (b.B > 1) & (b.P > 1)
    b["clv"] = np.where(ok, b.avg_price * b.P / b.Pm / b.B - 1, np.nan)
    b["fill"] = b.groupby(K).cumcount() + 1
    b["uk"] = b.t.dt.tz_convert("Europe/London")
    b["uk_hour"] = b.uk.dt.hour
    b["late"] = b.uk_hour >= 8
    b["mins_to_off"] = (b.off_t - b.t).dt.total_seconds() / 60
    b["day"] = day
    rows.append(b[["day"] + K + ["fill", "n", "uk", "uk_hour", "late", "mins_to_off", "matched", "clv"]])

f = pd.concat(rows, ignore_index=True)
f = f[f.fill <= 4]
print(f"\n{f.day.nunique()} days, {len(f):,} fills, GBP{f.matched.sum():,.2f}, "
      f"{f.groupby(['day'] + K).ngroups:,} horses; CLV known on GBP{f.loc[f.clv.notna(), 'matched'].sum():,.2f}")


def wclv(g):
    g = g[g.clv.notna()]
    return np.nan if g.matched.sum() == 0 else (g.clv * g.matched).sum() / g.matched.sum()


def ci(g, a, b_):
    """Stake-weighted CLV of group a less group b, 90% interval by race day."""
    days = g.day.unique()
    by = {d: g[g.day == d] for d in days}

    def diff(sample):
        s = pd.concat([by[d] for d in sample])
        return wclv(s[a(s)]) - wclv(s[b_(s)])
    pt = diff(days)
    draws = [diff(rng.choice(days, len(days))) for _ in range(10000)]
    lo, hi = np.nanpercentile(draws, [5, 95])
    return pt, lo, hi


print("\n== 1. fills and money by fill number and UK hour")
t1 = f.pivot_table(index="uk_hour", columns="fill", values="matched", aggfunc="sum", fill_value=0).round(0)
print(t1)
print("   share of each fill number's money from 08:00 UK:",
      {k: f"{v:.1%}" for k, v in (f[f.late].groupby("fill").matched.sum() / f.groupby("fill").matched.sum()).items()})

print("\n== 2. CLV at the settled price by fill number, before 08:00 UK and from 08:00")
t2 = f.groupby(["fill", "late"]).apply(lambda g: pd.Series({
    "fills": len(g), "staked": g.matched.sum(), "clv": wclv(g),
    "mins_to_off_median": g.mins_to_off.median()}), include_groups=False)
print(t2.round(4))
for k in (1, 2, 3, 4):
    pt, lo, hi = ci(f[f.fill == k], lambda s: s.late, lambda s: ~s.late)
    print(f"   fill {k}: from 08:00 less before {pt * 100:+.2f} points ({lo * 100:+.2f} to {hi * 100:+.2f})")

print("\n== 3. the last top-up of the horses at the cap (4 fills)")
last = f[(f.n >= 4) & (f.fill == 4)]
print(f"   horses at the cap {len(last):,} of {f.groupby(['day'] + K).ngroups:,}; "
      f"last top-up UK time median {last.uk.dt.strftime('%H:%M').sort_values().iloc[len(last) // 2]}, "
      f"from 08:00 {last.late.mean():.1%}; minutes to the off median {last.mins_to_off.median():.0f} "
      f"(10th {last.mins_to_off.quantile(.1):.0f}, 90th {last.mins_to_off.quantile(.9):.0f})")
print("   by UK hour of the last top-up:")
print(last.groupby("uk_hour").apply(lambda g: pd.Series({"horses": len(g), "staked": g.matched.sum(),
                                                       "clv": wclv(g)}), include_groups=False).round(4))
pt, lo, hi = ci(last, lambda s: s.late, lambda s: ~s.late)
print(f"   last top-up from 08:00 less before: {pt * 100:+.2f} points ({lo * 100:+.2f} to {hi * 100:+.2f})")
early3 = f[(f.n >= 4) & (f.fill < 4)]
print(f"   the same horses' fills 1-3: CLV {wclv(early3) * 100:+.2f}% on GBP{early3.matched.sum():,.2f}; "
      f"their fill 4: {wclv(last) * 100:+.2f}% on GBP{last.matched.sum():,.2f}")

print("\n== 4. by day: money from 08:00 UK and its CLV")
t4 = f.groupby("day").apply(lambda g: pd.Series({
    "staked": g.matched.sum(), "late_share": g.loc[g.late, "matched"].sum() / g.matched.sum(),
    "clv_before_8": wclv(g[~g.late]), "clv_from_8": wclv(g[g.late])}), include_groups=False)
print(t4.round(4))
pt, lo, hi = ci(f, lambda s: s.late, lambda s: ~s.late)
print(f"   all fills, from 08:00 less before: {pt * 100:+.2f} points ({lo * 100:+.2f} to {hi * 100:+.2f}); "
      f"money from 08:00 GBP{f.loc[f.late, 'matched'].sum():,.2f} ({f.loc[f.late, 'matched'].sum() / f.matched.sum():.1%})")
print("done")

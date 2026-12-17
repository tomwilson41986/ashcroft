"""Is the fall in CLV from 08:00 UK a clock effect or a time-to-off effect? (model-review-1217, clock-vs-time-to-off;
ledger clock-time-to-off-1217). Read-only, descriptive, 0 rules.

topup-timing-1215 read the clock only: its minutes-to-off column was wrong (the ledger's `off` is HH:MM). Here each
market's scheduled off comes from the day's recorded catalogue (s3 betfair_live/<day>/markets_trader.csv.gz and
markets.csv.gz, market_start_utc); where a market is in neither, the ledger's HH:MM UK on the day (counted).

Window: the live ledgers 22 Nov - 15 Dec 2026 ONLY. 16 Dec on is cutoff-0800-forward-1215's forward window and is not
read here. CLV as topup_timing_1215.py: each fill's price x the horse's settled price / its average matched price /
the BSP, less 1 (the fill's CLV at Betfair's settled price, after non-runners' reductions), stake-weighted; 90%
intervals by race day (bootstrap, seed 7, 10,000 draws).
"""
import io
import os
from zoneinfo import ZoneInfo

import boto3
import numpy as np
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
pd.set_option("display.width", 250)
K = ["market_id", "selection_id"]
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-11-22", "2026-12-15")]
assert max(DAYS) <= "2026-12-15"
rng = np.random.default_rng(7)
UK = ZoneInfo("Europe/London")
BANDS = ["<4h", "4-6h", "6-9h", "9h+"]


def csv(key, **kw):
    try:
        raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(raw), compression="gzip" if key.endswith(".gz") else None, low_memory=False, **kw)


rows, n_cat, n_hhmm = [], 0, 0
for day in DAYS:
    led = csv(f"trading/live/{day}/ledger.csv", dtype={"market_id": str})
    if led.empty:
        print(f"{day}: no data found")
        continue
    for c in ("matched", "avg_price", "bsp", "selection_id"):
        led[c] = pd.to_numeric(led[c], errors="coerce")
    led["t"] = pd.to_datetime(led.ts, utc=True, errors="coerce")
    cat = pd.concat([csv(f"betfair_live/{day}/{n}.csv.gz", dtype={"market_id": str})
                     for n in ("markets_trader", "markets")], ignore_index=True)
    start = {}
    if not cat.empty and "market_start_utc" in cat.columns:
        cat["s"] = pd.to_datetime(cat.market_start_utc, utc=True, errors="coerce")
        start = cat.dropna(subset=["s"]).drop_duplicates("market_id", keep="last").set_index("market_id").s.to_dict()
    st = led[led.event == "settle"].sort_values("t").drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price"]] \
        .rename(columns={"avg_price": "P", "bsp": "B"})
    b = led[(led.event == "back") & (led.matched > 0)].sort_values("t").copy()
    if b.empty:
        continue
    hh = pd.to_datetime(day + " " + b["off"].astype(str), errors="coerce").dt.tz_localize(UK, ambiguous="NaT",
                                                                                         nonexistent="NaT").dt.tz_convert("UTC")
    b["off_t"] = b.market_id.map(start)
    n_cat += int(b.off_t.notna().sum())
    n_hhmm += int((b.off_t.isna() & hh.notna()).sum())
    b["off_t"] = pd.to_datetime(b.off_t.fillna(hh), utc=True)
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["Pm"] = hm.sxp / hm.m
    b = b.drop(columns=["result", "bsp"]).merge(hm[K + ["Pm"]], on=K).merge(st, on=K, how="left")
    ok = b.result.isin(["WINNER", "LOSER"]) & (b.B > 1) & (b.P > 1)
    b["clv"] = np.where(ok, b.avg_price * b.P / b.Pm / b.B - 1, np.nan)
    b = b.sort_values("t")
    b["fill"] = b.groupby(K).cumcount() + 1
    b["kind"] = np.where(b.fill == 1, "first back", "top-up")
    uk = b.t.dt.tz_convert(UK)
    b["late"] = uk.dt.hour >= 8
    b["hours"] = (b.off_t - b.t).dt.total_seconds() / 3600
    b["band"] = pd.cut(b.hours, [-np.inf, 4, 6, 9, np.inf], labels=BANDS, right=False).astype(str)
    b["evening"] = b.off_t.dt.tz_convert(UK).dt.hour >= 17
    b["day"] = day
    rows.append(b[["day"] + K + ["fill", "kind", "late", "hours", "band", "evening", "matched", "clv"]])

f = pd.concat(rows, ignore_index=True)
f = f[f.fill <= 4]
print(f"\n{f.day.nunique()} days ({f.day.min()} .. {f.day.max()}), {len(f):,} fills, GBP{f.matched.sum():,.2f}; "
      f"off from the catalogue on {n_cat:,} fills, from the ledger's HH:MM on {n_hhmm:,}; hours to the off missing on "
      f"{int(f.hours.isna().sum())}; median {f.hours.median():.1f} h (10th {f.hours.quantile(.1):.1f}, 90th {f.hours.quantile(.9):.1f})")
f = f[f.hours.notna()]


def wclv(g):
    g = g[g.clv.notna()]
    return np.nan if g.matched.sum() == 0 else (g.clv * g.matched).sum() / g.matched.sum()


days = f.day.unique()
draws = [rng.choice(days, len(days)) for _ in range(10000)]


def table(g, keys):
    """Stake, fills and CLV by `keys`, with a 90% day-bootstrap interval of each cell's CLV."""
    g = g[g.clv.notna()].copy()
    g["w"] = g.matched
    g["wc"] = g.matched * g.clv
    by = g.groupby(["day"] + keys, observed=True)[["w", "wc"]].sum().reset_index()
    out = g.groupby(keys, observed=True).agg(fills=("w", "size"), staked=("w", "sum"), wc=("wc", "sum"))
    out["clv"] = out.wc / out.staked
    piv_w = by.pivot_table(index="day", columns=keys, values="w", aggfunc="sum", fill_value=0.0).reindex(days, fill_value=0.0)
    piv_c = by.pivot_table(index="day", columns=keys, values="wc", aggfunc="sum", fill_value=0.0).reindex(days, fill_value=0.0)
    pos = {d: i for i, d in enumerate(days)}
    W, C = piv_w.to_numpy(), piv_c.to_numpy()
    sims = np.empty((len(draws), W.shape[1]))
    for i, s in enumerate(draws):
        ix = [pos[d] for d in s]
        w = W[ix].sum(axis=0)
        sims[i] = np.where(w > 0, C[ix].sum(axis=0) / np.where(w > 0, w, 1), np.nan)
    lo, hi = np.nanpercentile(sims, 5, axis=0), np.nanpercentile(sims, 95, axis=0)
    ci = pd.DataFrame({"lo": lo, "hi": hi}, index=piv_w.columns)
    out = out.join(ci)
    return out.drop(columns="wc").round({"staked": 2, "clv": 4, "lo": 4, "hi": 4})


def diff(g, a, b_):
    by = {d: g[g.day == d] for d in days}

    def one(s):
        x = pd.concat([by[d] for d in s])
        return wclv(x[a(x)]) - wclv(x[b_(x)])
    pt = one(days)
    sims = [one(s) for s in draws[:4000]]
    return pt, np.nanpercentile(sims, 5), np.nanpercentile(sims, 95)


f["band"] = pd.Categorical(f.band, BANDS, ordered=True)
print("\n== 1. clock (from 08:00 UK) x hours to the off, all fills")
print(table(f, ["late", "band"]))
print("\n== 2. the same by first back / top-up")
print(table(f, ["kind", "late", "band"]))
print("\n== 3. hours to the off alone, and the clock alone")
print(table(f, ["band"]))
print(table(f, ["late"]))
print("\n== 4. within each hours-to-off band: from 08:00 less before 08:00 (points of CLV)")
for bnd in BANDS:
    g = f[f.band == bnd]
    if g[g.late].matched.sum() < 200 or g[~g.late].matched.sum() < 200:
        print(f"   {bnd}: under GBP200 on one side (before GBP{g[~g.late].matched.sum():,.0f}, from 08:00 GBP{g[g.late].matched.sum():,.0f}): not read")
        continue
    pt, lo, hi = diff(g, lambda s: s.late, lambda s: ~s.late)
    print(f"   {bnd}: {pt * 100:+.2f} ({lo * 100:+.2f} to {hi * 100:+.2f}); before GBP{g[~g.late].matched.sum():,.0f}, from 08:00 GBP{g[g.late].matched.sum():,.0f}")
print("\n== 5. within each side of the clock: 9h+ less under 6h (points of CLV)")
for late, name in ((False, "before 08:00"), (True, "from 08:00")):
    g = f[f.late == late]
    a, b_ = (lambda s: s.band == "9h+"), (lambda s: s.band.isin(["<4h", "4-6h"]))
    if g[a(g)].matched.sum() < 200 or g[b_(g)].matched.sum() < 200:
        print(f"   {name}: under GBP200 on one side: not read")
        continue
    pt, lo, hi = diff(g, a, b_)
    print(f"   {name}: {pt * 100:+.2f} ({lo * 100:+.2f} to {hi * 100:+.2f})")
print("\n== 6. afternoon against evening meetings (off from 17:00 UK), by the clock")
print(table(f, ["evening", "late"]))
print(table(f, ["evening", "kind", "late"]))
for ev, name in ((False, "afternoon"), (True, "evening")):
    g = f[f.evening == ev]
    if g[g.late].matched.sum() < 200 or g[~g.late].matched.sum() < 200:
        print(f"   {name}: under GBP200 on one side: not read")
        continue
    pt, lo, hi = diff(g, lambda s: s.late, lambda s: ~s.late)
    print(f"   {name} meetings, from 08:00 less before: {pt * 100:+.2f} ({lo * 100:+.2f} to {hi * 100:+.2f}); money from 08:00 GBP{g[g.late].matched.sum():,.0f}")
pt, lo, hi = diff(f, lambda s: s.late, lambda s: ~s.late)
print(f"\nall fills, from 08:00 less before: {pt * 100:+.2f} ({lo * 100:+.2f} to {hi * 100:+.2f}) (topup-timing-1215 read -6.29 on 22 Nov - 14 Dec)")
print("done")

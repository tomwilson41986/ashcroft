"""The account's risk by book (model-review-1217, account-risk-budget; ledger account-risk-1217). Read-only, report
only: no rule, no stake changes.

Daily settled P&L of each live book from its own S3 record, every figure computed here:
  horse      trading/live/<day>/summary.json settled_pnl (after commission); the ledger's settle rows give the gross
             and its commission rows the commission (for the Expert Fee reading)
  gh_sp_lay  sources/greyhound/sp_lay/live/<day>/status.json settled_net (the greyhound lay at the SP)
  gh_early   sources/greyhound/early_lay/live/<day>/status.json locked_pnl (the greyhound early lay)
  morning    morning/live/<day>/ledger.csv, the sum of pnl (the morning models, live from 15 Dec)
Days 30 Sep - 16 Dec 2026 are scanned; the risk table is read on 21 Nov - 16 Dec (the days the greyhound lay at the SP
has a live record are printed). Mean, sd, daily Sharpe (mean / sd), correlation with the horse book, and the account's
day sd with the greyhound SP lay at 100 / 50 / 25 / 0% of its stakes (its daily P&L scaled; arithmetic on these days,
not a forecast). Then research/expert_fee.weekly_fees on the weeks (Monday to Sunday), horse only against all books,
both band readings: the other books' settled P&L is taken as gross with no commission, as
expert_fee_projection_1109.py did.
"""
import io
import json
import os
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research import expert_fee as ef  # noqa: E402

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-09-30", "2026-12-16")]
FROM = "2026-11-21"
rng = np.random.default_rng(7)


def get(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:  # noqa: BLE001
        return None


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


rows = []
for day in DAYS:
    r = {"day": day, "horse": np.nan, "horse_gross": np.nan, "horse_comm": np.nan, "gh_sp_lay": np.nan,
         "gh_early": np.nan, "morning": np.nan}
    raw = get(f"trading/live/{day}/summary.json")
    if raw:
        j = json.loads(raw)
        if j.get("mode") == "live":
            r["horse"] = num(j.get("settled_pnl"))
    raw = get(f"trading/live/{day}/ledger.csv")
    if raw and np.isfinite(r["horse"]):
        led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
        for c in ("pnl", "commission"):
            led[c] = pd.to_numeric(led[c], errors="coerce") if c in led.columns else np.nan
        led["t"] = pd.to_datetime(led.ts, utc=True, errors="coerce")
        st = led[led.event == "settle"].sort_values("t").drop_duplicates(["market_id", "selection_id"], keep="last")
        r["horse_gross"] = float(st.pnl.sum())
        cm = led[led.event == "commission"].sort_values("t").drop_duplicates("market_id", keep="last")
        r["horse_comm"] = float(cm.commission.sum())
    raw = get(f"sources/greyhound/sp_lay/live/{day}/status.json")
    if raw:
        j = json.loads(raw)
        if j.get("mode") == "live":
            r["gh_sp_lay"] = num(j.get("settled_net"))
            r["gh_open"] = num(j.get("open_liability"))
    raw = get(f"sources/greyhound/early_lay/live/{day}/status.json")
    if raw:
        j = json.loads(raw)
        if j.get("mode") == "live":
            r["gh_early"] = num(j.get("locked_pnl"))
    raw = get(f"morning/live/{day}/ledger.csv")
    if raw:
        m = pd.read_csv(io.BytesIO(raw), low_memory=False)
        if "pnl" in m.columns and "mode" in m.columns:
            m = m[m["mode"].astype(str) == "live"]
            r["morning"] = float(pd.to_numeric(m.pnl, errors="coerce").sum()) if len(m) else np.nan
            r["morning_rows_with_pnl"] = int(pd.to_numeric(m.pnl, errors="coerce").notna().sum())
    rows.append(r)

D = pd.DataFrame(rows)
print("== the daily series (GBP; blank = no live record that day)")
print(D.round(2).to_string(index=False))
print(f"\nhorse summary (after commission) against its ledger's gross less commission: "
      f"sum GBP{D.horse.sum():,.2f} against GBP{(D.horse_gross - D.horse_comm).sum():,.2f} over {int(D.horse.notna().sum())} days")
if "gh_open" in D.columns and (D.gh_open.fillna(0) > 0).any():
    print("greyhound SP lay days whose status still showed open liability at its last write (settled_net may be short):",
          D.loc[D.gh_open.fillna(0) > 0, ["day", "gh_open", "gh_sp_lay"]].to_dict("records"))
if "morning_rows_with_pnl" in D.columns:
    print("morning models: ledger rows carrying a pnl by day:",
          D.loc[D.morning.notna(), ["day", "morning", "morning_rows_with_pnl"]].to_dict("records"))

W = D[(D.day >= FROM) & D.horse.notna()].copy()
books = ["horse", "gh_sp_lay", "gh_early", "morning"]
print(f"\n== risk by book, {W.day.min()} .. {W.day.max()}: {len(W)} days with a horse record")
out = []
for b in books:
    x = W[b].dropna()
    if len(x) < 3:
        out.append({"book": b, "days": len(x)})
        continue
    xb = x.to_numpy()
    idx = rng.integers(0, len(xb), (10000, len(xb)))
    sds = xb[idx].std(axis=1, ddof=1)
    out.append({"book": b, "days": len(x), "sum": x.sum(), "mean": x.mean(), "sd": x.std(ddof=1),
                "sd_lo": np.percentile(sds, 5), "sd_hi": np.percentile(sds, 95),
                "sharpe_daily": x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan,
                "down_days": int((x < 0).sum()), "worst": x.min(), "best": x.max(),
                "corr_with_horse": W[["horse", b]].dropna().corr().iloc[0, 1] if b != "horse" else 1.0})
print(pd.DataFrame(out).round(3).to_string(index=False))

print("\n== the account's day P&L with the greyhound lay at the SP scaled (the other books as they were)")
base = W.horse.fillna(0) + W.gh_early.fillna(0) + W.morning.fillna(0)
g = W.gh_sp_lay.fillna(0)
tab = []
for k in (1.0, 0.5, 0.25, 0.0):
    a = (base + k * g).to_numpy()
    idx = rng.integers(0, len(a), (10000, len(a)))
    sds = a[idx].std(axis=1, ddof=1)
    tab.append({"greyhound_sp_lay_at": f"{k:.0%}", "sum": a.sum(), "mean": a.mean(), "sd": a.std(ddof=1),
                "sd_lo": np.percentile(sds, 5), "sd_hi": np.percentile(sds, 95),
                "sharpe_daily": a.mean() / a.std(ddof=1), "down_days": int((a < 0).sum()), "worst": a.min()})
print(pd.DataFrame(tab).round(3).to_string(index=False))
print(f"   days with a greyhound SP lay record in the window: {int(W.gh_sp_lay.notna().sum())} of {len(W)}; "
      f"the horse book alone: mean GBP{W.horse.mean():.2f}, sd GBP{W.horse.std(ddof=1):.2f}")
cum = (base + g).cumsum()
ch = W.horse.fillna(0).cumsum()
print(f"   largest drawdown (peak to trough of the cumulative): account GBP{(cum - cum.cummax()).min():,.2f}; "
      f"horse book alone GBP{(ch - ch.cummax()).min():,.2f}")

print("\n== the Expert Fee on the weeks (research/expert_fee.py; the repository's reading of the terms, arithmetic only)")
A = D[D.horse.notna()].copy()
A["week"] = pd.to_datetime(A.day).dt.to_period("W-SUN").astype(str)
A["others"] = A.gh_sp_lay.fillna(0) + A.gh_early.fillna(0) + A.morning.fillna(0)
wk = A.groupby("week", as_index=False).agg(days=("day", "nunique"), horse_gross=("horse_gross", "sum"),
                                           commission=("horse_comm", "sum"), others=("others", "sum"))
wk["all_gross"] = wk.horse_gross + wk.others
print(wk.round(2).to_string(index=False))
for name, col in (("horse only", "horse_gross"), ("all books", "all_gross")):
    w = wk.rename(columns={col: "gross"})[["week", "gross", "commission"]]
    for band in ("week", "excess"):
        f = ef.weekly_fees(w, band=band)
        p = ef.project(w, 52, band=band)
        print(f"   {name}, band '{band}': record gross GBP{w.gross.sum():,.2f} over {len(w)} weeks (weekly sd "
              f"GBP{w.gross.std(ddof=1):,.2f}, losing weeks {int((w.gross < 0).sum())}); fee on the record "
              f"GBP{f.fee.sum():,.2f}; carried forward 52 weeks at the mean week: first fee week {p.get('first_fee_week')}, "
              f"fee GBP{p.get('projected_fee')}, kept GBP{p.get('projected_kept')} of gross GBP{p.get('projected_gross')}")
print("   (the other books' weeks before their first live day are 0; the US bettor and any deposit or withdrawal are not read)")
print("done")

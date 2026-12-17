"""What cutting the weak money does to the day's spread (model-review-1217, variance-read-of-cuts; ledger
variance-cuts-1217). Read-only, descriptive, 0 rules: nothing is adopted from it.

Every earlier test of these cuts read pounds a day only. Here, on the trader's REAL fills (s3
trading/live/<day>/ledger.csv, constructed as topup_real_fills_1207.py: a fill's CLV at the horse's settled price),
each arm is read on the day's spread as well as its mean. Windows are fixed so that no registered forward window is
read: the top-up arms stop at 7 Dec (topup-cap2-forward-1207 runs from 8 Dec), the 08:00 arm stops at 15 Dec
(cutoff-0800-forward-1215 runs from 16 Dec).

  A. 10 Oct - 7 Dec:  live; cap 2 (at most 2 top-ups a horse); top-up edge >= 5% (a top-up kept only when the
                      ledger's expected CLV at its placing was at least 5%); both together
  B. 22 Nov - 15 Dec: live; nothing from 08:00 UK (every fill at or after 08:00 dropped, first backs too); and top-ups only
                      dropped from 08:00

Per arm per day: stake; the SP-lay liability (matched x (price - 1)); locked = stake x CLV at the settled price, less 2%
of each market's positive net; settled = the result as Betfair settled it, a horse's back profit shared over its fills
by stake at each fill's price, its lay profit by each fill's liability, less 2% of each market's positive net (a fill
dropped takes its own lay with it). Read: the mean difference a day against live with a 90% day-bootstrap interval
(seed 7, 10,000 draws) against the non-inferiority margin FIXED before the run at -GBP5 a day; the ratio of the daily
sd to live's with its interval; the worst day; turnover. A dropped fill's money is not redeployed (a subset test).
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
COMMISSION = 0.02
MARGIN = -5.0                       # GBP a day, fixed before the run
WIN_A = ("2026-10-10", "2026-12-07")
WIN_B = ("2026-11-22", "2026-12-15")
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range(WIN_A[0], WIN_B[1])]
assert max(DAYS) <= "2026-12-15"
rng = np.random.default_rng(7)

frames, missing = [], []
for day in DAYS:
    try:
        raw = s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/ledger.csv")["Body"].read()
    except Exception:  # noqa: BLE001
        missing.append(day)
        continue
    d = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
    for c in ("matched", "avg_price", "bsp", "selection_id", "edge", "pnl_back", "pnl_lay"):
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    d["t"] = pd.to_datetime(d.ts, utc=True, errors="coerce")
    b = d[(d.event == "back") & (d.matched > 0)].copy()
    if b.empty:
        missing.append(day)
        continue
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["matched_price"] = hm.sxp / hm.m
    st = d[d.event == "settle"].sort_values("t").drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price", "pnl_back", "pnl_lay"]] \
        .rename(columns={"avg_price": "settled_price", "pnl_back": "h_back", "pnl_lay": "h_lay"})
    b = b.drop(columns=[c for c in ("result", "bsp", "clv", "pnl_back", "pnl_lay") if c in b.columns]).merge(
        hm[K + ["matched_price", "m"]], on=K).merge(st, on=K, how="left")
    b["ok"] = b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1) & (b.settled_price > 1)
    b["price_s"] = b.avg_price * b.settled_price / b.matched_price
    b["clv"] = np.where(b["ok"], b.price_s / b.bsp - 1, np.nan)
    b["day"] = day
    frames.append(b)
f = pd.concat(frames, ignore_index=True)
n0 = len(f)
f = f[f["ok"]].copy()
print(f"days with a ledger {f.day.nunique()} of {len(DAYS)}; missing or no backs: {missing}; matched backs {n0:,}, "
      f"scored {len(f):,} (dropped {n0 - len(f):,}: not settled WINNER/LOSER, no BSP or no settled price)")
f = f.sort_values(["day", "market_id", "selection_id", "t"], kind="stable").reset_index(drop=True)
g = f.groupby(["day"] + K, sort=False)
f["fill_no"] = g.cumcount()                       # 0 = the first back
f["first"] = f.fill_no == 0
f["late"] = f.t.dt.tz_convert("Europe/London").dt.hour >= 8
f["locked"] = f.matched * f.clv
f["liab"] = f.matched * (f.avg_price - 1)
# the settled result shared over the horse's fills: the back by stake at each fill's settled price, the lay by liability
f["back_i"] = np.where(f.result == "WINNER", f.matched * (f.price_s - 1), -f.matched)
f["lay_i"] = f.h_lay.fillna(0) * f.liab / g["liab"].transform("sum")
f["settled_i"] = f.back_i + f.lay_i
chk = f.groupby(["day"] + K).agg(a=("back_i", "sum"), hb=("h_back", "first"))
print(f"check: the fills' shared back profit against Betfair's settled back profit, sum GBP{chk.a.sum():,.2f} against "
      f"GBP{chk.hb.sum():,.2f} (horses with a settled figure {int(chk.hb.notna().sum()):,} of {len(chk):,})")
print(f"top-ups carrying an expected CLV (edge): {int(f.loc[~f['first'], 'edge'].notna().sum()):,} of {int((~f['first']).sum()):,}")


def daily(k, days):
    out = {}
    for col in ("locked", "settled_i"):
        m = k.groupby(["day", "market_id"])[col].sum()
        out[col] = (m - COMMISSION * m.clip(lower=0)).groupby(level=0).sum().reindex(days).fillna(0.0).to_numpy()
    out["stake"] = k.groupby("day").matched.sum().reindex(days).fillna(0.0).to_numpy()
    out["liab"] = k.groupby("day").liab.sum().reindex(days).fillna(0.0).to_numpy()
    return out


def read(title, win, arms):
    w = f[(f.day >= win[0]) & (f.day <= win[1])]
    days = sorted(w.day.unique())
    idx = rng.integers(0, len(days), (10000, len(days)))
    base = daily(w, days)
    print(f"\n== {title}: {days[0]} .. {days[-1]}, {len(days)} days, {len(w):,} fills, GBP{w.matched.sum():,.2f}")
    rows = []
    for name, keep in arms(w).items():
        a = daily(w[keep], days)
        for col, lab in (("locked", "CLV x stake"), ("settled_i", "settled")):
            x, y = base[col], a[col]
            dd = y - x
            dm = dd[idx].mean(axis=1)
            sx, sy = x[idx].std(axis=1, ddof=1), y[idx].std(axis=1, ddof=1)
            ratio = sy / sx
            lo, hi = np.percentile(dm, [5, 95])
            rows.append({"arm": name, "read": lab, "stake_a_day": a["stake"].mean(),
                         "turnover_vs_live": a["stake"].sum() / base["stake"].sum(),
                         "lay_liab_a_day": a["liab"].mean(), "mean": y.mean(), "sd": y.std(ddof=1),
                         "sharpe": y.mean() / y.std(ddof=1), "worst": y.min(), "down_days": int((y < 0).sum()),
                         "diff": dd.mean(), "diff_lo": lo, "diff_hi": hi,
                         "non_inferior": "live" if name == "live" else ("yes" if lo > MARGIN else "no"),
                         "sd_ratio": y.std(ddof=1) / x.std(ddof=1), "sd_ratio_lo": np.percentile(ratio, 5),
                         "sd_ratio_hi": np.percentile(ratio, 95)})
    t = pd.DataFrame(rows)
    for lab in ("CLV x stake", "settled"):
        print(f"-- read on {lab} (GBP a day, after 2% of each market's positive net); margin {MARGIN:+.0f} a day")
        print(t[t["read"] == lab].drop(columns="read").round(
            {"stake_a_day": 0, "turnover_vs_live": 3, "lay_liab_a_day": 0, "mean": 2, "sd": 2, "sharpe": 3, "worst": 2,
             "diff": 2, "diff_lo": 2, "diff_hi": 2, "sd_ratio": 3, "sd_ratio_lo": 3, "sd_ratio_hi": 3}).to_string(index=False))


def arms_a(w):
    tu = ~w["first"]
    cap2 = w.fill_no <= 2
    edge5 = w["first"] | (tu & (w.edge >= 0.05))
    return {"live": pd.Series(True, index=w.index), "cap 2 top-ups": cap2, "top-up edge >= 5%": edge5,
            "cap 2 and edge >= 5%": cap2 & edge5}


def arms_b(w):
    return {"live": pd.Series(True, index=w.index), "nothing from 08:00 UK": ~w.late,
            "no top-ups from 08:00 UK": w["first"] | ~w.late}


read("A. the top-up cuts", WIN_A, arms_a)
read("B. the 08:00 cut", WIN_B, arms_b)
print("\n(non_inferior = the 90% interval's lower end of the mean difference is above the margin; a subset test: the "
      "dropped money is not redeployed; descriptive, nothing adopted)")
print("done")

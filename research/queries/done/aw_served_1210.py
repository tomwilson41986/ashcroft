"""aw-served-1210 (read-only, descriptive): the all-weather correction's first three live days (8-10 Dec 2026, serve-aw-member-1207)
against the days before it. From trading/live/<day>/ledger.csv: the backs at the all-weather venues, first backs and
top-ups apart, their stake and CLV at the settled price against the Betfair SP; from predictions/<day>.csv the factors.
The trader writes no line for a runner the guard turns away (trading/strategy.py plan_race leaves it out), so refusals
are read as the change in the all-weather backs, not counted directly."""
import io
import os

import boto3
import numpy as np
import pandas as pd

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
K = ["market_id", "selection_id"]
AW = ("chelmsford", "kempton", "wolverhampton", "southwell", "lingfield", "newcastle", "dundalk")
DAYS = [f"2026-11-{d}" for d in range(22, 31)] + [f"2026-12-{d:02d}" for d in range(1, 11)]
pd.set_option("display.width", 250)


def get(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:
        return None


rows = []
for day in DAYS:
    raw = get(f"trading/live/{day}/ledger.csv")
    if raw is None:
        print(f"{day}: no ledger")
        continue
    d = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
    for c in ["matched", "avg_price", "bsp", "clv", "selection_id"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["aw"] = d["venue"].astype(str).str.lower().str.startswith(AW)
    b = d[(d.event == "back") & (d.matched > 0)].sort_values("ts").copy()
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["mp"] = hm.sxp / hm.m
    st = d[d.event == "settle"].drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price"]] \
        .rename(columns={"avg_price": "sp_"})
    b = b.drop(columns=["result", "bsp", "clv"], errors="ignore").merge(hm[K + ["mp"]], on=K).merge(st, on=K, how="left")
    ok = b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1)
    b["clv"] = np.where(ok, b.avg_price * b.sp_ / b.mp / b.bsp - 1, np.nan)
    b["first"] = ~b.duplicated(K)
    s = b[ok]
    for aw in (True, False):
        for kind, g in (("first back", s[s["first"] & (s.aw == aw)]), ("top-up", s[~s["first"] & (s.aw == aw)])):
            rows.append({"day": day, "aw": "all-weather" if aw else "turf/jumps", "kind": kind, "orders": len(g),
                         "horses": g.groupby(K).ngroups, "staked": g.matched.sum(),
                         "clv": (g.matched * g.clv).sum() / g.matched.sum() if len(g) else np.nan})
t = pd.DataFrame(rows)
print("== backs by day, all-weather venues vs the rest (CLV at the settled price against the Betfair SP)")
print(t.pivot_table(index="day", columns=["aw", "kind"], values=["staked", "clv"]).round(3).to_string())
a = t[t.aw == "all-weather"].groupby("day").apply(lambda g: pd.Series({
    "horses": g.horses.sum(), "staked": g.staked.sum(),
    "clv": (g.staked * g.clv.fillna(0)).sum() / max(g.staked.sum(), 1e-9)}))
print("\n== all-weather, all backs\n" + a.round(4).to_string())
p = get("predictions/2026-12-10.csv")
if p is not None:
    p = pd.read_csv(io.BytesIO(p), low_memory=False)
    if "aw_factor" in p.columns:
        f = pd.to_numeric(p["aw_factor"], errors="coerce")
        on = f.notna() & (f != 1.0)
        print(f"\n10 Dec predictions: {int(on.sum())} of {len(p)} runners corrected; factor median {f[on].median():.3f}, "
              f"10th {f[on].quantile(.1):.3f}, 90th {f[on].quantile(.9):.3f}")
        print(p[on].groupby("venue")["aw_factor"].describe()[["count", "50%", "min", "max"]].round(3).to_string()
              if "venue" in p.columns else "")
    else:
        print("10 Dec predictions carry no aw_factor column")
print("done")

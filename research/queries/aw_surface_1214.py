"""aw-surface-1214 (read-only, descriptive): the live backs' all-weather split by race, not by course (the owner,
14 Dec 2026: "Southwell isn't always all weather"). Every back in trading/live/<day>/ledger.csv, 22 Nov to 13 Dec 2026,
classified two ways: the old course list (Chelmsford, Kempton, Wolverhampton, Southwell, Lingfield, Newcastle, Dundalk)
and research/surface.py (race type, surface, track text, going, from race_results; the day's predictions aw_factor for
a race not yet loaded). Prints the agreement, the races where they differ, and the all-weather CLV both ways."""
import io
import os
import sqlite3
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research import surface as sf

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
K = ["market_id", "selection_id"]
OLD = ("chelmsford", "kempton", "wolverhampton", "southwell", "lingfield", "newcastle", "dundalk")
DAYS = [f"2026-11-{d}" for d in range(22, 31)] + [f"2026-12-{d:02d}" for d in range(1, 14)]
pd.set_option("display.width", 250)


def get(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:
        return None


con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
use = [c for c in ("race_date", "track", "race_time", "race_type", "race_name", "surface_type", "going_description")
       if c in cols]
res = pd.read_sql_query(f"SELECT DISTINCT {', '.join(use)} FROM race_results WHERE race_date >= ? AND race_date <= ?",
                        con, params=(DAYS[0], DAYS[-1]))
print(f"race_results {DAYS[0]}..{DAYS[-1]}: {len(res):,} distinct race rows; columns {use}")
races = sf.race_table(res)
print("races by surface (race_results): " + races["surface"].value_counts().to_dict().__repr__())
mixed = races[races.k_trk.isin(["southwell", "kempton", "lingfield", "newcastle"])]
print("\n== the mixed courses, races by surface and day (race_results)")
print(mixed.pivot_table(index="day", columns=["k_trk", "surface"], values="k_time", aggfunc="count").fillna(0)
      .astype(int).to_string())

rows = []
for day in DAYS:
    raw = get(f"trading/live/{day}/ledger.csv")
    if raw is None:
        print(f"{day}: no ledger")
        continue
    d = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
    for c in ["matched", "avg_price", "bsp", "selection_id"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    praw = get(f"predictions/{day}.csv")
    preds = pd.read_csv(io.BytesIO(praw), low_memory=False, dtype={"market_id": str}) if praw else None
    b = d[(d.event == "back") & (d.matched > 0)].sort_values("ts").copy()
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["mp"] = hm.sxp / hm.m
    st = d[d.event == "settle"].drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price"]] \
        .rename(columns={"avg_price": "sp_"})
    b = b.drop(columns=["result", "bsp"], errors="ignore").merge(hm[K + ["mp"]], on=K).merge(st, on=K, how="left")
    ok = b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1)
    b["clv"] = np.where(ok, b.avg_price * b.sp_ / b.mp / b.bsp - 1, np.nan)
    b["old"] = np.where(b["venue"].astype(str).str.lower().str.startswith(OLD), "aw", "not_aw")
    b["new"] = sf.ledger_surface(b, races, preds, day=day).to_numpy()
    b["day"] = day
    rows.append(b[ok])
f = pd.concat(rows, ignore_index=True)
f["new_aw"] = np.where(f.new == "aw", "aw", np.where(f.new == "unknown", "unknown", "not_aw"))
print(f"\nbacks with a BSP: {len(f):,}, GBP{f.matched.sum():,.2f}, {f.groupby(['day'] + K).ngroups} horse-days")
print("\n== the old course list against the race (backs, GBP)")
print(f.pivot_table(index="old", columns="new", values="matched", aggfunc=["count", "sum"]).fillna(0).round(2)
      .to_string())
diff = f[(f.old == "aw") != (f.new == "aw")]
print("\n== races where the two differ (by day and venue)")
print(diff.groupby(["day", "venue", "new"]).agg(races=("market_id", "nunique"), backs=("matched", "size"),
                                                  staked=("matched", "sum")).round(2).to_string())


def clv(g):
    return pd.Series({"horses": g.groupby(["day"] + K).ngroups, "staked": g.matched.sum(),
                      "clv": (g.matched * g.clv).sum() / g.matched.sum() if len(g) else np.nan})


print("\n== all-weather CLV at the settled price, the old split and the new, by day")
t = pd.concat({"old": f[f.old == "aw"].groupby("day").apply(clv), "new": f[f.new == "aw"].groupby("day").apply(clv)},
              axis=1)
print(t.round(4).to_string())
print("\n== totals\n" + pd.DataFrame({"old": clv(f[f.old == "aw"]), "new": clv(f[f.new == "aw"]),
                                       "new_unknown": clv(f[f.new == "unknown"])}).round(4).to_string())
print("done")

"""aw-served-reading-1209 (ledger, registered 9 Dec 2026): does the live rule, as served with the all-weather
correction from 8 Dec (serve-aw-member-1207), make money on the all-weather?

The owner, 9 Dec 2026 ("yes, register and run ideas 1 and 2"), idea 2 of the all-weather review (aw-betting-approach
workflow, 8 Dec): the correction passed on price error only (aw-confirm-1207); nothing reads whether the rule it feeds
pays on the all-weather. No change is tested; this reads the rule as it runs.

Data: the live trader's own ledger (S3 trading/live/<day>/ledger.csv), the backs at the all-weather venues (Chelmsford,
Kempton, Wolverhampton, Southwell, Lingfield, Newcastle, Dundalk; turf at Lingfield and Newcastle is rare in winter and
counted with them), each fill's CLV at its settled price (after the non-runners' reductions, as the trader settles it)
against the Betfair SP. Window: 8 Dec 2026 to 6 Jan 2027 (every race day with a ledger). Read once, on 7 Jan 2027, by
copying this file into research/queries/ (a scheduled reading). 8 Dec was raced before this line was written (its
aw-served-1208 figure, +6.76%, is known); it stays in, as registered.

Reading (registered): PASS if the stake-weighted CLV of the all-weather backs has its 90% day-bootstrap interval (seed
7, 10,000 draws, the ratio of sums over resampled days) above zero. Else FAIL (not shown to pay). Descriptive beside:
by venue, first backs and top-ups, the settled P&L of the all-weather races, and the same for turf and jumps. Void for
the days after the correction is switched off or refitted, or the live rule's bar, guard, top-up cap or staking
changes inside the window (dropped, and the reading says so).

Amended 14 Dec 2026 (ledger aw-served-reading-1209-amend-1214), before the reading: the all-weather backs are those in
races run on the all-weather (research/surface.py: race type, recorded surface, track text, going, from race_results;
the day's predictions aw_factor for a race not loaded), not every back at the seven courses. The course list counted
jumps races at Newcastle (10 Dec), Lingfield (12 Dec) and Southwell (13 Dec) as all-weather (aw-surface-1214). A back
whose race cannot be classified is left out and counted. The test, the window and the pass rule are unchanged.
"""
import io
import os
import sqlite3
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research import surface as sf  # noqa: E402

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
K = ["market_id", "selection_id"]
# the correction was refitted with the new blend, served after 22 Dec: later days are void (serve-fxhm-1222)
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-12-08", "2026-12-22")]
pd.set_option("display.width", 250)
con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
_cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
_use = [c for c in ("race_date", "track", "race_time", "race_type", "race_name", "surface_type", "going_description")
        if c in _cols]
RACES = sf.race_table(pd.read_sql_query(f"SELECT DISTINCT {', '.join(_use)} FROM race_results WHERE race_date >= ? "
                                        "AND race_date <= ?", con, params=(DAYS[0], DAYS[-1])))


def get(key):
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:
        return None


parts = []
for day in DAYS:
    raw = get(f"trading/live/{day}/ledger.csv")
    if raw is None:
        print(f"{day}: no ledger")
        continue
    d = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
    for c in ["matched", "avg_price", "bsp", "selection_id", "pnl"]:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    praw = get(f"predictions/{day}.csv")
    preds = pd.read_csv(io.BytesIO(praw), low_memory=False) if praw else None
    d["surface"] = sf.ledger_surface(d, RACES, preds, day=day).to_numpy()
    d["aw"] = d["surface"] == "aw"
    b = d[(d.event == "back") & (d.matched > 0)].sort_values("ts").copy()
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["mp"] = hm.sxp / hm.m
    st = d[d.event == "settle"].drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price", "pnl"]] \
        .rename(columns={"avg_price": "sp_", "pnl": "horse_pnl"})
    b = b.drop(columns=["result", "bsp", "pnl"], errors="ignore").merge(hm[K + ["mp"]], on=K).merge(st, on=K, how="left")
    ok = b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1)
    b = b[ok].copy()
    b["clv"] = b.avg_price * b.sp_ / b.mp / b.bsp - 1
    b["locked"] = b.matched * b.clv
    b["kind"] = np.where(~b.duplicated(K), "first back", "top-up")
    b["day"] = day
    parts.append(b[["day", "venue", "surface", "aw", "kind", "market_id", "selection_id", "matched", "locked", "horse_pnl"]])
if not parts:
    print("no data found: no ledger in the window")
    raise SystemExit(0)
f = pd.concat(parts, ignore_index=True)
a = f[f.aw]
by_day = a.groupby("day")[["locked", "matched"]].sum()
clv = by_day.locked.sum() / by_day.matched.sum()
rng = np.random.default_rng(7)
idx = rng.integers(0, len(by_day), size=(10_000, len(by_day)))
L, M = by_day.locked.to_numpy(), by_day.matched.to_numpy()
r = L[idx].sum(1) / M[idx].sum(1)
lo, hi = float(np.quantile(r, 0.05)), float(np.quantile(r, 0.95))
print(f"== the all-weather backs, {len(by_day)} race days {by_day.index.min()}..{by_day.index.max()}: "
      f"GBP{M.sum():,.2f} staked, CLV {clv:+.4f} (90% {lo:+.4f} to {hi:+.4f}); reading: {'PASS' if lo > 0 else 'FAIL'}")
horse = a.drop_duplicates(K)
print(f"settled P&L of the all-weather horses (before commission, beside): GBP{horse.horse_pnl.sum():,.2f}")
for col in ("venue", "kind"):
    g = a.groupby(col)[["matched", "locked"]].sum()
    g["clv"] = g.locked / g.matched
    print(g.round(4).to_string())
u = f[f.surface == "unknown"]
print(f"backs whose race could not be classified, left out: {len(u)}, GBP{u.matched.sum():,.2f}")
t = f[~f.aw & (f.surface != "unknown")]
print(f"turf and jumps beside: GBP{t.matched.sum():,.2f} staked, CLV {t.locked.sum() / max(t.matched.sum(), 1e-9):+.4f}")
print(by_day.assign(clv=by_day.locked / by_day.matched).round(4).to_string())

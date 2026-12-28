"""live-aw-guard-1207 (ledger, registered before its run): the stricter all-weather guard on the live record.

The owner, 7 Dec 2026: "test the stricter all-weather guard on the live record". From the predictions of 8 Dec the
all-weather price is corrected (serve-aw-member-1207: the level x the fitted member, factors about 1.06-1.10), and the
trader's guard (never back under our predicted BFSP, min_move 0) reads that price: fewer all-weather backs pass.
This replays only that guard on the trader's REAL fills of 10 Oct-6 Dec 2026, as research/queries/done/
topup_real_fills_1207.py scores them (each fill's CLV at the settled price; a day's score the sum over markets of
stake x CLV less 2% of each market's positive net).

Each live all-weather runner's factor is rebuilt by the served code (model/aw_member.py card_inputs and factors, the
fitted member in data/models/aw_member/) on race_results from 2018 to 6 Dec 2026 (the card day's inputs read earlier
days only), with the price from that morning's predictions/<day>.csv. Note: this reads the race results of Apr-Sep
2026 (the locked holdout's period) as horse histories, as the live predictions do every morning; no model is
evaluated on the holdout, only the live fills from 10 Oct. A runner with no rebuilt factor (no race_results row for
its day, or no match) keeps its fills and is counted.

    G1  a fill on an all-weather runner is dropped when its price is under the corrected price (each fill judged at
        its own price, as the guard judges each order)
    G2  as G1, and a horse whose first back is dropped loses its later fills too (the conservative reading)

Reading (registered): a rule is reported as an improvement only if its paired difference against the live record in
GBP a day has its 90% day-bootstrap interval (seed 7, 10,000 draws) above zero on the whole window and on the last 30
days, and the deflated Sharpe of the daily difference is at least 0.95 with every horse-racing rule in the ledger
counted; a rule with its interval below zero on the whole window is reported as a cost. Descriptive beside: the
dropped fills' stake and CLV, by track and by first back against top-up. The guard is already served; this says
whether the record supports it, not whether to serve it.
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk.trials import count_rules  # noqa: E402
from model import aw_member as am  # noqa: E402
from research.overfit import dsr_check  # noqa: E402

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
K = ["market_id", "selection_id"]
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-10-10", "2026-12-06")]
COMMISSION = 0.02
META = "data/models/aw_member/aw_member_meta.json"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
rng = np.random.default_rng(7)


def say(*a):
    print(*a, flush=True)


def hhmm(v):
    """Any of 1:35, 1.35, 13:35, 13:35:00, 2026-12-01 13:35:00 -> 1:35 (12-hour, as the cards write it)."""
    import re
    m = re.search(r"(\d{1,2})[:.](\d{2})(?!\d*-)", str(v).strip()[-8:] if " " in str(v).strip() else str(v).strip())
    if not m:
        return str(v).strip()
    return f"{int(m.group(1)) % 12 or 12}:{int(m.group(2)):02d}"


def name(v):
    """Lower case, the country suffix '(IRE)' and punctuation dropped."""
    import re
    s = re.sub(r"\([a-z]{2,3}\)", "", str(v).lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", "", s).split())


# ------------------------------------------------------------------------- the factors, rebuilt by the served code
booster, meta = am.load(META)
con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
use = [c for c in am.HIST_COLS if c in cols]
fr = pd.read_sql_query(f"SELECT {', '.join(use)} FROM race_results WHERE race_date >= '2018-01-01' AND race_date <= ?",
                       con, params=(DAYS[-1],))
con.close()
fr["race_date"] = fr["race_date"].astype(str).str[:10]
mask = fr["race_date"].isin(DAYS).to_numpy()
say(f"race_results 2018 to {DAYS[-1]}: {len(fr):,} rows; live-window rows {int(mask.sum()):,} on "
    f"{fr.loc[mask, 'race_date'].nunique()} days")
inp = am.card_inputs(fr, mask, meta, db=None)
say(f"inputs built for {len(inp):,} runners; all-weather {int((inp['code'] == 'aw').sum()):,}")
inp["k_trk"], inp["k_time"], inp["k_name"] = am.norm_track(inp["track"]), inp["race_time"].map(hhmm), inp["horse_name"].map(name)

preds, ledgers, missing = [], [], []
for day in DAYS:
    try:
        p = pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=f"predictions/{day}.csv")["Body"].read()),
                        dtype={"race_time": str, "market_id": str})
        p["day"] = day
        preds.append(p)
    except Exception as exc:  # noqa: BLE001
        missing.append(f"predictions {day} ({type(exc).__name__})")
    try:
        d = pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/ledger.csv")["Body"].read()),
                        low_memory=False, dtype={"market_id": str})
        d["day"] = day
        ledgers.append(d)
    except Exception as exc:  # noqa: BLE001
        missing.append(f"ledger {day} ({type(exc).__name__})")
say(f"missing: {missing}")
P = pd.concat(preds, ignore_index=True)
P["selection_id"] = pd.to_numeric(P["selection_id"], errors="coerce")
P["k_trk"], P["k_time"], P["k_name"] = am.norm_track(P["venue"]), P["race_time"].map(hhmm), P["runner_name"].map(name)
P["race"] = P["day"] + "|" + P["k_trk"] + "|" + P["k_time"]
P["nrun"] = P.groupby("race")["runner_name"].transform("size")
say("\nsamples, predictions: " + P[["day", "venue", "race_time", "runner_name"]].head(4).to_string(index=False))
d0 = P["day"].iloc[0]
say("samples, race_results the same day: " + inp[inp["race_date"] == d0][["race_date", "track", "race_time", "horse_name"]]
    .head(4).to_string(index=False))
for keys in (["day", "k_trk", "k_time", "k_name"], ["day", "k_trk", "k_name"], ["day", "k_name"]):
    a = set(map(tuple, P[keys].to_numpy()))
    bb = set(map(tuple, inp.rename(columns={"race_date": "day"})[keys].to_numpy()))
    say(f"   match rate on {keys}: {len(a & bb) / max(len(a), 1):.3f} of {len(a):,}")
M = P.merge(inp.drop(columns=["track", "race_time", "horse_name"]).rename(columns={"race_date": "day"}),
            on=["day", "k_trk", "k_time", "k_name"], how="left")
JK = ["day", "k_trk", "k_time", "k_name"]                      # amendment 2: the trader's own keys, not Betfair ids
M = M.drop_duplicates(JK)
rate = M["code"].notna().mean()
say(f"matched {rate:.3f} of the predictions runners (amendment 3: reported, not a gate; non-runners and days without "
    f"results have no row)")
say("by day, predictions runners matched:\n" + M.groupby("day")["code"].apply(lambda s: f"{s.notna().mean():.3f} of {len(s)}")
    .to_string())
aw_card = M["code"] == "aw"
say(f"predictions runners {len(M):,}; matched to an input row {int(M['code'].notna().sum()):,}; all-weather "
    f"{int(aw_card.sum()):,}; all-weather by day matched/unmatched at AW venues: "
    f"{int((M['k_trk'].isin(['chelmsfordcity', 'kempton', 'wolverhampton', 'dundalk']) & M['code'].isna()).sum())} "
    f"unmatched at the all-weather-only venues")
M["predicted_bfsp"] = pd.to_numeric(M["predicted_bfsp"], errors="coerce")
X = M.set_index(M.index)
fac = am.factors(X.assign(code=X["code"].fillna("?")), X["predicted_bfsp"], booster, meta)
M["aw_factor"] = fac.to_numpy()
M["corrected"] = M["predicted_bfsp"] * M["aw_factor"]
say(f"factors on the all-weather: median {M.loc[aw_card, 'aw_factor'].median():.3f}, 10th {M.loc[aw_card, 'aw_factor'].quantile(.1):.3f}, "
    f"90th {M.loc[aw_card, 'aw_factor'].quantile(.9):.3f}")

# --------------------------------------------------------------------------------------------------- the fills
f = pd.concat(ledgers, ignore_index=True)
for c in ["matched", "avg_price", "bsp", "selection_id"]:
    f[c] = pd.to_numeric(f[c], errors="coerce")
f["t"] = pd.to_datetime(f["ts"], utc=True, errors="coerce")
st = f[f.event == "settle"].drop_duplicates(["day"] + K, keep="last")[["day"] + K + ["result", "bsp", "avg_price"]] \
    .rename(columns={"avg_price": "settled_price"})
b = f[(f.event == "back") & (f.matched > 0)].sort_values("t").copy()
b["sxp"] = b.matched * b.avg_price
hm = b.groupby(["day"] + K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
hm["matched_price"] = hm.sxp / hm.m
b = b.drop(columns=["result", "bsp"]).merge(hm[["day"] + K + ["matched_price"]], on=["day"] + K) \
    .merge(st, on=["day"] + K, how="left")
b = b[b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1) & (b.settled_price > 1)].copy()
b["clv"] = b.avg_price * b.settled_price / b.matched_price / b.bsp - 1
b["locked"] = b.matched * b.clv
b = b.sort_values(["day", "market_id", "selection_id", "t"], kind="stable").reset_index(drop=True)
b["first"] = ~b.duplicated(["day"] + K)
# the fill's race and runner as the trader's ledger writes them: venue, the off (UTC) in UK time, the runner's name
off = pd.to_datetime(b["off"], utc=True, errors="coerce").dt.tz_convert("Europe/London")
b["k_trk"] = am.norm_track(b["venue"])
b["k_time"] = off.dt.strftime("%H:%M").map(hhmm)
b["k_name"] = b["runner"].map(name)
say("\nsamples, fills: " + b[["day", "venue", "off", "runner", "k_trk", "k_time", "k_name"]].head(3).to_string(index=False))
b = b.merge(M[JK + ["code", "aw_factor", "corrected"]], on=JK, how="left")
awv = b["k_trk"].isin(["chelmsfordcity", "kempton", "wolverhampton", "dundalk", "lingfield", "newcastle", "southwell"])
fill_rate = b["code"].notna().mean()
aw_rate = b.loc[awv, "code"].notna().mean() if awv.any() else float("nan")
say(f"fills matched to a priced runner with inputs: {fill_rate:.3f} of {len(b):,}; at the all-weather venues "
    f"{aw_rate:.3f} of {int(awv.sum()):,}")
say("by day, fills at the all-weather venues matched:\n" + b[awv].groupby("day")["code"].apply(
    lambda s: f"{s.notna().mean():.3f} of {len(s)}").to_string())
if not aw_rate >= 0.9:
    say("no data found: under 90% of the fills at the all-weather venues matched; nothing is scored")
    raise SystemExit(0)
b["aw"] = b["code"] == "aw"
b["refused"] = b["aw"] & (b["avg_price"] < b["corrected"] - 1e-9)
first_refused = b[b["first"] & b["refused"]].set_index(["day"] + K).index
b["horse_dropped"] = pd.MultiIndex.from_frame(b[["day"] + K]).isin(first_refused)
say(f"scored fills {len(b):,}; on all-weather runners {int(b['aw'].sum()):,} (GBP{b.loc[b['aw'], 'matched'].sum():,.0f}); "
    f"refused by the stricter guard (G1) {int(b['refused'].sum()):,} (GBP{b.loc[b['refused'], 'matched'].sum():,.0f}); "
    f"fills at the all-weather-only venues with no rebuilt factor: "
    f"{int((b['k_trk'].isin(['chelmsfordcity', 'kempton', 'wolverhampton', 'dundalk']) & b['code'].isna()).sum())}")

DAYS_SCORED = sorted(b["day"].unique())
LAST30 = DAYS_SCORED[-30:]


def daily(keep):
    k = b[keep]
    m = k.groupby(["day", "market_id"])["locked"].sum()
    return (m - COMMISSION * m.clip(lower=0)).groupby(level=0).sum().reindex(DAYS_SCORED).fillna(0.0)


def boot(x, draws=10_000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    return float(np.quantile(x[idx].mean(1), 0.05)), float(np.quantile(x[idx].mean(1), 0.95))


base = daily(pd.Series(True, index=b.index))
lines = [json.loads(x) for x in open("reports/research_ledger.jsonl") if x.strip()]
n_trials = count_rules(lines, "horse_racing")
rows = []
diffs = {}
for name_, keep in (("G1 each fill at its own price", ~b["refused"]),
                    ("G2 a refused first back drops the horse", ~(b["refused"] | b["horse_dropped"]))):
    d = daily(keep) - base
    diffs[name_] = d
    lo, hi = boot(d)
    lo30, hi30 = boot(d.loc[LAST30])
    rows.append({"rule": name_, "fills kept": int(keep.sum()), "diff/day": d.mean(), "lo": lo, "hi": hi,
                 "last30": d.loc[LAST30].mean(), "lo30": lo30, "hi30": hi30})
t = pd.DataFrame(rows)
sh = [diffs[r].mean() / diffs[r].std(ddof=1) for r in diffs]
t["dsr"] = [dsr_check(diffs[r].to_numpy(), n_trials, trial_sharpes=sh).get("dsr") for r in diffs]
t["reading"] = np.where((t["lo"] > 0) & (t["lo30"] > 0) & (t["dsr"].fillna(0) >= 0.95), "IMPROVEMENT",
                        np.where(t["hi"] < 0, "COST", "no difference resolved"))
say(f"\n== the stricter all-weather guard on the real fills, {DAYS_SCORED[0]} to {DAYS_SCORED[-1]} "
    f"({len(DAYS_SCORED)} days; last 30 from {LAST30[0]}); live GBP{base.mean():.2f} a day; {n_trials} rules counted")
say(t.round(3).to_string(index=False))

say("\n== the refused fills (descriptive): what the stricter guard would have turned away")
r = b[b["refused"]]
for seg in ("first", "k_trk"):
    g = r.groupby(seg).agg(fills=("matched", "size"), staked=("matched", "sum"), locked=("locked", "sum"))
    g["clv%"] = 100 * g["locked"] / g["staked"]
    say(g.round(2).to_string())
k = b[b["aw"] & ~b["refused"]]
say(f"\nall-weather fills kept: GBP{k['matched'].sum():,.0f} at CLV {100 * k['locked'].sum() / k['matched'].sum():+.2f}%; "
    f"refused: GBP{r['matched'].sum():,.0f} at CLV {100 * r['locked'].sum() / max(r['matched'].sum(), 1e-9):+.2f}%")
say("\ndone")

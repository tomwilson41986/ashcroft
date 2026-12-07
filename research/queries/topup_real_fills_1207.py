"""topup-real-fills-1207 (ledger, registered before its run): stricter top-up rules on the trader's REAL fills.

The owner, 7 Dec 2026: "also run the top-up replay you suggested". Evidence: since 9 Nov top-ups take about two thirds
of the stake at about +1% CLV against +6.6 to +7.4% on first backs (the review of 7 Dec, from the live_day reads);
expected +5.73% against realised +1.55% for gate_stn's top-ups (week-drop-1130). The book replay of 30 Nov
(topup-fix-1130) scored top-ups at +5.6% on the recorded books against +1.5% real: the delayed key's books are too
kind to a top-up, so this replay keeps the books out and reads only what the trader actually got.

Every back the live trader matched, 10 Oct 2026 to 6 Dec 2026 (S3 trading/live/<day>/ledger.csv; a day without its
ledger is listed and skipped). Each fill's CLV at the horse's settled price: its price cut as the horse's settled
price was cut for a non-runner, over the BSP, less 1 (as research/queries/done/live_day_1206.py). The first back on a
horse is always kept; a rule keeps or drops each top-up on what the trader knew when it was placed:

    R1  no top-ups
    R2  a top-up only when its expected CLV (the ledger's edge) is at least 5%
    R3  ... at least 7%
    R4  ... at least 10%
    R5  at most 1 top-up a horse (the first one)
    R6  at most 2 top-ups a horse
    R7  a top-up only at a price at or above the horse's first back
    R8  a top-up only at a price at or above the horse's previous fill
    R9  no top-ups on the all-weather (Betfair race type Flat at an all-weather venue)
    R10 top-ups only when entered before 08:00 UK

Score a day: the locked result of the kept fills, sum over markets of (stake x CLV) less 2% of each market's positive
net. Each rule against the live record (every fill) in GBP a day, paired by day.

Reading (registered): a rule is put to the owner only if its paired difference in GBP a day has its 90% day-bootstrap
interval (seed 7, 10,000 draws) above zero on the whole window AND on the last 30 days, and the deflated Sharpe of the
daily difference is at least 0.95 with every horse-racing rule in the ledger counted (desk/trials.count_rules;
research/overfit.dsr_check). Else no change. CLV per pound is reported beside, not read. Limits: a dropped top-up's
money is not re-spent (on a day at the GBP4,000 limit a dropped top-up could have funded another horse; those days are
flagged); a top-up's presence can move the market and so the later fills, which a subset cannot undo. Not blind: the
top-ups' weakness was seen before (strat100-1124, topup-fix-1130, the review of 7 Dec). Nothing reaches Betfair.
"""
from __future__ import annotations

import io
import json
import os
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk.trials import count_rules  # noqa: E402
from research.overfit import dsr_check  # noqa: E402

bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
K = ["market_id", "selection_id"]
AW = ("southwell", "wolverhampton", "kempton", "lingfield", "newcastle", "chelmsford", "dundalk")
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-10-10", "2026-12-06")]
COMMISSION = 0.02
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
rng = np.random.default_rng(7)


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ the fills
frames, missing = [], []
for day in DAYS:
    try:
        raw = s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/ledger.csv")["Body"].read()
    except Exception as exc:  # noqa: BLE001
        missing.append(f"{day} ({type(exc).__name__})")
        continue
    d = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
    if day == DAYS[0] or not frames:
        say(f"ledger columns: {list(d.columns)}")
    for c in ["matched", "avg_price", "bsp", "clv", "selection_id", "minutes_to_off", "edge"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["t"] = pd.to_datetime(d["ts"], utc=True, errors="coerce")
    b = d[(d.event == "back") & (d.matched > 0)].sort_values("t").copy()
    if b.empty:
        missing.append(f"{day} (no matched back)")
        continue
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["matched_price"] = hm.sxp / hm.m
    st = d[d.event == "settle"].drop_duplicates(K, keep="last")[K + ["result", "bsp", "avg_price"]] \
        .rename(columns={"avg_price": "settled_price"})
    b = b.drop(columns=[c for c in ("result", "bsp", "clv") if c in b.columns]).merge(
        hm[K + ["matched_price"]], on=K).merge(st, on=K, how="left")
    b["ok"] = b.result.isin(["WINNER", "LOSER"]) & (b.bsp > 1) & (b.settled_price > 1)
    b["price_s"] = b.avg_price * b.settled_price / b.matched_price
    b["clv"] = np.where(b["ok"], b.price_s / b.bsp - 1, np.nan)
    b["day"] = day
    b["day_turnover"] = b.matched.sum()
    frames.append(b)
f = pd.concat(frames, ignore_index=True)
say(f"days with a ledger: {f['day'].nunique()} of {len(DAYS)}; missing: {missing}")
n0 = len(f)
f = f[f["ok"]].copy()
say(f"matched backs {n0:,}; scored {len(f):,} (dropped {n0 - len(f):,}: the horse not settled WINNER/LOSER, no BSP or "
    f"no settled price); duplicates on (ts, market, selection, matched): "
    f"{int(f.duplicated(['ts', 'market_id', 'selection_id', 'matched']).sum())}")

f = f.sort_values(["day", "market_id", "selection_id", "t"], kind="stable").reset_index(drop=True)
g = f.groupby(["day"] + K, sort=False)
f["fill_no"] = g.cumcount()                                     # 0 = the first back
f["first"] = f["fill_no"] == 0
f["first_price"] = g["avg_price"].transform("first")
f["prev_price"] = g["avg_price"].shift(1)
f["uk"] = f["t"].dt.tz_convert("Europe/London")
f["early"] = f["uk"].dt.strftime("%H:%M") < "08:00"
venue = f["venue"].fillna("").astype(str).str.lower() if "venue" in f.columns else pd.Series("", index=f.index)
f["aw"] = venue.str.contains("|".join(AW))
f["locked"] = f["matched"] * f["clv"]
limit_days = sorted(f.groupby("day")["day_turnover"].first().loc[lambda s: s >= 3990].index)
say(f"days at the GBP4,000 limit ({len(limit_days)}): {limit_days}")
if "edge" not in f.columns:
    say("no data found: the ledger has no 'edge' column; R2-R4 cannot be scored")
    f["edge"] = np.nan
say(f"top-ups with an expected CLV (edge): {int(f.loc[~f['first'], 'edge'].notna().sum()):,} of {int((~f['first']).sum()):,}")
say(f"the venue column marks all-weather on {int(f['aw'].sum()):,} fills "
    f"({'venue' in f.columns and 'ok' or 'no venue column: R9 keeps every top-up'})")

tu = ~f["first"]
RULES = {
    "live (every fill)": pd.Series(True, index=f.index),
    "R1 no top-ups": f["first"],
    "R2 top-up edge >= 5%": f["first"] | (tu & (f["edge"] >= 0.05)),
    "R3 top-up edge >= 7%": f["first"] | (tu & (f["edge"] >= 0.07)),
    "R4 top-up edge >= 10%": f["first"] | (tu & (f["edge"] >= 0.10)),
    "R5 at most 1 top-up": f["fill_no"] <= 1,
    "R6 at most 2 top-ups": f["fill_no"] <= 2,
    "R7 top-up at or above the first back's price": f["first"] | (tu & (f["avg_price"] >= f["first_price"] - 1e-9)),
    "R8 top-up at or above the previous fill's price": f["first"] | (tu & (f["avg_price"] >= f["prev_price"] - 1e-9)),
    "R9 no top-ups on the all-weather": f["first"] | (tu & ~f["aw"]),
    "R10 top-ups only before 08:00 UK": f["first"] | (tu & f["early"]),
}


def daily(keep):
    k = f[keep]
    m = k.groupby(["day", "market_id"])["locked"].sum()
    net = (m - COMMISSION * m.clip(lower=0)).groupby(level=0).sum()
    stake = k.groupby("day")["matched"].sum()
    return net.reindex(DAYS_SCORED).fillna(0.0), stake.reindex(DAYS_SCORED).fillna(0.0), k


DAYS_SCORED = sorted(f["day"].unique())
LAST30 = DAYS_SCORED[-30:]
base_net, base_stake, _ = daily(RULES["live (every fill)"])
lines = [json.loads(x) for x in open("reports/research_ledger.jsonl") if x.strip()]
n_trials = count_rules(lines, "horse_racing")
say(f"\nhorse-racing rules counted in the ledger: {n_trials}")


def boot(x, draws=10_000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    return float(np.quantile(x[idx].mean(1), 0.05)), float(np.quantile(x[idx].mean(1), 0.95))


rows, sharpes, diffs = [], [], {}
for name, keep in RULES.items():
    net, stake, k = daily(keep)
    diff = net - base_net
    diffs[name] = diff
    lo, hi = boot(diff)
    l30 = diff.loc[LAST30]
    lo30, hi30 = boot(l30)
    sd = diff.std(ddof=1)
    sharpes.append(diff.mean() / sd if sd > 0 else np.nan)
    tu_k = k[~k["first"]]
    rows.append({"rule": name, "fills": len(k), "staked/day": stake.mean(), "net/day": net.mean(),
                 "CLV/GBP %": 100 * k["locked"].sum() / k["matched"].sum(),
                 "top-up stake %": 100 * tu_k["matched"].sum() / k["matched"].sum(),
                 "top-up CLV %": 100 * tu_k["locked"].sum() / tu_k["matched"].sum() if len(tu_k) else np.nan,
                 "diff/day": diff.mean(), "lo": lo, "hi": hi, "last30 diff": l30.mean(), "lo30": lo30, "hi30": hi30})
t = pd.DataFrame(rows)
dsr = []
for name, s in zip(t["rule"], sharpes):
    if name.startswith("live"):
        dsr.append(np.nan)
        continue
    r = dsr_check(diffs[name].to_numpy(), n_trials, trial_sharpes=[x for x in sharpes[1:] if np.isfinite(x)])
    dsr.append(r.get("dsr"))
t["dsr"] = dsr
t["reading"] = np.where(t["rule"].str.startswith("live"), "-",
                        np.where((t["lo"] > 0) & (t["lo30"] > 0) & (t["dsr"].fillna(0) >= 0.95), "PUT TO THE OWNER",
                                 np.where((t["lo"] > 0) & (t["lo30"] > 0), "interval clears, DSR does not",
                                          np.where(t["hi"] < 0, "worse than live", "no change"))))
say(f"\n== the rules on the real fills, {DAYS_SCORED[0]} to {DAYS_SCORED[-1]} ({len(DAYS_SCORED)} days; last 30 from "
    f"{LAST30[0]}); GBP a day after 2% on each market's positive net")
say(t.round(2).to_string(index=False))

# ------------------------------------------------------------------------------- the top-ups, descriptive
say("\n== the top-ups themselves (descriptive): CLV at the settled price by what was known when each was placed")
T = f[~f["first"]].copy()
T["expected CLV (edge)"] = pd.cut(T["edge"], [-1, 0.03, 0.05, 0.07, 0.10, 0.15, 10],
                                  labels=["<3%", "3-5%", "5-7%", "7-10%", "10-15%", "15%+"])
T["top-up no."] = T["fill_no"].clip(upper=4).astype(str)
T["price vs first back"] = np.select([T["avg_price"] > T["first_price"] * 1.02, T["avg_price"] < T["first_price"] / 1.02],
                                     ["longer by 2%+", "shorter by 2%+"], "within 2%")
T["price vs previous fill"] = np.select([T["avg_price"] > T["prev_price"] * 1.005, T["avg_price"] < T["prev_price"] / 1.005],
                                        ["longer", "shorter"], "same")
T["minutes to off"] = pd.cut(T["minutes_to_off"], [-1, 60, 180, 360, 1e9], labels=["<1h", "1-3h", "3-6h", "6h+"])
T["price band"] = pd.cut(T["avg_price"], [1, 3, 6, 12, 25, 1e9], labels=["<3", "3-6", "6-12", "12-25", "25+"])
T["surface"] = np.where(T["aw"], "all-weather venue", "other")
T["period"] = np.where(T["day"] < "2026-11-09", "10 Oct-8 Nov", "9 Nov-6 Dec")


def clv_ci(g):
    days, inv = np.unique(g["day"], return_inverse=True)
    sn, sd = np.bincount(inv, g["locked"], len(days)), np.bincount(inv, g["matched"], len(days))
    idx = rng.integers(0, len(days), size=(2000, len(days)))
    bs = sn[idx].sum(1) / sd[idx].sum(1)
    return pd.Series({"fills": len(g), "staked": round(g["matched"].sum()), "expected %": 100 * g["edge"].mean(),
                      "CLV %": 100 * sn.sum() / sd.sum(), "lo %": 100 * np.quantile(bs, 0.05),
                      "hi %": 100 * np.quantile(bs, 0.95)})


for seg in ("expected CLV (edge)", "top-up no.", "price vs first back", "price vs previous fill", "minutes to off",
            "price band", "surface"):
    say(f"\n-- top-ups by {seg}, each period")
    say(T.groupby(["period", seg], observed=True).apply(clv_ci, include_groups=False).round(2).to_string())
F = f[f["first"]]
say("\n-- first backs beside, by period")
say(F.assign(period=np.where(F["day"] < "2026-11-09", "10 Oct-8 Nov", "9 Nov-6 Dec")).groupby("period").apply(
    clv_ci, include_groups=False).round(2).to_string())
say("\ndone")

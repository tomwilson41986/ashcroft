"""aw-leader-tradeout-1209 (ledger, registered before its run): back the forecast all-weather early leader in the
morning, lay it at the Betfair SP for its winnings.

The owner, 9 Dec 2026 ("yes, register and run ideas 1 and 2"), idea 1 of the all-weather review (aw-betting-approach
workflow, 8 Dec): the edge, if any, is the morning-to-off move of a likely leader, not the result (holding the leader
already failed: Strategy J, A/E 1.006 at the BSP). Never tested as a trade-out.

Data: race_results to 27 Mar 2026 (research/aw_features.build, which asserts nothing from the locked holdout is read);
the walk-forward led-chance forecast of aw-pace-1207 (research/aw_pace.forecast: test year Y trained on every earlier
year, normalised within the race, q_new); Betfair's price files (betfair_prices, WIN market) joined by day and horse.
Test window: all-weather races 2024-01-01 to 2026-03-27.

The rule: in each all-weather race, the runner with q_new >= 0.6 (at most one a race), with at least GBP50 traded
before 11:00 UK (morning_vol), backed GBP1 at the morning WAP (morningwap) and laid at the BSP for its winnings, so
the race returns morningwap / BSP - 1 whatever the result, less 2% commission on a positive net.

Reading (registered): PASS if the mean daily P&L has its 90% day-bootstrap interval (seed 7, 10,000 draws) above zero
AND the deflated Sharpe of the daily P&L is at least 0.95 with every horse-racing rule in the ledger counted
(desk/trials.count_rules; research/overfit.dsr_check). Else FAIL. Void ('no data found') if under 70% of the
all-weather test runners match a price-file row. Limits stated, not corrected: the morning WAP is an average of what
traded, not a price on offer at 10:00; the reduction factors of later non-runners are not in the price files.
Descriptive beside (not read): the same trade on every all-weather runner, by chance band, by track and by year.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import betfair_prices as bp  # noqa: E402
from desk.trials import count_rules  # noqa: E402
from research.aw_features import HOLDOUT_FROM, build  # noqa: E402
from research.aw_pace import forecast  # noqa: E402
from research.overfit import dsr_check  # noqa: E402

FROM = "2024-01-01"
CUT, MIN_VOL, COMM = 0.6, 50.0, 0.02
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)


def say(*a):
    print(*a, flush=True)


def boot(x, draws=10_000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(7)
    m = x[rng.integers(0, len(x), size=(draws, len(x)))].mean(1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


h, _ = build(say=say)
aw = forecast(h, say=say)
aw = aw[(aw["race_date"] >= FROM) & (aw["race_date"] < HOLDOUT_FROM) & aw["q_new"].notna()].copy()
assert (aw["race_date"] < HOLDOUT_FROM).all()
say(f"all-weather test runners {len(aw):,} in {aw['race'].nunique():,} races, {aw['race_date'].min()} to "
    f"{aw['race_date'].max()}")

con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
bf = pd.read_sql_query("SELECT race_date, horse_norm, bsp, morningwap, morning_vol FROM betfair_prices "
                       "WHERE lower(market_type) = 'win' AND race_date >= ? AND race_date < ?", con,
                       params=(FROM, HOLDOUT_FROM))
con.close()
bf["race_date"] = bf["race_date"].astype(str).str[:10]
bf = bf.drop_duplicates(["race_date", "horse_norm"], keep=False)
aw["horse_norm"] = aw["horse_name"].map(bp.normalise_horse)
aw = aw.merge(bf, on=["race_date", "horse_norm"], how="left")
rate = aw["bsp"].notna().mean()
say(f"matched to a WIN price-file row: {rate:.3f} of {len(aw):,}")
if rate < 0.7:
    say("no data found: under 70% of the all-weather test runners matched a price-file row; nothing is scored")
    raise SystemExit(0)

for c in ("bsp", "morningwap", "morning_vol"):
    aw[c] = pd.to_numeric(aw[c], errors="coerce")
ok = (aw["bsp"] > 1) & (aw["morningwap"] > 1) & (aw["morning_vol"] >= MIN_VOL)
t = aw[ok].copy()
x = t["morningwap"] / t["bsp"] - 1
t["net"] = x - COMM * x.clip(lower=0)
say(f"tradable (BSP, morning WAP, GBP{MIN_VOL:.0f}+ traded in the morning): {len(t):,} runners "
    f"({len(t) / len(aw):.3f} of the matched-or-not test runners)")

days = sorted(aw["race_date"].unique())
rule = t[t["q_new"] >= CUT]
daily = rule.groupby("race_date")["net"].sum().reindex(days).fillna(0.0)
lo, hi = boot(daily)
lines = [json.loads(z) for z in open("reports/research_ledger.jsonl") if z.strip()]
n = count_rules(lines, "horse_racing")
dsr = dsr_check(daily.to_numpy(), n).get("dsr")
reading = "PASS" if lo > 0 and (dsr or 0) >= 0.95 else "FAIL"
say(f"\n== the rule: q_new >= {CUT}, backed at the morning WAP, laid at the BSP; {len(days)} race days, {n} rules counted")
say(f"bets {len(rule):,} ({rule['race'].nunique():,} races); return on stake {rule['net'].mean():+.4f} "
    f"(before commission {(rule['morningwap'] / rule['bsp'] - 1).mean():+.4f}); won the trade {(rule['net'] > 0).mean():.3f}")
say(f"daily P&L at GBP1 a bet: {daily.mean():+.4f} (90% {lo:+.4f} to {hi:+.4f}); DSR {dsr}; reading: {reading}")

say("\n== descriptive: the same trade by forecast chance band (return on stake after commission)")
t["band"] = pd.cut(t["q_new"], [0, 0.05, 0.2, 0.4, 0.6, 1.01], right=False)
say(t.groupby("band", observed=True)["net"].agg(["size", "mean"]).round(4).to_string())
say("\n== the rule by track and by year")
say(rule.groupby("trk")["net"].agg(["size", "mean"]).round(4).to_string())
say(rule.groupby(rule["race_date"].str[:4])["net"].agg(["size", "mean"]).round(4).to_string())
say("\n== the rule's prices: morning WAP and BSP medians")
say(rule[["morningwap", "bsp"]].median().round(3).to_string())
say("done")

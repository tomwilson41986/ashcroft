"""cutoff-0800-forward-1215 (ledger, registered 15 Dec 2026 before any of its days was raced): no new money from 08:00
UK against the live rule, on the live trader's REAL fills, on days AFTER the registration only.

The owner, 15 Dec 2026: "register the 08:00 cutoff forward test". The descriptive check topup-timing-1215 (22 Nov-14
Dec, CLV at the settled price) found the money from 08:00 UK 6.29 points below the money before (-8.58 to -3.99), at
every fill number. Seen on those days, so read once more on unseen days.

Arms, from each day's live ledger (s3 trading/live/<day>/ledger.csv):
  A  live      every filled back, as traded (new bets to 10:00 UK)
  B  cutoff    the same fills less every fill at or after 08:00 UK (Europe/London). The fills before 08:00 are the
               same in both arms: the trader plans each read from what it holds, and a fill not yet made cannot change
               an earlier one; the day limit only binds later money. So B less A is minus the late fills.
Window: 16 Dec 2026 to 14 Jan 2027 (every race day with a ledger). Read once, on 15 Jan 2027, by copying this file into
research/queries/ (a scheduled reading).

Reading (registered): the outcome is the expected value at the price matched against the Betfair SP after the
non-runners' reduction factors (each fill's stake x its CLV at the horse's settled price, as the live summary reads it),
B less A, GBP a day. PASS if its 90% day-bootstrap interval (seed 7, 10,000 draws) is above zero over the window and the
deflated Sharpe of the daily difference is at least 0.95 with every horse-racing rule in the ledger counted
(desk/trials.count_rules; research/overfit.dsr_check). COST if the interval is below zero. Else no difference resolved.
The settled result (each horse's settled P&L shared over its fills by stake) prints beside, not read. A day with no
ledger, or whose session did not trade to 10:00 UK (a cancel or a runner loss before 10:00), is dropped and counted.
Void for the days after any change to the live rule's trading window, bar, guard, top-up cap or staking inside the
window (dropped, and the reading says so). A pass goes to the owner as a proposal; nothing changes the live trader
without the owner's word.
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
WINDOW = ("2026-12-16", "2027-01-14")
CUTOFF_HOUR = 8
K = ["market_id", "selection_id"]
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"


def ledger(day: str) -> pd.DataFrame:
    try:
        raw = s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/ledger.csv")["Body"].read()
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)


def day_arms(led: pd.DataFrame) -> dict | None:
    for c in ("matched", "avg_price", "bsp", "selection_id", "pnl"):
        led[c] = pd.to_numeric(led.get(c), errors="coerce")
    led["t"] = pd.to_datetime(led.ts, utc=True, errors="coerce")
    st = led[led.event == "settle"].sort_values("t").drop_duplicates(K, keep="last")
    st = st[K + ["result", "bsp", "avg_price", "pnl"]].rename(columns={"avg_price": "P", "bsp": "B", "pnl": "hpnl"})
    b = led[(led.event == "back") & (led.matched > 0)].sort_values("t").copy()
    if b.empty:
        return None
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["Pm"] = hm.sxp / hm.m
    b = b.drop(columns=["result", "bsp", "pnl"]).merge(hm[K + ["Pm", "m"]], on=K).merge(st, on=K, how="left")
    ok = b.result.isin(["WINNER", "LOSER"]) & (b.B > 1) & (b.P > 1)
    b["ev"] = np.where(ok, b.matched * (b.avg_price * b.P / b.Pm / b.B - 1), 0.0)
    b["res"] = b.hpnl.fillna(0) * b.matched / b.m
    late = b.t.dt.tz_convert("Europe/London").dt.hour >= CUTOFF_HOUR
    return {"staked_A": b.matched.sum(), "staked_B": b.loc[~late, "matched"].sum(),
            "late_fills": int(late.sum()), "ev_A": b.ev.sum(), "ev_B": b.loc[~late, "ev"].sum(),
            "res_A": b.res.sum(), "res_B": b.loc[~late, "res"].sum()}


def traded_to_close(led: pd.DataFrame) -> bool:
    """The session's reads ran to 10:00 UK: its last row of any kind before the day's settle is at 09:55 UK or later."""
    t = pd.to_datetime(led.ts, utc=True, errors="coerce").dt.tz_convert("Europe/London")
    pre = t[led.event != "settle"]
    return bool(len(pre)) and (pre.dt.hour * 60 + pre.dt.minute).max() >= 9 * 60 + 55


def boot(x: pd.Series) -> tuple[float, float]:
    rng = np.random.default_rng(7)
    v = x.to_numpy()
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)]
    return tuple(np.percentile(m, [5, 95]))


def main() -> None:
    rows, skips = [], []
    for d in pd.date_range(*WINDOW):
        day = d.strftime("%Y-%m-%d")
        led = ledger(day)
        if led.empty:
            skips.append((day, "no ledger"))
            continue
        if not traded_to_close(led):
            skips.append((day, "the session did not trade to 10:00 UK"))
            continue
        a = day_arms(led)
        if a is None:
            skips.append((day, "no fill"))
            continue
        rows.append({"day": day, **a})
    for d, why in skips:
        print(f"  dropped {d}: {why}")
    if not rows:
        print("no data found: no day in the window")
        return
    t = pd.DataFrame(rows).set_index("day")
    diff = t.ev_B - t.ev_A
    lo, hi = boot(diff)
    from desk.trials import count_rules
    from research.overfit import dsr_check
    with open("reports/research_ledger.jsonl") as fh:
        lines = [json.loads(x) for x in fh if x.strip()]
    n = count_rules(lines, "horse_racing")
    dsr = dsr_check(diff.to_numpy(), n).get("dsr") if len(diff) > 2 else None
    reading = "PASS" if lo > 0 and (dsr or 0) >= 0.95 else "COST" if hi < 0 else "no difference resolved"
    print(t.round(2).to_string())
    print(f"\n== B (no new money from 08:00 UK) less A (live), {len(t)} days {t.index[0]}..{t.index[-1]}, "
          f"{n} rules counted")
    print(f"expected value after reduction factors: {diff.mean():+.2f} GBP a day (90% {lo:+.2f} to {hi:+.2f}); "
          f"DSR {dsr}; reading: {reading}")
    print(f"settled result (beside, not read): {(t.res_B - t.res_A).mean():+.2f} GBP a day; "
          f"money not staked {(t.staked_A - t.staked_B).mean():,.2f} GBP a day")


if __name__ == "__main__":
    main()

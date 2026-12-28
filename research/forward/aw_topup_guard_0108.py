"""aw-topup-guard-forward-1208 (ledger, registered 8 Dec 2026 before any of its days was raced): the all-weather
guard on top-ups only, against the live rule, on days AFTER the registration only.

The owner, 8 Dec 2026: "test a top-up only all-weather guard forward". From 8 Dec the served price carries the
all-weather correction (model/aw_member.py, serve-aw-member-1207), and the trader's guard (min_move 0) and its closing
model read it on every back, first backs and top-ups alike. On the live record (live-aw-guard-1207) the fills a
stricter guard turned away were mostly top-ups (222 fills, CLV -7.88%) and the first backs were near break-even (63,
-0.22%), but no rule resolved. This test reads the narrower rule on unseen days.

Arms, each day replayed a minute at a time through the live Session on the recorded books (research/arms/core.py:
the trader's own reads and the recorder's, fills against the recorded sizes, Betfair's price files for the BSP):
  A  live      every back at the served (corrected) price: the live rule from 8 Dec
  B  topup     a horse with no back yet is planned on the price before the correction (predicted_bfsp_pre_aw, the
               whole race's, so the closing model reads it too); a horse already backed is topped up only on the
               corrected price, as live
Window: 9 Dec 2026 to 7 Jan 2027 (the race days with books, a predictions file and Betfair's price file). Read once,
on 8 Jan 2027, by copying this file into research/queries/ (a scheduled reading).

Reading (registered): the outcome is the expected value at the price matched against the Betfair SP after the
non-runners' reduction factors (core.score clv_x_stake_reduced, GBP), B less A, a day. PASS if its 90% day-bootstrap
interval (seed 7, 10,000 draws) is above zero over the window and the deflated Sharpe of the daily difference is at
least 0.95 with every horse-racing rule in the ledger counted. COST if the interval is below zero. Else no
difference resolved. The settled result (result_reduced) prints beside, not read. A day whose predictions carry no
predicted_bfsp_pre_aw is dropped and counted. Void for the days after the correction is switched off or refitted, or
the live rule's bar, guard, top-up cap or staking changes inside the window (dropped, and the reading says so). A
pass goes to the owner as a proposal; nothing changes the live trader without the owner's word.

SMOKE=1 with DAYS=<day> runs the plumbing on a day outside the window (intraday books allowed) and prints counts only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research.arms import core  # noqa: E402
from trading.session import Session  # noqa: E402

WINDOW = ("2026-12-09", "2026-12-22")    # the correction was refitted after 22 Dec: later days are void (serve-fxhm-1222)
SMOKE = os.environ.get("SMOKE") == "1"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)


class TopupOnly(Session):
    """First backs planned on the price before the all-weather correction; top-ups on the served price."""

    def __init__(self, *a, policy=None, **k):
        super().__init__(*a, **k)
        self.pre = (policy or {}).get("pre", {})

    def plan(self, m, book):
        live = super().plan(m, book)
        pre = {k: v for k, v in self.pre.items() if k[0] == m.market_id and v != self.prices.get(k)}
        if not pre:
            return live
        saved = self.prices
        self.prices = {**saved, **pre}
        try:
            first = super().plan(m, book)
        finally:
            self.prices = saved
        held = {sid for (mid, sid), p in self.positions.items() if mid == m.market_id and p.matched > 0}
        return [d for d in live if d.selection_id in held] + [d for d in first if d.selection_id not in held]


def day_job(day: str) -> dict:
    d = date.fromisoformat(day)
    D = core.load_day(d, "win", intraday=SMOKE)
    if D is None:
        return {"day": day, "skip": "no books, no predictions or no price file"}
    p = D.preds
    if "predicted_bfsp_pre_aw" not in p.columns:
        return {"day": day, "skip": "no predicted_bfsp_pre_aw in the predictions"}
    pre_px = pd.to_numeric(p["predicted_bfsp_pre_aw"], errors="coerce")
    px = pd.to_numeric(p["predicted_bfsp"], errors="coerce")
    ok = pre_px.gt(1) & px.gt(1)
    pre = {(str(r.market_id), int(r.selection_id)): float(v)
           for r, v in zip(p[ok].itertuples(), pre_px[ok]) if abs(v - float(r.predicted_bfsp)) > 1e-9}
    aw_mkts = {k[0] for k in pre}
    t0 = core.session_start(D, "win")
    rows = []
    for name, cls, pol in (("A live", Session, None), ("B topup", TopupOnly, {"pre": pre})):
        cfg = core.make_cfg()
        core.set_plan_cfg(core.make_cfg(), reset=False)
        tic = time.time()
        led, s, x = core.run_session(D, cls, cfg, pol, t0)
        r = core.score(led, D, name, s.state.settled_pnl, s.state.turnover >= cfg.limits.max_daily_turnover - 2)
        b = led[(led.get("event") == "back") & (pd.to_numeric(led.get("matched"), errors="coerce") > 0)] \
            if len(led) else led
        if len(b):
            b = b.assign(matched=pd.to_numeric(b["matched"], errors="coerce"))
            b["k"] = b.groupby(["market_id", "selection_id"]).cumcount()
            aw = b[b["market_id"].astype(str).isin(aw_mkts)]
            r["aw_first_staked"] = round(float(aw.loc[aw.k == 0, "matched"].sum()), 2)
            r["aw_topup_staked"] = round(float(aw.loc[aw.k > 0, "matched"].sum()), 2)
        r["seconds"] = round(time.time() - tic)
        rows.append(r)
    return {"day": day, "rows": rows, "pre_prices": len(pre), "aw_markets": len(aw_mkts)}


def boot(x, draws=10_000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(7)
    m = x[rng.integers(0, len(x), size=(draws, len(x)))].mean(1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def main():
    span = (os.environ.get("DAYS") or ",".join(WINDOW)).split(",")
    a, b = date.fromisoformat(span[0]), date.fromisoformat(span[-1])
    days = [(a + timedelta(n)).isoformat() for n in range((b - a).days + 1)]
    print(f"aw-topup-guard-forward-1208: {len(days)} days {days[0]}..{days[-1]}{' (SMOKE: counts only)' if SMOKE else ''}",
          flush=True)
    out, skips = [], []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("JOBS", "2"))) as ex:
        futs = {ex.submit(day_job, d): d for d in days}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as exc:
                r = {"day": futs[f], "skip": f"died: {exc!r}"}
            if r.get("skip"):
                skips.append((r["day"], r["skip"]))
            else:
                print(f"  {r['day']}: {r['pre_prices']} pre-correction prices in {r['aw_markets']} markets", flush=True)
                out += r["rows"]
    for d, why in sorted(skips):
        print(f"  dropped {d}: {why}")
    if not out:
        print("no data found: no day replayed")
        return
    t = pd.DataFrame(out)
    cols = ["horses", "staked", "aw_first_staked", "aw_topup_staked", "clv_x_stake_reduced", "result_reduced"]
    t = t.reindex(columns=["day", "arm", *cols])
    if SMOKE:
        print(t[["day", "arm", "horses", "staked", "aw_first_staked", "aw_topup_staked"]].to_string(index=False))
        return
    w = t.pivot(index="day", columns="arm", values="clv_x_stake_reduced").dropna()
    s = t.pivot(index="day", columns="arm", values="result_reduced").reindex(w.index)
    diff = w["B topup"] - w["A live"]
    lo, hi = boot(diff)
    from desk.trials import count_rules
    from research.overfit import dsr_check
    lines = [json.loads(x) for x in open("reports/research_ledger.jsonl") if x.strip()]
    n = count_rules(lines, "horse_racing")
    dsr = dsr_check(diff.to_numpy(), n).get("dsr") if len(diff) > 2 else None
    reading = ("PASS" if lo > 0 and (dsr or 0) >= 0.95 else "COST" if hi < 0 else "no difference resolved")
    print(t.groupby("arm")[cols].sum().round(2).to_string())
    print(f"\n== B (top-up only guard) less A (live), {len(w)} days {w.index[0]}..{w.index[-1]}, {n} rules counted")
    print(f"expected value after reduction factors: {diff.mean():+.2f} GBP a day (90% {lo:+.2f} to {hi:+.2f}); "
          f"DSR {dsr}; reading: {reading}")
    print(f"settled result after reduction factors (beside, not read): "
          f"{(s['B topup'] - s['A live']).mean():+.2f} GBP a day")
    print(pd.DataFrame({"A": w["A live"], "B": w["B topup"], "B-A": diff}).round(2).to_string())


if __name__ == "__main__":
    main()

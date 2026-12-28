"""Equal-risk sizing of the SP lay on a price known at the lay (ledger greyhound-sp-lay-equal-risk-1217; read once).

The live lay (greyhound/sp_lay.py) lays the lay_bottom10 picks at the Betfair SP for a fixed GBP50 of liability, to win
and to be placed (2-place PLACE markets only), at about 10 minutes before the off. A descriptive check sized the
liability in proportion to sqrt(price - 1) and cut the day's spread, but it read the SP itself (look-ahead). This test
sizes on a price the trader holds when it lays.

**One rule, equal_risk_t10.** A lay risking L at price P wins L / (P - 1) or loses L; its variance on the liability is
about 1 / (P - 1), so equal variance is a liability in proportion to sqrt(P - 1). The sizing price, fixed before the
run (not tuned):

- WIN lay: the pick's WIN market last traded price standing 10 minutes before the scheduled off;
- PLACE lay: the Harville price to be placed in a 2-place market, from the race's WIN last traded prices at 10 minutes
  out (1 / LTP normalised over the race's runners; a race where any runner not removed lacks a price is sized flat).

Within each day and market type the picks with a sizing price share the flat book's liability (GBP50 each) in
proportion to sqrt(P - 1); then each lay is capped (GBP100 a WIN lay, GBP50 a PLACE lay: never above the live
stake); the amount over a cap is not laid elsewhere. A pick with no sizing price keeps GBP50. Both books settle at
the actual SP (win BSP, place BSP), netted by race and market, 2% commission off a race market's gain.

**The reading.** Days: Jan-Sep 2026 (the BASIC stream files the owner downloaded). The day's P&L is the win and place
books' sum. The statistic is the daily Sharpe (mean / standard deviation of day P&L) of the sized book minus the flat
book's, with a 90% interval from a bootstrap over days (10,000 draws, seed 0, the same days for both). Pass only if the
lower bound is above zero AND the sized book's worst day and its 5% CVaR of day P&L (the mean of the worst 5% of days)
are no worse than the flat book's. The deflated Sharpe of the sized book's daily P&L at every greyhound trial counted
(research/overfit.py) must be at least 0.95 as well (CLAUDE.md). Coverage (the share of picks with a sizing price) and each quarter.

Reads files; nothing reaches Betfair; the trader is unchanged.

    python -m research.greyhound.sp_lay_equal_risk --picks a/lay_picks.parquet b/lay_picks.parquet \\
        --win-marks win_marks.parquet --out out/study
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_strategies as rs
from research.greyhound.sp_lay_place_short import KEY, quarter, rows as place_rows

log = logging.getLogger(__name__)

TAG = "greyhound-sp-lay-equal-risk-1217"
FLAT = 50.0                                             # GBP of liability a lay, the live stake
CAPS = {"win": 100.0, "place": 50.0}                    # GBP a lay, after scaling
COMMISSION = 0.02                                       # as registered, per race market
MARK = "ltp_t_10"
DRAWS, SEED = 10_000, 0
CVAR_Q = 0.05
WINDOW = ("2026-01-01", "2026-09-30")
RACE = ["race_date", "race_time", "track"]


def harville_place2(p) -> np.ndarray:
    """Each runner's chance to finish in the first two (Harville) from win chances ``p`` (summing to 1)."""
    p = np.asarray(p, float)
    second = np.array([sum(p[j] * p[i] / (1.0 - p[j]) for j in range(len(p)) if j != i and p[j] < 1.0)
                       for i in range(len(p))])
    return p + second


def win_prices(marks: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The stream WIN marks (research/greyhound/stream_place_marks.py --market-type WIN) one row a runner: the WIN
    LTP at 10 minutes out and the race's Harville 2-place price from them (only where every runner not removed has
    a price). A race key two WIN markets share is dropped, not guessed; removed runners are left out."""
    m = marks
    if "market_type" in m:
        m = m[m.market_type == "WIN"]
    m = m.dropna(subset=["trap"])
    m = m.assign(trap=m.trap.astype("int64"), win_size=pd.to_numeric(m[MARK], errors="coerce"))
    status = m.runner_status.astype(str).str.upper() if "runner_status" in m else pd.Series("", index=m.index)
    removed = status == "REMOVED"
    per_key = m.groupby(RACE).market_id.transform("nunique")
    notes = {"stream_rows": int(len(marks)), "win_rows": int(len(m)), "removed_rows": int(removed.sum()),
             "rows_dropped_shared_key": int(((per_key > 1) & ~removed).sum())}
    m = m[(per_key == 1) & ~removed].drop_duplicates(KEY, keep="last")
    parts = []
    for _, g in m.groupby(RACE, sort=False):
        price = g.win_size.to_numpy(float)
        ok = len(g) >= 3 and bool(np.all(price > 1.0))
        if ok:
            inv = 1.0 / price
            pl = harville_place2(inv / inv.sum())
            parts.append(g.assign(place_size=1.0 / pl, race_complete=True))
        else:
            parts.append(g.assign(place_size=np.nan, race_complete=False))
    out = pd.concat(parts, ignore_index=True) if parts else m.assign(place_size=np.nan, race_complete=False)
    notes.update({"runners_kept": int(len(out)), "races": int(out.groupby(RACE).ngroups) if len(out) else 0,
                  "races_complete_at_t10": int(out[out.race_complete].groupby(RACE).ngroups) if len(out) else 0})
    return out[KEY + ["win_size", "place_size", "race_complete"]], notes


def size(day, price, flat: float = FLAT, cap: float = CAPS["win"]) -> np.ndarray:
    """Liability a lay: within each day the lays with a sizing ``price`` (> 1) share ``flat`` x their count in
    proportion to sqrt(price - 1), then each is capped at ``cap`` (the excess is not laid elsewhere); a lay with no
    sizing price keeps ``flat``."""
    day = np.asarray(day)
    p = np.asarray(price, float)
    has = np.isfinite(p) & (p > 1.0)
    w = np.where(has, np.sqrt(np.where(has, p, 2.0) - 1.0), 0.0)
    out = np.full(len(p), float(flat))
    d = pd.DataFrame({"day": day, "w": w, "has": has})
    tot = d[d.has].groupby("day").w.transform("sum")
    cnt = d[d.has].groupby("day").w.transform("count")
    idx = np.flatnonzero(has)
    out[idx] = w[idx] * flat * cnt.to_numpy() / tot.to_numpy()
    return np.minimum(out, cap)


def settle(p: pd.DataFrame, sp: str, outcome: str, liability, comm: float = COMMISSION) -> pd.DataFrame:
    """Lays risking ``liability`` at the SP column ``sp``, held to ``outcome``; netted by race, commission off a gain."""
    risk, gross = rs.hold("lay", p[sp], p[outcome], liability)
    return rs.per_race(p.day.astype(str), p.race_id, risk, gross, comm)


def books(picks: pd.DataFrame, wp: pd.DataFrame) -> tuple[dict, dict]:
    """The win and place lays with their sizing price and both liabilities: {market: frame}, coverage notes."""
    p = picks.assign(race_date=picks.race_date.astype(str).str[:10], race_time=picks.race_time.astype(str).str[:5],
                     track=picks.track.astype(str).str.strip(), trap=pd.to_numeric(picks.trap).astype("int64"),
                     day=picks.day.astype(str).str[:10])
    p = p.merge(wp, on=KEY, how="left", validate="many_to_one")
    win = p[(pd.to_numeric(p.bsp, errors="coerce") > 1) & p.won.notna()].copy()
    place = place_rows(p)
    out, cov = {}, {}
    for name, x, col, sp, res in (("win", win, "win_size", "bsp", "won"),
                                  ("place", place, "place_size", "place_bsp", "placed")):
        x = x.assign(size_price=pd.to_numeric(x[col], errors="coerce"))
        has = x.size_price > 1
        x["flat"] = FLAT
        x["sized"] = size(x.day, x.size_price, FLAT, CAPS[name])
        x["quarter"] = quarter(x.day) if len(x) else []
        x["sp"], x["outcome"] = pd.to_numeric(x[sp], errors="coerce"), pd.to_numeric(x[res], errors="coerce")
        pre_cap = size(x.day, x.size_price, FLAT, np.inf)
        out[name] = x
        cov[name] = {"lays": int(len(x)), "with_sizing_price": int(has.sum()),
                     "coverage": round(float(has.mean()), 4) if len(x) else None,
                     "coverage_by_quarter": {q: round(float(g.size_price.gt(1).mean()), 4)
                                             for q, g in x.groupby("quarter")} if len(x) else {},
                     "capped": int((pre_cap > CAPS[name] + 1e-9).sum()),
                     "liability_flat": round(float(x.flat.sum()), 2), "liability_sized": round(float(x.sized.sum()), 2)}
        if name == "place":
            cov[name]["race_in_win_marks"] = int(x.race_complete.notna().sum())
            cov[name]["race_incomplete_at_t10"] = int((x.race_complete == False).sum())   # noqa: E712
    return out, cov


def day_pnl(bk: dict, col: str, comm: float = COMMISSION) -> pd.Series:
    """Day P&L of the book whose liability is ``col``: the win and the place lays' race-market nets summed."""
    parts = [settle(x, "sp", "outcome", x[col].to_numpy(), comm) for x in bk.values() if len(x)]
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts, ignore_index=True).groupby("day").net.sum().sort_index()


def sharpe(x) -> float | None:
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else None


def cvar(x, q: float = CVAR_Q) -> float | None:
    """The mean of the worst ceil(q x days) days."""
    x = np.sort(np.asarray(x, float))
    if not len(x):
        return None
    return float(x[:max(1, math.ceil(q * len(x)))].mean())


def boot_diff(sized, flat, draws: int = DRAWS, seed: int = SEED) -> dict:
    """The daily Sharpe of sized minus flat and its 90% interval, days resampled with replacement (paired)."""
    s, f = np.asarray(sized, float), np.asarray(flat, float)
    n = len(s)
    if n < 2:
        return {"days": n, "diff": None, "diff_90%": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))

    def sr(a):
        sd = a.std(axis=1, ddof=1)
        return np.where(sd > 0, a.mean(axis=1) / np.where(sd > 0, sd, 1.0), np.nan)

    d = sr(s[idx]) - sr(f[idx])
    d = d[np.isfinite(d)]
    return {"days": n, "diff": round(sharpe(s) - sharpe(f), 4) if sharpe(s) is not None and sharpe(f) is not None
            else None, "diff_90%": [round(float(np.quantile(d, 0.05)), 4), round(float(np.quantile(d, 0.95)), 4)],
            "draws": int(len(d)), "seed": seed}


def describe(x) -> dict:
    x = np.asarray(x, float)
    r = lambda v: None if v is None else round(float(v), 4)
    return {"days": int(len(x)), "pnl": r(x.sum()) if len(x) else None, "mean": r(x.mean()) if len(x) else None,
            "sd": r(x.std(ddof=1)) if len(x) > 1 else None, "sharpe": r(sharpe(x)),
            "worst_day": r(x.min()) if len(x) else None, "cvar_5%": r(cvar(x))}


def study(picks: pd.DataFrame, marks: pd.DataFrame, n_trials: int, comm: float = COMMISSION,
          house_comm: float | None = None, lo: str = WINDOW[0], hi: str = WINDOW[1],
          draws: int = DRAWS) -> dict:
    from research.overfit import dsr_check
    wp, notes = win_prices(marks)
    pk = picks[(picks.day.astype(str).str[:10] >= lo) & (picks.day.astype(str).str[:10] <= hi)]
    pk = pk.drop_duplicates(["race_id", "trap"], keep="last")
    bk, cov = books(pk, wp)
    s, f = day_pnl(bk, "sized", comm), day_pnl(bk, "flat", comm)
    days = s.index.union(f.index)
    s, f = s.reindex(days, fill_value=0.0), f.reindex(days, fill_value=0.0)
    diff = boot_diff(s.to_numpy(), f.to_numpy(), draws)
    ds, dflat = describe(s), describe(f)
    dsr = dsr_check(s.to_numpy(), n_trials)
    lo_b = diff["diff_90%"][0]
    checks = {"lower_bound_above_zero": lo_b is not None and lo_b > 0,
              "worst_day_no_worse": ds["worst_day"] is not None and ds["worst_day"] >= dflat["worst_day"],
              "cvar_no_worse": ds["cvar_5%"] is not None and ds["cvar_5%"] >= dflat["cvar_5%"],
              # CLAUDE.md (the owner, 5 and 9 Nov 2026): a pass needs the deflated Sharpe at every trial counted
              "dsr_at_least_0.95": bool(dsr.get("passed"))}
    verdict = "pass" if all(checks.values()) else "fail"
    q = pd.Series(quarter(days), index=days) if len(days) else pd.Series(dtype=str)
    quarters = []
    for name in sorted(q.unique()):
        dd = q.index[q == name]
        quarters.append({"quarter": name, "sized": describe(s[dd]), "flat": describe(f[dd]),
                         "sharpe_diff": None if sharpe(s[dd]) is None or sharpe(f[dd]) is None
                         else round(sharpe(s[dd]) - sharpe(f[dd]), 4)})
    per_market = {}
    for m, x in bk.items():
        ms, mf = day_pnl({m: x}, "sized", comm), day_pnl({m: x}, "flat", comm)
        per_market[m] = {"sized": describe(ms), "flat": describe(mf)}
    return {
        "tag": TAG, "rule": "equal_risk_t10: liability in proportion to sqrt(P - 1) on the WIN LTP at T-10 (win lay) "
                            "and the Harville 2-place price from the race's WIN LTPs at T-10 (place lay), scaled within "
                            "each day and market to the flat book's liability, capped GBP100 win and GBP50 place",
        "commission": comm, "house_commission": house_comm, "n_trials": int(n_trials), "window": [lo, hi],
        "stream": notes,
        "rows": {"picks_in": int(len(picks)), "picks_in_window": int(len(pk)), "days": int(len(days)),
                 "date_range": [str(days.min()), str(days.max())] if len(days) else None},
        "coverage": cov, "sized": ds, "flat": dflat, "sharpe_diff": diff,
        "sized_dsr": {k: dsr.get(k) for k in ("sharpe", "dsr", "passed", "n_obs", "n_trials", "reason") if k in dsr},
        "checks": checks,
        "verdict": verdict if len(days) else "no reading: no lays in the window (no data found)",
        "quarters": quarters, "per_market": per_market,
    }


def markdown(r: dict) -> str:
    s, f, d, c = r["sized"], r["flat"], r["sharpe_diff"], r["checks"]
    L = [f"# {r['tag']}", "", f"Rule: {r['rule']}. Commission {r['commission']} a race market. Trials counted: "
         f"{r['n_trials']}. Window {r['window']}.", "", f"Stream WIN marks: {json.dumps(r['stream'])}", "",
         f"Rows: {json.dumps(r['rows'])}", "", f"Coverage: {json.dumps(r['coverage'])}", "",
         "| book | days | P&L GBP | mean | SD | daily Sharpe | worst day | 5% CVaR |", "|---|---|---|---|---|---|---|---|"]
    for name, x in (("sized", s), ("flat", f)):
        L.append(f"| {name} | {x['days']} | {x['pnl']} | {x['mean']} | {x['sd']} | {x['sharpe']} | {x['worst_day']} | "
                 f"{x['cvar_5%']} |")
    L += ["", f"Daily Sharpe, sized minus flat: {d.get('diff')} (90% day bootstrap {d.get('diff_90%')}, "
              f"{d.get('draws')} draws, seed {d.get('seed')})", "",
          f"Sized book deflated Sharpe (gating, at least 0.95): {json.dumps(r['sized_dsr'])}", "",
          f"Checks: lower bound above zero {c['lower_bound_above_zero']}; worst day no worse {c['worst_day_no_worse']}; "
          f"5% CVaR no worse {c['cvar_no_worse']}", "", f"**Verdict: {r['verdict']}**", "",
          "| quarter | sized P&L | sized SD | sized Sharpe | flat P&L | flat SD | flat Sharpe | diff |",
          "|---|---|---|---|---|---|---|---|"]
    for q in r["quarters"]:
        a, b = q["sized"], q["flat"]
        L.append(f"| {q['quarter']} | {a['pnl']} | {a['sd']} | {a['sharpe']} | {b['pnl']} | {b['sd']} | {b['sharpe']} | "
                 f"{q['sharpe_diff']} |")
    L += ["", "By market (descriptive):", ""]
    for m, x in r["per_market"].items():
        L.append(f"- {m}: sized {json.dumps(x['sized'])}; flat {json.dumps(x['flat'])}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    from greyhound.costs import commission
    from research.greyhound.trial_count import greyhound_trials
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--picks", required=True, nargs="+", help="sp_lay_review's lay_picks.parquet file(s)")
    ap.add_argument("--win-marks", required=True, help="stream_place_marks.py --market-type WIN's win_marks.parquet")
    ap.add_argument("--out", default="out/sp_lay_equal_risk")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = pd.concat([pd.read_parquet(x) for x in a.picks], ignore_index=True)
    res = study(picks, pd.read_parquet(a.win_marks), greyhound_trials(), COMMISSION, commission())
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

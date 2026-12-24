"""Lay by net edge against the live rule (ledger greyhound-lay-net-edge-1224; test 6 of the approach review,
reports/greyhound_approach_review_1224/critique.md section 4). Development evidence, and a paper rule if it passes.

The live SP lay (greyhound/sp_lay.py) lays the bottom 10% of the centred residuals at a flat GBP50 of liability. For a
lay at the SP the best liability is in proportion to the edge less the commission, whatever the price, and past the
bottom 10% the edge still clears the commission for a while. So the arm laid here goes wider and stakes the thin edges
small. No model is fitted: the residuals are the full recipe's of greyhound-refit-recipe-1217 (run 50046514508, every
month from January 2024 to November 2026 fitted on the races before its first day, 5 seeds).

**The two arms**, WIN lays at the BSP on the same races, commission off a race market's gain:

- ``live``: s at or under the 10th percentile of the previous month's s, GBP50 of liability a lay;
- ``net_edge``: s at or under the 30th percentile of the previous month's s, liability k x max(0, -s - 0.02). No price
  is read. k is fixed for a month on its first day: the live arm's daily standard deviation over the net-edge arm's (at
  k = 1), both before the loss limit, over every scored day of the months before it (from February 2024, the first
  month with a previous month's scores), at least two of them. So the reading starts on 1 April 2024.

**The GBP1,000 daily loss limit**, each arm on its own, in time order, as the live trader applies it: a lay is tried 10
minutes before the off and sent only if the day's settled net, less every open lay at its full liability, less its own,
stays at or above -GBP1,000; a lay held back is tried again as races settle, until 20 seconds before the off. A race
settles ``SETTLE_MINUTES`` after its off (the trader's own paper assumption). The off times are the feature cache's.

**The rule** (every part, or it fails): over 1 April 2024 to 30 November 2026 the net-edge arm's daily Sharpe less the
live arm's has a 90% lower bound above 0 (10,000 draws of the days, the same days for both, seed 0); the net-edge arm's
deflated Sharpe is at least 0.95 at every greyhound trial counted; and over July to November 2026 its daily Sharpe is
not below the live arm's. A missing month, or more than 1% of the races without a usable off time (none, two, or one on
another day), is no reading, not a fail. These days have been looked at (the review scored this rule on them): a pass
is development evidence and allows only the paper forward test written in the ledger line.

Reads the run's artifact and, for the off times, the feature cache in S3. Nothing is written to S3, nothing reaches
Betfair, the trader is unchanged.

    python -m research.greyhound.lay_net_edge --recipe art --out out/study
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from greyhound.sp_lay import loss_room, net_after_commission
from research.greyhound import refit_recipe as rr
from research.greyhound import residual_strategies as rs
from research.greyhound.sp_lay_calibration import ae
from research.greyhound.sp_lay_equal_risk import boot_diff, describe, sharpe

log = logging.getLogger(__name__)

TAG = "greyhound-lay-net-edge-1224"
RUN = 50046514508                                        # greyhound-refit-cadence.yml task recipe
ARMS = ("live", "net_edge")
Q = {"live": 0.10, "net_edge": 0.30}
FLAT = 50.0                                              # GBP of liability a lay, the live stake
COST = 0.02                                              # taken off the edge -s before sizing
LIMIT = 1000.0                                           # GBP, the live daily loss limit
LAY_FROM, LAY_TO = 600.0, 20.0                           # seconds before the off, as the live trader
SETTLE_MINUTES = 10.0                                    # after the off (greyhound/sp_lay.py open_liability on paper)
SCALE_MONTHS = 2                                         # past months a scale needs
MONTHS = ("2024-01", "2026-11")                          # the artifact's months
LATE = ("2026-07-01", "2026-11-30")                      # where the live residual failed
MAX_NO_TIME = 0.01                                       # share of the races without an off time
MIN_BSP_LIABILITY = 10.0                                 # Betfair takes no SP lay under GBP10 (trading/config.py)
DRAWS, SEED = 10_000, 0


# --------------------------------------------------------------------------------------------------------------------
# The inputs
# --------------------------------------------------------------------------------------------------------------------

def load_recipe(folder: Path) -> tuple[pd.DataFrame, dict, dict]:
    """The run's runners in their stored order, its full-recipe cut a month, and its feature cache's hash and parts."""
    files = sorted(Path(folder).rglob("runners_*.parquet"))
    if not files:
        raise SystemExit(f"no data found: no runners_*.parquet under {folder}")
    r = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    cuts = {}
    for p in sorted(Path(folder).rglob("cuts_*.json")):
        cuts.update({m: float(c["full"]) for m, c in json.loads(p.read_text()).items() if "full" in c})
    metas = [json.loads(p.read_text()) for p in sorted(Path(folder).rglob("meta_*.json"))]
    bad = sorted({str(m.get("tag")) for m in metas} - {rr.TAG})
    if bad:
        raise SystemExit(f"not the refit recipe's artifact: tag {bad}")
    return r, cuts, {"files": [p.name for p in files], "caches": sorted({str(m.get("cache")) for m in metas})}


def cache_times(store, hashes: list[str]) -> pd.DataFrame:
    """Each race's off (race_id, t) from the feature cache the run read. Read only."""
    from greyhound.fastloop import CACHE_PREFIX
    out = []
    for h in hashes:
        key = f"{CACHE_PREFIX}/{h}/features.parquet"
        raw = store.get(key)
        if raw is None:
            raise SystemExit(f"no data found: {key} (the off times of run {RUN}'s races)")
        out.append(pd.read_parquet(io.BytesIO(raw), columns=["race_id", "t"]).drop_duplicates())
        del raw
    return pd.concat(out, ignore_index=True)


def prepare(r: pd.DataFrame, times: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The runners both arms read, in time order, and the data report: rows in and out, what was dropped and why. A race
    is dropped whole. ``off`` is seconds on the off's own clock; it is only ever compared within a day."""
    rep = {"rows_in": int(len(r)), "races_in": int(r.race_id.nunique()),
           "duplicate_rows": int(r.duplicated().sum()),
           "nulls": {c: int(r[c].isna().sum()) for c in ("day", "race_id", "won", "bsp", "p", "s_full")}}
    dropped = {}

    def drop(d, bad, why):
        ids = d.race_id[np.asarray(bad)].unique()
        out = d[~d.race_id.isin(ids)]
        dropped[why] = {"races": int(len(ids)), "rows": int(len(d) - len(out))}
        return out

    d = r.drop_duplicates().reset_index(drop=True)
    d = d.assign(month=d.day.astype(str).str[:7], _row=np.arange(len(d)))
    d = drop(d, d.groupby("race_id").day.transform("nunique") > 1, "race on two days")
    d = drop(d, d[["won", "bsp", "s_full"]].isna().any(axis=1) | ~(d.bsp > 1), "null result, SP or residual")
    # with no winner recorded every lay of the race would be booked as won
    d = drop(d, d.groupby("race_id").won.transform("sum") <= 0, "no winner recorded")
    t = times.dropna().drop_duplicates()
    t = t[~t.race_id.duplicated(keep=False)]              # a race the cache gives two offs: which, cannot be told
    off = d.race_id.map(pd.Series(pd.to_datetime(t.t).to_numpy(), index=t.race_id.to_numpy()))
    n = max(1, d.race_id.nunique())
    d = d.assign(_t=off)
    d = drop(d, d._t.isna(), "no off time in the cache")
    d = drop(d, d._t.dt.strftime("%Y-%m-%d") != d.day.astype(str), "off time on another day")
    no_time = dropped["no off time in the cache"]["races"] + dropped["off time on another day"]["races"]
    d = d.assign(off=(d._t - pd.Timestamp("2000-01-01")).dt.total_seconds())
    # the stored order is the cache's: by off, race, trap; the sort only makes that certain
    d = d.sort_values(["off", "race_id", "_row"], kind="stable").reset_index(drop=True)
    w = d.groupby("race_id").won.sum()
    rep.update({"dropped": dropped, "share_no_time": round(no_time / n, 6), "rows_out": int(len(d)),
                "races_out": int(d.race_id.nunique()), "days": int(d.day.nunique()),
                "date_range": [str(d.day.min()), str(d.day.max())] if len(d) else None,
                "races_with_two_winners": int((w > 1).sum())})
    return d.drop(columns=["_t", "_row"]), rep


# --------------------------------------------------------------------------------------------------------------------
# The arms
# --------------------------------------------------------------------------------------------------------------------

def previous_cuts(d: pd.DataFrame, q: float) -> dict[str, float]:
    """Month -> the ``q`` quantile of the month before's s. A month whose previous month is not held has none."""
    by = {m: g.to_numpy(float) for m, g in d.groupby("month").s_full}
    return {m: float(np.quantile(by[rr.prev_month(m)], q)) for m in sorted(by) if rr.prev_month(m) in by}


def unit_liability(d: pd.DataFrame) -> pd.DataFrame:
    """Each arm's liability before scale and limit: ``live`` in GBP, ``net_edge`` at k = 1. NaN cuts lay nothing."""
    s = d.s_full.to_numpy(float)
    cut = {a: d.month.map(previous_cuts(d, Q[a])).to_numpy(float) for a in ARMS}
    return d.assign(live=np.where(s <= cut["live"], FLAT, 0.0),
                    net_edge=np.where(s <= cut["net_edge"], np.maximum(0.0, -s - COST), 0.0))


def day_net(d: pd.DataFrame, liability, comm: float) -> pd.Series:
    """The net a day of lays risking ``liability`` with no loss limit, every race day of ``d`` present."""
    w = np.asarray(liability, float)
    b, w = d[w > 0], w[w > 0]
    risk, gross = rs.hold("lay", b.bsp, b.won, w)
    pr = rs.per_race(b.day, b.race_id, risk, gross, comm)
    return pr.groupby("day").net.sum().reindex(sorted(d.day.unique()), fill_value=0.0)


def scales(u: pd.DataFrame, comm: float, need: int = SCALE_MONTHS) -> dict[str, dict]:
    """Month -> k and what it was read on: the live arm's daily SD over the net-edge arm's at k = 1, on every day of the
    months BEFORE it that have a cut. A month with fewer than ``need`` such months has no scale and is not scored."""
    have = [m for m in sorted(u.month.unique()) if m in previous_cuts(u, Q["net_edge"])]
    x = u[u.month.isin(have)]
    if not len(x):
        return {}
    a, b = day_net(x, x.live, comm), day_net(x, x.net_edge, comm)
    mon = a.index.str[:7]
    out = {}
    for m in have:
        past = mon < m
        if len(set(mon[past])) < need:
            continue
        sa, sb = float(a[past].std(ddof=1)), float(b[past].std(ddof=1))
        if sa > 0 and sb > 0:
            out[m] = {"k": sa / sb, "days": int(past.sum()), "to": str(a.index[past].max())}
    return out


def limited_day(off, race, liability, gross, comm: float, limit: float = LIMIT,
                settle: float = SETTLE_MINUTES * 60.0) -> tuple[np.ndarray, np.ndarray]:
    """One day's lays under the daily loss limit, in time order (rows sorted by off). Returns which were laid and which
    were held back at their first try. At any moment the only results read are those of races settled by then."""
    off, liab, gross = np.asarray(off, float), np.asarray(liability, float), np.asarray(gross, float)
    race = np.asarray(race)
    n = len(off)
    laid, held = np.zeros(n, bool), np.zeros(n, bool)
    if not n:
        return laid, held
    first, last, done_at = off - LAY_FROM, off - LAY_TO, off + settle
    waiting: list[int] = []
    for now in np.unique(np.concatenate([first, done_at])):
        new = np.flatnonzero(first == now)
        waiting = [i for i in waiting if last[i] >= now] + new.tolist()
        if not waiting:
            continue
        closed = laid & (done_at <= now)
        profit: dict = {}
        for i in np.flatnonzero(closed):
            profit[race[i]] = profit.get(race[i], 0.0) + gross[i]
        net = net_after_commission(profit, comm)
        open_ = float(liab[laid & ~closed].sum())
        still = []
        for i in waiting:
            if loss_room(net, open_, liab[i], limit)[0]:
                laid[i] = True
                open_ += liab[i]
            else:
                held[i] = True
                still.append(i)
        waiting = still
    return laid, held


def book(d: pd.DataFrame, liability, comm: float, limit: float = LIMIT) -> pd.DataFrame:
    """The lays risking ``liability`` (> 0) with ``gross``, ``laid`` and ``held`` after the daily loss limit."""
    w = np.asarray(liability, float)
    b = d.loc[w > 0, ["day", "race_id", "off", "won", "bsp"]].assign(liability=w[w > 0])
    _, gross = rs.hold("lay", b.bsp, b.won, b.liability)
    b = b.assign(gross=gross).reset_index(drop=True)
    laid, held = np.zeros(len(b), bool), np.zeros(len(b), bool)
    for idx in b.groupby("day", sort=False).indices.values():
        x = b.iloc[idx]
        laid[idx], held[idx] = limited_day(x.off, x.race_id, x.liability, x.gross, comm, limit)
    return b.assign(laid=laid, held=held)


def net_by_day(b: pd.DataFrame, days, comm: float) -> pd.Series:
    """A book's net a day, commission off each race's gain, a day with no lay at 0."""
    x = b[b.laid]
    pr = rs.per_race(x.day, x.race_id, x.liability, x.gross, comm)
    return pr.groupby("day").net.sum().reindex(days, fill_value=0.0)


def arm_report(b: pd.DataFrame, net: pd.Series, comm: float) -> dict:
    x = b[b.laid]
    if not len(x):
        return {"lays": 0, "note": "no data found"}
    pr = rs.per_race(x.day, x.race_id, x.liability, x.gross, comm)
    bs = rr.day_bootstrap(pr.day.to_numpy(), pr.net.to_numpy(float), pr.risk.to_numpy(float))
    pc = lambda v: None if v is None else round(100 * v, 3)
    a = ae(x.day, x.won, 1.0 / x.bsp)
    q = lambda p: round(float(np.quantile(x.liability, p)), 2)
    return {**describe(net.to_numpy()), "lays": int(len(x)), "races": int(len(pr)),
            "lays_a_day": round(len(x) / len(net), 1), "liability_a_day": round(float(x.liability.sum()) / len(net), 2),
            "liability_median": q(0.5), "liability_p95": q(0.95), "liability_max": q(1.0),
            "lays_under_the_sp_minimum": int((x.liability < MIN_BSP_LIABILITY).sum()),
            "roi_%": pc(bs["ratio"]), "roi_90%": [pc(bs["lo"]), pc(bs["hi"])], "mean_bsp": round(float(x.bsp.mean()), 2),
            "ae": {k: a.get(k) for k in ("A", "E", "ae", "lo", "hi")},
            "held_back_once": int(b.held.sum()), "never_laid": int((~b.laid).sum()),
            "days_the_limit_bound": int(b[b.held].day.nunique())}


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def forward_power(per_day_sd: float | None, effect: float | None, days=(90, 180, 365, 730)) -> list[dict]:
    """The chance a paired test of ``days`` days has its 90% lower bound above 0, at this run's difference and at half
    of it (normal approximation; ``per_day_sd``: the bootstrap's standard error x the root of its days)."""
    from scipy.stats import norm
    if not per_day_sd or effect is None:
        return []
    out = []
    for n in days:
        se = per_day_sd / np.sqrt(n)
        out.append({"days": n, "half_width_90%": round(1.6449 * se, 4),
                    "power": round(float(norm.sf(1.6449 - effect / se)), 3),
                    "power_at_half": round(float(norm.sf(1.6449 - effect / 2 / se)), 3)})
    return out


def months_missing(d: pd.DataFrame, span=MONTHS) -> list[str]:
    want = [str(m) for m in pd.period_range(*span, freq="M")]
    return sorted(set(want) - set(d.month.unique()))


def paired(a: pd.Series, b: pd.Series, draws: int = DRAWS) -> dict:
    """The net-edge arm's daily Sharpe less the live arm's on the same days."""
    return boot_diff(b.to_numpy(), a.to_numpy(), draws, SEED)


def study(d: pd.DataFrame, rep: dict, stored: dict, n_trials: int, comm: float, draws: int = DRAWS) -> dict:
    from research.overfit import dsr_check
    u = unit_liability(d)
    mine = previous_cuts(d, Q["live"])
    both = sorted(set(mine) & set(stored))
    cut_check = {"months_compared": len(both),
                 "largest_difference": max((abs(mine[m] - stored[m]) for m in both), default=None),
                 "picks_that_differ": int(sum(((g.s_full <= mine[m]) != (g.s_full <= stored[m])).sum()
                                              for m, g in d[d.month.isin(both)].groupby("month")))}
    ks = scales(u, comm)
    x = u[u.month.isin(list(ks))].reset_index(drop=True)
    head = {"tag": TAG, "run": RUN, "data": rep, "cut_check": cut_check, "commission": comm, "n_trials": int(n_trials),
            "loss_limit": LIMIT, "scale": ks, "cuts": {a: previous_cuts(d, Q[a]) for a in ARMS}}
    if not len(x):
        return {**head, "verdict": "no reading: no month with a scale (no data found)"}
    days = sorted(x.day.unique())
    w = {"live": x.live.to_numpy(float), "net_edge": x.net_edge.to_numpy(float) * x.month.map(
        {m: v["k"] for m, v in ks.items()}).to_numpy(float)}
    books = {a: book(x, w[a], comm) for a in ARMS}
    net = {a: net_by_day(books[a], days, comm) for a in ARMS}
    diff = paired(net["live"], net["net_edge"], draws)
    dsr = dsr_check(net["net_edge"].to_numpy(), n_trials)
    late = [z for z in days if LATE[0] <= z <= LATE[1]]
    late_diff = paired(net["live"][late], net["net_edge"][late], draws)
    missing = months_missing(d)
    why = ([f"months missing: {', '.join(missing)}"] if missing else []) + (
        [f"no off time on {rep['share_no_time']:.2%} of the races"] if rep["share_no_time"] > MAX_NO_TIME else [])
    lo = diff["diff_90%"][0]
    s_late = {a: sharpe(net[a][late].to_numpy()) for a in ARMS}      # unrounded: a hair below 0 is below 0
    checks = {"sharpe_difference_lower_bound_above_zero": bool(lo is not None and lo > 0),
              "deflated_sharpe_at_least_0.95": bool(dsr.get("passed")),
              "jul_nov_2026_not_worse": bool(None not in s_late.values()
                                             and s_late["net_edge"] >= s_late["live"])}
    # the lays Betfair would refuse left out before the limit: described, never in the rule
    small = book(x, np.where(w["net_edge"] >= MIN_BSP_LIABILITY, w["net_edge"], 0.0), comm)
    small_net = net_by_day(small, days, comm)
    half = lambda z: z[:4] + (" H1" if int(z[5:7]) <= 6 else " H2")
    periods = []
    for h in sorted({half(z) for z in days}):
        dd = [z for z in days if half(z) == h]
        s = {a: sharpe(net[a][dd].to_numpy()) for a in ARMS}
        periods.append({"period": h, "days": len(dd), **{a: {"pnl": round(float(net[a][dd].sum()), 2),
                                                             "sharpe": None if s[a] is None else round(s[a], 4)}
                                                         for a in ARMS}})
    lo_, hi_ = diff["diff_90%"]
    per_day = (hi_ - lo_) / (2 * 1.6449) * np.sqrt(len(days)) if lo_ is not None else None
    verdict = "no reading: " + "; ".join(why) if why else ("passed" if all(checks.values()) else "failed")
    return {**head, "window": [days[0], days[-1]], "days": len(days), "races": int(x.race_id.nunique()),
            "arms": {a: arm_report(books[a], net[a], comm) for a in ARMS}, "sharpe_diff": diff,
            "net_edge_dsr": {k: dsr.get(k) for k in ("sharpe", "sr_star", "dsr", "passed", "n_obs", "n_trials", "reason")},
            "late": {"window": list(LATE), **late_diff, **{a: describe(net[a][late].to_numpy()) for a in ARMS}},
            "checks": checks, "verdict": verdict,
            "beside": {"lays_under_gbp10_left_out": {**arm_report(small, small_net, comm),
                                                     "sharpe_diff": paired(net["live"], small_net, draws)},
                       "by_half_year": periods, "forward_power": forward_power(per_day, diff["diff"])},
            "reading": "development evidence on days already looked at: a pass allows only the paper forward test in the "
                       "ledger line, never a change to the live lay"}


def markdown(r: dict) -> str:
    L = [f"## Lay by net edge against the live rule ({TAG})", "", f"**Verdict: {r['verdict']}**", ""]
    L += [f"Residuals: run {r['run']} (full recipe). Commission {r['commission']} of a race's gain; daily loss limit "
          f"GBP{r['loss_limit']:,.0f} an arm; {r['n_trials']:,} greyhound trials counted.", "",
          f"Data: {json.dumps(r['data'])}", "", f"Live cut against the run's own: {json.dumps(r['cut_check'])}", ""]
    if "arms" not in r:
        return "\n".join(L) + "\n"
    c, f = r["checks"], r["sharpe_diff"]
    L += [f"{r['reading'][0].upper()}{r['reading'][1:]}.", "",
          f"{r['window'][0]} to {r['window'][1]}: {r['days']} days, {r['races']:,} races. WIN lays at the BSP.", "",
          "| Check | Result | Held |", "|---|---|---|",
          f"| Daily Sharpe, net edge less live, 90% lower bound above 0 | {f['diff']} ({f['diff_90%'][0]} to "
          f"{f['diff_90%'][1]}) | {c['sharpe_difference_lower_bound_above_zero']} |",
          f"| Net edge's deflated Sharpe at least 0.95 | {r['net_edge_dsr']['dsr']} | {c['deflated_sharpe_at_least_0.95']} |",
          f"| July to November 2026 not worse | {r['late']['diff']} ({r['late']['diff_90%'][0]} to "
          f"{r['late']['diff_90%'][1]}) | {c['jul_nov_2026_not_worse']} |", "",
          "| Arm | Lays a day | Liability a day | P&L GBP | Day SD | Daily Sharpe | Worst day | 5% CVaR | Return % (90%) | "
          "A/E | Days the limit bound | Never laid |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [(a, r["arms"][a]) for a in ARMS]
    rows.append(("net_edge, lays under GBP10 left out (beside the rule)", r["beside"]["lays_under_gbp10_left_out"]))
    for name, a in rows:
        if not a.get("lays"):
            L.append(f"| {name} | no data found |" + " |" * 10)
            continue
        L.append(f"| {name} | {a['lays_a_day']} | {a['liability_a_day']} | {a['pnl']} | {a['sd']} | {a['sharpe']} | "
                 f"{a['worst_day']} | {a['cvar_5%']} | {a['roi_%']} ({a['roi_90%'][0]} to {a['roi_90%'][1]}) | "
                 f"{a['ae'].get('ae')} | {a['days_the_limit_bound']} | {a['never_laid']} |")
    e = r["arms"]["net_edge"]
    if e.get("lays"):
        L += ["", f"Net edge's liability a lay: median GBP{e['liability_median']}, 95th percentile "
                  f"GBP{e['liability_p95']}, largest GBP{e['liability_max']}; {e['lays_under_the_sp_minimum']:,} of "
                  f"{e['lays']:,} lays are under Betfair's GBP10 minimum."]
    L += ["", "| Half year | Days | Live P&L | Live Sharpe | Net edge P&L | Net edge Sharpe |", "|---|---|---|---|---|---|"]
    L += [f"| {p['period']} | {p['days']} | {p['live']['pnl']} | {p['live']['sharpe']} | {p['net_edge']['pnl']} | "
          f"{p['net_edge']['sharpe']} |" for p in r["beside"]["by_half_year"]]
    L += ["", "| Month | Scale k | Days read | To |", "|---|---|---|---|"]
    L += [f"| {m} | {v['k']:.1f} | {v['days']} | {v['to']} |" for m, v in r["scale"].items()]
    L += ["", "Power of a paper forward test (chance its 90% lower bound is above 0), at this run's difference and half:",
          "", "| Days | 90% half-width | Power | Power at half |", "|---|---|---|---|"]
    L += [f"| {p['days']} | {p['half_width_90%']} | {p['power']} | {p['power_at_half']} |"
          for p in r["beside"]["forward_power"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    from greyhound.costs import commission
    from research.greyhound.trial_count import greyhound_trials
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recipe", required=True, help=f"a folder holding run {RUN}'s recipe-<year>-<half> artifacts")
    ap.add_argument("--times", default=None, help="a parquet of race_id and t instead of the feature cache in S3")
    ap.add_argument("--out", default="out/study")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r, cuts, src = load_recipe(Path(a.recipe))
    if a.times:
        times = pd.read_parquet(a.times, columns=["race_id", "t"])
    else:
        from sources.common import Store
        times = cache_times(Store(), src["caches"])
    d, rep = prepare(r, times)
    res = study(d, {**rep, **src, "times": a.times or "the feature cache"}, cuts, greyhound_trials(), commission())
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(f"{TAG}: {res['verdict']} ({out / 'report.md'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

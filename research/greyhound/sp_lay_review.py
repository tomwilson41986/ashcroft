"""The residual's SP lays reviewed (ledger greyhound-sp-lay-review-1130): where the live lay's return comes from, how a
day of it is spread, a fair-price cap, the races with a withdrawn runner, and stakes by pick strength.

The live strategy (greyhound/sp_lay.py) lays at the Betfair SP, in the WIN market and in the race's PLACE market, every
runner whose centred residual on the BSP (research/greyhound/sp_offset.py, frozen in sp_offset_forward.py) is in the
bottom 10% (lay_bottom10), GBP50 of liability a lay, and skips a race where a runner is withdrawn. The development
screen (research/greyhound/residual_strategies.py, greyhound-residual-strategies-1121) read lay_place_sp +2.662% (t
8.34) and lay_sp +1.345% (t 7.28). This study reads the same out-of-sample residual (three test folds 2024, 2025,
Jan-May 2026, the mean of 20 seeds, cuts from each fit's early-stopping days), the same picks and the same settlement
(a lay risking 1, netted by race and market, commission off a race's gain), for the win lay and the place lay:

1. **Splits** (descriptive, 0 trials): the return on liability with its 90% interval by day and t, by field size, by
   the places the place market pays (its winners in the price file), by place SP band, by win SP band, by pick
   strength (the bottom 2%, 2-5% and 5-10% of the centred residual, each fold's own cuts) and by fold. The daily
   distribution at GBP50 a lay: mean, standard deviation, the 5th percentile of a day and of a 3-day run.
2. **A fair-price cap**: lay at the SP only when the SP is at or under k x a card-time forecast of the BSP. A
   forecast must be out of sample over the folds; the stores that hold one (greyhound/live/oos_prices_*,
   greyhound/research/pred, greyhound/research/oos_prices_*: every one written by greyhound/fastloop.py from
   2026-06-01 or later) are probed and their coverage of the folds reported. No rule is registered: a reading is
   only made, as descriptive and unregistered, if a probe finds a forecast covering every fold.
3. **Withdrawn runners**: a race whose GB win market in Betfair's price file lists a selection with no BSP while
   others have one (a runner removed before the off). How many study races had one, whether the races are in the
   study's rows; two registered rules, lay_sp_withdrawn and lay_place_withdrawn (the picks in those races, settled at
   the SP), beside the picks in races without (descriptive).
4. **Sizing by pick strength** (descriptive): the three tiers, and liability in proportion to the tier (3, 2, 1 for
   the bottom 2%, 2-5%, 5-10%) beside flat liability.

    python -m research.greyhound.sp_lay_review --out out/study

``--drop-match trainer`` (the trainer drop test, the owner, 7 Dec 2026; ledger greyhound-trainer-drop-1207): the same
study with every card-safe feature whose name contains one of the given words withheld from the residual. GBGB serves a
past run with the dog's trainer of today, so a trainer feature may carry the dog's later yard into its earlier runs.
Each fold's per-race log-loss is written beside the report (race_gains.parquet) so two arms can be paired race by race.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_strategies as rs

log = logging.getLogger(__name__)

TAG = "greyhound-sp-lay-review-1130"
SEEDS = rs.SEEDS
DROP_FEATURES = rs.DROP_FEATURES
LAY_CUT = rs.LAY_CUT                                   # lay_bottom10
LIABILITY = 50.0                                       # GBP a lay, each market (greyhound/sp_lay.py CONFIG)
#: (tier, the cut above which it starts or None, the cut at or under which it ends): each fold's own cuts
TIERS = (("bottom2", None, "lay_bottom2"), ("2-5", "lay_bottom2", "lay_bottom5"), ("5-10", "lay_bottom5", "lay_bottom10"))
TIER_WEIGHT = {"bottom2": 3.0, "2-5": 2.0, "5-10": 1.0}
WIN_BANDS = (1.0, 3.0, 5.0, 8.0, 12.0, 20.0, np.inf)
PLACE_BANDS = (1.0, 1.5, 2.0, 3.0, 5.0, np.inf)
RATIO_BANDS = (0.0, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, np.inf)
FAIR_KS = (("lay_cap_fair_100", 1.00), ("lay_cap_fair_110", 1.10), ("lay_cap_fair_125", 1.25))
GOOD_COVERAGE = 0.8                                    # of the picks, in every fold, for a forecast to be read
#: the registered rules (2): (rule, market) - the lay_bottom10 picks in races with a withdrawn selection, at the SP
RULES = (("lay_sp_withdrawn", "win"), ("lay_place_withdrawn", "place"))
MARKETS = {"win": ("bsp", "won"), "place": ("place_bsp", "placed")}
KEY = ["race_date", "race_time", "track"]
FORECAST_PREFIXES = ("greyhound/live/", "greyhound/research/")
DAY_FILE = re.compile(r"^(.*)/(\d{4}-\d{2}-\d{2})\.parquet$")
PRICE_COLS = ["market", "country", "event_id", "selection_id", "race_date", "race_time", "track", "trap", "bsp",
              "ppwap", "morningwap", "morning_vol", "pp_vol", "win_lose"]


# --------------------------------------------------------------------------------------------------------------------
# The picks and their settlement
# --------------------------------------------------------------------------------------------------------------------

def fold_label(test) -> str:
    lo, hi = test
    return lo[:4] if lo[:4] == hi[:4] and lo[5:] == "01-01" and hi[5:] == "12-31" else f"{lo} to {hi}"


def tier(s, cuts: dict) -> np.ndarray:
    """Each pick's strength tier by its centred residual ``s`` against the fold's cuts ("" past the lay_bottom10 cut)."""
    s = np.asarray(s, float)
    out = np.full(len(s), "", dtype=object)
    for name, lo, hi in TIERS:
        m = s <= cuts[hi]
        if lo is not None:
            m &= s > cuts[lo]
        out[m & (out == "")] = name
    return out


def band(x, edges, missing: str = "no price") -> np.ndarray:
    """Each value's band "a-b" (a < x <= b), the last ">a"; a missing or non-positive value is ``missing``."""
    x = np.asarray(x, float)
    out = np.full(len(x), missing, dtype=object)
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.isfinite(x) & (x > a) & (x <= b)
        out[m] = f">{a:g}" if not np.isfinite(b) else f"{a:g}-{b:g}"
    return out


def lay_picks(folds: list[dict]) -> pd.DataFrame:
    """Every lay_bottom10 pick with a win SP over the folds, with its fold, tier and the runners in its race."""
    out = []
    for f in folds:
        r = f["_runners"]
        runners = r.groupby("race_id").race_id.transform("size")
        b = rs.selected(r.assign(runners=runners), f["cuts"], "lay")
        b = b[b.bsp > 1]
        out.append(b.assign(fold=fold_label(f["test"]), tier=tier(b.s, f["cuts"])))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def market_rows(p: pd.DataFrame, market: str) -> pd.DataFrame:
    """The picks a market can settle: the win SP, or a place SP with the place result (a whole-race place market)."""
    if market == "win":
        return p[p.bsp > 1]
    return p[(p.place_bsp > 1) & p.placed.notna()]


def settle(p: pd.DataFrame, market: str, comm: float, w=None) -> pd.DataFrame:
    """The lays of ``p`` in ``market`` (already ``market_rows``), risking ``w`` (1 each), netted by race."""
    price, outcome = MARKETS[market]
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    risk, gross = rs.hold("lay", p[price], p[outcome], w)
    return rs.per_race(p.day, p.race_id, risk, gross, comm)


def fold_of_day(day, folds=None) -> np.ndarray:
    from research.greyhound.sp_offset import FOLDS
    day = np.asarray(day).astype(str)
    out = np.full(len(day), "", dtype=object)
    for lo, hi in (folds or FOLDS):
        out[(day >= lo) & (day <= hi)] = fold_label((lo, hi))
    return out


def reading(pr: pd.DataFrame, n_trials: int, lays: int | None = None, folds=None) -> dict:
    """A rule's reading on its per-race frame: return on liability, 90% by day, t, deflated Sharpe, each fold's
    return and how many are positive."""
    from research.greyhound.sp_harness import read
    if not len(pr):
        return {"bets": 0, "note": "no data found"}
    out = read(pr, n_trials)
    out["lays"] = int(lays) if lays is not None else out.get("bets")
    fl = fold_of_day(pr.day, folds)
    by = []
    for name in pd.unique(fl):
        one = read(pr[fl == name], n_trials)
        by.append({"fold": name, "roi_%": one.get("roi_%"), "bets": one.get("bets")})
    out["folds"] = by
    out["folds_positive"] = sum(1 for x in by if (x.get("roi_%") or 0) > 0)
    return out


def brief(r: dict) -> dict:
    return {k: r.get(k) for k in ("lays", "bets", "days", "roi_%", "roi_90%", "t")}


def split(p: pd.DataFrame, by: str, comm: float, n_trials: int, order=None) -> list[dict]:
    """The win lay and the place lay of each group of ``p[by]`` (each group netted by race on its own)."""
    rows = []
    groups = order if order is not None else sorted(pd.unique(p[by].astype(str)))
    for g in groups:
        x = p[p[by].astype(str) == str(g)]
        row = {"group": str(g)}
        for m in MARKETS:
            b = market_rows(x, m)
            row[m] = brief(reading(settle(b, m, comm), n_trials, lays=len(b))) if len(b) else {"lays": 0}
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# A day of it at GBP50 a lay
# --------------------------------------------------------------------------------------------------------------------

def daily(pr: pd.DataFrame, liability: float = LIABILITY) -> pd.Series:
    """The net a day (GBP) at ``liability`` a unit of risk, the days in order."""
    return (pr.groupby("day").net.sum() * liability).sort_index()


def distribution(d: pd.Series, run: int = 3) -> dict:
    """Mean, standard deviation and percentiles of a day, the 5th percentile and worst of a ``run``-day run (the
    rolling sum over consecutive study days with bets)."""
    if not len(d):
        return {"days": 0, "note": "no data found"}
    v = d.to_numpy(float)
    q = lambda a, p: round(float(np.percentile(a, p)), 2)
    out = {"days": int(len(v)), "mean": round(float(v.mean()), 2), "sd": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
           "p1": q(v, 1), "p5": q(v, 5), "p10": q(v, 10), "p25": q(v, 25), "median": q(v, 50), "p75": q(v, 75),
           "p95": q(v, 95), "worst_day": round(float(v.min()), 2), "share_of_days_below_zero": round(float((v < 0).mean()), 3)}
    if len(v) >= run:
        r = d.rolling(run).sum().dropna().to_numpy(float)
        out.update({f"p5_{run}day": q(r, 5), f"worst_{run}day": round(float(r.min()), 2), f"mean_{run}day": round(float(r.mean()), 2)})
    return out


# --------------------------------------------------------------------------------------------------------------------
# The price files: each race's market (withdrawn selections, the places paid)
# --------------------------------------------------------------------------------------------------------------------

def race_keys(x: pd.DataFrame) -> pd.DataFrame:
    """``x`` with its date, off time and track in one form (YYYY-MM-DD, HH:MM, the name as given)."""
    return x.assign(race_date=pd.to_datetime(x.race_date.astype(str), errors="coerce").dt.strftime("%Y-%m-%d"),
                    race_time=x.race_time.astype(str).str[:5], track=x.track.astype(str).str.strip())


def market_table(prices: pd.DataFrame, market: str) -> pd.DataFrame:
    """One row a race (date, off time, track) of the GB ``market`` files: its selections, how many have a BSP, its
    winners (the places paid, for a place market), whether two selections share a trap, and how many markets the
    files hold for the race (the one with most priced selections is kept)."""
    from greyhound.data import canonical_track
    cols = KEY + ["markets", "selections", "priced", "winners", "trap_shared"]
    p = prices[prices.market == market]
    if not len(p):
        return pd.DataFrame(columns=cols)
    u = pd.Series(p.track.dropna().astype(str).unique())
    p = race_keys(p.assign(track=p.track.map(dict(zip(u, canonical_track(u))))))
    ev = p.event_id if "event_id" in p else pd.Series(0, index=p.index)
    wl = p.win_lose if "win_lose" in p else pd.Series(np.nan, index=p.index)
    p = p.assign(event_id=ev.fillna(-1), _priced=(p.bsp > 1).astype(int), _won=(wl == 1).astype(int))
    p = p.assign(_dup=(p.duplicated(KEY + ["event_id", "trap"]) & p.trap.notna()).astype(int))
    g = p.groupby(KEY + ["event_id"], as_index=False).agg(selections=("_priced", "size"), priced=("_priced", "sum"),
                                                           winners=("_won", "sum"), trap_shared=("_dup", "max"))
    g["markets"] = g.groupby(KEY).event_id.transform("size")
    g = g.sort_values("priced", kind="mergesort").drop_duplicates(KEY, keep="last")
    g["trap_shared"] = g.trap_shared.astype(bool)
    return g[cols].reset_index(drop=True)


def race_flags(races: pd.DataFrame, win: pd.DataFrame, place: pd.DataFrame) -> pd.DataFrame:
    """Per race (``races``: race_id and its key): the win market's selections and priced count, ``withdrawn`` (a
    selection with no BSP beside priced ones; NaN where the race has no win market), ``trap_shared``, and the place
    market's places paid (NaN where none, or no winner recorded)."""
    r = race_keys(races.drop_duplicates("race_id"))[["race_id"] + KEY]
    w = win.rename(columns={"selections": "win_selections", "priced": "win_priced", "markets": "win_markets"})
    r = r.merge(w[KEY + ["win_markets", "win_selections", "win_priced", "trap_shared"]], on=KEY, how="left")
    pl = place.rename(columns={"selections": "place_selections", "priced": "place_priced", "winners": "places_paid"})
    r = r.merge(pl[KEY + ["place_selections", "place_priced", "places_paid"]], on=KEY, how="left")
    has = r.win_selections.notna()
    r["withdrawn"] = np.where(has, (r.win_priced >= 1) & (r.win_selections > r.win_priced), np.nan)
    r["places_paid"] = r.places_paid.where(r.places_paid > 0)
    return r


def withdrawal_census(pre: pd.DataFrame, flags: pd.DataFrame) -> dict:
    """Every cache race of the folds (``pre``: race_id, kept, priced) against its win market: how many had a withdrawn
    selection, and of those how many the study reads (kept), how many it leaves out as not wholly priced and as
    touched by a twin row."""
    x = pre.merge(flags[["race_id", "withdrawn", "trap_shared", "win_selections"]], on="race_id", how="left")
    has = x.withdrawn.notna()
    wd = has & (x.withdrawn == 1)
    out = {"fold_races_in_cache": int(len(x)), "with_a_win_market": int(has.sum()),
           "with_a_withdrawn_selection": int(wd.sum()),
           "withdrawn_and_in_study_rows": int((wd & x.kept).sum()),
           "withdrawn_not_wholly_priced": int((wd & ~x.priced).sum()),
           "withdrawn_wholly_priced_but_twin_touched": int((wd & x.priced & ~x.kept).sum()),
           "study_races": int(x.kept.sum()), "study_races_with_a_win_market": int((has & x.kept).sum()),
           "study_races_withdrawn": int((wd & x.kept).sum()),
           "trap_shared_in_market": int((has & (x.trap_shared == True)).sum()),           # noqa: E712
           "trap_shared_and_in_study_rows": int((has & (x.trap_shared == True) & x.kept).sum())}  # noqa: E712
    out["share_of_study_races_withdrawn"] = round(out["study_races_withdrawn"] / max(1, out["study_races_with_a_win_market"]), 4)
    return out


# --------------------------------------------------------------------------------------------------------------------
# A card-time forecast of the BSP (the fair-price cap)
# --------------------------------------------------------------------------------------------------------------------

def in_ranges(days, ranges) -> list[str]:
    return [d for d in days if any(lo <= d <= hi for lo, hi in ranges)]


def probe_forecasts(store, ranges, prefixes=FORECAST_PREFIXES, max_mb: float = 300.0) -> list[dict]:
    """Every out-of-sample price store a fit writes (day files ``<prefix>/<day>.parquet``, or single files under a
    ``pred`` folder), with its days and how many fall in ``ranges`` (the study's folds)."""
    cands, singles = {}, []
    for pfx in prefixes:
        try:
            keys = store.listing(pfx)
        except Exception as e:                                       # a store that cannot be listed is reported
            cands[pfx] = {"source": pfx, "kind": "unlisted", "error": str(e)}
            continue
        for k, size in keys.items():
            if not k.endswith(".parquet") or not ("oos_prices" in k or "/pred" in k):
                continue
            m = DAY_FILE.match(k)
            if m:
                cands.setdefault(m.group(1), {"source": m.group(1), "kind": "day files", "days": []})["days"].append(m.group(2))
            else:
                singles.append((k, size))
    out = []
    for c in cands.values():
        if c["kind"] != "day files":
            out.append(c)
            continue
        days = sorted(c.pop("days"))
        c.update({"first": days[0], "last": days[-1], "n_days": len(days), "days_in_folds": len(in_ranges(days, ranges))})
        out.append(c)
    for k, size in singles:
        c = {"source": k, "kind": "file", "mb": round(size / 1e6, 1)}
        if size > max_mb * 1e6:
            c["note"] = "not read: too large"
            out.append(c)
            continue
        try:
            t = store.get_parquet(k)
        except Exception as e:
            c["note"] = f"not read: {e}"
            out.append(c)
            continue
        if t is None or not len(t) or "race_date" not in t:
            c["note"] = "no rows or no race_date"
            out.append(c)
            continue
        days = sorted(pd.to_datetime(t.race_date.astype(str), errors="coerce").dt.strftime("%Y-%m-%d").dropna().unique())
        c.update({"first": days[0] if days else None, "last": days[-1] if days else None, "n_days": len(days),
                  "days_in_folds": len(in_ranges(days, ranges)), "has_pred_bsp": "pred_bsp" in t})
        out.append(c)
    return sorted(out, key=lambda c: -(c.get("days_in_folds") or 0))


def load_forecast(store, cand: dict, ranges) -> pd.DataFrame:
    """A probed forecast's rows on the folds' days."""
    if cand["kind"] == "day files":
        days = in_ranges(pd.date_range(cand["first"], cand["last"]).strftime("%Y-%m-%d"), ranges)
        parts = [store.get_parquet(f"{cand['source']}/{d}.parquet") for d in days]
        t = pd.concat([x for x in parts if x is not None and len(x)], ignore_index=True) if parts else pd.DataFrame()
    else:
        t = store.get_parquet(cand["source"])
    if t is None or not len(t) or "pred_bsp" not in t:
        return pd.DataFrame()
    t = t.assign(race_date=pd.to_datetime(t.race_date.astype(str), errors="coerce").dt.strftime("%Y-%m-%d"))
    return t[t.race_date.isin(in_ranges(t.race_date.dropna().unique(), ranges))]


def attach_forecast(runners: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """``runners`` with ``fc_bsp``: the forecast's pred_bsp by race and dog (or by date, off time, track and trap)."""
    out = runners.drop(columns=[c for c in ("fc_bsp",) if c in runners])
    if not len(fc):
        return out.assign(fc_bsp=np.nan)
    if {"race_id", "dog_id"} <= set(fc) and {"race_id", "dog_id"} <= set(out):
        k = ["race_id", "dog_id"]
        f = fc[k + ["pred_bsp"]].dropna(subset=k).assign(race_id=lambda x: x.race_id.astype("int64"),
                                                          dog_id=lambda x: x.dog_id.astype("int64"))
        o = out.assign(_r=out.race_id.astype("int64"), _d=out.dog_id.astype("int64"))
        j = o.merge(f.drop_duplicates(k, keep="last").rename(columns={"race_id": "_r", "dog_id": "_d"}),
                    on=["_r", "_d"], how="left")
        return j.drop(columns=["_r", "_d"]).rename(columns={"pred_bsp": "fc_bsp"})
    k = KEY + ["trap"]
    if not set(k) <= set(fc):
        return out.assign(fc_bsp=np.nan)
    f = race_keys(fc)[k + ["pred_bsp"]].assign(trap=lambda x: pd.to_numeric(x.trap, errors="coerce"))
    o = race_keys(out).assign(trap=pd.to_numeric(out.trap, errors="coerce"))
    j = o.merge(f.dropna(subset=["trap"]).drop_duplicates(k, keep="last"), on=k, how="left")
    return out.assign(fc_bsp=j.pred_bsp.to_numpy(float))


def fair_cap(p: pd.DataFrame, k: float, price: str = "bsp", fc: str = "fc_bsp") -> pd.DataFrame:
    """The picks laid only where the SP ``price`` is at or under ``k`` x the forecast ``fc`` (no forecast: no lay)."""
    return p[(p[fc] > 1) & (p[price] <= k * p[fc])]


# --------------------------------------------------------------------------------------------------------------------
# The review
# --------------------------------------------------------------------------------------------------------------------

def review(p: pd.DataFrame, comm: float, n_trials: int, folds=None) -> dict:
    """Everything the study reads off the picks ``p`` (``lay_picks``, with ``withdrawn``, ``places_paid`` and, where a
    forecast was found, ``fc_bsp``)."""
    res = {"n_trials": int(n_trials), "picks": int(len(p))}
    # the reference: the two lays as registered before (counted before), and their daily distribution at GBP50
    ref, per = {}, {}
    for m in MARKETS:
        b = market_rows(p, m)
        per[m] = settle(b, m, comm)
        ref[m] = reading(per[m], n_trials, lays=len(b), folds=folds)
    res["reference"] = {"lay_sp (counted before)": ref["win"], "lay_place_sp (counted before)": ref["place"]}
    dw, dp = daily(per["win"]), daily(per["place"])
    both = dw.add(dp, fill_value=0.0).sort_index()
    lays_a_day = {m: round(len(market_rows(p, m)) / max(1, p.day.nunique()), 2) for m in MARKETS}
    res["daily_gbp50"] = {"win": distribution(dw), "place": distribution(dp), "win_and_place": distribution(both),
                          "lays_a_day": lays_a_day, "liability": LIABILITY}
    # 1. the splits
    x = p.assign(field=p.runners.astype(int).astype(str),
                 places=np.where(p.places_paid.notna(), p.places_paid.fillna(0).astype(int).astype(str), "no data found")
                 if "places_paid" in p else "no data found",
                 place_band=band(p.place_bsp, PLACE_BANDS), win_band=band(p.bsp, WIN_BANDS))
    band_order = lambda edges, extra: [f">{a:g}" if not np.isfinite(b) else f"{a:g}-{b:g}"
                                       for a, b in zip(edges[:-1], edges[1:])] + extra
    res["splits"] = {
        "field": split(x, "field", comm, n_trials),
        "places_paid": split(x, "places", comm, n_trials),
        "place_sp_band": split(x, "place_band", comm, n_trials, band_order(PLACE_BANDS, ["no price"])),
        "win_sp_band": split(x, "win_band", comm, n_trials, band_order(WIN_BANDS, [])),
        "tier": split(x, "tier", comm, n_trials, [t for t, *_ in TIERS]),
        "fold": split(x, "fold", comm, n_trials, list(pd.unique(x.fold))),
    }
    res["places_paid_note"] = None if (x.places != "no data found").any() else \
        "no data found: no place market in the price files names a winner for these races"
    # 4. sizing by pick strength: flat against liability in proportion to the tier, at the same mean liability a lay
    sizing = {}
    for m in MARKETS:
        b = market_rows(p, m)
        if not len(b):
            sizing[m] = {"note": "no data found"}
            continue
        w = b.tier.map(TIER_WEIGHT).to_numpy(float)
        w = w / w.mean()
        pw = settle(b, m, comm, w)
        sizing[m] = {"flat": brief(ref[m]), "by_tier": brief(reading(pw, n_trials, lays=len(b), folds=folds)),
                     "weights": TIER_WEIGHT, "flat_daily_gbp50": distribution(daily(per[m])),
                     "by_tier_daily_gbp50": distribution(daily(pw))}
    res["sizing"] = sizing
    # 3. the withdrawn runners: the registered rules and the picks in races without (descriptive)
    wd = p.withdrawn if "withdrawn" in p else pd.Series(np.nan, index=p.index)
    res["withdrawn"] = {"picks_with_a_win_market": int(wd.notna().sum()), "picks_in_withdrawn_races": int((wd == 1).sum())}
    rules = []
    for name, m in RULES:
        b = market_rows(p[wd == 1], m)
        r = reading(settle(b, m, comm), n_trials, lays=len(b), folds=folds) if len(b) else \
            {"bets": 0, "note": "no data found: no pick in a race with a withdrawn selection"}
        lo = (r.get("roi_90%") or [None])[0]
        rules.append({"rule": name, "market": m, "definition": f"the lay_bottom10 picks in races whose GB win market "
                      f"lists a selection with no BSP beside priced ones, laid risking 1 at the {m} SP",
                      "pooled": r, "pass": bool(lo is not None and lo > 0 and r.get("folds_positive", 0) >= 2
                                                and r.get("dsr_passed"))})
    res["rules"] = rules
    res["withdrawn"]["races_without"] = {
        m: brief(reading(settle(market_rows(p[wd == 0], m), m, comm), n_trials, lays=len(market_rows(p[wd == 0], m))))
        for m in MARKETS}
    # 2. the fair-price cap: read only with a forecast covering every fold, and then descriptive (not registered)
    res["fair_cap"] = fair_cap_reading(p, comm, n_trials, folds)
    res["passed"] = [r["rule"] for r in rules if r["pass"]]
    return res


def coverage_by_fold(p: pd.DataFrame) -> dict:
    if "fc_bsp" not in p:
        return {}
    return {f: round(float((g.fc_bsp > 1).mean()), 3) for f, g in p.groupby("fold", sort=False)}


def fair_cap_reading(p: pd.DataFrame, comm: float, n_trials: int, folds=None) -> dict:
    cov = coverage_by_fold(p)
    if not cov or min(cov.values()) < GOOD_COVERAGE:
        return {"status": "no data found", "coverage_of_picks_by_fold": cov, "rules": [],
                "note": "no card-time forecast of the BSP covers the folds out of sample; no fair-cap rule is read"}
    out = {"status": "forecast found", "coverage_of_picks_by_fold": cov, "registered": False,
           "note": "descriptive only: no forecast was known to cover the folds when the study was registered",
           "rules": [], "ratio_bands": []}
    for name, k in FAIR_KS:
        b = fair_cap(market_rows(p, "win"), k)
        out["rules"].append({"rule": name, "market": "win", "k": k,
                             "pooled": reading(settle(b, "win", comm), n_trials, lays=len(b), folds=folds)})
        if "fc_place_bsp" in p:
            b = fair_cap(market_rows(p, "place"), k, "place_bsp", "fc_place_bsp")
            out["rules"].append({"rule": name.replace("lay_", "lay_place_"), "market": "place", "k": k,
                                 "pooled": reading(settle(b, "place", comm), n_trials, lays=len(b), folds=folds)})
    if "fc_place_bsp" not in p:
        out["place_note"] = "no data found: the forecast holds no place price, so no place cap is read"
    x = p.assign(ratio_band=band(p.bsp / p.fc_bsp.where(p.fc_bsp > 1), RATIO_BANDS, "no forecast"))
    order = [f">{a:g}" if not np.isfinite(b) else f"{a:g}-{b:g}" for a, b in zip(RATIO_BANDS[:-1], RATIO_BANDS[1:])]
    out["ratio_bands"] = split(x, "ratio_band", comm, n_trials, order + ["no forecast"])
    return out


# --------------------------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------------------------

def _cells(r: dict) -> str:
    return f"{r.get('lays', 0)} | {r.get('roi_%', '')} | {r.get('roi_90%', '')} | {r.get('t', '')}"


def markdown(res: dict) -> str:
    rv = res["review"]
    md = [f"## The residual's SP lays reviewed ({TAG})", "",
          f"The out-of-sample residual (the mean of {res.get('seeds', 20)} seeds; tests 2024, 2025, Jan-May 2026), the "
          "lay_bottom10 picks, a lay risking 1 at the win SP and at the place SP, netted by race and market, "
          f"{res.get('commission', 0.02):.0%} off a gain. Return on liability, 90% interval by day. Deflated Sharpe at "
          f"{rv['n_trials']:,} greyhound trials. {rv['picks']:,} picks.", "",
          "### Registered rules", "",
          "| Rule | Lays | Return % | 90% | t | Deflated Sharpe | Folds + | Pass |", "|---|---|---|---|---|---|---|---|"]
    for r in rv["rules"]:
        p = r["pooled"]
        md.append(f"| {r['rule']} | {p.get('lays', 0)} | {p.get('roi_%', '')} | {p.get('roi_90%', '')} | {p.get('t', '')} | "
                  f"{p.get('dsr', '')} | {p.get('folds_positive', '')} | {r['pass']} |" + (f" {p['note']}" if p.get("note") else ""))
    for name, p in rv["reference"].items():
        md.append(f"| {name} | {p.get('lays', 0)} | {p.get('roi_%', '')} | {p.get('roi_90%', '')} | {p.get('t', '')} | "
                  f"{p.get('dsr', '')} | {p.get('folds_positive', '')} | |")
    md += ["", f"Passed (90% above zero, two of three folds positive, deflated Sharpe passed): {rv['passed'] or 'none'}."]
    d = rv["daily_gbp50"]
    md += ["", f"### A day at GBP{d['liability']:g} a lay (lays a day: win {d['lays_a_day']['win']}, place "
           f"{d['lays_a_day']['place']})", "",
           "| Market | Days | Mean | SD | 1st pct | 5th pct | 10th pct | Median | 95th pct | Worst day | Days below 0 | "
           "3-day: 5th pct | 3-day: worst | 3-day: mean |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("win", "place", "win_and_place"):
        x = d[m]
        md.append(f"| {m} | {x.get('days')} | {x.get('mean')} | {x.get('sd')} | {x.get('p1')} | {x.get('p5')} | "
                  f"{x.get('p10')} | {x.get('median')} | {x.get('p95')} | {x.get('worst_day')} | "
                  f"{x.get('share_of_days_below_zero')} | {x.get('p5_3day')} | {x.get('worst_3day')} | {x.get('mean_3day')} |")
    titles = {"field": "Field size (runners in the race)", "places_paid": "Places the place market pays",
              "place_sp_band": "Place SP band", "win_sp_band": "Win SP band",
              "tier": "Pick strength (centred residual, each fold's cuts)", "fold": "Fold"}
    for k, rows in rv["splits"].items():
        md += ["", f"### {titles[k]}", "", "| Group | Win lays | Return % | 90% | t | Place lays | Return % | 90% | t |",
               "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['group']} | {_cells(r['win'])} | {_cells(r['place'])} |" for r in rows]
        if k == "places_paid" and rv.get("places_paid_note"):
            md += ["", rv["places_paid_note"]]
    md += ["", "### Sizing by pick strength (liability 3, 2, 1 for the bottom 2%, 2-5%, 5-10%, scaled to the same mean)", "",
           "| Market | Flat: return % | 90% | t | By tier: return % | 90% | t | Flat: day SD | By tier: day SD | Flat: 5th pct day | By tier: 5th pct day |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in rv["sizing"].items():
        if "flat" not in s:
            md.append(f"| {m} | {s.get('note')} |")
            continue
        f, t = s["flat"], s["by_tier"]
        md.append(f"| {m} | {f.get('roi_%')} | {f.get('roi_90%')} | {f.get('t')} | {t.get('roi_%')} | {t.get('roi_90%')} | "
                  f"{t.get('t')} | {s['flat_daily_gbp50'].get('sd')} | {s['by_tier_daily_gbp50'].get('sd')} | "
                  f"{s['flat_daily_gbp50'].get('p5')} | {s['by_tier_daily_gbp50'].get('p5')} |")
    w = res.get("withdrawals") or {}
    md += ["", "### Withdrawn runners", "",
           "A withdrawal: the race's GB win market in Betfair's price file lists a selection with no BSP beside priced "
           "ones. " + (w.get("note") or ""), "", "```", json.dumps(w.get("census", {}), indent=1), "```", "",
           f"Picks with a win market: {rv['withdrawn']['picks_with_a_win_market']:,}; in races with a withdrawal: "
           f"{rv['withdrawn']['picks_in_withdrawn_races']:,}.", "",
           "| Picks in races without a withdrawal | Lays | Return % | 90% | t |", "|---|---|---|---|---|"]
    md += [f"| {m} | {_cells(r)} |" for m, r in rv["withdrawn"]["races_without"].items()]
    fc = rv["fair_cap"]
    md += ["", "### A fair-price cap", "", f"Status: {fc['status']}. {fc.get('note', '')}",
           f"Coverage of the picks by fold: {fc.get('coverage_of_picks_by_fold') or 'none'}.", "",
           "Forecast stores probed:", "", "| Source | Kind | First | Last | Days | Days in the folds | Note |",
           "|---|---|---|---|---|---|---|"]
    for c in res.get("forecast_probe") or []:
        md.append(f"| {c.get('source')} | {c.get('kind')} | {c.get('first', '')} | {c.get('last', '')} | "
                  f"{c.get('n_days', '')} | {c.get('days_in_folds', '')} | {c.get('note', c.get('error', ''))} |")
    if not res.get("forecast_probe"):
        md.append("| no data found | | | | | | |")
    if fc.get("rules"):
        md += ["", "| Cap (descriptive, unregistered) | Market | Lays | Return % | 90% | t | Folds + |", "|---|---|---|---|---|---|---|"]
        md += [f"| {r['rule']} | {r['market']} | {_cells(r['pooled'])} | {r['pooled'].get('folds_positive', '')} |"
               for r in fc["rules"]]
        md += ["", "| SP / forecast | Win lays | Return % | 90% | t | Place lays | Return % | 90% | t |",
               "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['group']} | {_cells(r['win'])} | {_cells(r['place'])} |" for r in fc["ratio_bands"]]
    cov = res.get("coverage") or {}
    md += ["", "Coverage of the test runners: " + ", ".join(f"{k} {v}" for k, v in cov.items())]
    return "\n".join(md)


# --------------------------------------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------------------------------------

def load_prices(store, years: str) -> pd.DataFrame:
    """The GB win and place price files (residual_strategies.load_all_prices' rows) with the market and selection ids
    the withdrawal count reads."""
    lo, hi = (int(x) for x in years.split("-"))
    keys = sorted(k for k in store.listing("greyhound_prices/") if re.search(r"prices_(\d{4})\.parquet$", k)
                  and lo <= int(re.search(r"prices_(\d{4})", k).group(1)) <= hi)
    parts = []
    for k in keys:
        t = store.get_parquet(k)
        if t is None or not len(t):
            continue
        t = t[(t.country == "GB") & t.market.isin(["win", "place"])]
        parts.append(t[[c for c in PRICE_COLS if c in t.columns]].copy())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PRICE_COLS)


def assemble(store, folds: list[dict], pre: pd.DataFrame, prices: pd.DataFrame, comm: float, n_trials: int,
             ranges) -> tuple[dict, pd.DataFrame]:
    """The fitted folds (their ``_runners`` and ``cuts``), every cache race of the folds (``pre``: race_id, its key,
    kept, priced) and the price files: the withdrawal census, the price join, the forecast probe and join, the picks
    and the review. Returns the report and the picks."""
    win_mt, place_mt = market_table(prices, "win"), market_table(prices, "place")
    flags = race_flags(pre, win_mt, place_mt)
    census = withdrawal_census(pre, flags)
    census["markets_with_a_selection_without_bsp_in_the_files"] = int(((win_mt.priced >= 1)
                                                                        & (win_mt.selections > win_mt.priced)).sum())
    census["win_markets_in_the_files"] = int(len(win_mt))
    census["races_with_two_or_more_win_markets"] = int((win_mt.markets > 1).sum())
    note = None if census["with_a_withdrawn_selection"] else \
        ("no data found: no GB win market of the fold races lists a selection without a BSP beside priced ones, so "
         "withdrawals cannot be identified from the price files; the withdrawn rules read nothing")
    for f in folds:
        f["_runners"] = rs.join_prices(f["_runners"], prices)
    probe = probe_forecasts(store, ranges)
    best = next((c for c in probe if (c.get("days_in_folds") or 0) > 0 and c.get("has_pred_bsp", True)), None)
    fc = load_forecast(store, best, ranges) if best else pd.DataFrame()
    log.info("forecast: %s (%d rows on the folds' days)", best.get("source") if best else "no data found", len(fc))
    for f in folds:
        f["_runners"] = attach_forecast(f["_runners"], fc)
    p = lay_picks(folds).merge(flags[["race_id", "withdrawn", "places_paid", "win_selections", "trap_shared"]],
                               on="race_id", how="left")
    allr = pd.concat([f["_runners"] for f in folds], ignore_index=True)
    cov = {"runners": int(len(allr)), "picks": int(len(p)),
           "place SP (whole race)": round(float((allr.place_bsp > 1).mean()), 3),
           "picks with a win market in the files": round(float(p.withdrawn.notna().mean()), 3) if len(p) else 0,
           "picks with places paid": round(float(p.places_paid.notna().mean()), 3) if len(p) else 0,
           "picks with a forecast": round(float((p.fc_bsp > 1).mean()), 3) if len(p) else 0}
    res = {"tag": TAG, "commission": comm, "coverage": cov,
           "fold_gain": [{"test": f["test"], "gain": f.get("gain"), "t": f.get("t"), "cuts": f.get("cuts")} for f in folds],
           "withdrawals": {"census": census, "note": note},
           "forecast_probe": probe, "forecast_used": best.get("source") if best else None,
           "review": review(p, comm, n_trials, folds=ranges)}
    return res, p


def main(argv=None) -> int:
    from greyhound import fastloop as fl
    from greyhound.costs import commission
    from research.greyhound import sp_offset as so
    from research.greyhound.trial_count import greyhound_trials
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out/sp_lay_review")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--drop-match", default="",
                    help="words, comma-separated: every feature whose name contains one is withheld (the trainer drop test)")
    ap.add_argument("--folds", default="",
                    help="test folds as lo:hi, comma-separated (YYYY-MM-DD); default sp_offset.FOLDS")
    a = ap.parse_args(argv)
    folds_r = tuple(tuple(x.split(":")) for x in a.folds.split(",") if x.strip()) or tuple(so.FOLDS)
    store = Store()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, meta = fl.load_cache(store)
    feats = [f for f in fl.feature_set(meta, "card_safe") if f in df.columns and f not in fl.LABELS and f not in DROP_FEATURES]
    words = [w.strip().lower() for w in a.drop_match.split(",") if w.strip()]
    withheld = sorted(f for f in feats if any(w in f.lower() for w in words))
    if words and not withheld:
        raise SystemExit(f"--drop-match {a.drop_match!r} matches no feature the residual reads")
    feats = [f for f in feats if f not in withheld]
    log.info("withheld (%d): %s", len(withheld), withheld)
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    # every cache race of the folds, kept or not, for the withdrawal census
    test = np.zeros(len(df), bool)
    for lo, hi in folds_r:
        test |= ((df.day >= lo) & (df.day <= hi)).to_numpy()
    pre = df.loc[test, ["race_id"] + KEY].assign(kept=keep[test], priced=df.bsp_p_norm.notna().to_numpy()[test])
    pre = pre.groupby("race_id", as_index=False).agg(race_date=("race_date", "first"), race_time=("race_time", "first"),
                                                     track=("track", "first"), kept=("kept", "any"), priced=("priced", "all"))
    d = df[keep]
    del df
    seeds = tuple(range(1, a.seeds + 1))
    log.info("%d rows, %d touched races out, %d features, seeds %s", len(d), dropped, len(feats), seeds)
    folds, per_race = [], []
    for lo, hi in folds_r:
        f = so.run_fold(d, feats, lo, hi, seeds=seeds)
        pr = f.pop("_per_race", None)
        if pr is not None:
            per_race.append(pr.assign(fold=lo))
        folds.append(f)
        log.info("fold %s..%s gain %s", lo, hi, f.get("gain"))
    del d
    prices = load_prices(store, "2024-2026")
    log.info("prices: %d rows (%s)", len(prices), prices.market.value_counts().to_dict() if len(prices) else {})
    res, p = assemble(store, folds, pre, prices, commission(), greyhound_trials(), list(folds_r))
    res["seeds"] = len(seeds)
    res["folds"] = [list(x) for x in folds_r]
    res["features"] = {"read": len(feats), "drop_match": words, "withheld": withheld,
                       "cache": {k: meta.get(k) for k in ("hash", "last_day")}}
    if per_race:
        pd.concat(per_race, ignore_index=True).to_parquet(out / "race_gains.parquet", index=False)
    p.to_parquet(out / "lay_picks.parquet", index=False)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

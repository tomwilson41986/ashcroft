"""In-running angles: BACK TO LAY and LAY TO BACK with a selection (racing², ledger inrunning-angles-1225).

The owner, 25 Dec 2026: "Only horse strategies here. Any ideas; Backs - try edge and different staking plans, Lays, Place,
Back to lay, Lay to back, Forecasts, Individual angles". Read-only on horse_racing.db; no order, no Betfair call, no S3.

    back to lay   back at the win market's Betfair SP (B), a lay resting in running at L = 1 + (B - 1) x 0.5 or 0.7
    lay to back   lay at the SP, a back resting in running at H = 1 + (B - 1) x 1.5 or 2
    fill          the order rests on Betfair's ladder (L rounded down, H rounded up) and is matched only when the day's
                  IPMIN is at least two ticks under it (IPMAX two ticks over it); unmatched, the SP bet stands to the result
    adverse fill  the same, but a winner always closes the back's lay and a loser always closes the lay's back, whatever low
                  or high the file holds: a horse past the post first must have gone through L, one beaten through H, so a
                  gap in the file pays nothing. A rule must hold under both

Known before this run: every offset with no selection loses (edge-inplay-offsets-1002); strat100-1124 tried nine
selections (S092-S100: a learned touch model, a lone PROJECTED leader on the Flat, the horse's half-price habit, grinders,
patient riders, closers, sloppy jumpers, flatterers) and none passed: seven lost, the two learned models had 27 and 138 bets,
too few to read; a TRAINED forecast leader closed at the SP before the off lost (aw-leader-tradeout-1209). New here: the
trained forecast of who leads and who is held up, every code from 2018, traded in running by code and field size; the
short-and-BEATEN habit against the price's own rate, by horse, trainer and jockey; the course and trip cells where past
leaders traded shortest; trained hold-up horses and habitual slow starters.

Reuses research/strat100 (core: settlement, commission, bootstrap, verdict; data_a_market: the loader's cleaning and
joins; strategies_a_market: windows of earlier days, stake caps, the bets frame) and model/race_shape.py (styles from
comments, decayed means of earlier days). The holdout (race_date from 2026-03-28) is left out in the SQL itself.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
import traceback

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from desk import trials  # noqa: E402
from model import race_shape as RS  # noqa: E402
from model.comment_features import COMMENT_CLASSES  # noqa: E402
from model.connections import going_group  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import core  # noqa: E402
from research.strat100 import data_a_market as D  # noqa: E402
from research.strat100 import strategies_a_market as A  # noqa: E402

TAG, N_RULES = "inrunning-angles-1225", 40                  # 36 candidates and the 4 unselected benchmarks, all counted
HISTORY_FROM = "2014-01-01"                                # results before the price files: the forecast's first training years
FIT_FROM, FIT_BACK, ROUNDS, MIN_FIT = 2015, 5, 300, 50_000    # 2014 only warms the inputs up; at most 5 years a fit
YEARS = range(2018, 2027)
BACK_BSP, LAY_BSP = (2.0, 20.0), (2.0, 12.0)
BACK_F, LAY_M = (0.5, 0.7), (1.5, 2.0)
TICKS_THROUGH = 2
HABIT_DAYS, CELL_DAYS, MIN_CUT, RATE_HALFLIFE = 730, 1095, 1000, 365.0      # the going rate drifts by year: it is read decayed
NEEDS_FORECAST = ("leader", "course and trip", "held up")                    # the families that are void without a sound forecast
DS = "inrun_1225"                                          # this test's windows, given to the reviewed core
core.WINDOWS[DS] = {"select": ("2018-01-01", "2022-12-31"), "confirm": ("2023-01-01", "2026-03-27")}
core.MIN_BETS[DS], core.DSR_WINDOW[DS], core.HAIRCUTS[DS] = 300, "confirm", (0.02, 0.05)
RR = ["id", "race_date", "race_time", "track", "race_type", "race_code", "surface_type", "dist_furlongs", "going_description",
      "number_of_runners", "placing_numerical", "horse_name", "trainer", "jockey_name", "official_rating", "stall",
      "days_since_lr", "headgear", "comment"]
T0 = time.time()


def say(*a) -> None:
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def table(df: pd.DataFrame) -> None:
    print(df.to_string(), flush=True)


# --- 1. the data ---------------------------------------------------------------------------------------------------

def load() -> tuple[pd.DataFrame, list]:
    """(runs, race days): race_results from HISTORY_FROM with the win market's prices joined by race_results_id."""
    db = D.db_path()
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
        if not set(RR) <= have:
            raise RuntimeError(f"no data found: race_results lacks {sorted(set(RR) - have)}")
        rr = pd.read_sql_query(f"SELECT {', '.join(RR)} FROM race_results WHERE race_date >= ? AND race_date < ?", con,
                               params=(HISTORY_FROM, core.HOLDOUT_FROM))
        say(f"race_results read: {len(rr):,} rows")
        bp = pd.read_sql_query(f"SELECT {', '.join(D.BP_COLS)} FROM betfair_prices WHERE race_date >= ? AND race_date < ? "
                               "AND market_type = 'win'", con, params=(D.START, core.HOLDOUT_FROM))
        say(f"betfair_prices read: {len(bp):,} win rows")
    finally:
        con.close()
    twice = rr.sort_values("id", kind="stable").duplicated(["race_date", "race_time", "track", "horse_name"]).reindex(rr.index)
    say(f"race_results: {int(twice.sum()):,} rows repeat a runner of the same race under another id (the first id is kept)")
    rr, bp = D._clean_results(rr[~twice]), D._clean_prices(bp)
    w = D._win_frame(bp, rr)
    del bp
    runs, days = D._runs_frame(rr, w, styles=False), sorted(w["race_date"].unique())
    core.assert_no_holdout(runs, what="runs")
    core.assert_no_holdout(w, what="win rows")
    return runs, days


# --- 2. who leads and who is held up: two walk-forward models on every code ------------------------------------------

def key(s: pd.Series) -> np.ndarray:
    """One code a name; -1 (no history, no query) where there is none."""
    t = A._name(s)
    return np.where(t.eq("").to_numpy(), -1, RS._codes(t))


def positions(r: pd.DataFrame) -> pd.DataFrame:
    """Adds, in place, each run's own early position (labels and later history) and the inputs f_* from EARLIER DAYS."""
    c = r["comment"]
    r["comment"] = c.where(c.ne(""), np.nan).astype(object)
    d = RS.add_race_shape(RS.add_style_projection(RS.add_run_styles(
        r[["race_date", "race_time", "track", "horse_name", "number_of_runners", "race_type", "surface_type", "dist_furlongs",
           "comment"]].copy())))
    say("styles parsed and projected")
    day, cls = RS.day_index(r), d["rs_class"].to_numpy(float)
    known = np.isfinite(cls)
    r["day"], r["race"] = day, pd.factorize(RS.race_key(r))[0]
    r["led"], r["rear"] = np.where(known, cls == 0, np.nan), np.where(known, cls == 3, np.nan)
    low = c.str.lower()
    r["slow"] = low.str.contains(COMMENT_CLASSES["slow_start"], regex=True).astype(float).where(c.ne("")).to_numpy(float)
    val = {"led": r["led"].to_numpy(float), "front": np.where(known, cls <= 1, np.nan), "rear": r["rear"].to_numpy(float),
           "epf": d["rs_epf"].to_numpy(float), "slow": r["slow"].to_numpy(float)}
    horse, jock, trn, trk = key(r["horse_name"]), key(r["jockey_name"]), key(r["trainer"]), key(r["track"])
    code = pd.factorize(r["code"])[0].astype(np.int64)
    F = {}
    for hl in (1.0, 3.0, 10.0):                            # the horse's own record, a run k days' racing back weighing 2^(-k/hl)
        s, n, _ = RS.horse_decayed_prior(horse, day, val, hl)
        for k in val:
            with np.errstate(invalid="ignore", divide="ignore"):
                F[f"f_{k}_{hl:.0f}"] = np.where(n[k] > 0, s[k] / n[k], np.nan)
        F[f"f_n_{hl:.0f}"] = n["led"]
    pair = lambda a, b: np.where((a >= 0) & (b >= 0), a * (int(b.max()) + 1) + b, -1)      # noqa: E731
    F["f_led_code"], _ = RS.asof_decayed_mean(pair(horse, code), day, val["led"], pair(horse, code), day)
    F["f_epf_code"], _ = RS.asof_decayed_mean(pair(horse, code), day, val["epf"], pair(horse, code), day)
    F["f_led_trk"], F["f_n_trk"] = RS.asof_decayed_mean(pair(horse, trk), day, val["led"], pair(horse, trk), day)
    for who, nm in ((jock, "jk"), (trn, "tr")):
        for v in ("led", "rear"):
            F[f"f_{nm}_{v}"], F[f"f_{nm}_n"] = RS.asof_decayed_mean(who, day, val[v], who, day, 365.0)
    F["f_trk_led"], _ = RS.asof_decayed_mean(pair(trk, code), day, val["led"], pair(trk, code), day, 730.0)
    n, stall = r["number_of_runners"].to_numpy(float), r["stall"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        F["f_draw"] = np.where((stall > 0) & (n > 1), (stall - 1) / (n - 1), np.nan)
    F["f_field"], F["f_dist"] = n, r["dist_furlongs"].to_numpy(float)
    F["f_or"], F["f_dsl"] = r["official_rating"].to_numpy(float), r["days_since_lr"].to_numpy(float)
    F["f_hg"] = r["headgear"].ne("").to_numpy(float)
    s, m, _ = RS.horse_decayed_prior(horse, day, {"h": F["f_hg"]}, 1.0)      # headgear on its last runs: a first time shows
    F["f_hg_before"] = np.where(m["h"] > 0, s["h"] / np.maximum(m["h"], 1e-9), np.nan)
    for v in ("p_lead", "p_rear", "pred_epf", "style_n_eff", "lead_share", "rel_epf", "shape_exp_leaders", "shape_lead1"):
        F[f"f_{v}"] = d[v].to_numpy(float)
    for v in ("led_3", "rear_3"):                          # against the field: rank, the best rival, how many want it
        s = pd.Series(np.nan_to_num(F[f"f_{v}"], nan=-1.0))
        g = s.groupby(r["race"].to_numpy())
        top, second = g.transform("max"), s.where(g.rank(method="first", ascending=False) == 2).groupby(r["race"].to_numpy()).transform("max")
        F[f"f_{v}_rank"], F[f"f_{v}_rival"] = g.rank(method="min", ascending=False).to_numpy(), np.where(s >= top, second, top)
        F[f"f_{v}_many"] = (s >= 0.3).groupby(r["race"].to_numpy()).transform("sum").to_numpy(float) - (s >= 0.3).to_numpy(float)
    F["f_code"] = code.astype(float)
    F["f_going"] = going_group(r["going_description"]).map({"firm": 0, "good": 1, "soft": 2}).astype(float).to_numpy()
    F["f_track"] = trk.astype(float)
    say(f"{len(F)} inputs built; comments parsed to a position by year: "
        + ", ".join(f"{y} {m:.0%}" for y, m in pd.Series(known).groupby(r["year"].to_numpy()).mean().items()))
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in F.items()})


def forecast(r: pd.DataFrame, F: pd.DataFrame) -> None:
    """r['p_led'], r['p_rear']: year Y scored by a model fitted on the runs of years Y-5..Y-1 only."""
    import lightgbm as lgb
    par = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=core.SEED, deterministic=True,
               force_col_wise=True, num_threads=int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 2))
    year, X, cats = r["year"].to_numpy(int), F.to_numpy(np.float32), ["f_code", "f_going", "f_track"]
    for lab, out in (("led", "p_led"), ("rear", "p_rear")):
        y, p, m = r[lab].to_numpy(float), np.full(len(r), np.nan), None
        for yr in YEARS:
            tr, te = np.isfinite(y) & (year >= max(FIT_FROM, yr - FIT_BACK)) & (year < yr), year == yr
            if tr.sum() < MIN_FIT or not te.any():
                say(f"  {lab} {yr}: NOT FITTED ({int(tr.sum()):,} labelled runs before it, {int(te.sum()):,} to score)")
                continue
            m = lgb.train(par, lgb.Dataset(X[tr], y[tr], feature_name=list(F.columns), categorical_feature=cats), ROUNDS)
            p[te] = m.predict(X[te])
            say(f"  {lab} {yr}: fitted on {int(tr.sum()):,} runs of {int(year[tr].min())}-{yr - 1}, scored {int(te.sum()):,}")
        if m is None:
            raise RuntimeError(f"no year of '{lab}' could be fitted")
        gain = pd.Series(m.feature_importance("gain"), index=F.columns).sort_values(ascending=False)
        say(f"  {lab}, the last fit's inputs by gain: " + ", ".join(f"{k[2:]} {v / gain.sum():.0%}" for k, v in gain.head(8).items()))
        r[out] = p


def top_of_race(r: pd.DataFrame, col: str) -> np.ndarray:
    """The race's highest chance, one a race. A tie is broken at random (seed 7), never by row order: HRB's rows may
    stand in finishing order."""
    s = r[col] + 1e-9 * np.random.default_rng(core.SEED).random(len(r))
    return (s.groupby(r["race"]).rank(ascending=False, method="first") == 1).to_numpy() & r[col].notna().to_numpy()


def auc(y, p) -> float:
    k = pd.Series(p).rank().to_numpy()
    a, b = (y == 1).sum(), (y == 0).sum()
    return float((k[y == 1].sum() - a * (a + 1) / 2) / (a * b)) if a and b else float("nan")


LEAK_AUC = 0.88                                            # far over what 2023-25 gave: something of the day itself got in


def forecast_report(r: pd.DataFrame) -> bool:
    """Prints how good and how well calibrated the two forecasts are; False where one is too good to be true."""
    sound, r = True, r.loc[r["year"] >= YEARS[0], ["race_date", "led", "rear", "p_led", "p_rear", "led_top", "rear_top"]]
    w = np.where(r["race_date"] < "2023-01-01", "SELECT", "CONFIRM")
    for lab, out, was in (("led", "p_led", "0.780 on 2023-25, leader-forecast"), ("rear", "p_rear", "no earlier figure")):
        ok = r[out].notna() & r[lab].notna()
        print(f"\n## Forecast of '{lab}' (AUC known before: {was})", flush=True)
        for v in ("SELECT", "CONFIRM"):
            s = r[ok & (w == v)]
            if s.empty:
                continue
            a, t = auc(s[lab].to_numpy(float), s[out].to_numpy(float)), s[s[f"{lab}_top"]]
            print(f"   {v}: {len(s):,} runs, base rate {s[lab].mean():.3f}, AUC {a:.3f}; the race's likeliest did it in "
                  f"{t[lab].mean():.1%} of {len(t):,}" + ("  <-- TOO GOOD: A LEAK, ITS RULES ARE VOID" if a > LEAK_AUC else ""), flush=True)
            sound &= not a > LEAK_AUC
        s = r[ok & r[f"{lab}_top"]]
        g = s.groupby([np.where(s["race_date"] < "2023-01-01", "SELECT", "CONFIRM"), pd.cut(s[out], [0, .2, .3, .4, .5, .6, .7, 1])],
                      observed=True).agg(races=(lab, "size"), chance=(out, "mean"), did=(lab, "mean"))
        table(g.round(3))
    return sound


# --- 3. habits, every one from earlier days -------------------------------------------------------------------------

BSP_BANDS = [1, 2, 3, 4, 6, 9, 13, 20, 35, 1001]


def priced(r: pd.DataFrame) -> pd.DataFrame:
    """The runs with a win BSP in a market that traded in running and had a winner, with 'half' (IPMIN at half the SP odds or
    less) and what it and 'half and beaten' were over the going rate of the price band (jumps apart) on earlier days, the
    recent ones weighing more. A run with no in-running low is unknown there, never 'did not trade short'."""
    x = r[r["bp_id"].notna() & r["bsp"].notna()].copy()
    x["field"] = x["number_of_runners"].fillna(x["n_bsp"])
    n0, lo = len(x), x["ipmin"].notna()
    drop = {"in markets with no in-running low at all": ~(lo.groupby(x["event_id"]).transform("sum") > 0),
            "with no result, or in a market with no winner (a void race)": ~x["win_lose"].isin([0, 1]) | ~(x["n_winners"] > 0),
            "sharing a horse and day with another row": x.duplicated(["race_date", "horse_norm"], keep=False)}
    said, gone = [], pd.Series(False, index=x.index)
    for why, m in drop.items():
        said.append(f"{int((m & ~gone).sum()):,} {why}")
        gone |= m
    x = x[~gone].copy()
    won, low, high = x["win_lose"].eq(1), x["ipmin"], x["ipmax"]
    say(f"runs with a win BSP: {n0:,}; {len(x):,} kept, dropped {', '.join(said)}; {x['race_date'].min()} .. {x['race_date'].max()}, "
        f"{x['event_id'].nunique():,} markets")
    say(f"  the files' lows and highs: no low {low.isna().mean():.2%} (winners {low[won].isna().mean():.2%}), winners whose low is over 1.05 "
        f"{(low[won] > 1.05).mean():.2%}; losers with no high or one under 900 {(~(high[~won] >= 900)).mean():.2%} (the adverse fill is for these)")
    half = np.where(low.notna(), low <= 1 + (x["bsp"] - 1) * 0.5, np.nan).astype(float)
    jumps = x["code"].isin(["hurdle", "chase", "nhflat"]).to_numpy()
    band = pd.cut(x["bsp"], BSP_BANDS, labels=False).fillna(-1).to_numpy(np.int64)
    cell, day = np.where(band >= 0, band * 2 + jumps, -1), x["day"].to_numpy(np.int64)
    for v, nm in ((half, "x_half"), (np.where(np.isfinite(half), half * ~won, np.nan), "x_short")):
        x[nm] = v - RS.asof_decayed_mean(cell, day, v, cell, day, RATE_HALFLIFE)[0]
    return x.reset_index(drop=True)


def habit(x: pd.DataFrame, who: pd.Series, value, back: int, need: int, k: float, prior=0.0, mask=None) -> np.ndarray:
    """(sum + k x prior) / (n + k) of ``value`` over the key's rows of the ``back`` days before; NaN under ``need`` rows."""
    v, day = np.asarray(value, float), x["day"].to_numpy(np.int64)
    ok = np.isfinite(v) if mask is None else np.isfinite(v) & np.asarray(mask, bool)
    s = A._window(who, day, {"n": ok.astype(float), "v": np.where(ok, v, 0.0)}, who, day, back)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s["n"] >= need, (s["v"] + k * prior) / (s["n"] + k), np.nan)


def over_cut(x: pd.DataFrame, score, among, q: float, tag: str) -> np.ndarray:
    """At or over the ``q`` quantile of the score among the eligible runners of the calendar year BEFORE."""
    s, yr, out, cuts = np.asarray(score, float), x["year"].to_numpy(int), np.zeros(len(x), bool), {}
    for y in np.unique(yr):
        ref = s[(yr == y - 1) & among & np.isfinite(s)]
        if len(ref) >= MIN_CUT:
            cuts[y] = np.quantile(ref, q)
            out |= (yr == y) & np.isfinite(s) & (s >= cuts[y])
    say(f"  {tag}: cut (quantile {q}) by year " + (", ".join(f"{y} {c:+.3f}" for y, c in cuts.items()) or "none") +
        f"; {int((out & among).sum()):,} eligible runners at or over it")
    return out & among


# --- 4. the rules --------------------------------------------------------------------------------------------------

def selections(x: pd.DataFrame) -> tuple[dict, dict]:
    """{name: (family, blind, mask)} for backs to lay and for lays to back. Each group on its own: one that fails says so."""
    inb, inl = x["bsp"].between(*BACK_BSP).to_numpy(), x["bsp"].between(*LAY_BSP).to_numpy()
    back = {"ALL runners, SP 2-20": ("benchmark", True, inb)}
    lay = {"ALL runners, SP 2-12": ("benchmark", True, inl)}
    p, code, n = x["p_led"].to_numpy(float), x["code"].to_numpy(str), x["field"].to_numpy(float)

    def leaders():
        l4 = inb & x["led_top"].to_numpy(bool) & (p >= 0.4)
        back["leader 0.4+"], back["leader 0.6+"] = ("leader", True, l4), ("leader", True, l4 & (p >= 0.6))
        for c in ("flat", "aw", "hurdle", "chase"):
            back[f"leader 0.4+, {c}"] = ("leader", True, l4 & (code == c))
        for nm, m in (("2-7 ran", n <= 7), ("8-11 ran", (n >= 8) & (n <= 11)), ("12+ ran", n >= 12)):
            back[f"leader 0.4+, {nm}"] = ("leader", True, l4 & m)

    def short():
        s = x["x_short"].to_numpy(float)              # the horse: 6+ recorded runs in two years, like S093's: seen, not blind
        for nm, col, need, k, blind in (("horse", x["horse_norm"], 6, 8.0, False), ("trainer", A._name(x["trainer"]), 100, 100.0, True),
                                        ("jockey", A._name(x["jockey_name"]), 100, 100.0, True)):
            m = over_cut(x, habit(x, col, s, HABIT_DAYS, need, k), inb, 0.9, f"short and beaten, {nm}")
            back[f"short and beaten, {nm}'s top tenth"] = ("short and beaten", blind, m)

    def cells():
        h, led = x["x_half"].to_numpy(float), x["led"].to_numpy(float) == 1        # PAST leaders of the course, code and trip
        cc = x["track"].str.lower() + "|" + x["code"] + "|" + x["dist_furlongs"].round().astype(str)
        prior = np.nan_to_num(habit(x, x["code"], h, CELL_DAYS, 1, 0.0, mask=led))
        s = habit(x, cc, h, CELL_DAYS, 20, 30.0, prior, led)
        top = inb & x["led_top"].to_numpy(bool) & (p >= 0.3)
        back["leader 0.3+ where leaders trade shortest (top fifth)"] = ("course and trip", True,
                                                                     over_cut(x, s, top, 0.8, "course, code and trip"))

    def rears():
        q = x["p_rear"].to_numpy(float)
        r5 = inl & x["rear_top"].to_numpy(bool) & (q >= 0.5)
        lay["held up 0.5+"], lay["held up 0.65+"] = ("held up", True, r5), ("held up", True, r5 & (q >= 0.65))
        jumps = np.isin(code, ["hurdle", "chase", "nhflat"])
        lay["held up 0.5+, flat and aw"], lay["held up 0.5+, jumps"] = ("held up", True, r5 & ~jumps), ("held up", True, r5 & jumps)

    def slow():
        s = habit(x, x["horse_norm"], x["slow"], HABIT_DAYS, 6, 8.0, float(x.loc[x["year"] == x["year"].min(), "slow"].mean()))
        lay["slow starter, top tenth"] = ("slow starter", True, over_cut(x, s, inl, 0.9, "slow starts, horse"))

    want = {leaders: (back, 9), short: (back, 3), cells: (back, 1), rears: (lay, 4), slow: (lay, 1)}
    for fn, (into, k) in want.items():
        was = len(into)
        try:
            fn()
            assert len(into) - was == k, f"{fn.__name__} gave {len(into) - was} selections, not {k}"
        except Exception:  # noqa: BLE001 -- the group is lost and says so; the rest still runs
            print(f"!! {fn.__name__}: ERROR, its rules are not read\n{traceback.format_exc(limit=4)}", flush=True)
    return back, lay


def trade(x: pd.DataFrame, side: str, k: float) -> pd.DataFrame:
    """Each row as if traded: stake, the resting price, matched or not (and under the adverse fill), the chance of the match in
    a fair market (two ticks through, as the match is read) and the rate at which the trade breaks even before commission."""
    b, w = x["bsp"].to_numpy(float), x["win_frac"].to_numpy(float)
    if side == "back":                                    # GBP20 (a lay: GBP40 of liability), at most 0.5% of the money before the off
        stake, rest = A._cap(20.0, x["pp_vol"], 0.005), core.tick_floor(A.lay_target(b, k))
        thru = core.tick_move(rest, -TICKS_THROUGH)
        with np.errstate(invalid="ignore"):
            hit = x["ipmin"].to_numpy(float) <= thru
        fair, even, worst = thru / b, rest / b, hit | (w > 0)
    else:
        stake, rest = A._sp_lay_size(b, x["pp_vol"], 40.0, 0.005), core.tick_ceil(A.back_target(b, k))
        thru = core.tick_move(rest, TICKS_THROUGH)
        with np.errstate(invalid="ignore"):
            hit = x["ipmax"].to_numpy(float) >= thru
        fair, even, worst = (1 - 1 / b) / (1 - 1 / thru), (1 - 1 / b) / (1 - 1 / rest), hit | (w == 0)
    with np.errstate(invalid="ignore", divide="ignore"):   # the closing order against what traded in running (after the fact: printed only)
        big = stake * b / rest > 0.05 * x["ip_vol"].to_numpy(float)
    return pd.DataFrame({"stake": stake, "rest": rest, "hit": hit, "worst": worst, "fair": fair, "even": even, "big": big,
                         "ok": (stake > 0) & np.isfinite(rest)})


def bets_of(x: pd.DataFrame, t: pd.DataFrame, side: str, fill: str = "hit") -> pd.DataFrame:
    hit = t[fill].to_numpy(bool)
    return A._bets(x, side, x["bsp"], stake=t["stake"], exit=np.where(hit, "inplay", "result"),
                   exit_price=np.where(hit, t["rest"], np.nan), won=x["win_frac"])


def adverse(s: core.Strategy, bets: pd.DataFrame, days: list) -> dict:
    """The rule again under the adverse fill: SELECT and CONFIRM returns, the CONFIRM one with its interval."""
    d = core.daily_series(core.check_bets(bets, s), days)
    w = core.window_of(d.index, DS)
    sel, con = (core.day_bootstrap(d.loc[w == v, "pnl"], d.loc[w == v, "stake"]) for v in ("select", "confirm"))
    return {"adv_select": sel[0], "adv_ret": con[0], "adv_lo": con[1], "adv_hi": con[2]}


def like_cells(x: pd.DataFrame) -> np.ndarray:
    """One integer a cell of price, code and field size: the runners a selection's match rate is held against."""
    fine = pd.cut(x["bsp"], [1, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 21], labels=False).fillna(99).to_numpy(np.int64)
    field = pd.cut(x["field"], [0, 7, 11, 99], labels=False).fillna(9).to_numpy(np.int64)
    return (fine * 10 + field) * 10 + pd.factorize(x["code"])[0]


def match_read(x: pd.DataFrame, t: pd.DataFrame, m: np.ndarray, uni: np.ndarray, win: np.ndarray, days: dict, cell: np.ndarray) -> list:
    """SELECT and CONFIRM: matched against the fair rate, and against the runners NOT selected of the same price, code and
    field (the lift), each with its 90% interval by race day; and how often a matched horse won against the resting price."""
    out, hit = [], t["hit"].to_numpy(float)
    for w in ("select", "confirm"):
        sel, oth = m & (win == w), uni & ~m & (win == w)
        d = pd.DataFrame({"day": x["race_date"].to_numpy()[sel], "hit": hit[sel], "won": x["win_frac"].to_numpy()[sel],
                          **{c: t[c].to_numpy(float)[sel] for c in ("fair", "even", "rest", "big")}})
        d["like"] = pd.Series(cell[sel]).map(pd.Series(hit[oth]).groupby(cell[oth]).mean()).to_numpy(float)
        row = {"n": len(d), "matched": d["hit"].mean(), "fair": d["fair"].mean(), "even": d["even"].mean()}
        for nm in ("fair", "like"):
            v = d["hit"] - d[nm]
            g = v[v.notna()].groupby(d["day"]).agg(["sum", "size"]).reindex(days[w], fill_value=0)
            row[f"less_{nm}"], row[f"{nm}_lo"], row[f"{nm}_hi"] = core.day_bootstrap(g["sum"], g["size"], draws=2000)
        h = d[d["hit"] == 1]
        row["won_if_matched"], row["price_says"], row["big"] = h["won"].mean(), (1 / h["rest"]).mean(), h["big"].mean()
        out.append(row)
    return out


def n_trials() -> int:
    """Every horse-racing rule in the ledger plus this test's own, which its registration there may already carry."""
    lines, _ = trials.parse(trials.LEDGER.read_text())
    return max(trials.count_rules([d for d in lines if d.get("tag") != TAG], "horse_racing") + N_RULES,
               trials.count_rules(lines, "horse_racing"))


# --- 5. the reading ------------------------------------------------------------------------------------------------

def hindsight(x: pd.DataFrame) -> None:
    """The ceiling, no rule: the horses that DID lead, and that WERE held up. If hindsight does not pay, no forecast can."""
    print("\n## The ceiling (hindsight: nobody can bet it, it is no rule): return per GBP, gross of commission", flush=True)
    rows = []
    for side, nm, bsp, col, ks in (("back", "really led", BACK_BSP, "led", BACK_F), ("lay", "really held up", LAY_BSP, "rear", LAY_M)):
        for k in ks:
            t, m = trade(x, side, k), (x["bsp"].between(*bsp) & (x[col] == 1)).to_numpy()
            m = m & t["ok"].to_numpy() & x["win_frac"].notna().to_numpy()
            s = core.settle(core.check_bets(bets_of(x[m], t[m], side)))      # the registered fill
            win = core.window_of(s["race_date"], DS)
            rows += [{"horses that": nm, "side": side, "exit": k, "window": w, "n": int((win == w).sum()),
                      "matched": t["hit"][m].to_numpy()[win == w].mean(), "fair": t["fair"][m].to_numpy()[win == w].mean(),
                      "gross_ret": s["pnl"][win == w].sum() / max(s["risk"][win == w].sum(), 1e-9)} for w in ("select", "confirm")]
    table(pd.DataFrame(rows).round(4))


def pc(v) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:+.1f}"


def verdict(r: dict, sound: bool) -> str:
    """The core's verdict (interval, SELECT's sign, deflated Sharpe, 300 bets), then the adverse fill, then the forecast."""
    if r["benchmark"]:
        return "benchmark"
    if not sound and r["family"] in NEEDS_FORECAST:
        return "VOID"
    if r["verdict"].startswith("PASS") and not (r.get("adv_lo") or 0) > 0:
        return "FAIL on the adverse fill"
    return r["verdict"]


def read(x: pd.DataFrame, days: list, back: dict, lay: dict, sound: bool = True) -> list:
    nt, cell = n_trials(), like_cells(x)
    dwin = core.window_of(days, DS)
    wdays, win = {w: [d for d, v in zip(days, dwin) if v == w] for w in ("select", "confirm")}, core.window_of(x["race_date"], DS)
    out, settled = [], x["win_frac"].notna().to_numpy()
    print("\n## Each rule as it is scored (SELECT, CONFIRM, net % per GBP at risk; the full tables follow)", flush=True)
    for side, rules, ks in (("back", back, BACK_F), ("lay", lay, LAY_M)):
        for k in ks:
            t = trade(x, side, k)
            uni = next(iter(rules.values()))[2] & t["ok"].to_numpy() & settled
            for nm, (fam, blind, m) in rules.items():
                name = f"{'back, lay at' if side == 'back' else 'lay, back at'} {k}: {nm}"
                try:
                    m = m & t["ok"].to_numpy() & settled
                    s = core.Strategy(id=f"R{len(out) + 1:02d}", name=name, family=fam, dataset=DS, side="both", market="win",
                                      build=lambda f: None, entry="sp", blind=blind, benchmark=fam == "benchmark")
                    r = core.score(s, bets_of(x[m], t[m], side), days)
                    r.update(adverse(s, bets_of(x[m], t[m], side, "worst"), days))
                    core.deflate(r, nt, None)              # deflated with the null's spread, as price-vs-sp-1225
                except Exception:  # noqa: BLE001
                    print(f"!! {name}: ERROR, not read\n{traceback.format_exc(limit=4)}", flush=True)
                    continue
                r["_match"] = None
                try:
                    r["_match"] = match_read(x, t, m, uni, win, wdays, cell)
                except Exception:  # noqa: BLE001 -- the money above is kept
                    print(f"!! {name}: the match rates: ERROR\n{traceback.format_exc(limit=4)}", flush=True)
                out.append(r)
                say(f"{r['id']} {name}: {r['select_bets']:,} bets {pc(r['select_ret'])}, {r['confirm_bets']:,} bets {pc(r['confirm_ret'])} "
                    f"({pc(r['confirm_lo'])} to {pc(r['confirm_hi'])}), adverse fill {pc(r['adv_ret'])}, DSR {r['dsr']}: {verdict(r, sound)}")
    good = [r["name"] + (" (not blind)" if not r["blind"] else "") for r in out if verdict(r, sound).startswith("PASS")]
    for part in (rules_table, match_tables, year_table):
        try:
            part(out, nt, sound)
        except Exception:  # noqa: BLE001 -- every rule's line and the reading stand without it
            print(f"!! {part.__name__}: ERROR\n{traceback.format_exc(limit=4)}", flush=True)
    lost = N_RULES - len(out)
    print(f"\n## READING: {'PASS: ' + '; '.join(good) if good else 'FAIL: no rule passed'}"
          + ("" if sound else "; the leader, course-and-trip and held-up rules are VOID (no sound forecast, see above)")
          + (f"; {lost} of {N_RULES} rules NOT READ after an error above" if lost else "")
          + ". A pass is a candidate for a registered paper forward test with real in-running books, nothing more.", flush=True)
    return out


def rules_table(out: list, nt: int, sound: bool) -> None:
    sharpes = [r["confirm_sharpe"] for r in out if r["confirm_sharpe"] is not None]
    print(f"\n## The rules: {len(out)} scored of {N_RULES} registered; deflated by {nt:,} horse-racing rules. Return in % per GBP staked "
          "(a lay: per GBP of liability) after 2% on each market's net win, 90% by race day (seed 7)", flush=True)
    table(pd.DataFrame([{"id": r["id"], "rule": r["name"], "SEL bets": r["select_bets"], "SEL ret": pc(r["select_ret"]),
                         "SEL 90%": f"{pc(r['select_lo'])} to {pc(r['select_hi'])}", "CON bets": r["confirm_bets"],
                         "CON ret": pc(r["confirm_ret"]), "CON 90%": f"{pc(r['confirm_lo'])} to {pc(r['confirm_hi'])}",
                         "adverse": pc(r["adv_ret"]), "adverse 90%": f"{pc(r['adv_lo'])} to {pc(r['adv_hi'])}", "DSR": r["dsr"],
                         "own spread": overfit.dsr_check(core._dsr_series(r), nt, sharpes).get("dsr"),
                         "verdict": verdict(r, sound), "fails": r["fails"]} for r in out]).set_index("id"))
    print("   fails: a the CONFIRM interval is not above zero, b SELECT has another sign, c the deflated Sharpe is under 0.95 (the "
          "null's spread; 'own spread' is beside and not the gate). Every in-running fill is an upper bound: the files hold no size at "
          "a price and no time of the low or high.", flush=True)


def match_tables(out: list, nt: int, sound: bool) -> None:
    for j, w in enumerate(("SELECT 2018-2022", "CONFIRM 2023 to 27 Mar 2026")):
        print(f"\n## Is there anything there? {w}: matched, in % of bets, against the fair rate (two ticks through, as the match is read) and "
              "against runners NOT selected of the same price, code and field; 'needs' is the rate that breaks even before commission; then how "
              "often a matched horse won against what the resting price says; 'big' is the share of matched exits over 5% of what the horse "
              "traded in running", flush=True)
        table(pd.DataFrame([{"id": r["id"], "rule": r["name"], "n": o["n"], "matched": pc(o["matched"]), "fair": pc(o["fair"]),
                             "needs": pc(o["even"]),
                             "less fair": f"{pc(o['less_fair'])} ({pc(o['fair_lo'])} to {pc(o['fair_hi'])})",
                             "less like runners": f"{pc(o['less_like'])} ({pc(o['like_lo'])} to {pc(o['like_hi'])})",
                             "won if matched": pc(o["won_if_matched"]), "price says": pc(o["price_says"]), "big": pc(o["big"])}
                            for r in out if r["_match"] for o in [r["_match"][j]]]).set_index("id"))
    there = [r["name"] for r in out if r["_match"] and not r["benchmark"] and all((o["like_lo"] or 0) > 0 for o in r["_match"])]
    print(f"\n   Something there (matched more often than like runners, interval above zero on SELECT and on CONFIRM), {len(there)} of "
          f"{sum(not r['benchmark'] for r in out)}: {'; '.join(there) or 'none'}", flush=True)


def year_table(out: list, nt: int, sound: bool) -> None:
    print("\n## Net return per GBP by year", flush=True)
    d = {r["id"]: r["_daily"].assign(y=r["_daily"]["race_date"].str[:4]).groupby("y")[["pnl", "stake"]].sum() for r in out}
    table(pd.DataFrame({k: (v["pnl"] / v["stake"].where(v["stake"] > 0)).round(3) for k, v in d.items()}).T)


def main() -> None:
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 200, "display.max_columns", 40)
    runs, days = load()
    print(f"\nrace days {len(days):,}: {days[0]} .. {days[-1]}; SELECT to 2022-12-31, CONFIRM 2023-01-01 to 2026-03-27; the locked "
          "holdout from 2026-03-28 was not read", flush=True)
    for c in ("p_led", "p_rear", "led", "rear", "slow"):
        runs[c] = np.nan
    runs["day"], runs["race"], runs["led_top"], runs["rear_top"] = RS.day_index(runs), -1, False, False
    sound = True
    try:
        F = positions(runs)
        forecast(runs, F)
        del F
        for lab in ("led", "rear"):
            runs[f"{lab}_top"] = top_of_race(runs, f"p_{lab}")
        sound = forecast_report(runs)
    except Exception:  # noqa: BLE001 -- the habit rules need no forecast
        sound = False
        print(f"!! the forecast: ERROR, the leader and held-up rules find no horse\n{traceback.format_exc(limit=6)}", flush=True)
    x = priced(runs)
    del runs
    back, lay = selections(x)
    try:
        hindsight(x)
    except Exception:  # noqa: BLE001
        print(f"!! the ceiling: ERROR\n{traceback.format_exc(limit=4)}", flush=True)
    read(x, days, back, lay, sound)
    say("done")


if __name__ == "__main__":
    main()

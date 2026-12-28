"""sp_residual_1225 (ledger sp-residual-1225, registered before its run; read-only): what the Betfair SP gets wrong, learned from the card, and bet at the SP.

For the greyhounds this is what passed (greyhound-sp-offset-1120, -seeds-1120, greyhound-residual-strategies-1121): trees on the race's winner that START from the
SP's own log chance, so that they can only learn what the SP misses; the part they add, less its race's mean, is a number known from the card before any price, and
laying its bottom tenth at the SP paid. Asked of the horses in September on 501 to 726 features with one seed a fold, the winner only, as backs of the top
rated (ledger iter1-baseline to iter12-inday: +0.02 thousandths of a nat a race and less): nothing. NOT asked there: lays, the residual's own ranks, the lab's
1,460 features, a mean over seeds, and the PLACE market, on Betfair's own place result from the place SP.

    win     a race softmax on the winner, started at log( (1/SP) / the race's sum )
    place   placed or not, started at the log-odds of ( (1/place SP) x places paid / the market's sum )
A part a scored year: y3 y4 y5 are 2023, 2024, 2025, y6 is 2026 to 27 March. Fitted on the lab's rows from 1 January 2021 (its first: no matrix with the blocks goes
back to 2018) to 30 June before the scored year; the last six months before it choose the number of trees (one for the ten seeds together, on their mean) and
the cuts, and no fit reads them. The settings are the greyhounds', but a tenth of the features a tree (there are 1,460), as the lab's second stage has it.

The places paid are what the place market's book sums to, not the count of who was placed; a dead heat pays its share, and a race with fewer home than places stays in.
Memory at its height is the binning's: the year's rows in single precision (3 GB for 2026) and LightGBM's sample of 200,000 of them (up to 3.5 GB), about 8 GB in all.

Eight rules, GBP1 at risk a bet (a lay's liability), 2% of a market's net win, SP 1.5 to 50: on each of the two markets at its own SP, lay the bottom 10% and the
bottom 5%, back the top 10% and the top 5% of the residual. Not one of them reads a price of the race to choose.

READING, the four parts together (the last part does it by itself if the others end within its time; else by hand, folder or run number:
`GITHUB_TOKEN=... PYTHONPATH=. python research/lab/exp/sp_residual_1225.py read <folder of the four artifacts | run number>`). A rule PASSES when, all four years pooled,
its return has its 90% day interval above zero, at least three of the four years are above zero, and the deflated Sharpe of its daily result is 0.95 with every
horse-racing rule of the ledger counted. The honest measure of whether there is anything is printed first: the log likelihood of the results over the SP's.

Look-ahead: post-race columns are asked for by name in the lists the engine and the blocks keep; then each feature's sum of (value less its race's mean) x (result less
the SP's chance, the SP's own bias at that price taken off) over the FIT's races is a z, and one past 8 either way (September's largest honest one was under 3; the
same-day Timeform columns that knew results gave 19) is blanked out of all three sets and named; one past 5 is kept and named, to be looked at before a pass is
read. The holdout is not in the lab and the price query stops at it. What goes out (public): sums by day and rule.
"""
# needs: db
# parts: y3 y4 y5 y6
from __future__ import annotations

import gc
import io
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from desk import trials
from research import overfit
from research.lab import core
from research.lab.core import HOLDOUT, TRAIN_FROM, say
from research.lab.members import ByRace, memory
from research.strat100 import core as sc, data_a_market as dm

TAG, NAME, T0 = "sp-residual-1225", "sp_residual_1225", time.time()
YEARS = {"y3": 2023, "y4": 2024, "y5": 2025, "y6": 2026}
PARAMS = dict(num_leaves=15, min_child_samples=2000, learning_rate=0.05, feature_fraction=0.1, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=63,
              verbose=-1, metric="None", deterministic=True, force_col_wise=True)
SEEDS, ROUNDS, STEP = range(1, 11), 300, 10
BAND, LEAK, LOOK = (1.5, 50.0), 8.0, 5.0
RULES = {"lay the bottom 10%": ("lay", 0.10), "lay the bottom 5%": ("lay", 0.05), "back the top 10%": ("back", 0.90), "back the top 5%": ("back", 0.95)}
EVERY = {"lay every runner": "lay", "back every runner": "back"}                       # beside, no rule: what the market and 2% leave of any bet
MINUTES, WAIT = float(os.environ.get("LAB_MINUTES") or 45), 12.0                       # for the fits; then the last part's wait for the others


# ---------------------------------------------------------------------------------------------------------- the prices and the results
def paid(race, R, sp, won, placing) -> tuple:
    """(places paid, the share of a bet that is paid, whether the race can be settled) of whole place markets. The places are what the market's own book sums to, never the count
    of who was placed (a fact of the result). Fewer home than places: nobody else was paid. More placed than places: a dead heat for the last one, and those who tied (the
    highest finishing position among the placed) share what is left of it. Anything else is a fault of the files: the race is not settled."""
    s = lambda v: np.bincount(race, np.nan_to_num(np.asarray(v, float)), R)[race]        # noqa: E731
    won, placing = np.asarray(won, float) == 1, np.asarray(placing, float)
    k, got, home = np.round(s(1 / np.asarray(sp, float))), s(won), s(placing > 0)
    last = np.full(R, -1.0)
    np.maximum.at(last, race[won], np.nan_to_num(placing[won], nan=np.inf))
    tied = won & (placing == last[race])
    left, ties = k - (got - s(tied)), s(tied)
    heat = (got > k) & (left > 0) & (left < ties)
    share = np.where(heat & tied, left / np.maximum(ties, 1), won.astype(float))
    return k, share, (got == k) | ((got < k) & (got == home) & (got > 0)) | heat


def prices(lab) -> pd.DataFrame:
    """A row a runner of the lab, in its order: Betfair's win and place SP and results (research/strat100/data_a_market.py's joins), and which races are whole."""
    r = lab.results(["id", "number_of_runners", "placing_numerical"])
    r = pd.DataFrame({"id": pd.to_numeric(r["id"], errors="coerce").to_numpy(), "race_date": lab.meta["race_date"].to_numpy(),
                      "number_of_runners": pd.to_numeric(r["number_of_runners"], errors="coerce").to_numpy(),
                      "placing_numerical": pd.to_numeric(r["placing_numerical"], errors="coerce").to_numpy()})
    db = Path(os.environ.get("LAB_DB") or "horse_racing.db").resolve()
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        bp = pd.read_sql_query(f"SELECT {', '.join(dm.BP_COLS)} FROM betfair_prices WHERE race_date >= ? AND race_date < ? AND market_type IN ('win', 'place')", c,
                               params=(TRAIN_FROM, HOLDOUT))
    bp = dm._clean_prices(bp)
    w = dm._win_frame(bp, r[r["id"].notna()])
    x = dm._pairs_frame(w, bp)
    side = lambda f, cols: f[f["rr_id"].notna()].set_index("rr_id")[cols].reindex(r["id"]).reset_index(drop=True)  # noqa: E731
    a = side(w, ["event_id", "bsp", "win_frac", "n_bsp", "pp_vol"])
    b = side(x, ["p_bsp", "p_win_lose", "k", "place_whole", "p_pp_vol"])
    m, race = lab.meta, lab.race
    every = lambda ok: np.bincount(race, ~np.asarray(ok, bool), lab.R)[race] == 0      # true of every runner of the race  # noqa: E731
    lead = lambda v: v.groupby(race).transform("first")                               # noqa: E731
    d = pd.DataFrame({"race_date": m["race_date"].to_numpy(), "race": race, "bsp": a["bsp"], "won": a["win_frac"], "p_bsp": b["p_bsp"], "vol": a["pp_vol"], "p_vol": b["p_pp_vol"]})
    n, joined = m["n"].to_numpy(), every(a["event_id"].notna()) & every(a["event_id"].eq(lead(a["event_id"])))
    priced = joined & every(a["bsp"].gt(1)) & every(a["n_bsp"].eq(n))                  # the market held these runners and no other
    d["win"] = priced & every(a["win_frac"].notna()) & (n >= 2)
    whole = d["win"] & every(b["place_whole"].fillna(False).astype(bool) & b["p_bsp"].gt(1) & b["p_win_lose"].isin([0, 1]))
    d["k"], d["placed"], settled = paid(race, lab.R, b["p_bsp"], b["p_win_lose"], m["placing"])
    got = np.bincount(race, b["p_win_lose"].eq(1), lab.R)[race]                          # among the lab's runners; b["k"] in the whole market
    terms = whole & d["k"].between(2, 4) & d["k"].lt(n)
    d["place"] = terms & settled & every(b["k"].eq(got))
    d.loc[~d["place"], ["k", "placed"]] = np.nan
    first, yr = ~m.duplicated("race").to_numpy(), m["race_date"].str[:4]
    say(f"\nrunners {len(d):,} in {lab.R:,} races, {d['race_date'].iloc[0]} to {d['race_date'].iloc[-1]}; a runner twice {int(m.duplicated(core.KEY).sum())}. Races dropped for the win: "
        f"{int((first & ~joined).sum()):,} not joined whole to one Betfair market, {int((first & joined & ~priced).sum()):,} with a runner that has no SP or another field, "
        f"{int((first & priced & ~d['win']).sum()):,} with no winner. For the place beside those: "
        f"{int((first & d['win'] & ~whole).sum()):,} whose place prices or results are not whole, "
        f"{int((first & whole & ~terms).sum()):,} paying other than 2 to 4 places by their book, {int((first & terms & ~d['place']).sum()):,} whose results do not fit it. Kept "
        f"beside the plain ones: {int((first & d['place'] & (got > d['k'])).sum()):,} with a dead heat for the last place (settled on its share), "
        f"{int((first & d['place'] & (got < d['k'])).sum()):,} with fewer home than places")
    t = pd.DataFrame({"year": yr[first], "races": 1, "win": d["win"][first].astype(int), "place": d["place"][first].astype(int)}).groupby("year").sum()
    say(t.to_string())
    q, z = d[d["win"]], d[d["place"]]
    say(f"the winner by Betfair is the results table's in {np.mean((q['won'] > 0).to_numpy() == (m['won'].to_numpy()[q.index] > 0)):.5f} of {len(q):,} runners; its SP the table's within 1% in "
        f"{np.mean(np.abs(q['bsp'].to_numpy() / m['bfsp'].to_numpy(float)[q.index] - 1) < .01):.4f}. Sum of 1/SP a race, 5%, half, 95%: win "
        f"{np.quantile((1 / q['bsp']).groupby(q['race']).sum(), [.05, .5, .95]).round(4).tolist()}, place over the places paid "
        f"{np.quantile((1 / z['p_bsp']).groupby(z['race']).sum() / z.groupby('race')['k'].first(), [.05, .5, .95]).round(4).tolist()}")
    return d


class Market:
    """One market's rows of three sets: its price, its result, the score the trees start from and what a score is worth."""

    def __init__(self, kind, d, rows):
        x = d.iloc[rows]
        self.kind, self.rows, self.race, self.day, self.by = kind, rows, x["race"].to_numpy(), x["race_date"].to_numpy(), ByRace(x["race"].to_numpy())
        self.sp, self.y = (x[c].to_numpy(float) for c in (("bsp", "won") if kind == "win" else ("p_bsp", "placed")))
        self.vol = x["vol" if kind == "win" else "p_vol"].to_numpy(float)
        q = 1 / self.sp / self.by.spread(np.add.reduceat(1 / self.sp, self.by.st))
        if kind == "place":
            q = np.clip(q * x["k"].to_numpy(float), 1e-4, 0.995)
        self.base = np.log(q) if kind == "win" else np.log(q / (1 - q))
        self.q = self.chance(self.base)

    def chance(self, score):
        return self.by.share(score) if self.kind == "win" else 1 / (1 + np.exp(-score))

    def likelihood(self, score) -> np.ndarray:
        """The log likelihood of each race's result."""
        p = np.clip(self.chance(score), 1e-12, 1 - 1e-12)
        return np.add.reduceat(self.y * np.log(p) + (0 if self.kind == "win" else (1 - self.y) * np.log(1 - p)), self.by.st)


# ---------------------------------------------------------------------------------------------------------- the trees
def screen(X, names, t) -> list:
    """The features of the fit's rows that know its results (see the head). z by race; beside it the correlation with the start, both less the race's mean. The SP's own bias at
    each price (a favourite-longshot slope of 1.03 alone gives a feature that follows the price a z near 9) is taken off the result first: following a biased SP is not knowing."""
    e, c = t.y - t.q, t.by.less_mean(t.base)
    cell = np.searchsorted(np.quantile(t.base, np.linspace(0, 1, 51)[1:-1]), t.base)
    said = [f"{t.y[cell // 10 == i].sum() / max(t.q[cell // 10 == i].sum(), 1e-9):.3f}" for i in range(5)]
    e = e - (np.bincount(cell, e, 50) / np.maximum(np.bincount(cell, minlength=50), 1))[cell]
    z, near = np.zeros(len(names)), np.zeros(len(names))
    for j in range(len(names)):
        x = X[:, j].astype(float)
        ok = np.isfinite(x)
        n = t.by.spread(np.add.reduceat(ok.astype(float), t.by.st))
        x = np.where(ok, x, 0.0)
        x = np.where(ok, x - t.by.spread(np.add.reduceat(x, t.by.st)) / np.maximum(n, 1), 0.0)
        g = np.add.reduceat(x * e, t.by.st)
        s, v = np.sqrt((g ** 2).sum()), np.sqrt((x ** 2).sum() * (c ** 2).sum())
        z[j], near[j] = g.sum() / s if s > 0 else 0.0, (x * c).sum() / v if v > 0 else 0.0
    o, p = np.argsort(-np.abs(z)), np.argsort(-np.abs(near))
    say(f"   the screen, {len(names):,} features on {len(t.by.st):,} races of the fit: past 2 {np.mean(np.abs(z) > 2):.3f} of them (chance 0.046), past 3 {int((np.abs(z) > 3).sum())} (chance "
        f"{len(names) * .0027:.0f}); largest z {', '.join(f'{names[j]} {z[j]:+.1f}' for j in o[:8])}\n   nearest to the SP inside the race (1.000 would be a copy of it): "
        + ", ".join(f"{names[j]} {near[j]:+.3f}" for j in p[:6]))
    say(f"   the SP by itself there, results over its chance from the longest fifth of the runners to the shortest: {' '.join(said)}")
    out = [j for j in o if abs(z[j]) > LEAK or abs(near[j]) > 0.995]
    odd = [j for j in o if LOOK < abs(z[j]) and j not in out]
    if odd:
        say(f"!! LOOK BEFORE A PASS IS READ, kept but far for a card (z past {LOOK:.0f}, {len(odd)} of them): {', '.join(f'{names[j]} {z[j]:+.1f}' for j in odd[:20])}")
    if out:
        say(f"!! BLANKED, they know the result or are the SP: {', '.join(f'{names[j]} z {z[j]:+.1f} r {near[j]:+.3f}' for j in out)}")
    return out


def grow(X, t, Xe, e, until) -> tuple:
    """(the boosters, how many trees of each): every seed grown to ROUNDS from the SP, one number of trees for all of them on their mean over the early-stopping months."""
    import lightgbm as lgb
    if not t.day.max() < e.day.min():
        raise ValueError("the early-stopping months are not after the fit's")
    tic = time.time()
    ds = lgb.Dataset(X, label=t.y, init_score=t.base, params=PARAMS, free_raw_data=True).construct()
    es = lgb.Dataset(Xe, label=e.y, init_score=e.base, params=PARAMS, reference=ds, free_raw_data=True).construct()
    say(f"   binned in {time.time() - tic:.0f}s; {memory()}")

    def objective(score, _):
        p = t.chance(np.asarray(score, float))
        return p - t.y, np.maximum(p * (1 - p), 1e-6)

    total, trees, longest = np.zeros((ROUNDS // STEP, len(e.y))), [], 0.0
    for s in SEEDS:
        if trees and time.time() + longest > until:
            say(f"   !! NOT THE RULE: the clock left {len(trees)} of {len(SEEDS)} seeds")
            break
        tic, at = time.time(), [0]

        def watch(score, _):
            at[0] += 1
            if at[0] % STEP == 0:
                total[at[0] // STEP - 1] += np.asarray(score, float) - e.base
            return "none", 0.0, False
        # bagging and feature draws by seed; "seed" itself would also change the binned data's own parameters
        b = lgb.train({**PARAMS, "objective": objective, "bagging_seed": s, "feature_fraction_seed": s}, ds, num_boost_round=ROUNDS, valid_sets=[es], feval=watch)
        if at[0] != ROUNDS:
            raise RuntimeError(f"{at[0]} of {ROUNDS} rounds were watched")
        trees.append(b)
        longest = max(longest, time.time() - tic)
    gain = np.array([(e.likelihood(e.base + f / len(trees)) - e.likelihood(e.base)).mean() for f in total]) * 1e3
    i = int(np.argmax(gain))
    n = (i + 1) * STEP
    say(f"   {len(trees)} seeds, {longest:.0f}s the longest; the months kept back, thousandths of a nat a race over the SP by trees: "
        + ", ".join(f"{(j + 1) * STEP} {gain[j]:+.2f}" for j in sorted({0, 2, 4, 9, 14, 19, 24, len(gain) - 1, i}) if j < len(gain))
        + f". {n} trees a seed" + ("; NO NUMBER BEATS THE SP THERE: the first step is kept so that there is an order to read" if gain[i] <= 0 else "; the most allowed" if n == ROUNDS else ""))
    return trees, n


def beside(lab, t, s, e, se) -> list:
    """Pounds better than the race's average runner and the normalised finish (the owner's rule: the most informative outcome): squared error on the scored rows of a cubic in
    the start's score, fitted on the early-stopping months, less that of the cubic and the residual."""
    out = []
    cube = lambda k, f: np.column_stack([k.by.less_mean(k.base ** p) for p in (1, 2, 3)] + ([f] if f is not None else []))  # noqa: E731
    for c, what in (("lbsc", "pounds beaten"), ("nfp", "normalised finish")):
        ye, y = (lab.centre(lab.meta[c].to_numpy(float)[k.rows], k.rows) for k in (e, t))
        a, b = np.isfinite(ye), np.isfinite(y)
        if min(a.sum(), b.sum()) < 50:
            say(f"   {what}: no data found")
            continue
        one, two = (np.square(y[b] - (cube(t, f)[b] @ np.linalg.lstsq(cube(e, g)[a], ye[a], rcond=None)[0])) for f, g in ((None, None), (s, se)))
        x = pd.DataFrame({"race_date": t.day[b], "num": one - two, "den": one}).groupby("race_date", as_index=False).sum()
        out.append(x.assign(kind="error", market=t.kind, name=c))
    return out


def one(lab, d, kind, year, until) -> pd.DataFrame:
    """One market of one scored year: the sums by day of every rule, of the likelihood and of the finish."""
    day, ok = d["race_date"].to_numpy(), d[kind].to_numpy()
    cut = [f"{year - 1}-07-01", f"{year}-01-01", f"{year + 1}-01-01"]
    t, e, v = (Market(kind, d, np.flatnonzero(ok & (day >= a) & (day < b))) for a, b in zip([TRAIN_FROM, *cut], cut))
    say(f"\n{kind}, {year}: fitted on {len(t.rows):,} runners in {len(t.by.st):,} races, {t.day.min()} to {t.day.max()}; {len(e.rows):,} in {len(e.by.st):,} kept back, {e.day.min()} to "
        f"{e.day.max()}; scored {len(v.rows):,} in {len(v.by.st):,}, {v.day.min()} to {v.day.max()} [{(time.time() - T0) / 60:.1f}m]")
    names = lab.names
    X, Xe = lab.X(t.rows, names), lab.X(e.rows, names)
    out = screen(X, names, t)
    X[:, out], Xe[:, out] = np.nan, np.nan
    trees, n = grow(X, t, Xe, e, until)
    del X
    gc.collect()
    Xv = lab.X(v.rows, names)
    Xv[:, out] = np.nan
    fe, fv = (np.mean([b.predict(x, num_iteration=n, raw_score=True) for b in trees], axis=0) for x in (Xe, Xv))
    del Xe, Xv
    g = np.sum([b.feature_importance("gain", iteration=n) for b in trees], axis=0)
    top, share = np.argsort(-g)[:15], pd.Series(g / max(g.sum(), 1e-9)).groupby([lab.group(c) for c in names]).sum().sort_values(ascending=False)
    say(f"   the gain, first features: {', '.join(f'{names[j]} {g[j] / max(g.sum(), 1e-9):.3f}' for j in top)}\n   by block: {', '.join(f'{a} {b:.2f}' for a, b in share.head(8).items())}")
    se, s = e.by.less_mean(fe), v.by.less_mean(fv)                                     # the residual: no price of the race is in it
    ll = v.likelihood(v.base + fv) - v.likelihood(v.base)
    x = pd.DataFrame({"race_date": v.day[v.by.st], "num": ll, "den": 1.0}).groupby("race_date", as_index=False).sum().assign(kind="likelihood", market=kind, name="over the SP")
    parts, days = [x, *beside(lab, v, s, e, se)], np.unique(v.day)
    band, be = (v.sp >= BAND[0]) & (v.sp <= BAND[1]), (e.sp >= BAND[0]) & (e.sp <= BAND[1])
    for name, (side, at) in {**RULES, **{k: (z, None) for k, z in EVERY.items()}}.items():
        c = np.quantile(se[be], at) if at else None                                    # among the runners a bet may be on, of the months kept back
        pick = band & ((s <= c) if side == "lay" else (s >= c)) if at else band
        b = pd.DataFrame({"race_date": v.day[pick], "race_key": v.race[pick].astype(str), "selection": v.rows[pick].astype(str), "side": side, "market": kind, "entry_type": "sp",
                          "entry_price": v.sp[pick], "exit": "result", "won": v.y[pick], "stake": 1.0 if side == "back" else np.nan, "liability": 1.0})
        z = sc.daily_series(sc.check_bets(b), days) if len(b) else pd.DataFrame({"pnl": 0.0, "stake": 0.0, "bets": 0}, index=pd.Index(days, name="race_date"))
        more = b.assign(expected=v.q[pick], sp=v.sp[pick]).groupby("race_date")[["won", "expected", "sp"]].sum().reindex(z.index, fill_value=0.0)
        z = z.join(more).reset_index().rename(columns={"pnl": "num", "stake": "den"})
        if at:
            say(f"   {kind}, {name}: cut {c:+.4f}, {len(b):,} bets, {len(b) / max(band.sum(), 1):.3f} of the runners at 1.5 to 50, {100 * z['num'].sum() / max(z['den'].sum(), 1e-9):+.2f}%"
                + (f"; matched on them before the off: GBP {np.nanquantile(v.vol[pick], .1):,.0f} at the lowest tenth, {np.nanquantile(v.vol[pick], .5):,.0f} at the middle" if len(b) else ""))
        parts.append(z.assign(kind="rule" if at else "every", market=kind, name=name))
    return pd.concat(parts, ignore_index=True).assign(year=year, seeds=len(trees), trees=n)


# ---------------------------------------------------------------------------------------------------------- the reading
def counted() -> tuple:
    lines, _ = trials.parse(trials.LEDGER.read_text())
    held = any(x.get("tag") == TAG and x.get("n_rules") for x in lines)
    return trials.count_rules(lines, "horse_racing") + (0 if held else 2 * len(RULES)), held


def gather(source) -> pd.DataFrame:
    """The parts' files, of a folder or of a run's artifacts."""
    want, src = [f"{NAME}_{p}.csv" for p in YEARS], str(source)
    if src.isdigit():
        from research.strat100 import data_a
        got = {os.path.basename(n): io.BytesIO(z.read(n)) for _, z in data_a._artifact_zips(int(src), f"lab-{NAME}_", {}) for n in z.namelist() if os.path.basename(n) in want}
    else:
        got = {f.name: f for f in Path(src).rglob(f"{NAME}_*.csv") if f.name in want}
    return pd.concat([pd.read_csv(got[f]) for f in want if f in got], ignore_index=True) if got else pd.DataFrame()


def reading(o) -> dict:
    """The registered reading on the parts' sums by day."""
    N, held = counted()
    years, need = sorted(map(int, o["year"].unique())) if len(o) else [], sorted(YEARS.values())
    say(f"\n{'=' * 40} THE READING, {TAG}{'' if held else ' (!! THE LEDGER HOLDS NO REGISTRATION OF IT)'}\nyears {years}; {N:,} horse-racing rules counted")
    if o.empty:
        say("NOT READ: no data found")
        return {}
    o["race_date"] = o["race_date"].astype(str).str[:10]
    if (o["race_date"] >= HOLDOUT).any():
        raise sc.HoldoutError("a day of the holdout")
    for (y, k), g in o.groupby(["year", "market"]):
        if g["seeds"].iloc[0] < len(SEEDS):
            say(f"!! {y} {k}: {g['seeds'].iloc[0]} seeds of {len(SEEDS)}")
    whole = lambda x: sorted(map(int, x["year"].unique())) == need                     # noqa: E731
    boot = lambda x, f=100.0: tuple(f * v for v in sc.day_bootstrap(x["num"], x["den"], 4000))  # noqa: E731
    names = {"over the SP": "the result", "lbsc": "pounds beaten", "nfp": "normalised finish"}
    say("\nIs there anything? (above zero: the card adds to the SP)")
    for (k, m, name), x in o[o["kind"].isin(["likelihood", "error"])].groupby(["kind", "market", "name"], sort=False):
        f, unit = (1e3, "thousandths of a nat a race over the SP") if k == "likelihood" else (100.0, "% of the squared error left by the SP")
        a, lo, hi = boot(x, f)
        by = "  ".join(f"{y} {f * g['num'].sum() / g['den'].sum():+.3f}" for y, g in x.groupby("year"))
        say(f"  {m:5s} {names[name]:18s} {a:+.3f} ({lo:+.3f} to {hi:+.3f}) {unit}; {by}{'' if whole(x) else '  !! NOT ALL FOUR YEARS'}")
    say("\nThe rules, % of the money at risk after 2% commission, GBP1 at risk a bet; A/E: winners (placed) over the SP's chance")
    say(f"  {'':27s}{'bets':>8s}{'mean SP':>9s}{'A/E':>7s}{'return':>9s}   90% by day{'':10s}" + "".join(f"{y:>8d}" for y in need) + "     DSR  reading")
    out = {}
    for (k, m, name), x in o[o["kind"].isin(["rule", "every"])].groupby(["kind", "market", "name"], sort=False):
        a, lo, hi = boot(x)
        by = {y: 100 * g["num"].sum() / g["den"].sum() if g["den"].sum() > 0 else float("nan") for y, g in x.groupby("year")}
        n, head = x["bets"].sum(), f"  {m + ', ' + name:27s}"
        line = (f"{head}{int(n):8,}{x['sp'].sum() / max(n, 1):9.1f}{x['won'].sum() / max(x['expected'].sum(), 1e-9):7.3f}{a:+9.2f}  ({lo:+6.2f} to {hi:+6.2f}) "
                + "".join(f"{by.get(y, float('nan')):+8.2f}" for y in need))
        if k == "every":
            say(line + "          beside, no rule")
            continue
        r = overfit.dsr_check(x.sort_values("race_date")["num"].to_numpy(float), N)
        why = [w for w, bad in (("interval", not lo > 0), ("years", sum(v > 0 for v in by.values()) < 3), ("DSR", not r["passed"])) if bad]
        out[f"{m}, {name}"] = v = ("NOT READ: not all four years" if not whole(x) else "FAIL: " + ", ".join(why) if why else
                                   "NOT READ: fewer seeds than registered" if x["seeds"].min() < len(SEEDS) else "PASS")
        say(f"{line}{(r['dsr'] if r['dsr'] is not None else float('nan')):8.3f}  {v}")
    say(f"\nPASSED: {', '.join(k for k, v in out.items() if v == 'PASS') or 'none'} of {len(out)}. A pass is read as a sign of a look ahead first and a strategy second; it earns a forward paper test.")
    return out


def together(part) -> None:
    """The last part waits a little for the others, then reads all four from the run's own artifacts, its own from the disk."""
    run_id, until = os.environ.get("GITHUB_RUN_ID", ""), time.time() + 60 * WAIT
    here = pd.read_csv(core.out_dir() / f"{NAME}_{part}.csv")
    while run_id and os.environ.get("GITHUB_TOKEN"):
        try:
            o = gather(run_id)
        except Exception as x:  # noqa: BLE001 - the reading by hand is still there
            say(f"   the other parts: {type(x).__name__}: {x}")
            o = pd.DataFrame()
        if len(o) and set(YEARS.values()) - {YEARS[part]} <= set(o["year"]):
            reading(pd.concat([o[o["year"] != YEARS[part]], here], ignore_index=True))
            return
        if time.time() > until:
            break
        time.sleep(30)
    say(f"\nThe other parts are not all there yet. By hand, once they are: python research/lab/exp/{NAME}.py read {run_id or '<folder>'}")


def run():
    want = os.environ.get("LAB_FOLD", "").strip()
    todo = [want] if want else list(YEARS)
    if set(todo) - set(YEARS):
        raise ValueError(f"no part {want!r}")
    N, held = counted()
    say(f"{TAG}, {', '.join(todo)}: {N:,} horse-racing rules counted; registered in the ledger: {'yes' if held else '!! NO'}")
    lab = core.open_lab()
    known_later(lab)
    d = prices(lab)
    gc.collect()
    say(f"   {memory()} [{(time.time() - T0) / 60:.1f}m]")
    jobs, failed = [(p, k) for p in todo for k in ("win", "place")], []
    for p in todo:
        got = []
        for k in ("win", "place"):
            left = T0 + 60 * MINUTES - time.time()
            try:
                got.append(one(lab, d, k, YEARS[p], time.time() + left / (len(jobs) - jobs.index((p, k)))))
            except Exception as x:  # noqa: BLE001 - the other market is still read
                import traceback
                failed.append(f"{p} {k}")
                say(f"!! {p} {k} FAILED: {type(x).__name__}: {x}\n{traceback.format_exc()}")
            gc.collect()
            if got:                                                                    # after each market: a runner that dies on the second keeps the first
                pd.concat(got, ignore_index=True).to_csv(core.out_dir() / f"{NAME}_{p}.csv", index=False)
                say(f"{p}, {len(got)} of 2 markets saved [{(time.time() - T0) / 60:.1f}m]")
    if not want:
        reading(gather(core.out_dir()))
    elif want == list(YEARS)[-1] and got:
        together(want)
    if failed:
        raise SystemExit(f"failed: {failed}")


def known_later(lab) -> None:
    """No feature is a column of the race's own SP or result: by the names the engine and the blocks keep of theirs, and the results table's own."""
    from model import blocks
    from model.bfsp_features import assert_no_post_race_features
    from research.lab import build
    own = {"bfsp", "bfsp_place", "bsp", "odds", "fav", "won", "placed", "place", "placing_numerical", "distbt", "total_dst_bt", "LB", "RSR", "comptime", "comptime_numeric", "comment", "horse_prizewin",
           "morningwap", "ppwap", "ppmax", "ppmin", "ipmax", "ipmin", "win_lose"}
    own |= {c for b in build.BLOCKS for c in blocks.post_race(b)}
    bad = sorted(own & set(lab.names))
    if bad:
        raise ValueError(f"features of the race's own price or result: {bad}")
    assert_no_post_race_features(lab.names)
    say(f"none of the {len(lab.names):,} features is one of the {len(own)} columns of a race's own price or result the blocks and the table name, nor one the engine's own check bars")


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        reading(gather(sys.argv[2]))
    else:
        core.main(run)

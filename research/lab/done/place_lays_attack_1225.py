"""place_lays_attack_1225 (ledger place-lays-attack-1225, registered before its run; read-only): is the place-lay pass of sp-residual-1225 real, and what is it worth?

The pass: trees on placed or not, started from the place SP on the lab's 1,460 features, their part less its race's mean (no price is in it); the bottom 10% laid at the
place SP made +2.35% of the liability (1.76 to 2.95) on 34,312 lays, 2023 to 27 March 2026. The registered file itself is imported here (its prices, its settlement, its
trees); nothing of it is written again. What could make it false: features taken from the results table know the day's late facts; the place SP's own slips against the win
market; settlement by places paid; thin pools.

    n        FRESH DAYS, the main reading. Fitted on 1 January 2021 to 27 September 2025, the cuts from 28 September 2025 to 27 March 2026 (the six months as registered),
             300 trees a seed fixed beforehand (the registered 2025 and 2026 fits both took the most allowed); 1 October to 21 December 2026 scored, days no version has
             seen. One confirming rule: lay the bottom 10%. Beside: the bottom 5%, backs of the top 10%, the same lays with the riders out and with a card's facts alone
    y3-y6    a scored year each (2023, 2024, 2025, 2026 to 27 March), the registered fit again (it must repeat its own number of bets and return), then the same rule
             with the riders out, and with every feature out that a 05:00 card cannot know or can get wrong (LATE below: by name and reason, printed by part y3)
    t3-t6    the same years started from BOTH markets, the place SP and the place chance the win SP gives (discounted Harville): what is left is no market's; then the
             registered start again, the fit let grow to 1,200 trees

POWER, before the run. (1) About 2,600 lays on the fresh days, 90% half-width about 2.2 points: if the edge is the 2.35% found the main reading confirms 56 times in 100
and kills 4; if half of it 23 and 18; if nothing 5 and 50. So UNRESOLVED is likely, and is not a pass. (2) Half-width about 0.6 points; at some 2,300 rules counted the
deflated Sharpe asks for about 1.9% of the liability: an edge of 2.35% on the card alone is confirmed 90 times in 100, one of 1.9% 50, one of half 3 (and killed 5).

READING, by hand on the parts together: `GITHUB_TOKEN=... PYTHONPATH=. python research/lab/exp/place_lays_attack_1225.py read <folder of the artifacts | run number>`. 90%
intervals by resampling race days, seed 7; GBP1 of liability a lay, 2% of a market's net win, place SP 1.5 to 50.
 1 THE PASS (fresh days, lay the bottom 10%)
     CONFIRMED   its interval is above zero
     KILLED      its return is at or below zero: the rule goes no further, whatever the older years say
     UNRESOLVED  anything between: paper only, until enough new days are in
   The slope of the results on the residual over every runner (1: worth what it says, 0: nothing) uses ten times the runners; it is printed beside and decides nothing.
 2 THE MORNING ORDER (the four years, a card's facts alone), by the registered bar
     CONFIRMED   interval above zero, three of the four years above zero, deflated Sharpe 0.95 with every horse-racing rule of the ledger counted, and still above zero
                 with the lays whose SP came under 1.5: a limit keeps an SP lay from a long price, nothing keeps it from a short one
     KILLED      its interval is not above zero: no SP order may be left in the morning on it; the pass, if (1) confirms it, holds for orders near the off alone, with the
                 final riders, field and going in the features
     UNRESOLVED  above zero with its interval, but short of one of the other three
   The riders alone: they CARRY it when the full rule less the one without them has its interval above zero and that one keeps less than half of the return.
Both of 1 and 2 CONFIRMED is the only reading that lets the rule be proposed for small stakes, as a morning order; the size is then section 5's. 1 alone: a paper test near
the off, once the features can be built there. 1 KILLED: nothing, whatever 2 says. Everything else is a description: cells, other prices, tree counts (uncounted, for the
form frozen for paper), the last recorded book.

Ten rules are counted. Fresh days: lay 10%, lay 5%, back 10%, the riders out, a card alone. The years: the riders out, a card alone, both markets, the win SP's view, GBP1,000.

Known beforehand. A fresh day is new to the fit, not free of look ahead: it has the results table's riders, field and going like every other. That no feature holds the day's
results or later days is sum-card-1225's finding (rebuilt from the history to the day before, 0.0000 apart on seven days), not this file's. The features left in still differ
on a real card (cand-card-1225's columns), nearly all by a history that ends a day or two earlier, the yard's last twenty runs the most, the rest in races whose name the card
lost. A race's mean is taken over the runners that ran, in the morning over those declared. A tenth of the money MATCHED on the horse stands in for the SP's own pool, which
nothing we hold shows; the greyhounds' place lays, the same rule, made +2.43% in the backtest and near nothing on 1,876 real lays, GBP50 of ours being most of that pool (ledger
greyhound-sp-lay-loss-audit-1220, -impact-1130): a fiftieth is printed beside.
The locked holdout is in no query. What goes out (public): sums by day, by rule and by cell.
"""
# needs: db
# live: yes
# parts: n y3 y4 y5 y6 t3 t4 t5 t6
from __future__ import annotations

import contextlib
import copy
import gc
import io
import math
import os
import re
import sqlite3
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from desk import trials
from research import overfit
from research.lab import core, leftover as lo
from research.lab.core import HOLDOUT, LAST, LIVE_FROM, TRAIN_FROM, say
from research.lab.members import ByRace, memory
from research.strat100 import core as sc, data_a_market as dm

sys.path.insert(0, str(core.ROOT / "research/lab/done"))
import sp_residual_1225 as sp  # noqa: E402 - the registered file: its prices, places paid, settlement, screen and trees

TAG, NAME, T0 = "place-lays-attack-1225", "place_lays_attack_1225", time.time()
YEAR = {"3": 2023, "4": 2024, "5": 2025, "6": 2026}
PARTS = ["n", *(a + b for a in "yt" for b in YEAR)]
AFTER, CUTS_FROM = "2026-12-22", "2025-09-28"                                          # the first day never opened; the first of the six months kept back for the fresh days
LAY, LAY5, BACK = "lay the bottom 10%", "lay the bottom 5%", "back the top 10%"
MOST, UNDER = ", GBP1,000 matched", "with those whose SP came under 1.5"
N_RULES = 10                                                                           # the head names them
ROUNDS, MORE = 300, (300, 600, 1200)                                                   # trees a seed: the registered most, and the diagnostic's
FOUND = {2023: (10662, 1.00), 2024: (11065, 3.57), 2025: (10749, 2.28), 2026: (1836, 3.25)}  # the registered run's lays and return, outputs/strategies_1225
STAKES, SHARES, LEAST = (10, 20, 50, 100), {"": 0.10, ", a fiftieth": 0.02}, 10.0      # GBP of liability a lay; the most of the money matched; Betfair's smallest lay at the SP
FAILED: list = []
MINUTES = float(os.environ.get("LAB_MINUTES") or 43)

# ---------------------------------------------------------------------------------------------------------- what a card at 05:00 cannot know, or can get wrong
# Found by building all 1,460 features on made-up histories and changing one thing of the day at a time (tests/test_lab_place_lays_attack.py does it again), then by reading
# the engine's and the blocks' definitions for what a small made-up field cannot show; cand-card-1225's five real cards agree (number_of_runners differs on 40% of runners,
# going_numeric 39%, median_or_num 20%), and what still differs there of the features left in is a record that ends a day or two earlier (yards, sires, past rivals).
# A pattern may take a harmless column with it, never leave a late one: the patterns are the rule, the names are printed.
LATE = {
    # today's rider and everything of him: his records, the pair's, the change of rider, and the sums and forecasts that hold him (yard plus rider, the composite's sum, the
    # expected time, the improvement and debut forecasts, the chance to lead and the pace of the race, which read his front-running)
    "the rider": r"ockey|_jk|TJ|^cr_sum|^hm_(tj|claim)$|^cx_(conn|gap|idx|lshare|res)$|^db_(pred|vs_mr|x|x_vs_mr)$|^et_|^im_(pred|z|rank|level|level_z|first)$"
                 r"|^mm_intent_m$|^mmr_conn|[Pp]ace_?[Ss]uit|[Ll]ead_?[Pp]rob|^pred_epf_norm$|^pred_(race_)?pace_(?!scenario$|spread$)|contested|draw_(lead|pos)_fit"
                 r"|DrawPosFit|^draw_x_pace$",
    # the weight as carried: the claim goes with the rider, a penalty or overweight comes late, and the race's weights move with a non-runner
    "the weight": r"^pounds|^weight_|WeightVs|weight_vs|_wt_vs_|claim",
    # today's going and rail: the records on this going (horse, sire, dam sire, forecast), the draw's bias read at it, the exposure score that counts them
    "the going": r"(?<!preferred_)going|Going|^tdg_|^rail_|nexposure|^cx_today$|^draw_bias_(ev$|ev_adj|ev_n_eff|gradient|spread)|^draw_advantage_comp|DrawAdvComp|DrawBiasEV",
    # the field as it ran: its size, every rank, gap and z-score against the runners, race sums and means, the draw relative to the field, the pace the field makes,
    # meetings with today's rivals, the ratings read as a share of the field or against it (kr_rating too: a horse's first one is its race's median), the yard's other runners
    "the field": r"^r[A-Z]|^r[rw]_|(?<!fav_)rank$|_z$|_rel$|_rel_race$|^RACE_|^racepace|^number_of_runners$|^(cl_|h2h_|hx_|CIL)|^F[CS]S$|^RPS$|^(max_or_race|median_or_num|or_vs_max|or_vs_median)$|"
                 r"^cf_.*field|^cm_(?!trend$|known$)|^cx_(?!trip$|course$|lb$|pos$|mv$|n$)|^dm_race|^db_unexp|^draw_|widest|^is_stall_1$|^course_front_edge$|^kr_(?!sd$|n$)|^hm_or_vs_top$|"
                 r"^mm_exp|^mmr_(l?share|field|draw)$|^mr_(l?share|gap|field|read_share)$|^p2_(race|rivals|contested|closer)|^pred_(?!early_pos$)|^pace_|^lead_competition$|^lone_front|"
                 r"^prom_runner$|^pl_prize_rank_tr$|^pr_(field|sum)$|^ss_(field_l1|hp_|pyth_rating|sos_gap)|^tp_(field|gap)$|^tv_(n_meeting|km_single)$",
    # the lab reads a committed table with a hole from July 2025 to March 2026, a card one fetched that morning: other numbers for the same horse (sum-card-1225)
    "the sectionals": r"^sc_",
}


def late(names) -> dict:
    """{the reason: the features it takes out}, each feature under its first reason alone."""
    out, seen = {}, set()
    for why, pattern in LATE.items():
        out[why] = [c for c in names if c not in seen and re.search(pattern, c)]
        seen |= set(out[why])
    return out


# ---------------------------------------------------------------------------------------------------------- the prices, the fresh days too
@contextlib.contextmanager
def window(first, after):
    """The registered file's price query and its joins' guard, moved to the days from `first` to before `after`. No window touches the holdout or a day from 22 December on."""
    if not (first < after <= HOLDOUT or LIVE_FROM <= first < after <= AFTER):
        raise sc.HoldoutError(f"{first} to {after}")
    was = sp.TRAIN_FROM, sp.HOLDOUT, sc.HOLDOUT_FROM
    sp.TRAIN_FROM, sp.HOLDOUT, sc.HOLDOUT_FROM = first, after, after
    try:
        yield
    finally:
        sp.TRAIN_FROM, sp.HOLDOUT, sc.HOLDOUT_FROM = was


class Rows:
    """Some rows of a lab, whole races, as a lab of their own: what sp.prices asks of one."""

    def __init__(self, lab, rows):
        self.meta = lab.meta.iloc[rows].reset_index(drop=True)
        self.race = np.unique(self.meta["race"], return_inverse=True)[1]
        self.meta["race"], self.R = self.race, int(self.race.max()) + 1
        self.results = lambda cols: lab.results(cols).iloc[rows].reset_index(drop=True)


def priced(lab, rows, first, after) -> pd.DataFrame:
    """sp.prices of these rows, with what it reads and does not keep: the country, the off, the place market's average price before it, the results table's id."""
    kept, was, part = {}, dm._pairs_frame, Rows(lab, rows)

    def keep(w, bp):
        x = was(w, bp)
        if len(x) and not x["race_date"].between(first, after, inclusive="left").all():
            raise sc.HoldoutError(f"a price outside {first} to {after}")
        kept["x"] = x[x["rr_id"].notna()].drop_duplicates("rr_id").set_index("rr_id")[["country", "event_ts", "p_ppwap"]]
        return x
    dm._pairs_frame = keep
    try:
        with window(first, after):
            d = sp.prices(part)
    finally:
        dm._pairs_frame = was
    ids = pd.to_numeric(part.results(["id"])["id"], errors="coerce")
    x = kept["x"].reindex(ids).reset_index(drop=True)
    d["country"], d["off"], d["wap"], d["id"], d["race"] = x["country"], x["event_ts"], x["p_ppwap"], ids, lab.race[rows]
    p, placing = d[d["place"]], part.meta["placing"].to_numpy(float)                   # is who Betfair paid who finished in the places its book pays?
    home = np.nan_to_num(placing[p.index], nan=99) <= p["k"].to_numpy()
    say("   Betfair's placed are the results table's first " + ", ".join(f"{int(k)} in {np.mean((g['placed'] > 0).to_numpy() == home[(p['k'] == k).to_numpy()]):.5f} of {len(g):,}"
                                                                        for k, g in p.groupby("k")))
    return d


def facts(lab, d) -> pd.DataFrame:
    """What the lays are cut by: a label a runner, in the lab's order."""
    cut = lambda x, at, words: np.asarray(words, object)[np.searchsorted(at, np.asarray(x, float), side="right")]  # noqa: E731
    rider = lab.col("cr_jk_change") if "cr_jk_change" in lab.names else np.full(lab.n, np.nan)
    return pd.DataFrame({"places paid": d["k"].map(lambda k: f"{k:.0f}"), "runners": cut(lab.meta["n"], [8, 12, 16], ["7 or fewer", "8 to 11", "12 to 15", "16 or more"]),
                         "code": lab.meta["code"].to_numpy(str), "country": d["country"].fillna("?").astype(str), "month": d["race_date"].str[5:7],
                         "place SP": cut(d["p_bsp"].fillna(0), [2, 3, 5, 10, 20], ["1.5 to 2", "2 to 3", "3 to 5", "5 to 10", "10 to 20", "20 to 50"]),
                         "today's rider": np.where(rider == 1, "not last time's", np.where(rider == 0, "rode it last time", "first run or not known"))})


# ---------------------------------------------------------------------------------------------------------- the win market's opinion of a place
def harville(bsp, k, race) -> np.ndarray:
    """The chance of a place the win SPs give, model/ordering.py's discounted Harville at core.ordering_exponents, exact for four places too (it draws them), races of one size together."""
    by, out = ByRace(race), np.full(len(bsp), np.nan)
    q = 1 / np.asarray(bsp, float)
    q, kk = q / by.spread(np.add.reduceat(q, by.st)), np.asarray(k)[by.st]
    for n, places in sorted(set(zip(by.size.tolist(), kk.tolist()))):
        at = by.st[(by.size == n) & (kk == places)]
        g, d = sc.ordering_exponents(n)
        room = max(1, 4_000_000 // n ** (3 if places > 3 else 2))                      # so many races at a time
        for a in np.array_split(at, math.ceil(len(at) / room)):
            i = a[:, None] + np.arange(n)
            p, s, t = (x / x.sum(1, keepdims=True) for x in (q[i], q[i] ** g, q[i] ** d))
            w = p / (1 - s)
            got = p + s * (w.sum(1, keepdims=True) - w)
            if places > 2:
                left = 1 - t[:, :, None] - t[:, None, :]
                left[:, np.arange(n), np.arange(n)] = np.inf                           # first and second are two horses
                A = w[:, :, None] * s[:, None, :] / np.maximum(left, 1e-12)            # first i, second j, over what is left for the third
                got = got + t * (A.sum((1, 2))[:, None] - A.sum(2) - A.sum(1))
            if places > 3:
                B = A[:, :, :, None] * t[:, None, None, :] / np.maximum(left[:, :, :, None] - t[:, None, None, :], 1e-12)
                j = np.arange(n)
                B[:, j, :, j], B[:, :, j, j] = 0, 0                                    # the third is neither of them (two alike in front: A is 0 there)
                got = got + t * (B.sum((1, 2, 3))[:, None] - B.sum((2, 3)) - B.sum((1, 3)) - B.sum((1, 2)))
            out[i] = got
    return np.clip(out, 1e-4, .995)


def both_markets(sets, k, h) -> list:
    """The sets again, started from both markets: a + b x the place SP's log-odds + c x those of the win SP's place chance, fitted on the FIT's rows for each number of places paid."""
    odds = lambda q: np.log(q / (1 - q))                                               # noqa: E731
    t, W = sets[0], {}
    for places in (2, 3, 4):
        i = k[t.rows] == places
        x, y, w = np.column_stack([np.ones(i.sum()), t.base[i], odds(h[t.rows[i]])]), t.y[i], np.array([0., 1, 0])
        for _ in range(30 if i.sum() > 500 else 0):                                    # Newton; too few to fit: the place SP as it is
            p = 1 / (1 + np.exp(-x @ w))
            w = w + np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(3), x.T @ (y - p))
        W[places] = w
    say("   the start from both markets, by places paid (constant, the place SP's part, the win SP's part): " + "; ".join(f"{a} " + " ".join(f"{z:+.3f}" for z in w) for a, w in W.items()))
    out = []
    for m in sets:
        c, w = copy.copy(m), np.array([W[int(a)] for a in k[m.rows]])
        c.base = w[:, 0] + w[:, 1] * m.base + w[:, 2] * odds(h[m.rows])
        c.q = c.chance(c.base)
        out.append(c)
    return out


# ---------------------------------------------------------------------------------------------------------- the fit, the bets
def fit(lab, t, e, v, names, blank, until, at=None) -> tuple:
    """The registered fit on these features: ({trees a seed: their part on the months kept back, on the scored rows}, seeds grown, the number those months choose, what the
    registered screen blanked). at: the numbers of trees wanted, else the chosen one. blank None: screen them here, as registered."""
    X, Xe = lab.X(t.rows, names), lab.X(e.rows, names)
    if blank is None:
        blank = [names[j] for j in sp.screen(X, names, t)]
    out = [j for j, c in enumerate(names) if c in set(blank)]
    X[:, out], Xe[:, out] = np.nan, np.nan
    was, sp.ROUNDS = sp.ROUNDS, max(at or [ROUNDS])
    try:
        trees, n = sp.grow(X, t, Xe, e, until)
    finally:
        sp.ROUNDS = was
    del X
    gc.collect()
    Xv = lab.X(v.rows, names)
    Xv[:, out] = np.nan
    got = {a: tuple(np.mean([b.predict(x, num_iteration=a, raw_score=True) for b in trees], axis=0) for x in (Xe, Xv)) for a in (at or [n])}
    say(f"   {len(names):,} features, {', '.join(map(str, got))} trees read; {memory()} [{(time.time() - T0) / 60:.1f}m]")
    return got, len(trees), n, blank


def band(m):
    return (m.sp >= sp.BAND[0]) & (m.sp <= sp.BAND[1])


def money(m, pick, side, days, price=None, risk=None) -> pd.DataFrame:
    """The net result by day of a bet on each row of `pick`, settled as the registered file settles its own. price: other than the SP; risk: other than GBP1."""
    i = np.flatnonzero(pick)
    price, risk = (m.sp if price is None else price)[i], np.ones(len(i)) if risk is None else risk[i]
    b = pd.DataFrame({"race_date": m.day[i], "race_key": m.race[i].astype(str), "selection": m.rows[i].astype(str), "side": side, "market": "place", "entry_type": "sp", "entry_price": price,
                      "exit": "result", "won": m.y[i], "stake": risk if side == "back" else np.nan, "liability": risk})
    z = sc.daily_series(sc.check_bets(b), days) if len(i) else pd.DataFrame({"pnl": 0.0, "stake": 0.0, "bets": 0}, index=pd.Index(days, name="race_date"))
    # fair: who would have been placed at the rate of ALL runners at these prices in the same scored days (twenty steps of the SP), so that the SP's own bias is not taken for skill
    ok = band(m)
    step = np.searchsorted(np.quantile(m.sp[ok], np.linspace(0, 1, 21)[1:-1]), m.sp)
    rate = np.bincount(step[ok], m.y[ok], 20) / np.maximum(np.bincount(step[ok], m.q[ok], 20), 1e-9)
    more = b.assign(expected=m.q[i], fair=(m.q * rate[step])[i], sp=price).groupby("race_date")[["won", "expected", "fair", "sp"]].sum().reindex(z.index, fill_value=0.0)
    return z.join(more).reset_index().rename(columns={"pnl": "num", "stake": "den"})[["race_date", "num", "den", "bets", "won", "expected", "fair", "sp"]]


def sums(z) -> dict:
    """A day series as the sums its return and interval are made of, so that years pool without a row a day."""
    return {**z[["num", "den", "bets", "won", "expected"]].sum().to_dict(), "nn": (z["num"] ** 2).sum(), "nd": (z["num"] * z["den"]).sum(), "dd": (z["den"] ** 2).sum()}


def arm(name, e, v, fe, fv, days, rules, start=None) -> tuple:
    """([the sums by day of an arm's rules, likelihood and slope], the rows its first rule picks, those an SP order would lay: under 1.5 too). start: the place SP's own market where
    the trees began elsewhere."""
    se, s, w, taken = e.by.less_mean(fe), v.by.less_mean(fv), start or v, None
    by_day = lambda num, den: pd.DataFrame({"race_date": w.day, "num": num, "den": den}).groupby("race_date", as_index=False).sum()  # noqa: E731
    ll = pd.DataFrame({"race_date": v.day[v.by.st], "num": v.likelihood(v.base + fv) - w.likelihood(w.base), "den": 1.0}).groupby("race_date", as_index=False).sum()
    more = [] if start is None else [pd.DataFrame({"race_date": v.day[v.by.st], "num": v.likelihood(v.base + fv) - v.likelihood(v.base), "den": 1.0})
                                     .groupby("race_date", as_index=False).sum().assign(kind="likelihood", name="over its own start")]
    out, first = [ll.assign(kind="likelihood", name="over the place SP"), *more, by_day(s * (v.y - v.q), s ** 2 * v.q * (1 - v.q)).assign(kind="slope", name="slope")], None
    for rule in rules:
        side, at = sp.RULES[rule]
        c = np.quantile(se[band(e)], at)
        pick = band(v) & ((s <= c) if side == "lay" else (s >= c))
        first = pick if first is None else first
        z = money(w, pick, side, days)
        a, lo_, hi = (100 * x for x in sc.day_bootstrap(z["num"], z["den"], 4000))
        say(f"   {name}, {rule}: cut {c:+.4f}, {pick.sum():,} bets, {pick.sum() / max(band(v).sum(), 1):.3f} of the runners at 1.5 to 50, {a:+.2f}% ({lo_:+.2f} to {hi:+.2f})")
        out.append(z.assign(kind="rule", name=rule))
        if rule == LAY:                                                                # a limit keeps a lay from over 50; under 1.5 it is taken all the same
            taken = (s <= c) & (w.sp <= sp.BAND[1])
            out.append(money(w, taken, side, days).assign(kind="price", name=UNDER))
    return [x.assign(arm=name) for x in out], first, taken


def worth(m, pick, off, days) -> list:
    """The lays at each size, by day. The most a horse takes is a tenth (or a fiftieth) of the money matched on it before the off, for the liability and for the backer's stake alike (the
    harder of the two readings), and nothing under GBP10 is an order. open30: the most liability in races off within half an hour of each other."""
    out = []
    for (words, share), size in ((x, y) for x in SHARES.items() for y in STAKES):
        give = np.minimum(size, share * np.nan_to_num(m.vol) * np.minimum(1, m.sp - 1))
        give = np.where(pick & (give >= LEAST), give, 0.0)
        z = money(m, give > 0, "lay", days, risk=give)
        i = np.flatnonzero(give > 0)
        i = i[np.argsort(off[i], kind="stable")]
        when, c = off[i], np.r_[0.0, np.cumsum(give[i])]
        held = c[np.searchsorted(when, when + np.timedelta64(30, "m"))] - c[:-1]
        z["open30"] = z["race_date"].map(pd.Series(held).groupby(m.day[i]).max()).fillna(0.0) if len(i) else 0.0
        z["asked"] = z["race_date"].map(pd.Series(size * pick.astype(float)).groupby(m.day).sum()).fillna(0.0)
        out.append(z.assign(kind="worth", name=f"GBP{size}{words}"))
    return out


def beside(d, F, v, pick, off, days) -> list:
    """The registered lays, looked at: other prices, the cells, what they are worth in pounds."""
    x = d.iloc[v.rows]
    out = [money(v, pick, "lay", days, price=v.sp * (1 + w / 100)).assign(kind="price", name=f"the SP {w}% longer") for w in (1, 2, 3, 5, 10)]
    wap = x["wap"].to_numpy(float)
    has = wap > 1.01
    out += [money(v, pick & has, "lay", days, price=np.where(has, wap, 2.0)).assign(kind="price", name="the place market's average price before the off"),
            money(v, band(v), "lay", days).assign(kind="every", name="lay every runner")]
    rich = v.vol >= 1000
    out.append(money(v, pick & rich, "lay", days).assign(kind="rule", name=LAY + MOST))
    G = F.iloc[v.rows].reset_index(drop=True)
    G["matched on the horse, tenths"] = np.ceil(10 * pd.Series(np.where(band(v), v.vol, np.nan)).rank(pct=True, method="first")).fillna(0).map("{:02.0f}".format)
    G["matched on the horse"] = np.where(rich, "GBP1,000 or more", "less")
    G["matched in its place market"] = np.asarray(["1,000 or less", "1,000 to 10,000", "10,000 to 30,000", "30,000 or more"], object)[
        np.searchsorted([1e3, 1e4, 3e4], v.by.spread(np.add.reduceat(np.nan_to_num(v.vol), v.by.st)), side="right")]
    cells = []
    for c in G:
        for label in sorted(set(G.loc[band(v), c]), key=lambda w: (float((re.match(r"[\d.]+", w) or [0])[0]), w)):
            i = (G[c] == label).to_numpy()
            for who, p in (("picked", pick), ("every", band(v))):
                cells.append({"kind": "cell", "name": c, "cell": label, "who": who, "matched": float(np.nanmedian(v.vol[p & i])) if (p & i).any() else np.nan, **sums(money(v, p & i, "lay", days))})
    say(f"   {len(cells) // 2} cells; matched on the lays before the off: GBP " + ", ".join(f"{np.nanquantile(v.vol[pick], a):,.0f} at {a:.0%}" for a in (.1, .25, .5, .75)))
    out += worth(v, pick, off, days) + [pd.DataFrame(cells)]
    return [z.assign(arm="full") for z in out]


def last_book(d, v, pick, days) -> list:
    """The lays taken at the best lay price of the last book recorded in the minute before the off (betfair_live_marks, the delayed key), and the liability that waited there."""
    try:
        db = Path(os.environ.get("LAB_DB") or "horse_racing.db").resolve()
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            b = pd.read_sql_query("SELECT m.race_results_id AS id, k.back1, k.lay1, k.lay1_size FROM betfair_live_marks k JOIN betfair_live_markets m ON m.market_id = k.market_id AND m.selection_id = k.selection_id "
                                  "WHERE UPPER(m.market_type) = 'PLACE' AND k.mark = 'off_1' AND k.race_date >= ? AND k.race_date <= ? AND m.race_results_id IS NOT NULL", c, params=(LIVE_FROM, LAST))
    except (sqlite3.Error, pd.errors.DatabaseError) as x:
        say(f"   the last recorded place books: no data found ({type(x).__name__}: {x})")
        return []
    b = b.apply(pd.to_numeric, errors="coerce").dropna().drop_duplicates("id", keep=False).set_index("id").reindex(d["id"].iloc[v.rows])
    back, price, size = (b[c].to_numpy(float) for c in ("back1", "lay1", "lay1_size"))
    has = pick & (back > 1.01) & (price - 1 <= 1.5 * (back - 1))                       # wider than that is an empty book, no offer: known then, as the SP is not
    if not has.any():
        say("   the last recorded place books: no data found for the lays")
        return []
    room = size[has] * (price[has] - 1)
    say(f"   the last recorded place book holds a lay price for {has.sum():,} of the {pick.sum():,} lays: the middle one {np.median((price[has] - 1) / (v.sp[has] - 1)):.3f} of the SP's odds; liability "
        f"waiting at it GBP {np.median(room):,.0f} in the middle, " + ", ".join(f"GBP{a} or more on {np.mean(room >= a):.2f}" for a in STAKES))
    return [money(v, has, "lay", days, price=np.where(has, price, 2.0)).assign(kind="price", name="the best lay price in the last book", arm="full"),
            money(v, has, "lay", days).assign(kind="price", name="the same lays at the SP", arm="full")]


# ---------------------------------------------------------------------------------------------------------- the parts
def job(lab, d, part) -> None:
    """One part: its three sets, its fits, its sums by day, saved after each fit."""
    kind, year = part[0], YEAR.get(part[1:])
    a, b, c = (CUTS_FROM, HOLDOUT, AFTER) if kind == "n" else (f"{year - 1}-07-01", f"{year}-01-01", f"{year + 1}-01-01")
    day, ok = d["race_date"].to_numpy(), d["place"].to_numpy()
    t, e, v = (sp.Market("place", d, np.flatnonzero(ok & (day >= x) & (day < y))) for x, y in ((TRAIN_FROM, a), (a, b), (LIVE_FROM if kind == "n" else b, c)))
    days, names, out, saved = np.unique(v.day), lab.names, late(lab.names), []
    gone = {"riders": set(out["the rider"]), "morning": {x for z in out.values() for x in z}}
    say(f"\n{part}: fitted on {len(t.rows):,} runners in {len(t.by.st):,} races, {t.day.min()} to {t.day.max()}; {len(e.rows):,} in {len(e.by.st):,} kept back, {e.day.min()} to {e.day.max()}; scored "
        f"{len(v.rows):,} in {len(v.by.st):,} on {len(days)} days, {v.day.min()} to {v.day.max()} [{(time.time() - T0) / 60:.1f}m]")
    say("out of the morning's features: " + ", ".join(f"{k} {len(x)}" for k, x in out.items()) + f"; {len(names) - len(gone['morning'])} of {len(names):,} left")
    if part == "y3":
        for k, x in out.items():
            say(f"   {k}: {' '.join(x)}")
    if kind == "n":
        say(power(int(round(.1 * band(v).sum()))))

    def save(frames):
        saved.extend(frames)
        if not saved:
            return
        pd.concat(saved, ignore_index=True).assign(part=part, year=2099 if kind == "n" else year).to_csv(core.out_dir() / f"{NAME}_{part}.csv", index=False)
        say(f"   saved [{(time.time() - T0) / 60:.1f}m]")

    def until(share):                                                                  # of the time left, what this fit may take
        return time.time() + share * max(T0 + 60 * MINUTES - time.time(), 0)
    if kind == "t":
        with going_on(f"{part}, both markets"):                                        # the question comes before the diagnostic
            h, i = np.full(lab.n, np.nan), np.flatnonzero(ok)
            h[i] = harville(d["bsp"].to_numpy(float)[i], d["k"].to_numpy(float)[i], d["race"].to_numpy()[i])
            T, E, V = both_markets((t, e, v), d["k"].to_numpy(float), h)
            view = [m.base - z.base for m, z in ((E, e), (V, v))]                      # no trees: where the two markets differ
            save([x.assign(seeds=len(sp.SEEDS), trees=0) for x in arm("the win SP's view", e, v, *view, days, [LAY])[0]])
            got, seeds, n, _ = fit(lab, T, E, V, names, None, until(.5))
            save([x.assign(seeds=seeds, trees=n) for x in arm("both markets", E, V, *got[n], days, [LAY], start=v)[0]])
            say(f"   what the trees still find and the win SP's view, less the race's mean, correlate {np.corrcoef(v.by.less_mean(view[1]), v.by.less_mean(got[n][1]))[0, 1]:+.3f}")
        gc.collect()
        with going_on(f"{part}, more trees"):
            got, seeds, n, _ = fit(lab, t, e, v, names, None, until(1), at=MORE)
            for a, f in got.items():
                save([x.assign(seeds=seeds, trees=n) for x in arm(f"{a} trees", e, v, *f, days, [LAY])[0]])
        return
    F, blank, off = facts(lab, d), None, d["off"].to_numpy("datetime64[ns]")[v.rows]
    for name, share in (("full", .6), ("riders", .5), ("morning", 1)):                 # the main reading's fit has the clock first
        with going_on(f"{part}, {name}"):
            got, seeds, n, blank = fit(lab, t, e, v, [c for c in names if c not in gone.get(name, ())], blank, until(share), at=(ROUNDS,) if kind == "n" else None)
            n = ROUNDS if kind == "n" else n
            marked = lambda rows: [x.assign(seeds=seeds, trees=n) for x in rows]       # noqa: E731
            rows, pick, taken = arm(name, e, v, *got[n], days, [LAY, LAY5, BACK] if name == "full" else [LAY])
            save(marked(rows))                                                         # the reading's own rows first, whatever the descriptions do
            if name == "full" and kind == "y":
                z = next(x for x in rows if x["name"].iloc[0] == LAY)
                now, was = (int(z["bets"].sum()), 100 * z["num"].sum() / z["den"].sum()), FOUND[year]
                near = "THE SAME" if (now[0], round(now[1], 2)) == was else "as near as another processor's rounding" if abs(now[0] / was[0] - 1) < .01 and abs(now[1] - was[1]) < .15 else "!! NOT THE SAME"
                say(f"   the registered run again: {now[0]:,} lays, {now[1]:+.2f}%, then {was[0]:,}, {was[1]:+.2f}%: {near}")
            if name == "full":
                save(marked(beside(d, F, v, pick, off, days)))
                if kind == "n":
                    save(marked(last_book(d, v, pick, days)))
            if name == "morning":                                                      # the pounds of the order that could be left at 05:00
                save(marked(z.assign(arm=name) for z in worth(v, taken, off, days)))
        gc.collect()
    if kind == "n":
        reading(gather(core.out_dir()))


@contextlib.contextmanager
def going_on(what):
    """A step that fails is told in full and the part goes on: what is saved stays, and the job ends in red."""
    try:
        yield
    except Exception as x:  # noqa: BLE001 - told, counted, and raised at the end
        FAILED.append(what)
        say(f"!! {what} FAILED: {type(x).__name__}: {x}\n{traceback.format_exc()}")


def power(lays) -> str:
    se = 0.595 * math.sqrt(34312 / max(lays, 1)) / 1.645                               # the registered interval, at this many lays
    up = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))                               # noqa: E731
    return (f"power, before anything is scored: about {lays:,} lays, a 90% half-width of {1.645 * se:.1f} points. "
            + "; ".join(f"a true edge of {x:.2f}% confirms in {up(x / se - 1.645):.2f}, is killed in {up(-x / se):.2f}" for x in (2.35, 1.18, 0.0)))


def run():
    want = os.environ.get("LAB_FOLD", "").strip()
    todo = [want] if want else PARTS
    if set(todo) - set(PARTS):
        raise ValueError(f"no part {want!r}")
    N, held = counted()
    say(f"{TAG}, {', '.join(todo)}: {N:,} horse-racing rules counted; registered in the ledger: {'yes' if held else '!! NO'}")
    labs = {}
    for p in todo:
        live = p == "n"
        if live:
            lo.registered(TAG)                                                         # refuses before the line is in the ledger, and after its result
        if live not in labs:
            lab = core.Lab(live=live)                                                  # the other parts never open the fresh days, whatever LAB_LIVE says
            say(f"lab: {lab.n:,} runners, {lab.meta['race_date'].iloc[0]} to {lab.meta['race_date'].iloc[-1]}, {len(lab.names):,} features{', live days open' if live else ''}; matrix {lab.info.get('key', '?')}")
            sp.known_later(lab)
            new = (lab.meta["race_date"] >= LIVE_FROM).to_numpy()
            d = [priced(lab, np.flatnonzero(~new), TRAIN_FROM, HOLDOUT)]
            if live:
                say(f"\nthe fresh days, {LIVE_FROM} to {LAST}, through the same joins ('the holdout' in their words is {AFTER} here)")
                d.append(priced(lab, np.flatnonzero(new), LIVE_FROM, AFTER))
            labs[live] = lab, pd.concat(d, ignore_index=True)
            gc.collect()
        job(*labs[live], p)
    if not want:
        reading(gather(core.out_dir()))
    if FAILED:
        raise SystemExit(f"failed: {FAILED}")


# ---------------------------------------------------------------------------------------------------------- the reading
def counted() -> tuple:
    lines, _ = trials.parse(trials.LEDGER.read_text())
    held = any(x.get("tag") == TAG and x.get("n_rules") for x in lines)
    return trials.count_rules(lines, "horse_racing") + (0 if held else N_RULES), held


def gather(source) -> pd.DataFrame:
    """The parts' files, of a folder or of a run's artifacts."""
    want, src = [f"{NAME}_{p}.csv" for p in PARTS], str(source)
    if src.isdigit():
        from research.strat100 import data_a
        got = {os.path.basename(n): io.BytesIO(z.read(n)) for _, z in data_a._artifact_zips(int(src), f"lab-{NAME}_", {}) for n in z.namelist() if os.path.basename(n) in want}
    else:
        got = {f.name: f for f in Path(src).rglob(f"{NAME}_*.csv") if f.name in want}
    return pd.concat([pd.read_csv(got[f], dtype={"cell": str}) for f in want if f in got], ignore_index=True) if got else pd.DataFrame()


def less(a, b, draws=4000) -> tuple:
    """Return of a less return of b, % of the money at risk, with its interval: the same race days drawn for both."""
    x = pd.concat([z.set_index("race_date")[["num", "den"]] for z in (a, b)], axis=1).fillna(0.0).to_numpy()
    f = lambda s: 100 * (s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3])                # noqa: E731
    r = np.random.default_rng(core.SEED)
    got = np.concatenate([f(x[r.integers(0, len(x), (400, len(x)))].sum(1)) for _ in range(draws // 400)])
    return float(f(x.sum(0))), *np.nanquantile(got, [.05, .95])


def in_pounds(z) -> str:
    z = z.sort_values("race_date")
    c = z["num"].cumsum().to_numpy()
    run = most = 0
    for x in z["num"]:
        run = run + 1 if x < 0 else 0
        most = max(most, run)
    return (f"{z['num'].mean():+9.2f}{z['bets'].mean():8.1f}{z['den'].mean():10,.0f}{z['den'].sum() / max(z['asked'].sum(), 1e-9):9.2f}{z['num'].min():11,.0f}"
            f"{(np.maximum.accumulate(np.r_[0, c]) - np.r_[0, c]).max():11,.0f}{most:9d}{z['den'].max():12,.0f}{z['open30'].max():12,.0f}")


def reading(o) -> dict:
    """The registered reading on the parts there are; a section whose parts are missing says so."""
    N, held = counted()
    say(f"\n{'=' * 40} THE READING, {TAG}{'' if held else ' (!! THE LEDGER HOLDS NO REGISTRATION OF IT)'}")
    if o.empty:
        say("NOT READ: no data found")
        return {}
    say(f"parts {', '.join(p for p in PARTS if p in set(o['part']))}; {N:,} horse-racing rules counted")
    days = o["race_date"].dropna().astype(str)
    if (days.ge(HOLDOUT) & days.lt(LIVE_FROM)).any() or days.ge(AFTER).any():
        raise sc.HoldoutError("a day that is not opened")
    few = o[o["seeds"] < len(sp.SEEDS)].groupby(["part", "arm"], sort=False)["seeds"].first()
    if len(few):
        say(f"!! NOT THE RULE, fewer than {len(sp.SEEDS)} seeds: " + ", ".join(f"{p} {a} {n:.0f}" for (p, a), n in few.items()))
    years, out = sorted(YEAR.values()), {}
    of = lambda arm, kind, name, new=False: o[(o["arm"] == arm) & (o["kind"] == kind) & (o["name"] == name) & ((o["part"] == "n") == new)].sort_values("race_date")  # noqa: E731
    boot = lambda x, f=100.0: tuple(f * v for v in sc.day_bootstrap(x["num"], x["den"], 4000))  # noqa: E731
    head = f"  {'':52s}{'bets':>8s}{'mean SP':>8s}{'A/E':>7s}{'at price':>9s}{'return':>8s}   90% by day"

    def line(words, x, n=True):
        a, l, h = boot(x)
        r = overfit.dsr_check(x["num"].to_numpy(float), N)["dsr"]
        by = {y: 100 * g["num"].sum() / g["den"].sum() if g["den"].sum() > 0 else float("nan") for y, g in x.groupby("year")}
        k = max(x["bets"].sum(), 1)
        say(f"  {words:52s}{int(x['bets'].sum()):8,}{x['sp'].sum() / k:8.1f}{x['won'].sum() / max(x['expected'].sum(), 1e-9):7.3f}{x['won'].sum() / max(x['fair'].sum(), 1e-9):9.3f}{a:+8.2f}  ({l:+6.2f} to {h:+6.2f})"
            + ("" if 2099 in by else "".join(f"{by.get(y, float('nan')):+8.2f}" for y in years)) + (f"   DSR {r if r is not None else float('nan'):.3f}" if n else ""))
        return a, l, h, r or 0.0, by

    def tail(arm, new):
        for kind, name, f, words in (("likelihood", "over the place SP", 1e3, "thousandths of a nat a race over the place SP"),
                                     ("likelihood", "over its own start", 1e3, "of it over both markets' SPs, what only the card knows"), ("slope", "slope", 1.0, "slope of the results on the residual")):
            x = of(arm, kind, name, new)
            if len(x):
                a, l, h = boot(x, f)
                say(f"     {arm}: {a:+.3f} ({l:+.3f} to {h:+.3f}) {words}")

    say(f"\n1. FRESH DAYS, {LIVE_FROM} to {LAST}")
    x = of("full", "rule", LAY, True)
    if x.empty:
        say("  NOT READ: no data found (part n)")
    else:
        say(head)
        a, l, h, _, _ = line("THE RULE: " + LAY, x)
        out["pass"] = "NOT READ: fewer seeds than registered" if x["seeds"].min() < len(sp.SEEDS) else "CONFIRMED" if l > 0 else "KILLED" if a <= 0 else "UNRESOLVED"
        for m, g in x.groupby(x["race_date"].str[:7]):
            say(f"     {m}: {int(g['bets'].sum()):,} lays, {100 * g['num'].sum() / max(g['den'].sum(), 1e-9):+.2f}%")
        line("beside: " + LAY5, of("full", "rule", LAY5, True))
        line("beside: " + BACK, of("full", "rule", BACK, True))
        for name in ("riders", "morning"):
            if len(y := of(name, "rule", LAY, True)):
                line(f"beside: {LAY}, {'the riders out' if name == 'riders' else 'a card alone'}", y)
        for name in ("full", "riders", "morning"):
            tail(name, True)
        both = pd.concat([of("full", "rule", LAY), x])
        if set(years) <= set(both["year"]):
            line("the four years and the fresh days together", both.assign(year=2099))
        say(f"  THE PASS, sp-residual-1225's place lays: {out['pass']}")

    say("\n2. THE FOUR YEARS: the registered rule, without the riders, and on what a 05:00 card knows")
    x = {k: of(k, "rule", LAY) for k in ("full", "riders", "morning")}
    if any(sorted(set(z["year"])) != years for z in x.values()):
        say("  NOT READ: not all four years (parts y3 y4 y5 y6)")
    else:
        say(head + " " * 11 + "".join(f"{y:>8d}" for y in years))
        full, r, m = (line(w, x[k]) for w, k in (("as registered", "full"), ("the riders out", "riders"), ("a card alone", "morning")))
        short = of("morning", "price", UNDER)
        line("a card alone, " + UNDER, short)
        for name in x:
            tail(name, False)
        a, b = less(x["full"], x["riders"]), less(x["full"], x["morning"])
        say(f"  as registered less the riders out {a[0]:+.2f} ({a[1]:+.2f} to {a[2]:+.2f}); less a card alone {b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f})")
        out["riders"] = "THE RIDERS CARRY IT" if a[1] > 0 and r[0] < full[0] / 2 else "THE RIDERS DO NOT CARRY IT ALONE"
        out["morning"] = ("NOT READ: fewer seeds than registered" if x["morning"]["seeds"].min() < len(sp.SEEDS) else "KILLED" if not m[1] > 0 else
                          "CONFIRMED" if sum(v > 0 for v in m[4].values()) >= 3 and m[3] >= overfit.DSR_THRESHOLD and short["num"].sum() > 0 else "UNRESOLVED")
        say(f"  {out['riders']}\n  THE MORNING ORDER: {out['morning']}")

    say("\n3. WHERE IT COMES FROM (a description, no verdict)")
    if len(of("both markets", "rule", LAY)):
        say(head + " " * 11 + "".join(f"{y:>8d}" for y in years))
        line("the trees started from both markets' SPs", of("both markets", "rule", LAY))
        line("no trees: the win SP's view alone (not known in time)", of("the win SP's view", "rule", LAY))
        tail("both markets", False)
        tail("the win SP's view", False)
    if len(y := of("full", "rule", LAY + MOST)):
        line("GBP1,000 or more matched on the horse", y)
    for new in (False, True):
        z = o[o["kind"].eq("price") & o["arm"].eq("full") & ((o["part"] == "n") == new)]
        if len(z):
            line(f"every runner laid at the SP, {'the fresh days' if new else 'the four years'}", of("full", "every", "lay every runner", new), n=False)
            say(f"  the registered lays at another price, {'the fresh days' if new else 'the four years'}")
            for name in dict.fromkeys(z["name"]):
                line("   " + name, of("full", "price", name, new), n=False)
    C = o[o["kind"].eq("cell") & o["part"].ne("n")] if "cell" in o else pd.DataFrame()
    if len(C):
        say(f"\n  the four years' lays by cell, each as if only its bets were made; every runner of the cell laid beside. {len(C[['name', 'cell']].drop_duplicates())} cells: a few stand out by luck")
        say(f"  {'':46s}{'lays':>8s}{'A/E':>7s}{'return':>8s}{'+-90%':>7s}{'every':>8s}  years above 0   matched, middle")
        for (name, cell), g in C.groupby(["name", "cell"], sort=False):
            r = {}
            for who, z in g.groupby("who"):
                s = z[["num", "den", "bets", "won", "expected", "nn", "nd", "dd"]].sum()
                if s["den"] > 0:
                    a = s["num"] / s["den"]
                    r[who] = s, 100 * a, 164.5 * math.sqrt(max(s["nn"] - 2 * a * s["nd"] + a * a * s["dd"], 0)) / s["den"]
            if "picked" in r:
                s, a, w = r["picked"]
                z = g[g["who"].eq("picked") & g["den"].gt(0)]
                say(f"  {name + ': ' + str(cell):46s}{int(s['bets']):8,}{s['won'] / max(s['expected'], 1e-9):7.3f}{a:+8.2f}{w:7.2f}{r['every'][1]:+8.2f}  {int((z['num'] > 0).sum())} of {len(z)}"
                    f"         GBP {np.average(z['matched'].fillna(0), weights=z['bets']):,.0f}")

    say("\n4. MORE TREES (for the form frozen for paper; uncounted)")
    for a in MORE:
        if len(x := of(f"{a} trees", "rule", LAY)):
            line(f"{a} trees a seed", x)
            tail(f"{a} trees", False)
    chosen = o[o["arm"].eq(f"{MORE[0]} trees")].groupby("year")["trees"].first()
    if len(chosen):
        say(f"  the number the months kept back would take, of {MORE[-1]:,}: " + ", ".join(f"{y} {int(n)}" for y, n in chosen.items()))

    say(f"\n5. WHAT IT IS WORTH: at most a tenth of the money matched on the horse (or a fiftieth), nothing under GBP{LEAST:.0f}, 2% commission; GBP a race day")
    say(f"  {'':60s}{'a day':>9s}{'lays':>8s}{'liability':>10s}{'placed':>9s}{'worst day':>11s}{'deep fall':>11s}{'in a row':>9s}{'most a day':>12s}{'in 30 min':>12s}")
    for arm_, what in (("full", "as registered"), ("morning", "a card alone, any SP to 50")):
        for new in (False, True):
            for size in (f"GBP{size}{words}" for words in SHARES for size in STAKES):
                if len(z := of(arm_, "worth", size, new)):
                    say(f"  {what + (', fresh days' if new else ', four years') + ', ' + size:60s}{in_pounds(z)}")
    say("  liability: GBP a day; placed: of what was asked, the share the horse's matched money lets through; in a row: losing days; most a day: the liability open at once if every order is\n"
        "  left in the morning; in 30 min: if each goes in near its off and is settled within half an hour. The SP is taken as unmoved by our own lay: section 3's longer SPs say what that costs.")
    say(f"\nREADING: {out or 'nothing to read yet'}. Small stakes may be proposed only when 'pass' and 'morning' are both CONFIRMED; 'pass' KILLED ends it whatever 'morning' says; no order "
        "follows from this file.")
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        reading(gather(sys.argv[2]))
    else:
        core.main(run)

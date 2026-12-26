"""Individual angles, one registered scan (racing², 25 Dec 2026, ledger angles-1225). Research only: no order, no
Betfair call; horse_racing.db is read read-only and nothing is written but this text.

The owner: "Individual angles". Each entry of ANGLES is a yes/no about a horse known on the morning card, from the card
and the horse's, yard's and rider's runs on EARLIER days. Each angle is four bets, GBP1 at risk each, 2% of a market's
net win paid as commission:

    BW  back at the Betfair win SP              LW  lay at the win SP (GBP1 is the liability)
    BP  back at the Betfair place SP            AM  back at the morning average, closed at the win SP: a YARDSTICK
                                                    (nobody was offered an average), read again at a price 5% worse

SELECT 2018-2022: a rule is chosen when its return is above zero at a Benjamini-Hochberg rate of 10% across every rule
AND across its own kind (the SP bets apart from the yardstick, whose small p-values would loosen the bar for the rest).
CONFIRM 2023 to 27 Mar 2026: it HELD when its 90% race-day interval is above zero on 300+ bets, and an SP bet PASSES
when its deflated Sharpe is 0.95 too, every horse rule of the ledger and this scan's counted. An angle that holds only
at the morning average, and does better there than runners of its code and morning price, is a lead for the price, not a
bet. The locked holdout (28 Mar 2026 on) and the live days after it are left out in the SQL. A placebo runs the same scan
with the results dealt again among runners of the same code and SP.

    python research/queries/angles_1225.py            the run (STRAT100_DB for a database elsewhere)
    python research/queries/angles_1225.py --count    the rules, no data read
"""
import os
import sqlite3
import sys
import time
import traceback
from functools import cached_property
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from model.blocks import stable, travel  # noqa: E402
from model.comment_features import comment_flags  # noqa: E402
from model.intent_features import previous_run  # noqa: E402
from model.lagsafe import race_minutes  # noqa: E402
from model.perf_figures import parse_beaten_lengths  # noqa: E402
from model.primitives import going_group  # noqa: E402
from model.race_shape import asof_decayed_mean  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import core  # noqa: E402
from research.strat100 import data_a_market as D  # noqa: E402
from research.strat100.strategies_a_market import _day, _name, _window  # noqa: E402

TAG = "angles-1225"
SEL, CON = ("2018-01-01", "2022-12-31"), ("2023-01-01", "2026-03-27")
HIST_FROM, TEXT_FROM = "2014-01-01", "2016-01-01"      # history behind the first bet; comments read from here
BETS = ("BW", "LW", "BP", "AM")
RATE, WORLDS, DRAWS = 0.10, 40, 5000                   # Benjamini-Hochberg rate; placebo deals; bootstrap draws
MIN_N, MIN_EXP = 300, 20.0                             # a rule thinner than this in SELECT is counted, never chosen
MAX_MINUTES = 48.0                                     # the placebo stops here; everything else is done by then
RR = [c for c in D.RR_COLS if c not in ("bfsp_place", "bf_plcs_paid", "headgear")] + [
    "place", "total_dst_bt", "pounds", "major"]
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


# --------------------------------------------------------------------------------------------------------- loading
def read_tables(db):
    """race_results from 2014 and betfair_prices from 2018 (win, place), a year at a time, every row dated before the
    locked holdout (the SQL's upper bound is never later than it)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
        lack = [c for c in RR if c not in have]
        if lack:
            say(f"race_results lacks {lack}: read as empty")
        out = {}
        for table, cols, first, where in (
                ("race_results", [c for c in RR if c in have], HIST_FROM, ""),
                ("betfair_prices", D.BP_COLS, D.START, " AND market_type IN ('win', 'place')")):
            parts = []
            for y in range(int(first[:4]), int(core.HOLDOUT_FROM[:4]) + 1):
                hi = min(f"{y + 1}-01-01", core.HOLDOUT_FROM)
                parts.append(pd.read_sql_query(f"SELECT {', '.join(cols)} FROM {table} WHERE race_date >= ? AND "
                                               f"race_date < ?{where}", con, params=(f"{y}-01-01", hi)))
            out[table] = pd.concat([p for p in parts if len(p)], ignore_index=True)
            say(f"{table}: {len(out[table]):,} rows, {out[table]['race_date'].min()} to {out[table]['race_date'].max()}")
    finally:
        con.close()
    rr = out["race_results"]
    for c in lack:
        rr[c] = np.nan
    return rr, out["betfair_prices"]


def place_share(x):
    """What a place bet settles on: 1 or 0, and in a dead heat for the last place the share of the stake Betfair pays
    (two for one place left: half each). The files mark every one of them a winner. A dead heat: more winners than the
    places paid (the sum of 1 / place SP), and the last of them level in the results."""
    won, g = x["p_win_lose"].eq(1), x["p_event_id"]
    extra = np.rint(x["k"] - (1 / x["p_bsp"]).groupby(g).transform("sum"))
    pos = x["placing"].where(won)
    level = won & pos.eq(pos.groupby(g).transform("max"))
    t = level.groupby(g).transform("sum")
    tied = level & (t >= 2) & (extra >= 1) & (extra < t)
    say(f"place markets {g.nunique():,}; a dead heat for the last place in {g[tied].nunique():,}: "
        f"{int(tied.sum()):,} runners paid a share")
    return x["p_win_lose"].where(~tied, (t - extra) / t.clip(lower=1))


def load():
    """One row a runner of race_results with its win-market row and its place market's SP and result, by the reviewed
    loader of the 100-strategy test (research/strat100/data_a_market.py build_frames)."""
    rr, bp = read_tables(D.db_path())
    fr = D.build_frames(rr, bp, place_chance=False, styles=False)
    runs, pairs = fr["runs"], fr["pairs"]
    pairs = pairs.assign(p_win_lose=place_share(pairs))
    p = pairs[pairs["rr_id"].notna()].drop_duplicates("rr_id").set_index("rr_id")
    runs["p_bsp"], runs["p_won"] = runs["id"].map(p["p_bsp"]), runs["id"].map(p["p_win_lose"])
    key = ["race_date", "track", "race_time", "horse_name"]
    say(f"runs {len(runs):,}, {runs['race_date'].min()} to {runs['race_date'].max()}; the same horse twice in a race "
        f"{int(runs.duplicated(key).sum()):,}; with a win SP and result {int((runs['bsp'].notna() & runs['win_frac'].notna()).sum()):,}, "
        f"a place SP {int(runs['p_bsp'].notna().sum()):,}")
    keep = RR + ["code", "bfsp", "bsp", "win_frac", "morningwap", "morning_vol", "ipmin", "ip_vol", "race_whole",
                 "event_id", "bp_id", "p_bsp", "p_won"]
    return runs[list(dict.fromkeys(keep))].copy(), fr["days"]


# ----------------------------------------------------------------------------------------------------------- facts
GOING = {"firm": 1.0, "good to firm": 2.0, "good": 3.0, "good to soft": 4.0, "soft": 5.0, "heavy": 6.0}
SAID = {   # the race comment's own words, beside the classes of model/comment_features.py; no look-arounds (RE2)
    "denied": r"\bdenied (?:a )?clear run\b|\bno clear run\b|\bnot clear run\b|\bshort of room\b|\bno room\b"
              r"|\bnot much room\b|\bblocked\b",
    "headed_late": r"\bheaded (?:well |just |soon )?(?:inside |in |entering |and no extra )*(?:the )?(?:final|last|close home"
                   r"|post|line|near finish|towards finish|run-in|flat)\b|\bcaught (?:close home|near finish|post|on line"
                   r"|on post|last|final)\b",
    "strongly": r"\btravell?ed (?:well|strongly|smoothly|best|easily|powerfully)\b|\bon (?:the )?bridle\b|\bcruised\b"
                r"|\bgoing (?:well|easily|best|strongly)\b|\btanked\b",
    "jumped_badly": r"\bmistakes?\b|\bblundered\b|\bjumped (?:left|right|badly|poorly|slowly|awkwardly|big)\b"
                    r"|\bnot (?:always )?(?:fluent|jump)\b",
    "made_all": r"\bmade (?:virtually |almost |nearly )?all\b",
    "led": r"^(?:soon )?led\b|^made\b|\bmade (?:virtually |almost |nearly )?(?:all|most)\b|\bsoon led\b|\bled after (?:1f|2f|1st|2nd)\b",
    "never": r"\bnever (?:dangerous|a factor|a threat|involved|on terms|in contention)\b"
             r"|\balways (?:behind|in rear|towards rear|rear)\b",
    "hung": r"\bhung (?:left|right|badly)\b|\bhanging\b",
    "green": r"\bgreen(?:ly)?\b|\binexperienced?\b",
    "tack": r"\bsaddle slipped\b|\blost (?:a )?shoe\b|\bspread a plate\b|\blost (?:an )?irons?\b|\blost action\b",
    "eased": r"\beased\b",
    "tender": r"\bnot knocked about\b|\bnot given a hard time\b|\bnot pushed\b|\bhands and heels\b|\bkindly ridden\b"
              r"|\bnot persevered\b|\bnot unduly punished\b",                    # the feature class adds green and eased
    "outpaced": r"\boutpaced\b.*\b(?:stayed on|kept on|ran on)\b",
}
HCAP, SELLER = r"handicap|nursery|h'cap|hcap", r"sell|claim"


class Facts:
    """What the angles read, one value a row of ``runs``. ``L(v)`` is v at the horse's last run on an EARLIER day,
    ``past`` counts its earlier-day runs, ``carry`` its earlier extremes; ``window`` sums a yard's or rider's runs on
    the days before today. The day's own results never enter (the toy check alters them and every angle stands)."""

    def __init__(s, runs):
        d, s.N = runs, len(runs)
        s.d, num = d, lambda c: pd.to_numeric(d[c], errors="coerce").to_numpy(float)
        text = lambda c: D._text(d[c]).str.lower()                                             # noqa: E731
        s.day = _day(d["race_date"])
        s.yr, s.mon = d["race_date"].str[:4].astype(int).to_numpy(), d["race_date"].str[5:7].astype(int).to_numpy()
        fac = lambda v: pd.factorize(v)[0].astype(np.int64)                                    # noqa: E731
        s.course = travel.course_name(d["track"]).to_numpy(object)
        s.ccode = fac(s.course)
        s.strip = fac(d["track"].str.lower() + "|" + d["code"].map({"aw": "aw", "flat": "turf"}).fillna("jumps"))
        #         the track itself: Lingfield's turf is not its all-weather, Newmarket's July course not the Rowley Mile
        s.meet = fac(d["race_date"] + "|" + d["track"])
        s.off = race_minutes(d["race_time"]).to_numpy(float)
        s.race = fac(pd.Series(s.meet * 2000 + s.off.astype(np.int64)))
        s.n = s.R(np.ones(s.N), "sum")
        s.horse = fac(d["horse_name"].str.strip().str.lower())
        s.tr, s.jk = _name(d["trainer"]), _name(d["jockey_name"])
        s.trc, s.jkc = fac(s.tr), fac(s.jk)
        s.prev, s.seen = previous_run(d[["horse_name", "race_date", "race_time"]])
        s.pos = num("placing_numerical")
        s.fin, s.won = np.isfinite(s.pos), s.pos == 1
        out = D._text(d["place"]).str.upper()
        s.fell, s.pu = out.isin(["F", "UR", "BD", "SU"]).to_numpy(), out.eq("PU").to_numpy()
        s.bd, s.ur = out.eq("BD").to_numpy(), out.eq("UR").to_numpy()
        s.refused = out.isin(["REF", "RR", "RO", "CO"]).to_numpy()
        sp = num("bfsp")
        s.sp = np.where((sp > 1) & (sp <= 1000), sp, num("bsp"))
        s.sprank = s.R(s.sp, "rank")
        s.fav = s.sprank == 1
        inv, u = pd.factorize(D._text(d["total_dst_bt"]))                    # '' where the table holds none (a winner, a faller)
        s.lb = np.where(s.won, 0.0, np.array([parse_beaten_lengths(x) for x in u], float)[inv])
        s.margin = np.where(s.won, np.where(s.R(s.won, "sum") > 1, 0.0, s.R(np.where(s.pos >= 2, s.lb, np.nan), "min")),
                            np.nan)                                          # a winner's own margin (0 in a dead heat)
        s.nfp = np.where(s.n > 1, (s.n - s.pos) / np.maximum(s.n - 1, 1), np.nan)
        code = d["code"].astype(str).to_numpy(object)
        s.chase, s.hurdle, s.aw, s.turf, s.bumper = (code == c for c in ("chase", "hurdle", "aw", "flat", "nhflat"))
        s.jumps, s.flat = s.chase | s.hurdle, s.aw | s.turf
        s.kind = np.where(s.flat, 0, 1)
        words = (text("race_type") + " " + text("race_name")).str.replace(r"non.handicap", " ", regex=True)
        s.hcap, s.seller = words.str.contains(HCAP).to_numpy(bool), words.str.contains(SELLER).to_numpy(bool)
        s.pattern = text("major").str.contains("group|grade|listed").to_numpy(bool)
        c = pd.to_numeric(text("race_class").str.extract(r"(\d)")[0], errors="coerce").to_numpy(float)
        s.cls = np.where((c >= 1) & (c <= 7), c, np.nan)                                       # none on Irish cards
        s.mark = np.where(num("official_rating") > 0, num("official_rating"), np.nan)
        s.dist, s.age = num("dist_furlongs"), num("horse_age")
        s.claim = np.nan_to_num(num("jockeys_claim")).clip(0)
        s.wt = num("pounds") + s.claim                                       # the results hold the weight after the claim
        s.going = pd.Series(going_group(d["going_description"].to_numpy(object))).map(GOING).to_numpy(float)
        s.career = num("career_runs")                                        # runs before today's
        s.known = ~(s.seen < s.career)                                       # the frame holds the horse's whole career
        s.ran, gap = s.prev >= 0, num("days_since_lr")
        s.gap = np.where(gap > 0, gap, np.where(s.ran, s.day - s.day[np.maximum(s.prev, 0)], np.nan))
        s.lost = s.ran & ~s.L(s.won | out.eq("VOI").to_numpy())              # it has run, and was beaten last time (not in a void race)
        s.mark1 = np.where(s.L(s.kind) == s.kind, s.L(s.mark), np.nan)       # its mark last time, on today's scale: Flat or jumps
        am = num("morningwap")
        s.am = np.where((am > 1.01) & (num("morning_vol") >= 50), am, np.nan)                  # GBP50 matched or no price
        s.bsp = num("bsp")
        s.move = s.bsp / s.am                                                # above 1 it drifted to its SP
        s.low = np.where((num("ipmin") > 1) & (num("ip_vol") >= 100), num("ipmin"), np.nan)    # the in-running low

    def R(s, v, how):
        """A reading across the race: sum, max, min, count or rank (1 = lowest)."""
        g = pd.Series(np.asarray(v, float)).groupby(s.race)
        return (g.rank(method="min") if how == "rank" else g.transform(how)).to_numpy(float)

    def L(s, v, k=1):
        v, p = np.asarray(v), s.prev
        for _ in range(k - 1):
            p = np.where(p >= 0, s.prev[np.maximum(p, 0)], -1)
        x = v[np.maximum(p, 0)]
        return (x & (p >= 0)) if v.dtype == bool else np.where(p >= 0, x.astype(float), np.nan)

    def past(s, flag, *also):
        """How many of the horse's runs on earlier days had ``flag`` (and today's value of each of ``also``)."""
        key = s.horse
        for a in also:
            c = pd.factorize(pd.Series(a))[0].astype(np.int64)
            key = pd.factorize(key * (c.max() + 2) + c + 1)[0].astype(np.int64)
        m, n = asof_decayed_mean(key, s.day, np.asarray(flag, float), key, s.day)
        return np.where(n > 0, np.rint(np.nan_to_num(m) * n), 0.0)

    def carry(s, v, how, kind=False):
        """The last, lowest or highest of v over the horse's earlier runs (NaN where it has none); with ``kind``, over
        those of today's kind (Flat or jumps: a mark over jumps is not a mark on the Flat)."""
        key = s.horse * 2 + (s.kind if kind else 0)
        order = np.lexsort((np.arange(s.N), s.day, key))
        g, o = pd.Series(np.asarray(v, float)[order]), key[order]
        x = (g if how == "last" else getattr(g.groupby(o), f"cum{how}")()).groupby(o).ffill().groupby(o).shift(1)
        out = np.empty(s.N)
        out[order] = x.to_numpy(float)
        return out

    def lead(s, v):
        """How far the race's highest v is clear of the next (NaN for the rest, and where two share the top)."""
        v = np.asarray(v, float)
        top = v == s.R(v, "max")
        return np.where(top & (s.R(top, "sum") == 1), v - s.R(np.where(top, np.nan, v), "max"), np.nan)

    def window(s, who, back):
        """A name's runs, wins, wins the SP expected and first threes on the ``back`` days before today."""
        e = np.where(s.sp > 1, 1 / s.sp, 0.0)
        return SimpleNamespace(**_window(who, s.day, {"n": np.ones(s.N), "w": s.won.astype(float), "e": e,
                                                      "p": (s.pos <= 3).astype(float)}, who, s.day, back))

    t7 = cached_property(lambda s: s.window(s.tr, 7))
    t14 = cached_property(lambda s: s.window(s.tr, 14))
    t30 = cached_property(lambda s: s.window(s.tr, 30))
    t365 = cached_property(lambda s: s.window(s.tr, 365))
    j14 = cached_property(lambda s: s.window(s.jk, 14))
    j365 = cached_property(lambda s: s.window(s.jk, 365))
    pair365 = cached_property(lambda s: s.window(s.tr + "|" + s.jk, 365))
    here365 = cached_property(lambda s: s.window(s.tr + "|" + pd.Series(s.course, index=s.tr.index).astype(str), 365))
    h60 = cached_property(lambda s: s.window(pd.Series(s.horse).astype(str), 60))
    h365 = cached_property(lambda s: s.window(pd.Series(s.horse).astype(str), 365))

    @cached_property
    def backed14(s):
        """The yard's runners of the last 14 days: how many had a morning price, and their mean log move to the SP."""
        x = np.log(s.move)
        w = _window(s.tr, s.day, {"n": np.isfinite(x).astype(float), "x": x}, s.tr, s.day, 14)
        return w["n"], np.where(w["n"] > 0, w["x"] / np.maximum(w["n"], 1), np.nan)

    @cached_property
    def words(s):
        """What each run's comment says, a yes/no a class (no comment: no)."""
        i = int(np.searchsorted(s.day, _day([TEXT_FROM])[0]))                # the runs are in date order
        c = s.d["comment"].iloc[i:].astype(object).where(lambda x: x.ne(""), None)
        t = pd.Series(c, dtype="str").str.lower()
        got = {k[3:]: v.fillna(0).to_numpy(bool) for k, v in comment_flags(c).items()}
        got |= {k: t.str.contains(rx).fillna(False).to_numpy(bool) for k, rx in SAID.items()}
        say("comments read from", TEXT_FROM + ": share of the", f"{int(t.notna().sum()):,} that say",
            ", ".join(f"{k} {v.mean():.1%}" for k, v in got.items()))
        return {k: np.r_[np.zeros(i, bool), v] for k, v in got.items()}

    def said(s, what, k=1):
        return s.L(s.words[what], k)

    st = cached_property(lambda s: SimpleNamespace(**{k: v.to_numpy(float) for k, v in stable.build(s.d[[c for c in stable.READS if c in s.d]])[
        stable.FEATURES].items()}))                                          # stablemates, and each rider's share of the yard's rides
    tv = cached_property(lambda s: SimpleNamespace(**{k: v.to_numpy(float) for k, v in travel.build(s.d[[c for c in travel.READS if c in s.d]])[
        travel.FEATURES].items()}))                                          # km from the yard's usual courses
    irish = cached_property(lambda s: pd.Series(s.course).map({k: v[2] for k, v in travel.COURSES.items()}).to_numpy(float))
    mate = cached_property(lambda s: pd.factorize(s.race * (s.trc.max() + 2) + s.trc + 1)[0])
    main = cached_property(lambda s: (s.t365.n >= 30) & (s.st.st_jk_share >= 0.25))     # one of the yard's main riders

    @cached_property
    def mates(s):
        """Within the yard's runners in the race: how many, and each one's morning price against its shortest mate."""
        g = pd.Series(s.am).groupby(s.mate)
        priced = g.transform("count").to_numpy() == s.st.st_n_race           # every one of them has a morning price
        return SimpleNamespace(two=s.st.st_n_race == 2, more=s.st.st_n_race >= 2, priced=priced & (s.st.st_n_race >= 2),
                               rank=g.rank(method="first").to_numpy(float), low=g.transform("min").to_numpy(float))

    amrank = cached_property(lambda s: s.R(s.am, "rank"))

    @cached_property
    def excess(s):
        """A handicap's weight above the mark, against the race's usual (its median): 2 and over is a penalty, or a
        horse out of the weights. Not where three-year-olds get weight for age from others."""
        x = np.where(s.hcap, s.wt - s.mark, np.nan)
        x = x - s.R(x, "median")
        return np.where((s.R(s.age, "min") >= 4) | (s.R(s.age, "min") == s.R(s.age, "max")), x, np.nan)

    @cached_property
    def stalls(s):
        """The stall as a share of the field (0 lowest, 1 highest) and its third (0, 1, 2); fields of 8 and more."""
        st = pd.to_numeric(s.d["stall"], errors="coerce").to_numpy(float)
        st = np.where(s.flat & (st > 0) & (s.n >= 8), st, np.nan)
        rank, n = s.R(st, "rank"), s.R(st, "count")
        return SimpleNamespace(share=(rank - 1) / np.maximum(n - 1, 1), third=np.clip(np.floor((rank - 1) / np.maximum(n, 1) * 3), 0, 2))

    @cached_property
    def draw_record(s):
        """Each course and trip's best and worst third of the draw in the five calendar years BEFORE today's: by wins
        against the SP (shrunk, 15 winners) and by the share of the field beaten; 40+ runners a third."""
        cell = s.strip * 100 + np.nan_to_num(np.rint(s.dist)).astype(np.int64).clip(0, 99)
        out = {k: np.full(s.N, np.nan) for k in ("ae_best", "ae_worst", "nfp_best", "nfp_worst")}
        ok = np.isfinite(s.stalls.third) & (s.sp > 1)
        h = pd.DataFrame({"cell": cell, "third": s.stalls.third, "yr": s.yr, "w": s.won.astype(float),
                          "e": 1 / s.sp, "nfp": np.nan_to_num(s.nfp)})[ok]    # one that did not finish beat nobody
        for y in range(2018, int(s.yr.max()) + 1):
            t = h[(h["yr"] < y) & (h["yr"] >= y - 5)].groupby(["cell", "third"]).agg(
                n=("w", "size"), w=("w", "sum"), e=("e", "sum"), nfp=("nfp", "mean")).unstack()
            if t.empty or t["n"].shape[1] < 3:
                continue
            t = t[(t["n"] >= 40).all(axis=1)]
            ae, now = (t["w"] + 15) / (t["e"] + 15), s.yr == y
            for name, tab in (("ae", ae), ("nfp", t["nfp"])):
                for side, pick in (("best", tab.idxmax(axis=1)), ("worst", tab.idxmin(axis=1))) if len(tab) else ():
                    out[f"{name}_{side}"][now] = pd.Series(cell[now]).map(pick).to_numpy(float)
        return SimpleNamespace(**out)

    @cached_property
    def deserted(s):
        """The rider of the horse's last run rides another horse in today's race."""
        k = s.jkc.max() + 2
        last = s.L(s.jkc)
        want = np.where(np.isfinite(last) & (last != s.jkc), s.race * k + np.nan_to_num(last).astype(np.int64), -1)
        return np.isin(want, s.race * k + s.jkc)

    def only(s, flag):
        """The one runner of the race with ``flag`` (fields of 5 and more)."""
        return flag & (s.R(flag, "sum") == 1) & (s.n >= 5)

    def drawn(s, course, lo, hi, third):
        return (s.course == course) & (s.dist >= lo) & (s.dist <= hi) & (s.stalls.third == third)

    first_race = cached_property(lambda s: (s.off == pd.Series(s.off).groupby(s.meet).transform("min").to_numpy()) & s.long_card)
    last_race = cached_property(lambda s: (s.off == pd.Series(s.off).groupby(s.meet).transform("max").to_numpy()) & s.long_card)
    long_card = cached_property(lambda s: pd.Series(s.off).groupby(s.meet).transform("nunique").to_numpy() >= 5)
    lastwon = cached_property(lambda s: s.carry(np.where(s.won, s.day, np.nan), "last"))       # the day of its last win
    winmark = cached_property(lambda s: s.carry(np.where(s.won & s.hcap, s.mark, np.nan), "last", kind=True))
    wins = cached_property(lambda s: s.past(s.won))
    placed = cached_property(lambda s: s.past(s.pos <= 3))
    here = cached_property(lambda s: s.past(np.ones(s.N), s.ccode))          # its runs at today's course
    trip = cached_property(lambda s: np.where(s.L(s.kind) == s.kind, s.dist / s.L(s.dist), np.nan))   # against last time
    half = cached_property(lambda s: np.nan_to_num(np.rint(s.dist * 2)).astype(np.int64))      # the trip to the half furlong
    debut = cached_property(lambda s: s.known & s.ran & (s.past(s.hcap) == 0) & s.hcap)
    top = cached_property(lambda s: s.R(s.mark, "max"))
    ranked = cached_property(lambda s: s.R(-s.mark, "rank"))                 # 1 = the highest rating
    wrank = cached_property(lambda s: s.R(-s.wt, "rank"))


# ---------------------------------------------------------------------------------------------------------- angles
_ = None
ANGLES = [     # family, the angle, its yes/no; a fourth item "am": it reads today's morning price, so no AM bet is scored
    ("last run: result", "beaten favourite last time", lambda f: f.lost & f.L(f.fav)),
    (_, "beaten favourite last time, by a length or less", lambda f: f.lost & f.L(f.fav) & (f.L(f.lb) <= 1)),
    (_, "beaten favourite last time, by 10+ lengths or not finishing",
     lambda f: f.lost & f.L(f.fav) & ((f.L(f.lb) >= 10) | ~f.L(f.fin))),
    (_, "beaten at odds on last time", lambda f: f.lost & (f.L(f.sp) <= 2)),
    (_, "beaten favourite in its last two runs", lambda f: f.lost & f.L(f.fav) & f.L(f.fav & ~f.won, 2)),
    (_, "beaten favourite last time, down in class", lambda f: f.lost & f.L(f.fav) & (f.cls > f.L(f.cls))),
    (_, "won last time", lambda f: f.L(f.won)),
    (_, "won its last two", lambda f: f.L(f.won) & f.L(f.won, 2)),
    (_, "won last time by 5+ lengths", lambda f: f.L(f.margin) >= 5),
    (_, "won last time by a neck or less", lambda f: f.L(f.margin) <= 0.3),
    (_, "won last time over today's course and trip",
     lambda f: f.L(f.won) & (f.L(f.strip) == f.strip) & (f.L(f.half) == f.half)),
    (_, "won last time, back within 7 days", lambda f: f.L(f.won) & (f.gap <= 7)),
    (_, "won a handicap last time, same mark today", lambda f: f.L(f.won & f.hcap) & f.hcap & (f.mark == f.mark1)),
    (_, "second last time", lambda f: f.L(f.pos) == 2),
    (_, "second in its last two runs", lambda f: (f.L(f.pos) == 2) & (f.L(f.pos, 2) == 2)),
    (_, "beaten half a length or less last time", lambda f: f.lost & (f.L(f.lb) <= 0.5)),
    (_, "beaten 30+ lengths last time", lambda f: f.L(f.lb) >= 30),
    (_, "finished 4+ places above its price rank last time", lambda f: f.L(f.sprank - f.pos) >= 4),
    (_, "finished 6+ places below its price rank last time", lambda f: f.L(f.pos - f.sprank) >= 6),
    (_, "won its only run", lambda f: f.known & (f.seen == 1) & f.L(f.won)),
    (_, "second run of its life", lambda f: f.known & (f.seen == 1)),
    (_, "beat more of the field in each of its last three runs",
     lambda f: (f.L(f.nfp) > f.L(f.nfp, 2)) & (f.L(f.nfp, 2) > f.L(f.nfp, 3))),

    ("fell or pulled up", "fell, unseated or brought down last time", lambda f: f.L(f.fell)),
    (_, "came down last time at an SP of 5.0 or less", lambda f: f.L(f.fell & (f.sp <= 5))),
    (_, "came down last time having halved its SP in running", lambda f: f.L(f.fell & (f.low <= f.bsp / 2))),
    (_, "brought down last time", lambda f: f.L(f.bd)),
    (_, "unseated last time", lambda f: f.L(f.ur)),
    (_, "pulled up last time", lambda f: f.L(f.pu)),
    (_, "pulled up last time at an SP of 6.0 or less", lambda f: f.L(f.pu & (f.sp <= 6))),
    (_, "pulled up in its last two runs", lambda f: f.L(f.pu) & f.L(f.pu, 2)),
    (_, "pulled up last time, 60+ days off since", lambda f: f.L(f.pu) & (f.gap >= 60)),
    (_, "pulled up last time, down in class", lambda f: f.L(f.pu) & (f.cls > f.L(f.cls))),
    (_, "refused, ran out or carried out last time", lambda f: f.L(f.refused)),
    (_, "pulled up two back, first three last time", lambda f: f.L(f.pu, 2) & (f.L(f.pos) <= 3)),

    ("trouble in running", "hampered or short of room last time", lambda f: f.said("trouble")),
    (_, "hampered last time and beaten 3 lengths or less", lambda f: f.lost & f.said("trouble") & (f.L(f.lb) <= 3)),
    (_, "denied a clear run last time", lambda f: f.lost & f.said("denied")),
    (_, "hampered in its last two runs", lambda f: f.said("trouble") & f.said("trouble", 2)),
    (_, "slowly away last time", lambda f: f.said("slow_start")),
    (_, "slowly away last time and beaten 5 lengths or less",
     lambda f: f.lost & f.said("slow_start") & (f.L(f.lb) <= 5)),
    (_, "slowly away in its last two runs", lambda f: f.said("slow_start") & f.said("slow_start", 2)),
    (_, "raced keenly last time", lambda f: f.said("keen")),
    (_, "raced wide last time, beaten", lambda f: f.lost & f.said("wide")),
    (_, "not knocked about last time", lambda f: f.lost & f.said("tender")),
    (_, "not knocked about last time, beaten 5 lengths or less",
     lambda f: f.lost & f.said("tender") & (f.L(f.lb) <= 5)),
    (_, "led until headed late last time", lambda f: f.lost & f.said("headed_late")),
    (_, "led until headed late last time, down in trip", lambda f: f.lost & f.said("headed_late") & (f.trip <= 0.95)),
    (_, "travelled strongly last time, beaten", lambda f: f.lost & f.said("strongly")),
    (_, "ran on last time, beaten", lambda f: f.lost & f.said("finished_well")),
    (_, "outpaced then stayed on last time, up in trip", lambda f: f.lost & f.said("outpaced") & (f.trip >= 1.08)),
    (_, "weakened last time, down in trip", lambda f: f.lost & f.said("weakened") & (f.trip <= 0.93)),
    (_, "hung last time", lambda f: f.said("hung")),
    (_, "ran green last time", lambda f: f.said("green")),
    (_, "lost a shoe, its action or its tack last time", lambda f: f.lost & f.said("tack")),
    (_, "jumped badly last time over jumps", lambda f: f.L(f.jumps) & f.jumps & f.said("jumped_badly")),
    (_, "made all last time", lambda f: f.L(f.won) & f.said("made_all")),
    (_, "never a factor last time", lambda f: f.said("never")),
    (_, "eased last time, beaten 10+ lengths", lambda f: f.said("eased") & (f.L(f.lb) >= 10)),

    ("days since a run", "back within 7 days, beaten 3 lengths or less", lambda f: f.lost & (f.gap <= 7) & (f.L(f.lb) <= 3)),
    (_, "back within 7 days, beaten 15+ lengths", lambda f: f.lost & (f.gap <= 7) & (f.L(f.lb) >= 15)),
    (_, "back within 7 days at the same course", lambda f: (f.gap <= 7) & (f.L(f.ccode) == f.ccode)),
    (_, "60 to 119 days off", lambda f: (f.gap >= 60) & (f.gap < 120)),
    (_, "120 to 364 days off", lambda f: (f.gap >= 120) & (f.gap < 365)),
    (_, "a year or more off", lambda f: f.gap >= 365),
    (_, "60+ days off, has won after 60+ days off", lambda f: (f.gap >= 60) & (f.past(f.won & (f.gap >= 60)) >= 1)),
    (_, "60+ days off, off a lower mark than its last run",
     lambda f: (f.gap >= 60) & f.hcap & (f.mark <= f.mark1 - 3)),
    (_, "second run after 60+ days off", lambda f: (f.gap < 60) & (f.L(f.gap) >= 60)),
    (_, "second run after 60+ days off, beaten 5 lengths or less first",
     lambda f: f.lost & (f.gap < 60) & (f.L(f.gap) >= 60) & (f.L(f.lb) <= 5)),
    (_, "second run after 60+ days off, in the last third first",
     lambda f: (f.gap < 60) & (f.L(f.gap) >= 60) & (f.L(f.nfp) <= 1 / 3)),
    (_, "third run after 60+ days off", lambda f: (f.gap < 60) & (f.L(f.gap) < 60) & (f.L(f.gap, 2) >= 60)),
    (_, "first run since the autumn, turf Flat, March to May",
     lambda f: f.turf & (f.mon >= 3) & (f.mon <= 5) & (f.gap >= 120)),
    (_, "five or more runs in 60 days", lambda f: f.h60.n >= 5),
    (_, "one run in the last year", lambda f: (f.h365.n == 1) & (f.seen >= 4)),

    ("trainer form", "yard hot: 8+ runners in 14 days, wins 1.5 times the SP's",
     lambda f: (f.t14.n >= 8) & (f.t14.w >= 2) & (f.t14.w >= 1.5 * f.t14.e)),
    (_, "yard cold: 15+ runners in 14 days, no winner", lambda f: (f.t14.n >= 15) & (f.t14.w == 0)),
    (_, "yard cold: 30+ runners in 30 days, no winner", lambda f: (f.t30.n >= 30) & (f.t30.w == 0)),
    (_, "yard winning a quarter of 10+ runners in 14 days", lambda f: (f.t14.n >= 10) & (f.t14.w >= f.t14.n / 4)),
    (_, "yard placing half of 10+ runners in 14 days", lambda f: (f.t14.n >= 10) & (f.t14.p >= f.t14.n / 2)),
    (_, "yard winners back: two in 7 days after a winless three weeks",
     lambda f: (f.t7.w >= 2) & (f.t30.w == f.t7.w) & (f.t30.n - f.t7.n >= 8)),
    (_, "yard's runners backed: SPs 5% under the morning in 14 days",
     lambda f: (f.backed14[0] >= 8) & (f.backed14[1] <= -0.05)),
    (_, "yard's runners easy to back: SPs 10% over in 14 days",
     lambda f: (f.backed14[0] >= 8) & (f.backed14[1] >= 0.10)),
    (_, "yard and rider both hot in 14 days",
     lambda f: (f.t14.n >= 8) & (f.t14.w >= 1.3 * f.t14.e) & (f.j14.n >= 10) & (f.j14.w >= 1.3 * f.j14.e) & (f.t14.w >= 2)),
    (_, "yard with no runner for 14 days", lambda f: (f.t14.n == 0) & (f.t365.n >= 10)),
    (_, "small yard: 20 or fewer runners in a year", lambda f: f.t365.n <= 20),
    (_, "small yard with a winner in the last 14 days", lambda f: (f.t365.n <= 40) & (f.t14.w >= 1)),
    (_, "yard's few raids pay: 2+ wins from 10 or fewer here in a year",
     lambda f: (f.here365.n <= 10) & (f.here365.w >= 2)),

    ("stable companions", "yard runs two or more", lambda f: f.mates.more),
    (_, "the lower rated of the yard's runners", lambda f: f.st.st_or_rank >= 2),
    (_, "the higher rated of the yard's runners", lambda f: (f.st.st_or_rank == 1) & f.mates.more),
    (_, "the one the yard's usual rider takes", lambda f: f.st.st_jk_first == 1),
    (_, "the one the yard's usual rider leaves", lambda f: f.st.st_jk_first == 0),
    (_, "the lower rated, yet the yard's usual rider takes it",
     lambda f: (f.st.st_or_rank >= 2) & (f.st.st_jk_first == 1)),
    (_, "the longer mate in the morning", lambda f: f.mates.priced & (f.mates.rank >= 2), "am"),
    (_, "the shorter mate in the morning", lambda f: f.mates.priced & (f.mates.rank == 1), "am"),
    (_, "the longer mate, its shorter one 4.0 or less", lambda f: f.mates.priced & (f.mates.rank >= 2) & (f.mates.low <= 4), "am"),
    (_, "the longer mate, within twice the shorter one's price",
     lambda f: f.mates.priced & (f.mates.rank == 2) & (f.am <= 2 * f.mates.low), "am"),
    (_, "yard's only runner in the race, 5+ at the meeting", lambda f: (f.st.st_n_race == 1) & (f.st.st_n_meeting >= 5)),

    ("class and rating", "down in class", lambda f: f.cls > f.L(f.cls)),
    (_, "down two or more classes", lambda f: f.cls >= f.L(f.cls) + 2),
    (_, "up in class", lambda f: f.cls < f.L(f.cls)),
    (_, "up two or more classes", lambda f: f.cls <= f.L(f.cls) - 2),
    (_, "won last time, up in class", lambda f: f.L(f.won) & (f.cls < f.L(f.cls))),
    (_, "lowest class of its last six runs",
     lambda f: f.cls > np.max([f.L(f.cls, k) for k in range(1, 6)], axis=0)),
    (_, "handicap mark down 5+ since its last run", lambda f: f.hcap & f.L(f.hcap) & (f.mark <= f.mark1 - 5)),
    (_, "handicap mark up 5+ since its last run", lambda f: f.hcap & f.L(f.hcap) & (f.mark >= f.mark1 + 5)),
    (_, "handicap mark up 10+ since its last run", lambda f: f.hcap & f.L(f.hcap) & (f.mark >= f.mark1 + 10)),
    (_, "10+ under its last winning mark", lambda f: f.hcap & (f.mark <= f.winmark - 10)),
    (_, "on the mark it last won off, or 3 under", lambda f: f.hcap & f.lost & (f.mark <= f.winmark) & (f.mark >= f.winmark - 3)),
    (_, "lowest handicap mark of its life (6+ handicaps)",
     lambda f: f.hcap & (f.past(f.hcap, f.kind) >= 6) & (f.mark < f.carry(np.where(f.hcap, f.mark, np.nan), "min", kind=True))),
    (_, "highest handicap mark of its life (6+ handicaps)",
     lambda f: f.hcap & (f.past(f.hcap, f.kind) >= 6) & (f.mark > f.carry(np.where(f.hcap, f.mark, np.nan), "max", kind=True))),
    (_, "top rated by 5+ in a non-handicap",
     lambda f: ~f.hcap & (f.lead(f.mark) >= 5)),
    (_, "first time in a seller or claimer", lambda f: f.seller & f.known & f.ran & (f.past(f.seller) == 0)),
    (_, "seller or claimer last time, a handicap today", lambda f: f.hcap & ~f.seller & f.L(f.seller)),
    (_, "Group, Grade or Listed last time, a handicap today", lambda f: f.hcap & ~f.pattern & f.L(f.pattern)),

    ("trip", "up in trip by 15% or more", lambda f: f.trip >= 1.15),
    (_, "up in trip by 30% or more", lambda f: f.trip >= 1.30),
    (_, "down in trip by 13% or more", lambda f: f.trip <= 0.87),
    (_, "down in trip by 23% or more", lambda f: f.trip <= 0.77),
    (_, "longest trip of its life (3+ runs)",
     lambda f: (f.seen >= 3) & (f.trip > 1.04) & (f.dist > 1.04 * f.carry(f.dist, "max"))),
    (_, "shortest trip of its life (3+ runs)",
     lambda f: (f.seen >= 3) & (f.trip < 0.96) & (f.dist < 0.96 * f.carry(f.dist, "min"))),
    (_, "back at a trip it has won over",
     lambda f: (np.abs(f.trip - 1) > 0.08) & (f.past(f.won, f.half, f.kind) >= 1)),
    (_, "first try at three miles over jumps",
     lambda f: f.jumps & (f.dist >= 23.5) & f.known & (f.seen >= 3) & (f.past(f.dist >= 23.5) == 0)),
    (_, "down to five furlongs", lambda f: f.flat & (f.dist < 5.7) & (f.L(f.dist) >= 6)),

    ("going", "ground two or more steps softer than last time", lambda f: f.going >= f.L(f.going) + 2),
    (_, "ground two or more steps firmer than last time", lambda f: f.going <= f.L(f.going) - 2),
    (_, "first time on soft or heavy (3+ runs)",
     lambda f: (f.going >= 5) & f.known & (f.seen >= 3) & (f.past(f.going >= 5) == 0)),
    (_, "first time on good to firm or firmer (3+ runs)",
     lambda f: (f.going <= 2) & f.known & (f.seen >= 3) & (f.past(f.going <= 2) == 0)),
    (_, "back on soft or heavy, has won on it",
     lambda f: (f.going >= 5) & (f.L(f.going) <= 4) & (f.past(f.won & (f.going >= 5)) >= 1)),
    (_, "back on good to firm or firmer, has won on it",
     lambda f: (f.going <= 2) & (f.L(f.going) >= 3) & (f.past(f.won & (f.going <= 2)) >= 1)),
    (_, "never in the first three in 4+ runs on today's going",
     lambda f: np.isfinite(f.going) & (f.past(f.going > 0, f.going) >= 4) & (f.past(f.pos <= 3, f.going) == 0)),

    ("course record", "course and distance winner, two or more", lambda f: f.past(f.won, f.strip, f.half) >= 2),
    (_, "course winner, not at the trip",
     lambda f: (f.past(f.won, f.ccode) >= 1) & (f.past(f.won, f.strip, f.half) == 0)),
    (_, "every win it has had was here (2+, 5+ runs elsewhere)",
     lambda f: (f.wins >= 2) & (f.past(f.won, f.ccode) == f.wins) & (f.seen - f.here >= 5)),
    (_, "never in the first three in 4+ runs here",
     lambda f: (f.here >= 4) & (f.past(f.pos <= 3, f.ccode) == 0)),
    (_, "first look at the course after 10+ runs", lambda f: (f.seen >= 10) & (f.here == 0)),
    (_, "handicap winner here, on or under its last winning mark",
     lambda f: f.hcap & (f.past(f.won & f.hcap, f.ccode) >= 1) & (f.mark <= f.winmark) & (f.L(f.ccode) != f.ccode)),
    (_, "the only course winner in the race", lambda f: f.only(f.past(f.won, f.ccode) >= 1)),

    ("first times", "first run in a handicap", lambda f: f.debut),
    (_, "first handicap, exactly three runs before, Flat", lambda f: f.debut & f.flat & (f.seen == 3)),
    (_, "first handicap, up in trip 15%+", lambda f: f.debut & (f.trip >= 1.15)),
    (_, "first handicap over jumps", lambda f: f.hcap & f.jumps & f.known & f.ran & (f.past(f.hcap & f.jumps) == 0)),
    (_, "first handicap, never in the first three", lambda f: f.debut & (f.placed == 0)),
    (_, "second run in a handicap, first three in the first", lambda f: f.hcap & (f.past(f.hcap) == 1) & f.L(f.hcap & (f.pos <= 3))),
    (_, "first time on all-weather (2+ turf runs)", lambda f: f.aw & f.known & (f.past(f.aw) == 0) & (f.past(f.turf) >= 2)),
    (_, "first time on turf (2+ all-weather runs)", lambda f: f.turf & f.known & (f.past(f.turf) == 0) & (f.past(f.aw) >= 2)),
    (_, "first time over hurdles", lambda f: f.hurdle & f.known & f.ran & (f.past(f.hurdle) == 0)),
    (_, "first time over hurdles, a bumper winner", lambda f: f.hurdle & f.known & (f.past(f.hurdle) == 0) & (f.past(f.won & f.bumper) >= 1)),
    (_, "first time over hurdles, rated 75+ on the Flat",
     lambda f: f.hurdle & f.known & (f.past(f.hurdle) == 0) & (f.carry(np.where(f.flat, f.mark, np.nan), "last") >= 75)),
    (_, "second time over hurdles", lambda f: f.hurdle & f.known & (f.past(f.hurdle) == 1)),
    (_, "first time over fences", lambda f: f.chase & f.known & f.ran & (f.past(f.chase) == 0)),
    (_, "first time over fences, a hurdles winner", lambda f: f.chase & f.known & (f.past(f.chase) == 0) & (f.past(f.won & f.hurdle) >= 1)),
    (_, "second time over fences", lambda f: f.chase & f.known & (f.past(f.chase) == 1)),
    (_, "back on the Flat after a jumps run", lambda f: f.flat & f.L(f.jumps)),

    ("age and allowances", "3yo against older horses, April to June", lambda f: f.flat & (f.age == 3) & (f.R(f.age, "max") >= 4) & (f.mon >= 4) & (f.mon <= 6)),
    (_, "3yo against older horses at 1m4f and over, July to October",
     lambda f: f.flat & (f.age == 3) & (f.R(f.age, "max") >= 4) & (f.mon >= 7) & (f.mon <= 10) & (f.dist >= 11.5)),
    (_, "4yo against older horses over hurdles, January to April",
     lambda f: f.hurdle & (f.age == 4) & (f.R(f.age, "max") >= 5) & (f.mon <= 4)),
    (_, "5yo or younger against older horses over fences", lambda f: f.chase & (f.age <= 5) & (f.R(f.age, "max") >= 6)),
    (_, "the youngest in the race by itself", lambda f: f.only(f.age == f.R(f.age, "min"))),
    (_, "the oldest in the race by itself", lambda f: f.only(f.age == f.R(f.age, "max"))),
    (_, "8yo or older on the Flat", lambda f: f.flat & (f.age >= 8)),
    (_, "11yo or older over jumps", lambda f: f.jumps & (f.age >= 11)),

    ("riders", "7lb claimer in a handicap", lambda f: f.hcap & (f.claim >= 7)),
    (_, "5lb claimer in a handicap", lambda f: f.hcap & (f.claim >= 5) & (f.claim < 7)),
    (_, "claimer on last time, a full jockey today", lambda f: (f.claim == 0) & (f.L(f.claim) >= 3)),
    (_, "a 5lb+ claimer put on today", lambda f: (f.claim >= 5) & (f.L(f.claim) == 0)),
    (_, "top weight with a 5lb+ claimer", lambda f: f.hcap & (f.wrank == 1) & (f.claim >= 5)),
    (_, "switch to one of the yard's main riders", lambda f: f.main & (f.L(f.st.st_jk_share) < 0.10)),
    (_, "switch away from the yard's main riders", lambda f: (f.t365.n >= 30) & (f.st.st_jk_share < 0.10) & f.L(f.main)),
    (_, "a rider who has won on it is back", lambda f: (f.L(f.jkc) != f.jkc) & (f.past(f.won, f.jkc) >= 1)),
    (_, "its last rider is on another in the race", lambda f: f.deserted),
    (_, "its last rider, who won on it, is on another", lambda f: f.deserted & f.L(f.won)),
    (_, "rider hot: 15+ rides in 14 days, wins 1.5 times the SP's",
     lambda f: (f.j14.n >= 15) & (f.j14.w >= 3) & (f.j14.w >= 1.5 * f.j14.e)),
    (_, "rider cold: 30+ rides in 14 days, 1 winner or none", lambda f: (f.j14.n >= 30) & (f.j14.w <= 1)),
    (_, "first ride for the yard in a year, 200+ rides elsewhere", lambda f: (f.pair365.n == 0) & (f.j365.n >= 200) & (f.t365.n >= 20)),
    (_, "yard and rider winning 30%+ together (20+ rides in a year)",
     lambda f: (f.pair365.n >= 20) & (f.pair365.w >= 0.3 * f.pair365.n)),

    ("weights", "top weight by 4lb or more", lambda f: f.hcap & (f.lead(f.wt) >= 4)),
    (_, "top weight over jumps on soft or heavy", lambda f: f.hcap & f.jumps & (f.wrank == 1) & (f.going >= 5)),
    (_, "weight 2lb+ over its mark, did not win last time", lambda f: f.lost & (f.excess >= 2)),
    (_, "won last time, 4lb+ penalty today", lambda f: f.L(f.won) & (f.excess >= 4)),
    (_, "20lb or more below the top rated in a handicap", lambda f: f.hcap & (f.mark <= f.top - 20)),

    ("the race and the card", "top rated in a field of 5 or fewer", lambda f: (f.n <= 5) & (f.n >= 2) & (f.ranked == 1)),
    (_, "bottom rated in a field of 5 or fewer", lambda f: (f.n <= 5) & (f.n >= 3) & (f.mark == f.R(f.mark, "min"))),
    (_, "the only last-time winner in the race", lambda f: f.only(f.L(f.won))),
    (_, "the only one that led last time", lambda f: f.only(f.said("led"))),
    (_, "behind and ran on last time, three or more led theirs", lambda f: f.ran & ~f.said("led") & (f.R(f.said("led"), "sum") >= 3) & f.said("finished_well")),
    (_, "the only runner back within 30 days", lambda f: f.only(f.gap <= 30)),
    (_, "top rated in the first race", lambda f: f.first_race & (f.ranked == 1) & f.hcap),
    (_, "top rated in the last race", lambda f: f.last_race & (f.ranked == 1) & f.hcap),
    (_, "morning favourite in the first race", lambda f: f.first_race & (f.amrank == 1), "am"),
    (_, "third or fourth favourite in the morning, last race", lambda f: f.last_race & (f.amrank >= 3) & (f.amrank <= 4), "am"),
    (_, "30.0 or more in the morning, last race", lambda f: f.last_race & (f.am >= 30), "am"),
    (_, "morning favourite in a field of 5 or fewer", lambda f: (f.n <= 5) & (f.amrank == 1), "am"),
    (_, "morning favourite in a handicap of 16+", lambda f: f.hcap & (f.n >= 16) & (f.amrank == 1), "am"),

    ("travel", "300km or more from the yard's usual courses", lambda f: f.tv.tv_km >= 300),
    (_, "300km or more, the yard's only runner there", lambda f: f.tv.tv_km_single >= 300),
    (_, "sent twice as far as the yard usually goes (150km+)", lambda f: (f.tv.tv_km >= 150) & (f.tv.tv_km_ratio >= np.log(2))),
    (_, "at home: within 30km", lambda f: f.tv.tv_km <= 30),
    (_, "Irish yard in Britain", lambda f: (f.tv.tv_raid == 1) & (f.irish == 0)),
    (_, "British yard in Ireland", lambda f: (f.tv.tv_raid == 1) & (f.irish == 1)),
    (_, "yard's first runner here for a year (50+ elsewhere)", lambda f: (f.here365.n == 0) & (f.t365.n >= 50)),
    (_, "back near home after a trip of 300km+", lambda f: (f.L(f.tv.tv_km) >= 300) & (f.tv.tv_km <= 100)),

    ("price history", "won last time at an SP of 20.0 or more", lambda f: f.L(f.won & (f.sp >= 20))),
    (_, "first three last time at an SP of 30.0 or more", lambda f: f.L((f.pos <= 3) & (f.sp >= 30))),
    (_, "drifted 30%+ last time and lost", lambda f: f.lost & (f.L(f.move) >= 1.3)),
    (_, "drifted 30%+ last time and won", lambda f: f.L(f.won) & (f.L(f.move) >= 1.3)),
    (_, "steamed 25%+ last time and lost", lambda f: f.lost & (f.L(f.move) <= 0.75)),
    (_, "steamed 25%+ last time and won", lambda f: f.L(f.won) & (f.L(f.move) <= 0.75)),
    (_, "SP half its morning price or less last time", lambda f: f.L(f.move) <= 0.5),
    (_, "SP twice its morning price or more last time", lambda f: f.L(f.move) >= 2),
    (_, "steamed in its last two runs and lost both", lambda f: f.lost & (f.L(f.move) <= 0.85) & f.L(~f.won & (f.move <= 0.85), 2)),
    (_, "traded at a third of its SP or less last time and lost", lambda f: f.lost & (f.L(f.low / f.bsp) <= 1 / 3)),
    (_, "traded at 1.5 or less last time and lost", lambda f: f.lost & (f.L(f.low) <= 1.5)),
    (_, "traded odds on in its last two runs and lost both", lambda f: f.lost & (f.L(f.low) <= 2) & f.L(~f.won & (f.low <= 2), 2)),
    (_, "never traded 10% under its SP last time", lambda f: f.lost & (f.L(f.low / f.bsp) >= 0.9)),
    (_, "SP last time three times the one before", lambda f: f.L(f.sp) >= 3 * f.L(f.sp, 2)),
    (_, "SP last time a third of the one before", lambda f: f.L(f.sp) <= f.L(f.sp, 2) / 3),
    (_, "shortest SP of its life last time and lost (5+ runs)",
     lambda f: f.lost & (f.seen >= 5) & (f.L(f.sp) <= f.carry(f.sp, "min"))),
    (_, "5.0 or less in each of its last three, no win",
     lambda f: f.lost & (f.L(f.sp) <= 5) & f.L(~f.won & (f.sp <= 5), 2) & f.L(~f.won & (f.sp <= 5), 3)),
    (_, "half its last SP or less this morning", lambda f: f.am <= f.L(f.sp) / 2, "am"),
    (_, "twice its last SP or more this morning", lambda f: f.am >= 2 * f.L(f.sp), "am"),

    ("placed without winning", "placed in its last three, no win", lambda f: f.lost & (f.L(f.pos) <= 3) & f.L((f.pos > 1) & (f.pos <= 3), 2) & f.L((f.pos > 1) & (f.pos <= 3), 3)),
    (_, "maiden after 10+ runs, five or more places", lambda f: f.known & (f.seen >= 10) & (f.wins == 0) & (f.placed >= 5)),
    (_, "maiden after 20+ runs", lambda f: f.known & (f.seen >= 20) & (f.wins == 0)),
    (_, "placed in half of 10+ runs, won one in ten or fewer",
     lambda f: (f.seen >= 10) & (f.placed >= f.seen / 2) & (f.wins <= f.seen / 10)),
    (_, "first four in each of its last four, no win", lambda f: f.lost & np.all([f.L((f.pos > 1) & (f.pos <= 4), k) for k in (1, 2, 3, 4)], axis=0)),
    (_, "has won, but not for two years and 8+ runs",
     lambda f: (f.day - f.lastwon >= 730) & (f.seen - f.carry(np.where(f.won, f.seen, np.nan), "last") > 8)),
    (_, "second three or more times in its last six", lambda f: np.sum([f.L(f.pos, k) == 2 for k in range(1, 7)], axis=0) >= 3),
    (_, "wins 30%+ of its races (8+ runs)", lambda f: (f.seen >= 8) & (f.wins >= 0.3 * f.seen)),

    ("draw", "best third of the draw here by earlier wins against SP", lambda f: f.stalls.third == f.draw_record.ae_best),
    (_, "worst third of the draw here by earlier wins against SP", lambda f: f.stalls.third == f.draw_record.ae_worst),
    (_, "best third of the draw here by earlier finishes", lambda f: f.stalls.third == f.draw_record.nfp_best),
    (_, "worst third of the draw here by earlier finishes", lambda f: f.stalls.third == f.draw_record.nfp_worst),
    (_, "badly drawn last time, well drawn today", lambda f: f.L(f.stalls.third == f.draw_record.nfp_worst) & (f.stalls.third == f.draw_record.nfp_best)),
    (_, "badly drawn last time, beaten 3 lengths or less",
     lambda f: f.lost & f.L(f.stalls.third == f.draw_record.nfp_worst) & (f.L(f.lb) <= 3)),
    (_, "the lowest stall in a field of 12+", lambda f: (f.stalls.share == 0) & (f.n >= 12)),
    (_, "the highest stall in a field of 12+", lambda f: (f.stalls.share == 1) & (f.n >= 12)),
    (_, "Chester to 7.6f, low third", lambda f: f.drawn("chester", 5, 7.8, 0)),
    (_, "Chester to 7.6f, high third", lambda f: f.drawn("chester", 5, 7.8, 2)),
    (_, "Beverley 5f, low third", lambda f: f.drawn("beverley", 5, 5.4, 0)),
    (_, "Goodwood 7f to 1m, low third", lambda f: f.drawn("goodwood", 6.8, 8.4, 0)),
    (_, "Pontefract to 1m, low third", lambda f: f.drawn("pontefract", 5, 8.4, 0)),
    (_, "Kempton to 6f, low third", lambda f: f.drawn("kempton", 5, 6.2, 0)),
    (_, "turf to 6f on soft or heavy, low third", lambda f: f.turf & (f.dist <= 6.5) & (f.going >= 5) & (f.stalls.third == 0)),
]
ANGLES = [(fam, *rest) for fam, rest in zip(pd.Series([a[0] for a in ANGLES], dtype=object).ffill(), [a[1:] for a in ANGLES])]
SITUATIONS = {   # the yard cells: the 100 busiest yards by six situations, pooled into one rule a situation
    "first run after 60+ days off": lambda f: f.gap >= 60,
    "second run after 60+ days off": lambda f: (f.gap < 60) & (f.L(f.gap) >= 60),
    "down in class": lambda f: f.cls > f.L(f.cls),
    "first run in a handicap": lambda f: f.debut,
    "first run at the course": lambda f: f.ran & f.known & (f.here == 0),
    "back within 7 days": lambda f: f.gap <= 7,
}
# Angles whose like was read before on years inside CONFIRM (strat_a, strat_g and strat_h of 4 Nov 2026, tested on 2022 on;
# strat100-1124 S080-S089, confirmed on 2024 on): a pass by one of them is marked "not blind"
SEEN = {
    "beaten favourite last time", "beaten favourite last time, by a length or less", "beaten favourite last time, down in class",
    "beaten favourite last time, by 10+ lengths or not finishing", "beaten favourite in its last two runs",
    "won last time, back within 7 days", "back within 7 days, beaten 3 lengths or less", "back within 7 days, beaten 15+ lengths",
    "back within 7 days at the same course", "yards best at it: back within 7 days", "beaten half a length or less last time",
    "finished 4+ places above its price rank last time", "beat more of the field in each of its last three runs",
    "second run of its life", "fell, unseated or brought down last time", "pulled up last time",
    "hampered or short of room last time", "denied a clear run last time", "slowly away last time",
    "yard hot: 8+ runners in 14 days, wins 1.5 times the SP's", "yard cold: 15+ runners in 14 days, no winner",
    "yard and rider both hot in 14 days", "rider hot: 15+ rides in 14 days, wins 1.5 times the SP's",
    "the longer mate in the morning", "the longer mate, its shorter one 4.0 or less",
    "the longer mate, within twice the shorter one's price", "down in class", "down two or more classes",
    "yards best at it: down in class", "handicap mark down 5+ since its last run", "10+ under its last winning mark",
    "on the mark it last won off, or 3 under", "up in trip by 15% or more", "up in trip by 30% or more",
    "down in trip by 13% or more", "down in trip by 23% or more", "back on soft or heavy, has won on it",
    "back on good to firm or firmer, has won on it", "course and distance winner, two or more", "course winner, not at the trip",
    "handicap winner here, on or under its last winning mark", "the only course winner in the race",
    "first run in a handicap", "first handicap, exactly three runs before, Flat", "first handicap over jumps",
    "yards best at it: first run in a handicap", "first time on all-weather (2+ turf runs)", "first time over fences",
    "first time over fences, a hurdles winner", "3yo against older horses at 1m4f and over, July to October",
    "7lb claimer in a handicap", "top rated in a field of 5 or fewer", "top rated in the first race", "top rated in the last race",
    "morning favourite in the first race", "morning favourite in a field of 5 or fewer", "morning favourite in a handicap of 16+",
    "traded at a third of its SP or less last time and lost", "traded at 1.5 or less last time and lost",
    "traded odds on in its last two runs and lost both",
}
YARDS, CHOSEN_YARDS, YARD_K = 100, 20, {"BW": 20.0, "LW": 20.0, "BP": 20.0, "AM": 100.0}


def rules():
    """Every rule of the scan: (family, angle, bet)."""
    out = [(a[0], a[1], b) for a in ANGLES for b in BETS if not (b == "AM" and len(a) > 3)]
    return out + [("yard by situation", f"yards best at it: {s}", b) for s in SITUATIONS for b in BETS]


# --------------------------------------------------------------------------------------------------------- scoring
class Score:
    """The four bets' money, one value a scored runner (a win SP in the price files from 2018 on)."""

    def __init__(s, f):
        d, first = f.d, _day([SEL[0]])[0]
        s.rows = np.flatnonzero((f.day >= first) & np.isfinite(f.bsp) & d["bp_id"].notna().to_numpy())
        r = s.rows
        num = lambda c: pd.to_numeric(d[c], errors="coerce").to_numpy(float)[r]              # noqa: E731
        s.am = f.am[r]
        s.day, s.bsp, wf, pb, pw = f.day[r], f.bsp[r], num("win_frac"), num("p_bsp"), num("p_won")
        s.mk = pd.factorize(num("event_id"))[0]
        s.nm = int(s.mk.max()) + 1
        some = np.bincount(s.mk, np.nan_to_num(pw), s.nm)[s.mk] > 0           # a place market with no placed runner is void
        won, whole = np.isfinite(wf), d["race_whole"].eq(True).to_numpy()[r]
        s.ok = {"BW": won, "LW": won, "BP": np.isfinite(pb) & np.isfinite(pw) & some,
                "AM": np.isfinite(f.am[r]) & whole}                           # K6: no price before the off where a runner came out
        ratio, worse = f.am[r] / s.bsp, np.maximum(1.01, 0.95 * f.am[r]) / s.bsp
        with np.errstate(invalid="ignore", divide="ignore"):
            s.g = {"BW": wf * (s.bsp - 1) - (1 - wf), "LW": (1 - wf) / (s.bsp - 1) - wf, "BP": pw * (pb - 1) - (1 - pw),
                   "AM": ratio - 1, "AM5": worse - 1}
            # the spread a fair price gives a bet: a rule whose rare losers never came is not read as certain
            s.v = {"BW": s.bsp - 1, "LW": 1 / (s.bsp - 1), "BP": pb - 1, "AM": 0 * s.bsp, "AM5": 0 * s.bsp}
            s.exp = {"BW": 1 / s.bsp, "LW": 1 / s.bsp, "BP": 1 / pb, "AM": np.ones(len(r)), "AM5": np.ones(len(r))}
        s.hit = {"BW": wf, "LW": wf, "BP": pw, "AM": ratio, "AM5": ratio}
        s.ok["AM5"] = s.ok["AM"]
        s.cut = int(np.searchsorted(s.day, _day([CON[0]])[0]))                # the rows are in date order
        s.days = np.unique(s.day)
        s.dix = np.searchsorted(s.days, s.day)
        s.mday = np.zeros(s.nm, np.int64)
        s.mday[s.mk] = s.dix
        s.dcut = int(np.searchsorted(s.days, _day([CON[0]])[0]))
        s.tr, s.code = f.trc[r], d["code"].astype(str).to_numpy(object)[r]
        n = {b: (int(s.ok[b][:s.cut].sum()), int(s.ok[b][s.cut:].sum())) for b in BETS}
        say(f"scored runners {len(r):,} in {s.nm:,} win markets, {s.dcut:,} race days to {SEL[1]} and "
            f"{len(s.days) - s.dcut:,} from {CON[0]}; bets SELECT and CONFIRM: "
            + ", ".join(f"{b} {a:,} and {c:,}" for b, (a, c) in n.items()))

    def over_usual(s):
        """At the morning average: each CONFIRM bet's return less the mean of every runner of its code and morning price."""
        ok = s.ok["AM"] & (np.arange(len(s.day)) >= s.cut)
        cell = pd.Series(s.code[ok]).astype(str) + "|" + pd.Series(np.digitize(s.am[ok], [2, 3, 4, 6, 8, 12, 16, 24, 34, 50, 100])).astype(str)
        g, out = pd.Series(s.g["AM"][ok]), np.full(len(s.day), np.nan)
        out[ok] = (g - g.groupby(cell).transform("mean")).to_numpy(float)
        return out

    def read(s, idx, bet, w, g=None, v=None, ok=None):
        """One rule in one window (0 SELECT, 1 CONFIRM): bets, net return per GBP at risk, its error by race day, t,
        wins over the SP's own expectation, and the daily net and risk."""
        g, v, ok = (s.g[bet], s.v[bet], s.ok[bet]) if g is None else (g, v, ok)
        i = idx[idx < s.cut] if w == 0 else idx[idx >= s.cut]
        i = i[ok[i]]
        n = len(i)
        if n == 0:
            return SimpleNamespace(n=0, ret=np.nan, se=np.nan, t=np.nan, ae=np.nan, exp=0.0, days=0, P=None, S=None)
        net = np.bincount(s.mk[i], g[i], s.nm)
        net -= core.COMMISSION * np.maximum(net, 0.0)
        lo, hi = (0, s.dcut) if w == 0 else (s.dcut, len(s.days))
        P = np.bincount(s.mday, net, len(s.days))[lo:hi]
        S = np.bincount(s.dix[i], minlength=len(s.days))[lo:hi].astype(float)
        ret, D_ = P.sum() / n, hi - lo
        se = np.sqrt(max(((P - ret * S) ** 2).sum() * D_ / max(D_ - 1, 1), v[i].sum())) / n
        e = s.exp[bet][i].sum()
        return SimpleNamespace(n=n, ret=ret, se=se, t=ret / se if se > 0 else np.nan, ae=s.hit[bet][i].sum() / e, exp=e,
                               days=int((S > 0).sum()), P=P, S=S)


def yard_rule(z, idx, bet):
    """The runners in a situation from the 20 yards with the best shrunk record at it (the worst, for a lay), of the 100
    busiest. The yards are chosen on 2018-2020 and read on 2021-2022 for SELECT, then on 2018-2022 for CONFIRM."""
    def pick(a, b, lo, hi):
        t = (z.day >= _day([a])[0]) & (z.day <= _day([b])[0])
        busy = np.argsort(-np.bincount(z.tr[t], minlength=z.tr.max() + 1), kind="stable")[:YARDS]
        i = idx[t[idx] & z.ok[bet][idx]]
        hit = np.minimum(z.hit[bet][i], 2.0) if bet == "AM" else z.hit[bet][i]          # one wild price is not a record
        w, e = (np.bincount(z.tr[i], x, z.tr.max() + 1)[busy] for x in (hit, z.exp[bet][i]))
        rec = (w + YARD_K[bet] * w.sum() / max(e.sum(), 1e-9)) / (e + YARD_K[bet])
        good = busy[np.argsort(rec if bet == "LW" else -rec, kind="stable")[:CHOSEN_YARDS]]
        now = (z.day >= _day([lo])[0]) & (z.day <= _day([hi])[0])
        return idx[now[idx] & np.isin(z.tr[idx], good)]
    return np.r_[pick("2018-01-01", "2020-12-31", "2021-01-01", SEL[1]), pick(*SEL, *CON)]


def bh(p, rate):
    """Benjamini-Hochberg: which p-values are taken at a false discovery rate of ``rate``."""
    p = np.asarray(p, float)
    s = np.sort(p)
    k = np.flatnonzero(s <= rate * np.arange(1, len(p) + 1) / len(p))
    return p <= (s[k[-1]] if len(k) else -1.0)


def choose(p, am):
    out = bh(p, RATE)
    for kind in (am, ~am):
        out[kind] &= bh(p[kind], RATE) if kind.any() else False
    return out


def select_p(r):
    return float(norm.sf(r.t)) if r.n >= MIN_N and r.exp >= MIN_EXP and np.isfinite(r.t) else 1.0


def boot(z, idx, bet, w):
    r = z.read(idx, bet, w)
    return core.day_bootstrap(r.P, r.S, draws=DRAWS) if r.n else (np.nan,) * 3


# --------------------------------------------------------------------------------------------------------- the run
def scan(f, z):
    """Every angle's runners, as positions among the scored ones; an angle that fails is printed and bets nothing."""
    where, t = {}, time.time()
    for k, a in enumerate(ANGLES):
        try:
            with np.errstate(all="ignore"):
                m = np.asarray(a[2](f), bool)
            if m.shape != (f.N,):
                raise ValueError(f"mask of shape {m.shape}")
            where[a[1]] = np.flatnonzero(m[z.rows])
        except Exception as exc:  # noqa: BLE001 -- one angle must not stop the rest
            say(f"ANGLE NOT READ: {a[1]}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
            where[a[1]] = np.zeros(0, np.int64)
        if (k + 1) % 25 == 0:
            say(f"{k + 1} of {len(ANGLES)} angles read ({time.time() - t:.0f}s)")
    for s, fn in SITUATIONS.items():
        name = f"yards best at it: {s}"
        try:
            with np.errstate(all="ignore"):
                idx = np.flatnonzero(fn(f)[z.rows])
            where[name] = {b: yard_rule(z, idx, b) for b in BETS}
        except Exception as exc:  # noqa: BLE001
            say(f"ANGLE NOT READ: {name}: {type(exc).__name__}: {exc}")
            where[name] = np.zeros(0, np.int64)
    return where


def rows_of(where, angle, bet):
    w = where[angle]
    return w[bet] if isinstance(w, dict) else w


def placebo(z, where, R, am):
    """The same scan where nothing can be known: each runner's money is dealt again among the runners of the same code,
    SP band and window, so what it finds is luck or the price band. (chosen, held) a deal, the SP bets and the yardstick
    apart."""
    band = np.digitize(z.bsp, [2, 3, 4, 6, 8, 12, 16, 24, 34, 50, 100])
    strata = pd.factorize(pd.Series(z.code).astype(str) + "|" + pd.Series(band).astype(str))[0] * 2 + (np.arange(len(z.day)) >= z.cut)
    rng, home, out = np.random.default_rng(core.SEED), np.argsort(strata, kind="stable"), []
    for w in range(WORLDS):
        if (time.time() - T0) / 60 > MAX_MINUTES:
            say(f"the placebo stopped at {w} deals: out of time")
            break
        pi = np.empty(len(home), np.int64)
        pi[home] = np.lexsort((rng.random(len(home)), strata))
        deal = {b: (z.g[b][pi], z.v[b][pi], z.ok[b][pi]) for b in BETS}
        idx = [rows_of(where, a, b) for a, b in zip(R["angle"], R["bet"])]
        p = np.array([select_p(z.read(i, b, 0, *deal[b])) for i, b in zip(idx, R["bet"])])
        took = choose(p, am)
        held = np.zeros(len(p), bool)
        for k in np.flatnonzero(took):
            c = z.read(idx[k], R["bet"].iat[k], 1, *deal[R["bet"].iat[k]])
            held[k] = c.n >= MIN_N and c.t > 1.645
        out.append((took[~am].sum(), held[~am].sum(), took[am].sum(), held[am].sum()))
        if w == 0 or (w + 1) % 10 == 0:
            say(f"placebo deal {w + 1}")
    return np.array(out).reshape(-1, 4)


def part(fn):
    """Run one section now; if it fails its error is printed and the rest of the run goes on."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        say(f"SECTION FAILED: {fn.__name__}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    sys.stdout.flush()


def line(r):
    mark = ("PASS (not blind)" if r["angle"] in SEEN else "PASS") if r["pass"] else "held" if r["held"] else "chosen" if r["chosen"] else ""
    ae = (lambda x: "      " if r["bet"] == "AM" else f"{x:6.3f}")                                 # noqa: E731
    return (f"  {r['angle'][:62]:62s} {r['bet']} {r['n0']:7,} {ae(r['ae0'])} {100 * r['ret0']:+7.2f}% t {r['t0']:+5.2f} | {r['n1']:7,} "
            f"{ae(r['ae1'])} {100 * r['ret1']:+7.2f}% ({100 * r['lo1']:+.2f} to {100 * r['hi1']:+.2f}) {mark}")


HEAD = (f"  {'angle':62s} bet  SELECT  wins/SP   return            | CONFIRM wins/SP   return (90% by race day; a normal "
        "one where the rule was not chosen)")


def table(title, R):
    print(f"\n{title}\n{HEAD}", flush=True)
    print("\n".join(line(r) for _, r in R.iterrows()) if len(R) else "  none", flush=True)


def main():
    every = rules()
    lost = SEEN - {r[1] for r in every}
    assert not lost, f"SEEN names no angle: {lost}"
    if "--count" in sys.argv:
        fam = pd.Series([r[0] for r in every])
        print(fam.value_counts(sort=False).to_string(), f"\n{len({r[1] for r in every})} angles, {len(every)} rules, {len(SEEN)} angles not blind")
        return
    lines, _ = trials.parse(trials.LEDGER.read_text())
    before = trials.count_rules([d for d in lines if d.get("tag") != TAG], "horse_racing")
    n_trials = before + len(every)
    say(f"{TAG}: {len({r[1] for r in every})} angles, {len(every)} rules; the ledger's {before:,} other horse rules counted "
        f"too: {n_trials:,} for the deflated Sharpe")
    runs, _ = load()
    with np.errstate(all="ignore"):
        f = Facts(runs)
        say(f"facts built; runners with an earlier run {f.ran.mean():.1%}, whole career held {f.known.mean():.1%}")
        z = Score(f)
    where = scan(f, z)
    f.__dict__.clear()                                                       # the facts' memory is not needed again
    del runs
    everyone, usual = np.arange(len(z.rows)), {}                             # usual: what every runner returned in CONFIRM

    @part
    def control():
        print("\nCONTROL: every scored runner (not a rule)\n" + HEAD)
        for b in (*BETS, "AM5"):
            a, c = z.read(everyone, b, 0), z.read(everyone, b, 1)
            usual[b] = c.ret
            if b in BETS:
                print(line(dict(angle="every runner", bet=b, n0=a.n, ae0=a.ae, ret0=a.ret, t0=a.t, n1=c.n, ae1=c.ae, ret1=c.ret,
                                lo1=c.ret - 1.645 * c.se, hi1=c.ret + 1.645 * c.se, **{"pass": 0, "held": 0, "chosen": 0})))

    rec = []
    for fam, angle, b in every:
        idx = rows_of(where, angle, b)
        a, c = z.read(idx, b, 0), z.read(idx, b, 1)
        rec.append(dict(family=fam, angle=angle, bet=b, n0=a.n, ae0=a.ae, ret0=a.ret, t0=a.t, p=select_p(a), days0=a.days,
                        n1=c.n, ae1=c.ae, ret1=c.ret, t1=c.t, lo1=c.ret - 1.645 * c.se, hi1=c.ret + 1.645 * c.se, dsr=np.nan))
    R = pd.DataFrame(rec)
    am = R["bet"].eq("AM").to_numpy()
    R["chosen"], R["chosen_all"], R["held"], R["pass"] = choose(R["p"].to_numpy(), am), bh(R["p"], RATE), False, False
    thin = int((~((R["n0"] >= MIN_N) & (R["p"] < 1))).sum())
    say(f"{len(R)} rules read; {thin} too thin for SELECT (under {MIN_N} bets or {MIN_EXP:.0f} expected winners); "
        f"chosen {int(R['chosen'].sum())} ({int((R['chosen'] & ~am).sum())} at the SP, {int((R['chosen'] & am).sum())} at the "
        f"morning average); across everything alone it would be {int(R['chosen_all'].sum())}")

    more = {}

    @part
    def confirm():                                                           # the bootstrap, for the chosen ones only
        yrs = pd.to_datetime(pd.Series(z.days[z.dcut:]), unit="D").dt.year.to_numpy()
        for k in np.flatnonzero(R["chosen"]):
            idx, b = rows_of(where, R.at[k, "angle"], R.at[k, "bet"]), R.at[k, "bet"]
            _, lo, hi = boot(z, idx, b, 1)
            c = z.read(idx, b, 1)
            d = overfit.dsr_check(c.P, n_trials) if c.n else {"dsr": None, "passed": False}
            held = bool(c.n >= MIN_N and c.ret > 0 and lo > 0)
            five = boot(z, idx, "AM5", 1) if b == "AM" else None
            more[k] = (five, {int(y): c.P[yrs == y].sum() / max(c.S[yrs == y].sum(), 1) for y in np.unique(yrs)} if c.n else {})
            R.loc[k, ["lo1", "hi1", "dsr"]] = lo, hi, np.nan if d["dsr"] is None else d["dsr"]
            R.loc[k, ["held", "pass"]] = held, bool(held and d["passed"] and b != "AM")
            if len(more) % 25 == 0:
                say(f"{len(more)} chosen rules bootstrapped")
    held, kinds = R["held"].to_numpy(bool), R[~am].sort_values(["p", "t0"], ascending=[True, False])

    @part
    def the_reading():
        print("\n==== THE READING ====")
        for name, m in (("at the SP", ~am), ("at the morning average (a yardstick, no bet)", am)):
            k, h = int((R["chosen"] & m).sum()), int((held & m).sum())
            print(f"{name}: {int(m.sum())} rules, chosen {k} (by chance at most {RATE * k:.1f} of them), held {h} (by chance {0.05 * k:.1f})"
                  + (f", PASSED {int(R['pass'].sum())}" if name == "at the SP" else
                     f"; those chances hold only if the usual runner makes nothing there, and it returned {100 * usual['AM']:+.2f}%"))
            q = R[m & (R["n1"] >= MIN_N)]
            print(f"  of all {len(q)} with {MIN_N}+ bets in CONFIRM, chosen or not, {int((q['t1'] > 1.645).sum())} are above zero there "
                  f"(t over 1.645; by chance {0.05 * len(q):.0f} at most)")
        H = R[~am & (R["n0"] >= MIN_N) & (R["n1"] >= MIN_N)]
        for b in ("BW", "LW", "BP"):
            q = H[H["bet"] == b]
            if len(q) >= 10:
                c = spearmanr(q["ae0"], q["ae1"])
                print(f"  {b}: does an angle's record carry over? rank correlation of wins over the SP's, SELECT with CONFIRM: "
                      f"{c.statistic:+.2f} (p {c.pvalue:.3f}) over {len(q)} angles")
        print("  SELECT of a 'yards best at it' rule is 2021-2022, its yards chosen on 2018-2020")

    @part
    def the_chosen():
        table("PASSED, bets at the SP", kinds[kinds["pass"]])
        table("CHOSEN AND HELD, not deflated enough to pass (DSR below)", kinds[kinds["held"] & ~kinds["pass"]])
        for k, r in R[held & ~am].iterrows():
            print(f"    {r['angle']} {r['bet']}: DSR {r['dsr']:.3f}{', not blind' if r['angle'] in SEEN else ''}; by year "
                  + ", ".join(f"{y} {100 * v:+.1f}%" for y, v in more[k][1].items()))

    @part
    def the_best():
        table("THE BEST 40 OF SELECT, bets at the SP", kinds.head(40))
        table("THE BEST 40 OF SELECT at the morning average (yardstick)", R[am].sort_values(["p", "t0"], ascending=[True, False]).head(40))

    @part
    def leads():
        print("\nLEADS FOR THE PRICE, not bets: chosen and held at the morning average, no bet of the angle at the SP held, and more than "
              f"the runners of the same code and morning price returned (over its like, before commission). Every runner returned {100 * usual['AM']:+.2f}% there "
              f"({100 * usual['AM5']:+.2f}% at a price 5% worse), so above zero alone says little")
        sp_held, over, n, still = set(R.loc[held & ~am, "angle"]), z.over_usual(), 0, 0
        q = R[held & am & ~R["angle"].isin(sp_held)].sort_values("ret1", ascending=False)
        for k, r in q.iterrows():
            i = rows_of(where, r["angle"], "AM")
            i = i[(i >= z.cut) & np.isfinite(over[i])]
            more_than = core.day_bootstrap(*(np.bincount(z.dix[i], w, len(z.days))[z.dcut:] for w in (over[i], np.ones(len(i)))), draws=DRAWS)
            if not more_than[1] > 0:
                continue
            e, lo, hi = more[k][0]
            n, still = n + 1, still + (lo > 0)
            print(f"  {r['angle'][:62]:62s} {r['n1']:7,} bets {100 * r['ret1']:+6.2f}% ({100 * r['lo1']:+.2f} to {100 * r['hi1']:+.2f}), "
                  f"over its like {100 * more_than[0]:+.2f}% ({100 * more_than[1]:+.2f} to {100 * more_than[2]:+.2f}); at a price 5% worse "
                  f"{100 * e:+6.2f}% ({100 * lo:+.2f} to {100 * hi:+.2f}){'  still above zero' if lo > 0 else ''}")
        print(f"  {n} leads, {still} above zero at a price 5% worse; {len(q) - n} more held above zero but did no better than their like")

    @part
    def families():
        print("\nBY FAMILY (rules, chosen, held, passed; SP bets then the yardstick)")
        for fam, q in R.groupby("family", sort=False):
            s, a = q[q["bet"] != "AM"], q[q["bet"] == "AM"]
            print(f"  {fam:26s} {len(s):4d} {int(s['chosen'].sum()):3d} {int(s['held'].sum()):3d} {int(s['pass'].sum()):3d}   |"
                  f" {len(a):4d} {int(a['chosen'].sum()):3d} {int(a['held'].sum()):3d}")

    @part
    def every_angle():
        print("\nEVERY ANGLE: bets to win, then a bet a column: wins over the SP's expectation (or the mean of price / SP) and return, "
              "SELECT then CONFIRM")
        W = {(r["angle"], r["bet"]): r for r in R.to_dict("records")}
        for angle in dict.fromkeys(R["angle"]):
            cells = [W.get((angle, b)) for b in BETS]
            one = cells[0]
            print(f"  {angle[:62]:62s} {one['n0']:7,} {one['n1']:7,}  " + " | ".join(
                f"{b} -" if r is None or r["n0"] == 0 or r["n1"] == 0 else
                f"{b} {r['ae0']:.2f} {r['ae1']:.2f} {100 * r['ret0']:+.1f}% {100 * r['ret1']:+.1f}%" for b, r in zip(BETS, cells)))

    @part
    def chance():
        N = placebo(z, where, R, am)
        if len(N):
            print(f"\nPLACEBO: the scan on {len(N)} deals of the results among runners of the same code and SP band (what luck and the "
                  f"price band alone would give), chosen and then above zero in CONFIRM (t over 1.645)\n  at the SP: {N[:, 0].mean():.1f} chosen a deal (at most {N[:, 0].max()}), "
                  f"{N[:, 1].mean():.2f} held (at most {N[:, 1].max()}); real {int((R['chosen'] & ~am).sum())} and {int((held & ~am).sum())}"
                  f"\n  at the morning average: {N[:, 2].mean():.1f} chosen (at most {N[:, 2].max()}), {N[:, 3].mean():.1f} held "
                  f"(at most {N[:, 3].max()}); real {int((R['chosen'] & am).sum())} and {int((held & am).sum())}")
    say("done")


if __name__ == "__main__":
    main()

"""seq-layer-live-1224 (to be registered in the ledger before its run; read-only): the sequence layer on the prices really served.

model/seq_layer.py corrects our price by the horse's last runs, each with what our own price got wrong on it and on the rivals it has
met since. On the served recipe's folds it takes the place of the miss memory (fitted walk-forward, 28 Dec 2024 to 27 Mar 2026). Here it
is fitted once on every out-of-sample price before the holdout (30 Sep 2023 to 27 Mar 2026), frozen, and read on the live record.

    served    the served price
    memory    with the miss memory exactly as served (memory-as-served-1224: the serving code, the morning card's riders)
    seq       the sequence layer in the memory's place: the mean of the trees (two seeds) and the net (two seeds)
    seq_gb    its trees alone
    control   the same two learners (trees and net, averaged alike) on the card's facts, the price's shape and the memory's shift only: a
              refitted curve and what we serve, so that seq less control is the sequence alone; control_gb is its trees alone, for seq_gb
    placebo   seq with every horse's record (its runs, days off, runs held, memory) dealt to another runner of the same race

As the 03:00 run sees it: the runners are the whole predictions file (later non-runners in it), the riders the first card of the
morning's, runs and misses to two days before. The race's facts (going, class, trip) are the results table's. Our misses are known to
27 Mar 2026 (out-of-sample folds) and from 1 Oct 2026 (the stored predictions, before any correction): between them the results are
read and the misses are not. The locked holdout's rows are history only: never fitted on, scored or printed.
From 8 Dec 2026 the served price of an all-weather runner already holds the all-weather correction (model/aw_member.py): every arm starts
from it, as memory-as-served-1224 did, where serving would put the layer before the correction. The misses are the uncorrected price's.

n_rules 1 (seq), 29 Oct - 21 Dec 2026 (1-28 Oct warm the misses), 90% intervals by resampling days, seed 7:
READING 1 (price): seq less memory at least 0.0007 lower in error, interval below zero, Brier skill against the BSP not resolved worse;
   seq less control, interval below zero; the placebo less the control not below zero (a check of the harness: it cannot do well).
READING 2 (money, the trader's own Session at the recorded books, closed at the BSP after cuts): seq less control at equal stakes, GBP a
   day, interval above zero, and seq less memory above zero with the last 20 days of the same sign; the placebo less the control not above.
1 alone is a price change for the owner. Days from 22 Dec 2026 are never opened. The layer needs torch to fit its net (never to serve it):
installed here for the run; without it the layer is the trees alone, and says so.
"""
from __future__ import annotations

import importlib
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import betfair_prices as bp  # noqa: E402
from desk import trials  # noqa: E402
from model import miss_memory as mm  # noqa: E402
from model import race_book as rb  # noqa: E402
from model import seq_layer as sl  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 10, 1), date(2026, 12, 21), 28
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to a registered forward test"
DB, OUT, HOLDOUT, READS = "horse_racing.db", "out/seq_layer_live_1224", "2026-03-28", ("05:16", "08:00")
MODEL, COEF_FILE, TORCH = "data/models/closing_model_novol.json", "data/models/miss_memory.json", "torch==2.16.0"
OOS = (("oos_stack_b.csv", [(43713746163, "research-iter124b")], "2024-12-28"), ("oos_gate_fxhm.csv", [(50990998426, "research-iter135")], HOLDOUT))
KEY = ["race_date", "track", "race_time", "horse_name"]
ARMS = {"served": "p", "memory": "p_mem", "seq": "p_seq", "seq_gb": "p_gb", "control": "p_ctl", "control_gb": "p_ctg", "placebo": "p_pla"}
MONEY = ("served", "memory", "seq", "control", "placebo")
RACE = ["track", "race_type", "race_code", "race_name", "surface_type", "going_description", "dist_furlongs", "race_class"]
HOLES = True              # half the training races lose half a year of misses, as the live days have (better on the folds under a hole: seq_layer's docstring)
pd.set_option("display.width", 220)
logging.getLogger("model.miss_memory").setLevel(logging.WARNING)              # its line a day, 82 days


def say(*a):
    print(*a, flush=True)


class LevelExchange(ac.ReplayExchange):
    """ReplayExchange with each level of a ladder fill taken out at its own price (the harness books it all at the limit)."""

    def back(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0):
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        levels = list(q.back) if q is not None else []
        key = (market_id, int(selection_id), round(float(price), 2))
        before = self.data.taken.get(key, 0.0)
        f = super().back(market_id, selection_id, price, size, ref, min_fill)
        if f.status == "SUCCESS":
            self.data.taken[key], left = before, f.matched
            for p, s in levels:
                if p + 1e-9 < price or left <= 1e-9:
                    break
                take = min(s, left)
                self.data.taken[(market_id, int(selection_id), round(float(p), 2))] += take
                left -= take
        return f


def load(day):
    with data_b._memo_s3():
        written = data_b._modified(f"predictions/{day}.csv")
        if written is None or written > data_b.uk_time(day, data_b.PRED_LATEST_UK):
            return None, None, None
        return data_b.load_replay_day(day), data_b.removals_of(data_b.read_raw(day)), written


def prices(day):
    """The served price and the BSP of every runner of the day's WIN markets."""
    try:
        D, _, _ = load(day)
        if D is None:
            return day, None, "no data found: books, price file or a predictions file written in time"
        name = {(m.market_id, int(s)): bp.normalise_horse(n) for m in D.markets for s, n in m.runners.items()}
        p = D.preds[["market_id", "selection_id", "predicted_bfsp"]].drop_duplicates(["market_id", "selection_id"])
        rows = [(day, str(m), int(s), name.get((str(m), int(s))), float(x), *D.settled.get((str(m), int(s)), (np.nan, "")))
                for m, s, x in p.itertuples(index=False) if pd.notna(x) and x > 1]
        return day, pd.DataFrame(rows, columns=["day", "market", "sel", "horse", "p", "bsp", "result"]), ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=3)


def csv_of(key):
    raw = data_b._get(key)
    return pd.read_csv(io.BytesIO(raw), low_memory=False) if raw else pd.DataFrame()


# ---------------------------------------------------------------------------------------------- the runs and our prices on them
def results() -> pd.DataFrame:
    """race_results from MAX_AGE days before the first price of ours; the holdout's rows are there as earlier runs only."""
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    want = KEY + RACE[1:] + ["jockey_name", "trainer", "placing_numerical", "total_dst_bt", "official_rating", "number_of_runners", "bfsp"]
    h = pd.read_sql_query(f"SELECT {', '.join(c for c in want if c in have)} FROM race_results WHERE race_date >= ? AND race_date <= ?", con,
                          params=((pd.Timestamp("2023-09-30") - pd.Timedelta(days=sl.MAX_AGE)).strftime("%Y-%m-%d"), f"{LAST.isoformat()}~"))
    con.close()
    h["race_date"] = h["race_date"].astype(str).str[:10]
    return h.drop_duplicates(KEY).reset_index(drop=True)


def oos() -> pd.DataFrame:
    """Our out-of-sample price of every development runner: the older recipe's to 27 Dec 2024, the served recipe's from then."""
    from research.strat100 import data_a
    got = []
    for file, sources, until in OOS:
        o, src = data_a._oos_frame(file, sources, {})
        o["race_date"] = o["race_date"].astype(str).str[:10]
        o = o[(o["race_date"] < until) & (o["predicted_bfsp"] > 1)].drop_duplicates(KEY)
        say(f"{file}: {src}; {len(o):,} runners, {o['race_date'].min()} to {o['race_date'].max()}")
        got.append(o[KEY + ["predicted_bfsp"]])
    o = pd.concat(got, ignore_index=True).drop_duplicates(KEY, keep="last")
    assert (o["race_date"] < HOLDOUT).all()
    return o


def reader(x, files={}):  # noqa: B006 - one read a day's file
    if x not in files:
        assert x <= LAST.isoformat()
        files[x] = csv_of(f"predictions/{x}.csv")
    return files[x]


def record():
    """(the history the layer reads, the development rows it learns from)."""
    h = results()
    h = h.merge(oos(), on=KEY, how="left", validate="one_to_one")
    live = mm.live_history((LAST + timedelta(1)).isoformat(), DB, reader)[["date", "horse", "price"]]
    live = live.assign(k=live["horse"].map(mm.horse_key)).drop_duplicates(["date", "k"]).set_index(["date", "k"])["price"]
    k = pd.MultiIndex.from_arrays([h["race_date"], h["horse_name"].map(mm.horse_key)])
    price = h["predicted_bfsp"].fillna(pd.Series(live.reindex(k).to_numpy(), index=h.index))
    held = (h["race_date"] >= HOLDOUT) & (h["race_date"] < FIRST.isoformat())
    assert price[held].isna().all(), "no price of ours is read in the holdout"
    past = sl.facts(h, price, pd.to_numeric(h["bfsp"], errors="coerce"))
    dev = past[(past["date"] < HOLDOUT) & (past["bsp"] > 1)]
    dev = dev[(dev["price"] > 1).groupby([dev["date"], dev["race"]]).transform("all") & (dev.groupby(["date", "race"])["bsp"].transform("size") > 1)]
    say(f"race_results: {len(h):,} runs {h['race_date'].min()} to {h['race_date'].max()}; with a price of ours {price.notna().mean():.3f}: development "
        f"{int(price[h['race_date'] < HOLDOUT].notna().sum()):,}, live {int(price[h['race_date'] >= FIRST.isoformat()].notna().sum()):,}; learnt from {len(dev):,} runners in "
        f"{dev.groupby(['date', 'race']).ngroups:,} whole races; pounds beaten known {past['lbsc'].notna().mean():.3f}, class {past['cls'].notna().mean():.3f}")
    return past, dev


def have_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", TORCH, "--index-url", "https://download.pytorch.org/whl/cpu"], capture_output=True, text=True)
        importlib.invalidate_caches()                                                      # installed after this process began
        try:
            import torch  # noqa: F401
            return True
        except ImportError:
            say(f"!! no torch ({r.stderr[-300:]}): the layer is its trees alone")
            return False


# ---------------------------------------------------------------------------------------------- the live days
def card_rows(d: pd.DataFrame) -> pd.DataFrame:
    """Every runner of the predictions files with its race's facts and the rider of the morning's first card."""
    d = d.reset_index(drop=True)
    d["k"] = d["horse"].map(mm.horse_key)
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    h = pd.read_sql_query(f"SELECT race_date, horse_name, {', '.join(c for c in RACE if c in have)} FROM race_results WHERE race_date >= ? AND race_date <= ?",
                          con, params=(d["day"].min(), d["day"].max() + "~"))
    con.close()
    h["day"], h["k"] = h["race_date"].astype(str).str[:10], h["horse_name"].map(mm.horse_key)
    race = [c for c in RACE if c in h.columns]
    d = d.merge(h.drop_duplicates(["day", "k"])[["day", "k"] + race], on=["day", "k"], how="left")
    for c in race:                                                    # facts of the RACE, the same for every runner on the card
        d[c] = d.groupby("market")[c].transform(lambda v: v.dropna().iloc[0] if v.notna().any() else np.nan)
    d["jockey_name"], cards = "", 0
    for day in sorted(d["day"].unique()):
        keys = sorted(data_b._ls(f"racecards/{day}_"))
        card = csv_of(keys[0]) if keys else pd.DataFrame()
        if len(card) and "jockey_name" in card.columns:
            i = d.index[d["day"] == day]
            who = card.assign(k=card["horse_name"].map(mm.horse_key)).drop_duplicates("k").set_index("k")["jockey_name"]
            d.loc[i, "jockey_name"] = d.loc[i, "k"].map(who).fillna("")
            cards += 1
    d["track"] = d["track"].fillna("")
    say(f"cards read {cards} of {d['day'].nunique()} days; rider known {d['jockey_name'].ne('').mean():.3f}; race's facts known {d['race_type'].notna().mean():.3f}")
    return d.assign(race_date=d["day"], race_time=d["market"], horse_name=d["horse"].fillna(""), trainer="", predicted_bfsp=d["p"])


def with_memory(d):
    """memory-as-served-1224's price: the serving code, misses to two days before."""
    d["mem"], bad = 0.0, []
    mm.UNREAD = 1.0                      # the day before is withheld here on purpose (the results load a day late); files really missing are counted below
    for day in sorted(d["day"].unique()):
        i = d.index[d["day"] == day]
        last = (pd.Timestamp(day) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        out = mm.maybe_apply(d.loc[i], db=DB, file=os.path.abspath(COEF_FILE), replace=False, reader=lambda x, last=last: reader(x) if x <= last else pd.DataFrame())
        if "predicted_bfsp_memory" not in out.columns:
            bad.append(day)
            continue
        d.loc[i, "mem"] = np.log(out["predicted_bfsp_memory"] / out["predicted_bfsp"])
    d["mem"] -= d.groupby("market")["mem"].transform("mean")
    empty = [x for x in sorted(d["day"].unique()) if not len(reader(x))]
    say(f"days the memory's serving code did not apply (1 and 2 October have nothing before them): {bad or 'none'}; prediction files not read: {empty or 'none'}")
    d["p_mem"] = moved(d, -d["mem"].to_numpy())
    return d


def moved(d, s):
    """The served price moved by a log share, the race's book kept."""
    x = d["p"] * np.exp(-pd.Series(np.asarray(s, float), index=d.index))
    book = lambda c: (1 / c).groupby(d["market"]).transform("sum")  # noqa: E731
    return np.maximum(x * book(x) / book(d["p"]), 1.01)


def with_layer(d, past, dev, net: bool):
    """The layer, its trees alone, the control and the placebo on every live runner; all fitted before the holdout."""
    H, w = sl.History(past, json.load(open(COEF_FILE))["coef"]), os.cpu_count() or 2
    tic = time.time()
    fits = sl.fit(dev, H, net=net, holes=HOLES, control=True, threads=w)
    say(f"fitted on {len(dev):,} runners {dev['date'].min()} to {dev['date'].max()} less the first {sl.WARM} days in {time.time() - tic:.0f} s: {len(fits['trees'])} boosters, "
        f"{len(fits['nets'])} nets" + (", holes dealt" if HOLES else ""))
    gain = pd.Series(np.mean([b.feature_importance("gain") for b in fits["trees"]], 0), index=sl.NAMES)
    say("gain: " + ", ".join(f"{k} {v:.3f}" for k, v in (gain / gain.sum()).sort_values(ascending=False).head(15).items()))
    t = sl.facts(d, d["p"])
    X, T, g, rng = sl.columns(t, H), sl.tokens(t, H), pd.factorize(d["market"])[0], np.random.default_rng(1224)
    i = np.lexsort((rng.random(len(d)), g))
    deal = np.empty(len(d), int)
    deal[np.argsort(g, kind="stable")] = i                                        # each runner's donor, in its own race
    own = ["dsl", "held", "none", "mem"] + [c for c in sl.NAMES if c[0] == "r" and c[1].isdigit()]
    Z, V = X.copy(), {**T, "x": T["x"][deal], "v": T["v"][deal], "c": T["c"].copy()}
    Z[own] = X[own].to_numpy()[deal]
    at = [sl.CARD.index(c) for c in own[:3]]
    V["c"][:, at] = T["c"][deal][:, at]
    cen = lambda s: sl._cen(np.mean(s, 0), g, int(g.max()) + 1)  # noqa: E731
    trees = lambda m, x: cen([b.predict(x.to_numpy(), num_threads=1) for b in m])  # noqa: E731
    nets = lambda m, x: cen([sl.forward(W, x) for W in m])  # noqa: E731
    gb, pl, ct = trees(fits["trees"], X), trees(fits["trees"], Z), trees(fits["control"], X[sl.CONTROL])
    d["p_gb"], d["p_ctg"] = moved(d, gb), moved(d, ct)
    if fits["nets"]:
        gb, pl, ct = (gb + nets(fits["nets"], T)) / 2, (pl + nets(fits["nets"], V)) / 2, (ct + nets(fits["control_nets"], sl.bare(T, X["mem"]))) / 2
    d["p_seq"], d["p_pla"], d["p_ctl"] = moved(d, gb), moved(d, pl), moved(d, ct)
    s = (d["day"] >= (FIRST + timedelta(WARM)).isoformat()).to_numpy()
    say(f"live, scored days: runs held {(X['none'][s] == 0).mean():.3f}; our miss known on the last run {X['r1_miss'][s].notna().mean():.3f}, on the third {X['r3_miss'][s].notna().mean():.3f} "
        f"(development {(sl.columns(dev.tail(20000), H)['r1_miss']).notna().mean():.3f}); the memory's shift here and as served correlate "
        f"{np.corrcoef(X['mem'][s], -d['mem'][s])[0, 1]:.4f}; mean |shift| seq {np.abs(np.log(d['p_seq'] / d['p']))[s].mean():.3f}, control {np.abs(np.log(d['p_ctl'] / d['p']))[s].mean():.3f}")
    return d


def day_job(job):
    """The closing forecast at the reads, by arm, and the live rule on each price."""
    day, new = job
    try:
        D, rem, written = load(day)
        if D is None:
            return day, None, None, "no data found"
        price = {a: {(m, int(s)): float(p) for m, s, p in new[["market", "sel", c]].itertuples(index=False)} for a, c in ARMS.items()}
        model, rows = rb.load_closing_model(MODEL), []
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                hr, mi = map(int, hh.split(":"))
                at = datetime(D.day.year, D.day.month, D.day.day, hr, mi, tzinfo=UK).astimezone(timezone.utc)
                z = [b for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                if not z:
                    continue
                r = [(s, v) for s, v in z[0].runners.items() if v.status == "ACTIVE"]        # the whole card as the trader saw it
                if len(r) < 2 or any(not v.back or (m.market_id, s) not in price["served"] for s, v in r):
                    continue
                now = rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r])
                bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
                ran = bsp > 1
                if ran.sum() < 2:
                    continue
                tgt, out = (1 / bsp[ran]) / (1 / bsp[ran]).sum(), []
                for a in ARMS:
                    f = pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": [price[a][(m.market_id, s)] for s, _ in r], "morning_vol": 0.0})
                    e = model.predict(rb.closing_inputs(f), np.zeros(len(r), int))[ran]              # given the horses that ran
                    out.append(float(-(tgt * np.log(e / e.sum())).sum()))
                rows.append((day, m.market_id, hh, len(r), *out))
        bets, old = [], ac.ReplayExchange
        try:
            ac.ReplayExchange = LevelExchange
            for arm in MONEY:
                ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
                ps["predicted_bfsp"] = [price[arm].get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
                X = SimpleNamespace(**vars(D))
                X.preds = ps
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange = old
        bets = [b for b in bets if len(b)]
        return day, pd.DataFrame(rows, columns=["day", "market", "read", "n", *ARMS]), pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, None, traceback.format_exc(limit=5)


def ratio(num, den, days, n=10_000):
    g = pd.DataFrame({"a": np.asarray(num, float), "b": np.asarray(den, float), "d": np.asarray(days)}).groupby("d").sum()
    i = np.random.default_rng(7).integers(0, len(g), (n, len(g)))
    r = g["a"].to_numpy()[i].sum(1) / g["b"].to_numpy()[i].sum(1)
    return g["a"].sum() / g["b"].sum(), *np.quantile(r, [.05, .95])


PAIRS = (("memory", "served"), ("seq", "memory"), ("seq", "control"), ("seq_gb", "memory"), ("seq_gb", "control_gb"), ("seq", "seq_gb"), ("control", "memory"),
         ("placebo", "control"), ("seq", "served"))


def the_price(d, start) -> bool:
    s = d[(d["day"] >= start) & (d["bsp"] > 1)]
    s = s[s.groupby("market")["bsp"].transform("size") > 1].copy()
    won, one, m = s["result"].eq("WINNER").astype(float), np.ones(len(s)), s["market"]
    g = lambda c: 1 / c / (1 / c).groupby(m).transform("sum")  # noqa: E731
    q, first = g(s["bsp"]), ~m.duplicated()
    err = {a: np.abs(np.log(s[c] / s["bsp"])) for a, c in ARMS.items()}
    ce = {a: -(q * np.log(g(s[c]) / q)) for a, c in ARMS.items()}
    say(f"\n1. THE PRICE: {len(s):,} runners, {m.nunique():,} races, {s['day'].nunique()} days\n   error {({a: round(float(e.mean()), 4) for a, e in err.items()})}\n"
        f"   race cross-entropy to the BSP book x1000 {({a: round(float(c.sum() / m.nunique() * 1e3), 2) for a, c in ce.items()})}")
    res = {}
    for a, b in PAIRS:
        r = res[(a, b)] = ratio(err[a] - err[b], one, s["day"])
        c = np.array(ratio(ce[a] - ce[b], first, s["day"])) * 1e3
        k = res[(a, b, "brier")] = ratio(-((g(s[ARMS[a]]) - won) ** 2 - (g(s[ARMS[b]]) - won) ** 2), (q - won) ** 2, s["day"])
        say(f"   {a} less {b}: error {r[0]:+.4f} ({r[1]:+.4f} to {r[2]:+.4f}); CE {c[0]:+.2f} ({c[1]:+.2f} to {c[2]:+.2f}); Brier skill {k[0]:+.5f} ({k[1]:+.5f} to {k[2]:+.5f})")
    a, b, c = res[("seq", "memory")], res[("seq", "control")], res[("placebo", "control")]
    ok = a[0] <= -.0007 and a[2] < 0 and res[("seq", "memory", "brier")][2] >= 0 and b[2] < 0 and c[2] >= 0
    say(f"   READING 1: {'PASS' if ok else 'FAIL'}")
    for lab, z in (("our price", pd.cut(s["p"], [1, 4, 8, 16, 40, 1e9])), ("month", s["day"].str[:7])):
        for x, y in (("seq", "memory"), ("seq", "control")):
            say(f"      {x} less {y} by {lab}: {({str(i): float(v) for i, v in (err[x] - err[y]).groupby(z, observed=True).mean().round(4).items()})}")
    return ok


def the_money(res, ok1):
    ok = [x for x, a, _, n in res if not n]
    bets = pd.concat([b for _, _, b, _ in res if b is not None], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily, stake = {}, {}
    say("\n3. THE LIVE RULE, closed at the BSP after cuts")
    for a, b in bets.groupby("id"):
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        stake[a] = v["stake"].sum() / len(ok)
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        say(f"   {a}: {len(v):,} fills, GBP{stake[a]:,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, CLV {gbp.sum() / v['stake'].sum():+.2%}, "
            f"GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    nt, R = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing"), {}
    for p, q in (("seq", "memory"), ("seq", "control"), ("control", "memory"), ("placebo", "control"), ("memory", "served"), ("seq", "served")):
        x = (daily[p] - daily[q]).to_numpy(float)
        eq = (daily[p] * stake[q] / stake[p] - daily[q]).to_numpy(float)
        R[(p, q)] = f(x), f(eq), f(x[-20:])
        say(f"   {p} less {q}, GBP a day {f(x)}; at equal stakes {f(eq)}; last 20 days {f(x[-20:])}; ahead {int((x > 0).sum())} of {len(x)}; without the best 3 days "
            f"{np.sort(x)[:-3].mean():+.2f}; DSR {overfit.dsr_check(x, nt, None)['dsr']}")
    ok2 = R[("seq", "control")][1][1] > 0 and R[("seq", "memory")][0][1] > 0 and R[("seq", "memory")][2][0] > 0 and not R[("placebo", "control")][1][1] > 0
    say(f"   seq: READING 1 {'PASS' if ok1 else 'FAIL'}, READING 2 {'PASS' if ok2 else 'FAIL'}")
    pd.DataFrame(daily).to_csv(f"{OUT}/daily.csv")


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    os.makedirs(OUT, exist_ok=True)
    net = have_torch()
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(prices, days))
    for d, _, n in got:
        if n:
            say(f"-- {d}: {n}")
    d = with_memory(card_rows(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True)))
    d = with_layer(d, *record(), net)
    d[["day", "market", "sel", "bsp", "result", *ARMS.values()]].to_csv(f"{OUT}/prices.csv.gz", index=False)          # prices only: no input goes out
    start = (FIRST + timedelta(WARM)).isoformat()
    ok1 = the_price(d, start)
    d = d[["day", "market", "sel", *ARMS.values()]]
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique()) if x >= start]))
    for x, _, _, n in res:
        if n:
            say(f"-- {x}: {n}")
    R = pd.concat([a for _, a, _, _ in res if a is not None], ignore_index=True)
    R.to_csv(f"{OUT}/reads.csv.gz", index=False)
    say("\n2. THE MORNING: the served closing model's race cross-entropy against the BSP book x 1000 (05:16 rewards a stretched price: 08:00 is the one to read)")
    for a, b in PAIRS:
        for hh, x in R.groupby("read"):
            q = np.array(ratio(x[a] - x[b], np.ones(len(x)), x["day"])) * 1e3
            say(f"   {a} less {b} at {hh}: {len(x):,} races, {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})")
    the_money(res, ok1)
    say(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

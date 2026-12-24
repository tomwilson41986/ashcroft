"""second-stage-live-1224 (ledger, registered before its run; read-only): the learned second stage of second-stage-gbm-1224 on
the books the trader really saw, 1 Oct - 21 Dec 2026, through the trader's own Session.

second-stage-gbm-1224 passed at the morning average price, which nobody was offered, on Dec 2024 to Mar 2026. Here its
card-and-history form (G1, the simple one: 23 facts, no feature matrix) is fitted once on those months, frozen, and read
on days it never saw, at the prices the recorder held. The served closing model stays the base: log q = log(served
closing forecast) + f(x), renormalised in the race, f a small LightGBM fitted by the race cross-entropy to the BSP book
from that base (no trees = the live rule); trees chosen on Feb-Mar 2026. Every fact is as the morning has it: the runner's
age, rating, trainer and headgear from the first card of the day (S3 racecards/), the race's class, trip and type from
race_results, history from two days back or older, no jockey and no field-size fact but the runners the book shows.
Changed from G1 before any live day was read: jockey, claim, month, overround and the counts that grow with the calendar
are left out, history is lagged two days.

    served          the live rule: served price, served closing model
    learned         served price, served closing model + f                              THE READING, against served
    layer           the miss memory's price (model/miss_memory.py), served closing model        29 Oct on
    layer_learned   the miss memory's price, served closing model + f                           29 Oct on
    placebo         learned with the facts shuffled between the race's runners (the forecast only): must not be better than served

n_rules 1. 90% intervals by resampling days (seed 7).
READING 1: race cross-entropy against the BSP book at the first read from 05:16 UK, learned less served, day interval below
   zero, and the placebo's not below zero.
READING 2: the live rule, ladder fills level by level, closed at the BSP after cuts: GBP a day, learned less served, day interval
   above zero and the last 20 days of the same sign; the deflated Sharpe is printed, 0.95 stands for adoption.
Beside, descriptive (the attack on this script, 24 Dec, before any result): a shape arm (the same trees on the prices' shape alone: the facts are
claimed only if learned beats it), reading 1 on the reads after the day's price file was written, money at equal stakes and from 25 Oct.
Both: a forward shadow is built. Nothing here changes the trader, closing_model_novol.json or closing_spread.json. The locked
holdout's rows (28 Mar to 30 Sep 2026) are history only (a horse's last run): no price or bet of those days is scored. Days
from 22 Dec 2026 belong to spread-close-forward-1222 and are never opened. A replayed price is not a fill.
"""
from __future__ import annotations

import multiprocessing
import os
import sqlite3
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
from model import race_book as rb  # noqa: E402
from research import miss_memory as mm  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402
from trading import strategy  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 10, 1), date(2026, 12, 21), 28
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to a registered forward test"
READS = ("05:16", "06:00", "07:00", "08:00", "09:00")
MODEL, OUT, HOLDOUT = "data/models/closing_model_novol.json", "out/second_stage_live_1224", "2026-03-28"
OOS = ("oos_gate_fxhm.csv", [(50990998426, "research-iter135")])
COEF = {"own": 0.8099451107914821, "riv": 0.7722498338740942, "jky": 0.766751139624226}          # run 51552774592, frozen
KEY = ["race_date", "track", "race_time", "horse_name"]
FACTS = ["dslr", "p_fpos", "p_lbsp", "p_mv", "runs_held", "tr_change", "hg_on", "hg_off", "ho_mv", "tr_mv", "code", "hcap", "green", "cls",
         "ire", "age", "or", "or_gap", "dist"]
SHAPE = ["lm", "lf", "gap", "n", "rk_m", "rk_f", "fav_m", "fav_f", "disagree", "gap_fav"]
MAX_TREES, STEP, LAG = 1200, 50, 2
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, min_sum_hessian_in_leaf=1.0, lambda_l2=20.0,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=7)
ORIG = rb.race_expected_clv
CUR = {"sel": None, "facts": None, "booster": None, "shape": None}
pd.set_option("display.width", 220)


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
    """Stage 1: the served price and the BSP of every runner of the day's WIN markets."""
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


def results(first, last):
    """race_results' facts a runner: jockey, trainer, race type, code, distance, course; one row a horse a day."""
    con = sqlite3.connect("file:" + os.path.abspath("horse_racing.db") + "?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, track, race_time, horse_name, jockey_name, trainer, race_type, race_code, dist_furlongs "
                          "FROM race_results WHERE race_date >= ? AND race_date <= ?", con, params=(first, last))
    con.close()
    h["day"], h["k"] = h["race_date"].astype(str).str[:10], h["horse_name"].map(mm.horse_key)
    return h.drop_duplicates(["day", "k"])


def frame(day, race, horse, h, price, bsp):
    return pd.DataFrame({"date": day, "race": race, "horse": horse, "track": h["track"], "race_type": h["race_type"], "code": h["race_code"],
                         "dist": h["dist_furlongs"], "price": price, "bsp": bsp, "jockey": h["jockey_name"], "trainer": h["trainer"]})


def with_memory(d, coef):
    """Each day priced by the layer as live would: the whole card, misses of earlier days only."""
    d = d.reset_index(drop=True)
    h = results(d["day"].min(), d["day"].max())
    d["k"] = d["horse"].map(mm.horse_key)
    j = d[["day", "k"]].merge(h, on=["day", "k"], how="left")
    f = frame(d["day"], d["market"], d["horse"], j, d["p"], d["bsp"])
    print(f"live runners found in race_results: {j['jockey_name'].notna().mean():.3f}")
    d["mem"], d["runs"], bad = 0.0, 0, {}
    for day in sorted(d["day"].unique()):
        t = f[(f["date"] == day) & f["horse"].notna() & f["horse"].astype(str).ne("")]
        t = t[~t.assign(k=d.loc[t.index, "k"]).duplicated(["race", "k"])]
        got = mm.safe_apply(t.drop(columns="bsp"), f[f["date"] < day], coef=coef)
        if got["mem_status"].iloc[0] != "ok":
            bad[day] = got["mem_status"].iloc[0]
            continue
        d.loc[got.index, "mem"], d.loc[got.index, "runs"] = got["mem_shift"], got["mem_runs"]
    print(f"days the layer did not apply: {bad or 'none'}")
    x = d["p"] * np.exp(d["mem"] - d.groupby("market")["mem"].transform("mean"))
    book = lambda c: (1 / c).groupby(d["market"]).transform("sum")  # noqa: E731
    d["p_mem"] = np.maximum(x * book(x) / book(d["p"]), 1.01)
    return d


# ---------------------------------------------------------------------------------------------- the facts, as the morning has them
def history():
    con = sqlite3.connect("file:" + os.path.abspath("horse_racing.db") + "?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT id, race_date, track, race_time, horse_name, trainer, headgear, placing_numerical, bfsp, horse_age, official_rating, "
                          "race_name, race_type, race_code, race_class, dist_furlongs FROM race_results WHERE race_date >= '2017-01-01' AND race_date <= ?",
                          con, params=(LAST.isoformat(),))
    p = pd.read_sql_query("SELECT race_results_id AS id, country, bsp AS b_bsp, morningwap AS b_wap FROM betfair_prices WHERE market_type = 'win' "
                          "AND race_results_id IS NOT NULL AND race_date <= ?", con, params=(LAST.isoformat(),)).drop_duplicates("id")
    con.close()
    h = h.merge(p, on="id", how="left")
    for c in ("placing_numerical", "bfsp", "horse_age", "official_rating", "dist_furlongs", "b_bsp", "b_wap"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h["race_date"] = h["race_date"].astype(str).str[:10]
    h["date"], h["k"] = pd.to_datetime(h["race_date"]), h["horse_name"].map(mm.horse_key)
    h["rk"] = h["race_date"] + "|" + h["track"].astype(str) + "|" + h["race_time"].astype(str)
    whole = ((h["b_bsp"] > 1) & (h["b_wap"] > 1)).groupby(h["rk"]).transform("all")
    lq = lambda c: np.log((1 / h[c]).where(whole) / (1 / h[c]).where(whole).groupby(h["rk"]).transform("sum"))  # noqa: E731
    h["mv"] = lq("b_bsp") - lq("b_wap")                                                      # above zero: it shortened
    h["has"], h["mv0"] = h["mv"].notna().astype(float), h["mv"].fillna(0.0).clip(-1.5, 1.5)
    h["fpos"] = (h["placing_numerical"] / h.groupby("rk")["k"].transform("size")).fillna(1.2)
    h["lbsp"] = np.log(h["bfsp"].where(h["bfsp"] > 1))
    h["ire_track"] = h["track"].map(h.dropna(subset=["country"]).groupby("track")["country"].agg(lambda v: str(v.iloc[-1]).lower().startswith("ir")))
    return h.sort_values(["date", "rk"], kind="stable").reset_index(drop=True)


def facts(t, h):
    """The FACTS of the runners t (date, race, k, trainer, headgear, age, rating and the race's facts), from rows of h at least LAG days older."""
    t = t.assign(_i=np.arange(len(t)), asof=t["date"] - pd.Timedelta(days=LAG)).sort_values("asof", kind="stable")
    one = h.drop_duplicates(["k", "date"]).copy()
    one["seen"], one["c_mv"], one["c_has"] = one.groupby("k").cumcount() + 1, one.groupby("k")["mv0"].cumsum(), one.groupby("k")["has"].cumsum()
    prev = one[["k", "date", "fpos", "lbsp", "mv", "trainer", "headgear", "seen", "c_mv", "c_has"]].rename(
        columns={"date": "p_date", "trainer": "p_tr", "headgear": "p_hg", "mv": "p_mv", "fpos": "p_fpos", "lbsp": "p_lbsp"})
    x = pd.merge_asof(t, prev.sort_values("p_date", kind="stable"), left_on="asof", right_on="p_date", by="k")
    day = h.groupby(["trainer", "date"])[["mv0", "has"]].sum().groupby(level=0).cumsum().reset_index().rename(columns={"date": "t_date", "mv0": "t_mv", "has": "t_has"})
    x = pd.merge_asof(x, day.sort_values("t_date", kind="stable"), left_on="asof", right_on="t_date", by="trainer")
    o = pd.DataFrame(index=x.index)
    o["dslr"] = (x["date"] - x["p_date"]).dt.days.clip(upper=400)
    o["p_fpos"], o["p_lbsp"], o["p_mv"], o["runs_held"] = x["p_fpos"], x["p_lbsp"], x["p_mv"], x["seen"].fillna(0)
    o["tr_change"] = (x["trainer"] != x["p_tr"]).where(x["p_tr"].notna()).astype(float)
    hg, phg = (x[c].fillna("").astype(str).str.replace(r"\s", "", regex=True) for c in ("headgear", "p_hg"))
    o["hg_on"], o["hg_off"] = ((hg != "") & (phg == "")).astype(float), ((hg == "") & (phg != "")).astype(float)
    o["ho_mv"], o["tr_mv"] = x["c_mv"].fillna(0) / (x["c_has"].fillna(0) + 3), x["t_mv"].fillna(0) / (x["t_has"].fillna(0) + 30)
    rt = x["race_type"].fillna("").astype(str).str.lower()
    o["code"] = np.select([rt.str.contains("chase"), rt.str.contains("hurdle"), rt.str.contains("nh flat|bumper"),
                           x["race_code"].fillna("").astype(str).str.lower().str.contains("all weather")], [3, 2, 4, 1], 0)
    nm = x["race_name"].fillna("").astype(str).str.lower() + " " + rt
    o["hcap"], o["green"] = (nm.str.contains(z).astype(float) for z in ("handicap|nursery", "novice|maiden|beginner|juvenile|bumper|nh flat"))
    o["cls"] = pd.to_numeric(x["race_class"].astype(str).str.extract(r"(\d)")[0], errors="coerce")
    o["ire"], o["age"], o["dist"] = x["ire_track"].astype(float), x["horse_age"], x["dist_furlongs"]
    o["or"] = x["official_rating"].where(x["official_rating"] > 0)
    o["or_gap"] = o["or"] - o["or"].groupby(x["race"]).transform("max")
    o["_i"] = x["_i"]
    return o.sort_values("_i")[FACTS].reset_index(drop=True).astype(float)


def shape(g, market, price):
    """The race's shape from the market's price now and ours: SHAPE's columns, race codes g."""
    r = pd.Series(np.asarray(g))
    lm, lf = (pd.Series(np.log(rb.normalise_within(1 / np.asarray(c, float), np.asarray(g)))) for c in (market, price))
    x = pd.DataFrame({"lm": lm, "lf": lf, "gap": lf - lm, "n": r.groupby(r).transform("size")})
    x["rk_m"], x["rk_f"] = lm.groupby(r).rank(ascending=False), lf.groupby(r).rank(ascending=False)
    x["fav_m"], x["fav_f"] = lm.groupby(r).transform("max"), lf.groupby(r).transform("max")
    x["disagree"] = x["gap"].abs().groupby(r).transform("mean")
    x["gap_fav"] = x["gap"].where(x["rk_m"] == 1).groupby(r).transform("max")
    return x[SHAPE]


# ---------------------------------------------------------------------------------------------- the second stage
def trees(X, off, q, g, rounds, valid=None):
    import lightgbm as lgb

    def obj(score, data):
        p = np.exp(rb.group_log_softmax(off + score, g))
        return p - q, np.maximum(p * (1 - p), 1e-6)

    b = lgb.train({**PARAMS, "num_threads": os.cpu_count() or 2, "objective": obj}, lgb.Dataset(X, label=q, free_raw_data=False), num_boost_round=rounds)
    if valid is None:
        return b
    Xv, ov, qv, gv = valid
    ce = {k: -float(np.sum(qv * rb.group_log_softmax(ov + (b.predict(Xv, num_iteration=k, raw_score=True) if k else 0.0), gv))) / (gv.max() + 1)
          for k in range(0, rounds + 1, STEP)}
    k = min(ce, key=ce.get)
    print(f"trees: {k} by the last two months' cross-entropy, {1e3 * (ce[k] - ce[0]):+.2f} x1000 a race against no trees")
    return k


def fit(h):
    """The second stage on the served recipe's out-of-sample prices with a morning average and a BSP, whole races, before the holdout."""
    from research.strat100 import data_a
    o, src = data_a._oos_frame(OOS[0], OOS[1], {})
    o["race_date"] = o["race_date"].astype(str).str[:10]
    assert (o["race_date"] < HOLDOUT).all()
    cols = KEY + ["k", "date", "trainer", "headgear", "horse_age", "official_rating", "race_name", "race_type", "race_code", "race_class", "dist_furlongs",
                  "ire_track", "b_bsp", "b_wap"]
    w = o[KEY + ["predicted_bfsp"]].drop_duplicates(KEY).merge(h[cols].drop_duplicates(KEY), on=KEY, how="inner", validate="one_to_one")
    w["race"] = w["race_date"] + "|" + w["track"].astype(str) + "|" + w["race_time"].astype(str)
    n = h[h["race_date"].between("2024-12-28", "2026-03-27")].groupby("rk").size()
    ok = ((w["b_wap"] > 1) & (w["b_bsp"] > 1) & (w["predicted_bfsp"] > 1)).groupby(w["race"]).transform("all")
    w = w[ok & (w.groupby("race")["k"].transform("size") == w["race"].map(n)) & (w["race"].map(n) >= 3)]
    w = w.sort_values(["race_date", "race", "k"], kind="stable").reset_index(drop=True)
    g = rb.race_codes(w["race"])
    X = pd.concat([shape(g, w["b_wap"], w["predicted_bfsp"]), facts(w, h)], axis=1)
    base = rb.load_closing_model(MODEL)
    off = np.log(base.predict(rb.closing_inputs(pd.DataFrame({"race": g, "morningwap": w["b_wap"], "predicted_bfsp": w["predicted_bfsp"], "morning_vol": 0.0})), g))
    q = rb.normalise_within(1 / w["b_bsp"].to_numpy(float), g)
    print(f"fit: {src}; {len(w):,} runners in {g.max() + 1:,} whole races, {w['race_date'].min()} to {w['race_date'].max()}; last run missing on "
          f"{X['dslr'].isna().mean():.3f}")
    a, b = np.flatnonzero(w["race_date"] < "2026-02-01"), np.flatnonzero(w["race_date"] >= "2026-02-01")
    c = lambda i: rb.race_codes(w["race"].to_numpy()[i])  # noqa: E731
    n = trees(X.iloc[a], off[a], q[a], c(a), MAX_TREES, (X.iloc[b], off[b], q[b], c(b)))
    if not n:
        raise SystemExit("no trees chosen: the second stage is the live rule, nothing to read")
    m = trees(X, off, q, g, n)
    s = pd.Series(m.feature_importance("gain"), index=X.columns)
    print("gain share: " + ", ".join(f"{k} {v:.3f}" for k, v in (s / s.sum()).sort_values(ascending=False).items()))
    m.save_model(f"{OUT}/booster.txt")
    S = X[SHAPE]                                                              # beside: the prices' shape alone, its own number of trees
    trees(S, off, q, g, max(trees(S.iloc[a], off[a], q[a], c(a), MAX_TREES, (S.iloc[b], off[b], q[b], c(b))), STEP)).save_model(f"{OUT}/booster_shape.txt")
    return X


def boosted(back, lay, model_price, matched, model, n_draws=50000, rng=None, market=None):
    """race_book.race_expected_clv with the second stage's forecast in place of the closing model's; nothing else changes."""
    back = np.asarray(back, float)
    now = rb.market_now(back, lay) if market is None else np.asarray(market, float)
    d = pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": np.asarray(model_price, float), "morning_vol": np.asarray(matched, float)})
    inputs, g = rb.closing_inputs(d), np.zeros(len(d), int)
    q = second(model.predict(inputs, g), now, model_price, CUR["sel"])
    inv = rb.closing_draws(q, model.sigma(inputs), book=model.book, n_draws=n_draws, rng=np.random.default_rng(0) if rng is None else rng).mean(axis=0)
    return back * inv - 1.0, 1.0 / inv


def second(q, now, price, sel, shape_only=False):
    if shape_only:
        u = np.log(q) + CUR["shape"].predict(shape(np.zeros(len(q), int), now, price).to_numpy(float), raw_score=True, num_threads=1)
        return np.exp(rb.group_log_softmax(u, np.zeros(len(u), int)))
    empty = np.full(len(FACTS), np.nan)
    x = np.column_stack([shape(np.zeros(len(q), int), now, price).to_numpy(float), np.array([CUR["facts"].get(int(s), empty) for s in sel])])
    u = np.log(q) + CUR["booster"].predict(x, raw_score=True, num_threads=1)
    return np.exp(rb.group_log_softmax(u, np.zeros(len(u), int)))


# ---------------------------------------------------------------------------------------------- the live days
def live_facts(d, h):
    """The facts of every priced runner of the live days: card for the runner, race_results for the race, history LAG days old."""
    r = h[h["race_date"] >= FIRST.isoformat()].drop_duplicates(["race_date", "k"])
    race = ["track", "race_name", "race_type", "race_code", "race_class", "dist_furlongs", "ire_track"]
    d["k"] = d["horse"].map(mm.horse_key)
    x = d[["day", "market", "sel", "k"]].merge(r[["race_date", "k"] + race].rename(columns={"race_date": "day"}), on=["day", "k"], how="left")
    for c in race:                                                           # facts of the race, the same for every runner on the card
        x[c] = x.groupby("market")[c].transform(lambda v: v.dropna().iloc[0] if v.notna().any() else np.nan)
    got = []
    for day in sorted(x["day"].unique()):
        keys = sorted(data_b._ls(f"racecards/{day}_"))
        if keys:
            c = data_b._csv(keys[0], dtype=str)
            c["day"], c["k"] = day, c["horse_name"].map(mm.horse_key)
            got.append(c.reindex(columns=["day", "k", "trainer", "headgear", "horse_age", "official_rating"]).drop_duplicates("k"))
    x = x.merge(pd.concat(got, ignore_index=True), on=["day", "k"], how="left")
    for c in ("horse_age", "official_rating"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["trainer"] = x["trainer"].fillna("")
    x["date"], x["race"] = pd.to_datetime(x["day"]), x["market"]
    f = facts(x, h)
    print(f"live facts: {len(x):,} runners; on the card {x['trainer'].ne('').mean():.3f}, race facts {x['race_type'].notna().mean():.3f}, an earlier run "
          f"{f['dslr'].notna().mean():.3f}, trainer known {(f['tr_mv'] != 0).mean():.3f}")
    assert len(f) == len(d)
    return f


def day_job(job):
    """The closing forecast at five reads and the live rule, by arm."""
    day, new, late = job
    try:
        import lightgbm as lgb
        D, rem, written = load(day)
        if D is None:
            return day, None, None, "no data found"
        CUR["booster"], CUR["shape"] = (lgb.Booster(model_file=f"{OUT}/{n}.txt") for n in ("booster", "booster_shape"))
        true = {int(s): v for s, v in zip(new["sel"], new[FACTS].to_numpy(float))}
        rng, shuf = np.random.default_rng(1224), {}
        for _, z in new.groupby("market"):
            shuf.update({int(s): v for s, v in zip(z["sel"], z[FACTS].to_numpy(float)[rng.permutation(len(z))])})
        price = {c: {(m, int(s)): float(p) for m, s, p in new[["market", "sel", c]].itertuples(index=False)} for c in ("p", "p_mem")}
        model, rows = rb.load_closing_model(MODEL), []
        ways = {"served": ("p", None), "learned": ("p", true), "placebo": ("p", shuf), "shape": ("p", "shape"), "layer": ("p_mem", None), "layer_learned": ("p_mem", true)}
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                hr, mi = map(int, hh.split(":"))
                at = datetime(D.day.year, D.day.month, D.day.day, hr, mi, tzinfo=UK).astimezone(timezone.utc)
                z = [(t, b) for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                if not z:
                    continue
                r = [(s, v) for s, v in z[0][1].runners.items() if v.status == "ACTIVE"]        # the whole card as the trader saw it
                if len(r) < 2 or any(not v.back or (m.market_id, s) not in price["p"] for s, v in r):
                    continue
                now = rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r])
                bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
                ran = bsp > 1
                if ran.sum() < 2:
                    continue
                tgt, out = (1 / bsp[ran]) / (1 / bsp[ran]).sum(), []
                for c, fx in ways.values():
                    q = [price[c][(m.market_id, s)] for s, _ in r]
                    e = model.predict(rb.closing_inputs(pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": q, "morning_vol": 0.0})), np.zeros(len(r), int))
                    if fx is not None:
                        CUR["facts"] = fx if isinstance(fx, dict) else true
                        e = second(e, now, q, [s for s, _ in r], isinstance(fx, str))
                    out.append(float(-(tgt * np.log(e[ran] / e[ran].sum())).sum()))              # given the horses that ran
                rows.append((day, m.market_id, hh, len(r), bool(z[0][0] >= pd.Timestamp(written)), *out))
        D2, bets, old, plan = SimpleNamespace(**vars(D)), [], ac.ReplayExchange, strategy._plan_closing_clv
        ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        ps["predicted_bfsp"] = [price["p_mem"].get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
        D2.preds = ps

        def known(live, cfg):
            CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        try:
            ac.ReplayExchange, strategy._plan_closing_clv, CUR["facts"] = LevelExchange, known, true
            for arm, X, learn in (("served", D, 0), ("learned", D, 1), ("layer", D2, 0), ("layer_learned", D2, 1)):
                if arm.startswith("layer") and not late:
                    continue
                rb.race_expected_clv = boosted if learn else ORIG
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange, strategy._plan_closing_clv, rb.race_expected_clv = old, plan, ORIG
        bets = [b for b in bets if len(b)]
        return day, pd.DataFrame(rows, columns=["day", "market", "read", "n", "after_file", *ways]), pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, None, traceback.format_exc(limit=5)


def ratio(num, den, days, n=10_000):
    g = pd.DataFrame({"a": np.asarray(num, float), "b": np.asarray(den, float), "d": np.asarray(days)}).groupby("d").sum()
    i = np.random.default_rng(7).integers(0, len(g), (n, len(g)))
    r = g["a"].to_numpy()[i].sum(1) / g["b"].to_numpy()[i].sum(1)
    return g["a"].sum() / g["b"].sum(), *np.quantile(r, [.05, .95])


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    os.makedirs(OUT, exist_ok=True)
    h = history()
    X = fit(h)
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(prices, days))
    for d, _, n in got:
        if n:
            print(f"-- {d}: {n}")
    d = with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True), COEF)
    d[FACTS] = live_facts(d, h).to_numpy()
    print("the facts, live beside the fit (mean; share missing):\n" + pd.DataFrame({"fit": X[FACTS].mean(), "live": d[FACTS].mean(),
          "fit_nan": X[FACTS].isna().mean(), "live_nan": d[FACTS].isna().mean()}).round(3).to_string())
    d.to_csv(f"{OUT}/prices.csv.gz", index=False)
    start = (FIRST + timedelta(WARM)).isoformat()
    del h, X
    with ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn")) as ex:       # LightGBM hangs in a fork after a fit
        res = list(ex.map(day_job, [(x, d[d["day"] == x], x >= start) for x in sorted(d["day"].unique())]))
    for x, _, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    R = pd.concat([a for _, a, _, _ in res if a is not None], ignore_index=True)
    R.to_csv(f"{OUT}/reads.csv.gz", index=False)
    pairs = (("learned", "served"), ("placebo", "served"), ("shape", "served"), ("learned", "shape"), ("layer", "served"), ("layer_learned", "layer"), ("layer_learned", "served"))
    print("\n1. THE CLOSING FORECAST, race cross-entropy against the BSP book x 1000")
    ce = {}
    for a, b in pairs:
        for hh, x in R[R["day"] >= (start if "layer" in a else "2026")].groupby("read"):
            q = ce[(a, hh)] = np.array(ratio(x[a] - x[b], np.ones(len(x)), x["day"])) * 1e3
            print(f"   {a} less {b} at {hh}: {len(x):,} races, {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})")
    x = R[R["read"] == READS[0]]
    for hh, z in R[R["after_file"]].groupby("read"):
        q = np.array(ratio(z["learned"] - z["served"], np.ones(len(z)), z["day"])) * 1e3
        print(f"   learned less served at {hh}, reads after the price file was written: {len(z):,} races, {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})")
    print("   learned less served at 05:16 by month:", ((x["learned"] - x["served"]) * 1e3).groupby(x["day"].str[:7]).mean().round(2).to_dict())
    print(f"   READING 1: {'PASS' if ce[('learned', READS[0])][2] < 0 and ce[('placebo', READS[0])][2] >= 0 else 'FAIL'}")

    ok = [x for x, a, _, n in res if not n]
    bets = pd.concat([b for _, _, b, _ in res if b is not None], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily = {}
    print("\n2. THE LIVE RULE, closed at the BSP after cuts")
    for a, b in bets.groupby("id"):
        on = [x for x in ok if x >= start] if "layer" in a else ok
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=on).reindex(on, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        print(f"   {a}: {len(on)} days, {len(v):,} fills, GBP{v['stake'].sum() / len(on):,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, "
              f"CLV {gbp.sum() / v['stake'].sum():+.2%}, GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    nt = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing")
    for p, q in (("learned", "served"), ("layer", "served"), ("layer_learned", "layer"), ("layer_learned", "served")):
        i = daily[p].index.intersection(daily[q].index)
        x = (daily[p].loc[i] - daily[q].loc[i]).to_numpy(float)
        a, last = f(x), f(x[-20:])
        print(f"   {p} less {q}, GBP a day {a}; last 20 days {last}; ahead {int((x > 0).sum())} of {len(x)}; DSR {overfit.dsr_check(x, nt, None)['dsr']}")
        st = {k: bets[(bets["id"] == k) & ~bets["void"].astype(bool)].groupby("race_date")["stake"].sum().reindex(i, fill_value=0.0).sum() for k in (p, q)}
        eq = (daily[p].loc[i] * st[q] / st[p] - daily[q].loc[i]).to_numpy(float)
        late = np.array([d >= "2026-10-25" for d in i])
        print(f"      at equal stakes {f(eq)}; GBP per 100 staked {100 * daily[p].loc[i].sum() / st[p]:.2f} against {100 * daily[q].loc[i].sum() / st[q]:.2f}; "
              f"from 25 Oct {f(x[late])}")
        if (p, q) == ("learned", "served"):
            print(f"   READING 2: {'PASS' if a[1] > 0 and last[0] > 0 else 'FAIL'}")
    pd.DataFrame(daily).to_csv(f"{OUT}/daily.csv")
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

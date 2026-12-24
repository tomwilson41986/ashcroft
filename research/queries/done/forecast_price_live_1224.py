"""forecast-price-live-1224 (ledger, registered before its run; read-only): is the published forecast price worth reading?

Betfair's card carries a forecast price for every runner (a tipster's tissue, recorded since 1 Oct 2026). Nothing we serve reads
it. move-model-1021 cut the error from 0.396 to 0.377 with the whole catalogue on seven October days and an older model; the
forecast alone was never separated (review of 24 Dec, held data finding 3). Two questions on 1 Oct - 21 Dec 2026, each day fitted
on the days before it only, scored 29 Oct - 21 Dec:

  1 THE PRICE. The race-centred miss of our price with the miss memory (model/miss_memory.py, frozen), log(BSP / price), on log(price)
    alone (control: a refit curve) and on log(price), log(forecast / price) and the same in maidens, novices, juveniles and bumpers.
    Applied as price x exp(fit), the race's book kept.
  2 THE MORNING. The closing book at the first read from 05:16 UK, a conditional logit on the spread-aware form's five inputs
    (race_book.spread_inputs, refitted here; closing_spread.json is not touched), with and without the forecast's log share. The
    forecast is used only where it was first recorded by that read.

READING (n_rules 1): 1, forecast less control: error at least 0.0007 lower, 90% day interval below zero, Brier skill against the BSP not
resolved worse; AND 2, race cross-entropy against the BSP book with less without, 90% day interval below zero. A pass earns a
replay through the trader's Session. 1 alone would pull our price towards the market we bet against: no change. Days from 22 Dec
2026 are never opened.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import betfair_prices as bp  # noqa: E402
from model import race_book as rb  # noqa: E402
from research import miss_memory as mm  # noqa: E402
from research.strat100 import data_b  # noqa: E402


UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 10, 1), date(2026, 12, 21), 28
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to a registered forward test"
READS, OUT = ("05:16", "08:00"), "out/forecast_price_live_1224"
COEF = {"own": 0.8099451107914821, "riv": 0.7722498338740942, "jky": 0.766751139624226}          # run 51552774592, frozen
GREEN = r"\b(?:mdn|nov|juv|beg|nhf|inhf|maiden|novice|juvenile|beginners|bumper)\b"


def load(day):
    with data_b._memo_s3():
        written = data_b._modified(f"predictions/{day}.csv")
        if written is None or written > data_b.uk_time(day, data_b.PRED_LATEST_UK):
            return None, None, None
        return data_b.load_replay_day(day), data_b.removals_of(data_b.read_raw(day)), written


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


def prices(day):
    """The served price, the BSP, the first recorded forecast and the book at each read, a row a runner of the day's WIN markets."""
    try:
        D, _, _ = load(day)
        if D is None:
            return day, None, "no data found: books, price file or a predictions file written in time"
        cat = [data_b._csv(f"betfair_live/{day}/{n}.csv.gz", dtype={"market_id": str}) for n in ("markets_trader", "markets")]
        cat = pd.concat([c for c in cat if len(c) and "forecast_num" in c.columns] or [pd.DataFrame(columns=["market_id"])], ignore_index=True)
        fc = {}
        if len(cat):
            cat["F"] = 1 + pd.to_numeric(cat["forecast_num"], errors="coerce") / pd.to_numeric(cat["forecast_den"], errors="coerce")
            cat["t"] = pd.to_datetime(cat["recorded_utc"], utc=True, errors="coerce")
            cat = cat[cat["F"] > 1].sort_values("t", kind="stable").drop_duplicates(["market_id", "selection_id"])
            fc = {(str(m), int(s)): (f, t) for m, s, f, t in cat[["market_id", "selection_id", "F", "t"]].itertuples(index=False)}
        rows, name = [], {m.market_id: (m.name, {int(s): bp.normalise_horse(n) for s, n in m.runners.items()}) for m in D.markets}
        book = {}
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                h, mi = map(int, hh.split(":"))
                at = datetime(D.day.year, D.day.month, D.day.day, h, mi, tzinfo=UK).astimezone(timezone.utc)
                z = [(t, b) for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                if z:
                    for s, v in z[0][1].runners.items():
                        if v.status == "ACTIVE":
                            book[(m.market_id, int(s), hh)] = (z[0][0], v.back[0][0] if v.back else np.nan, v.lay[0][0] if v.lay else np.nan)
        p = D.preds[["market_id", "selection_id", "predicted_bfsp"]].drop_duplicates(["market_id", "selection_id"])
        for m, s, x in p.itertuples(index=False):
            m, s = str(m), int(s)
            if not (pd.notna(x) and x > 1 and m in name):
                continue
            f, t = fc.get((m, s), (np.nan, pd.NaT))
            r = dict(day=day, market=m, sel=s, horse=name[m][1].get(s), race_name=name[m][0], p=float(x), F=f, F_t=t)
            r["bsp"], r["result"] = D.settled.get((m, s), (np.nan, ""))
            for hh in READS:
                r["t" + hh], r["b" + hh], r["l" + hh] = book.get((m, s, hh), (pd.NaT, np.nan, np.nan))
            rows.append(r)
        return day, pd.DataFrame(rows), ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=3)


def ratio(num, den, days, n=10_000):
    g = pd.DataFrame({"a": np.asarray(num, float), "b": np.asarray(den, float), "d": np.asarray(days)}).groupby("d").sum()
    i = np.random.default_rng(7).integers(0, len(g), (n, len(g)))
    r = g["a"].to_numpy()[i].sum(1) / g["b"].to_numpy()[i].sum(1)
    return g["a"].sum() / g["b"].sum(), *np.quantile(r, [.05, .95])


def logit(X, q, g):
    """A conditional logit book: weights by race cross-entropy against q, a small ridge."""
    from scipy.optimize import minimize
    n = g.max() + 1

    def f(b):
        lp = rb.group_log_softmax(X @ b, g)
        return -(q * lp).sum() / n + 1e-4 * (b ** 2).sum(), X.T @ (np.exp(lp) - q) / n + 2e-4 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="BFGS").x


def the_price(d, start):
    s = d[(d["bsp"] > 1) & d["F"].gt(1)].copy()
    s = s[s.groupby("market")["sel"].transform("size") >= 2]
    c = lambda v: v - v.groupby(s["market"]).transform("mean")  # noqa: E731
    s["y"], s["b"], s["a"] = c(np.log(s["bsp"] / s["p_mem"])), c(np.log(s["p_mem"])), c(np.log(s["F"] / s["p_mem"]))
    s["ag"] = s["a"] * s["green"]
    arms = {"control": ["b"], "forecast": ["b", "a", "ag"]}
    for k in arms:
        s["f_" + k] = np.nan
    for day in sorted(x for x in s["day"].unique() if x >= start):
        tr, te = s["day"] < day, s["day"] == day
        for k, cols in arms.items():
            X = s.loc[tr, cols].to_numpy()
            w = np.linalg.solve(X.T @ X + 50 * np.eye(len(cols)), X.T @ s.loc[tr, "y"].to_numpy())
            s.loc[te, "f_" + k] = s.loc[te, cols].to_numpy() @ w
            if te.any() and day == max(s["day"]):
                print(f"   last day's weights, {k}: {dict(zip(cols, w.round(3)))}")
    s = s[s["day"] >= start]
    book = lambda v: (1 / v).groupby(s["market"]).transform("sum")  # noqa: E731
    P = {"served": s["p"], "memory": s["p_mem"]}
    for k in arms:
        x = s["p_mem"] * np.exp(s["f_" + k])
        P[k] = np.maximum(x * book(x) / book(s["p_mem"]), 1.01)
    won, g = s["result"].eq("WINNER").astype(float), lambda v: 1 / v / book(v)
    err = {k: np.abs(np.log(v / s["bsp"])) for k, v in P.items()}
    print(f"1. THE PRICE: {len(s):,} runners in {s['market'].nunique():,} races, {s['day'].nunique()} days; the forecast's own error "
          f"{np.abs(np.log(s['F'] / s['bsp'])).mean():.4f}; errors {({k: round(v.mean(), 4) for k, v in err.items()})}")
    ok = False
    for a, b in (("forecast", "control"), ("forecast", "memory"), ("control", "memory")):
        r = ratio(err[a] - err[b], np.ones(len(s)), s["day"])
        k = ratio(-((g(P[a]) - won) ** 2 - (g(P[b]) - won) ** 2), (g(s["bsp"]) - won) ** 2, s["day"])
        print(f"   {a} less {b}: error {r[0]:+.4f} ({r[1]:+.4f} to {r[2]:+.4f}); Brier skill {k[0]:+.5f} ({k[1]:+.5f} to {k[2]:+.5f})")
        if (a, b) == ("forecast", "control"):
            ok = r[0] <= -.0007 and r[2] < 0 and k[2] >= 0
            for lab, z in (("green", s["green"].astype(int)), ("our price", pd.cut(s["p"], [1, 4, 8, 16, 32, 1e9])), ("month", s["day"].str[:7])):
                print(f"      by {lab}: {(err[a] - err[b]).groupby(z, observed=True).mean().round(4).to_dict()}")
    print(f"   READING 1: {'PASS' if ok else 'FAIL'}")
    return ok


def the_morning(d, start, hh):
    ok = d["b" + hh].notna()
    s = d[ok & (ok.groupby(d["market"]).transform("sum") >= 2)].copy()
    s = s[s["F"].gt(1) & (s["F_t"] <= s["t" + hh])]
    full = d[ok].groupby("market").size()
    s = s[s.groupby("market")["sel"].transform("size") == s["market"].map(full)]                    # the whole card, every forecast in time
    s = s.sort_values(["day", "market", "sel"]).reset_index(drop=True)
    X = []
    for _, r in s.groupby("market", sort=False):
        b, l = r["b" + hh].to_numpy(), r["l" + hh].to_numpy()
        five = rb.spread_inputs(b, l, r["p_mem"].to_numpy(), rb.market_now(b, l))
        X.append(np.column_stack([five, -np.log(r["F"].to_numpy())]))
    X = np.vstack(X)
    ran = (s["bsp"] > 1).to_numpy()
    s, X = s[ran].reset_index(drop=True), X[ran]                                                   # given the horses that ran
    two = (s.groupby("market")["sel"].transform("size") >= 2).to_numpy()
    s, X = s[two].reset_index(drop=True), X[two]
    q = (1 / s["bsp"] / (1 / s["bsp"]).groupby(s["market"]).transform("sum")).to_numpy()
    arms, out = {"two": [0, 1], "two+F": [0, 1, 5], "five": [0, 1, 2, 3, 4], "five+F": [0, 1, 2, 3, 4, 5]}, []
    day = s["day"].to_numpy()
    for x in sorted(v for v in set(day) if v >= start):
        tr, te = np.flatnonzero(day < x), np.flatnonzero(day == x)
        gt, ge = rb.race_codes(s["market"].to_numpy()[tr]), rb.race_codes(s["market"].to_numpy()[te])
        r = pd.DataFrame({"day": x, "market": s["market"].to_numpy()[te]})
        for k, c in arms.items():
            w = logit(X[tr][:, c], q[tr], gt)
            r[k] = -q[te] * rb.group_log_softmax(X[te][:, c] @ w, ge)
        out.append(r)
    last = {k: w for k, w in ((k, logit(X[:, c], q, rb.race_codes(s["market"])).round(3).tolist()) for k, c in arms.items())}
    r = pd.concat(out).groupby(["day", "market"]).sum().reset_index()
    print(f"2. THE MORNING at {hh}: {len(r):,} races, {r['day'].nunique()} days; cross-entropy x1000 "
          f"{({k: round(1e3 * r[k].mean(), 2) for k in arms})}; weights on every day {last}")
    ok = False
    for a, b in (("five+F", "five"), ("two+F", "two"), ("five", "two")):
        z = np.array(ratio(r[a] - r[b], np.ones(len(r)), r["day"])) * 1e3
        print(f"   {a} less {b}: {z[0]:+.2f} ({z[1]:+.2f} to {z[2]:+.2f})")
        ok = ok or ((a, b) == ("five+F", "five") and z[2] < 0)
    if hh == READS[0]:
        print(f"   READING 2: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    tic = time.time()
    os.makedirs(OUT, exist_ok=True)
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1))) as ex:
        got = list(ex.map(prices, days))
    for d, _, n in got:
        if n:
            print(f"-- {d}: {n}")
    d = with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True), COEF)
    d["green"] = d["race_name"].fillna("").str.lower().str.contains(GREEN).astype(float)
    for c in ["F_t"] + ["t" + hh for hh in READS]:
        d[c] = pd.to_datetime(d[c], utc=True)
    d.to_csv(f"{OUT}/rows.csv.gz", index=False)
    t = d["F_t"].dt.tz_convert("Europe/London")
    print(f"{len(d):,} runners on {d['day'].nunique()} days; a forecast on {d['F'].gt(1).mean():.3f}; first recorded, UK clock hours, 5/50/95%: "
          f"{(t.dt.hour + t.dt.minute / 60).quantile([.05, .5, .95]).round(2).tolist()}; in green races {d['green'].mean():.3f}; by month "
          f"{d['F'].gt(1).groupby(d['day'].str[:7]).mean().round(3).to_dict()}")
    start = (FIRST + timedelta(WARM)).isoformat()
    one = the_price(d, start)
    two = [the_morning(d, start, hh) for hh in READS][0]
    print(f"THE READING: {'PASS' if one and two else 'FAIL'}\ndone in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

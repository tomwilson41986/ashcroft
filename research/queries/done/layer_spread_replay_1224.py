"""layer-spread-replay-1224 (ledger, registered before its run; read-only): does the miss memory layer earn more when the
spread-aware forecast (data/models/closing_spread.json, frozen) runs the trader?

The served closing model gives our price a fixed weight of 0.26 whatever the book; the spread-aware one gives it more the
wider the spread, which is where a better price should tell. Four arms through the trader's own Session, ladder fills
level by level, closed at the BSP after cuts, on 29 Oct to 21 Dec 2026 (1-28 Oct warm the memory):

    served         the served price, the served closing model (the live rule)
    layer          research/miss_memory.py's price, the served closing model (memory-layer-live-1224's arm)
    served_spread  the served price, the frozen spread-aware forecast
    layer_spread   the layer's price, the frozen spread-aware forecast

The frozen weights were fitted on 5 Nov to 18 Dec 2026 on the SERVED price, so both spread arms are partly in-sample and
their gain over the live rule is flattered; the layer's gain over the served price INSIDE the spread arms is not, and the
weights were not fitted to it. n_rules 1.
READING: PROMISING if layer_spread less served_spread, GBP a day, has its 90% day-bootstrap interval above zero and the
last 20 days the same sign. Beside: every other pair. Nothing here changes the trader, closing_spread.json, or
spread-close-forward-1222, whose days (from 22 Dec 2026) are never opened. A replayed price is not a fill.
"""
from __future__ import annotations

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

UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 10, 1), date(2026, 12, 21), 28
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to a registered forward test"
READS = ()
SPREAD, RULE = "data/models/closing_spread.json", dict(data_b.RULE)
MODEL, OUT = "data/models/closing_model_novol.json", "out/layer_spread_replay_1224"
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


def coefficients():
    from research.strat100 import data_a
    d, src = data_a._oos_frame("oos_gate_fxhm.csv", [(50990998426, "research-iter135")], {})
    d["race_date"] = d["race_date"].astype(str).str[:10]
    assert (d["race_date"] < "2026-03-28").all()
    h = results(d["race_date"].min(), "2026-03-27")
    d = d.assign(k=d["horse_name"].map(mm.horse_key)).merge(h.drop(columns=["race_date", "race_time", "horse_name"]), left_on=["race_date", "k"],
                                                            right_on=["day", "k"], how="left", suffixes=("_oos", ""))
    f = frame(d["race_date"], d["track_oos"].astype(str) + d["race_time"].astype(str), d["horse_name"], d, d["predicted_bfsp"], d["bfsp"])
    c = mm.refit(f, "2025-03-29")
    print(f"coefficients from {src}, {len(f):,} runners, jockeys on {f['jockey'].notna().mean():.3f}: { {k: round(v, 4) for k, v in c.items()} }")
    return c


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


def day_job(job):
    """Stage 2: the closing forecast at five reads, and the live rule, on the served price and on the memory price."""
    day, new = job
    try:
        D, rem, written = load(day)
        if D is None:
            return day, None, None, "no data found"
        q0 = {(m, int(s)): float(p) for m, s, p in new[["market", "sel", "p"]].itertuples(index=False)}
        q1 = {(m, int(s)): float(p) for m, s, p in new[["market", "sel", "p_mem"]].itertuples(index=False)}
        model, rows = rb.load_closing_model(MODEL), []
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                h, mi = map(int, hh.split(":"))
                at = datetime(D.day.year, D.day.month, D.day.day, h, mi, tzinfo=UK).astimezone(timezone.utc)
                z = [b for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                if not z:
                    continue
                r = [(s, v) for s, v in z[0].runners.items() if v.status == "ACTIVE"]        # the whole card as the trader saw it
                if len(r) < 2 or any(not v.back or (m.market_id, s) not in q0 for s, v in r):
                    continue
                now = rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r])
                bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
                ran = bsp > 1
                if ran.sum() < 2:
                    continue
                tgt = (1 / bsp[ran]) / (1 / bsp[ran]).sum()
                out = []
                for q in (q0, q1):
                    f = pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": [q[(m.market_id, s)] for s, _ in r], "morning_vol": 0.0})
                    e = model.predict(rb.closing_inputs(f), np.zeros(len(f), int))[ran]          # given the horses that ran
                    out.append(float(-(tgt * np.log(e / e.sum())).sum()))
                rows.append((day, m.market_id, hh, len(r), *out))
        D2, bets, old = SimpleNamespace(**vars(D)), [], ac.ReplayExchange
        ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        ps["predicted_bfsp"] = [q1.get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
        D2.preds = ps
        try:
            ac.ReplayExchange = LevelExchange
            for arm, X, spread in (("served", D, None), ("layer", D2, None), ("served_spread", D, SPREAD), ("layer_spread", D2, SPREAD)):
                data_b.RULE = {**RULE, "closing_spread": spread} if spread else dict(RULE)
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange = old
            data_b.RULE = RULE
        bets = [b for b in bets if len(b)]
        return day, pd.DataFrame(), pd.concat(bets, ignore_index=True) if bets else None, ""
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
    coef = coefficients()
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(prices, days))
    for d, x, n in got:
        if n:
            print(f"-- {d}: {n}")
    d = with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True), coef)
    d.to_csv(f"{OUT}/prices.csv.gz", index=False)
    start = (FIRST + timedelta(WARM)).isoformat()
    s = d[(d["day"] >= start) & (d["bsp"] > 1)].copy()
    print(f"{d['day'].nunique()} days priced, {len(d):,} runners, no BSP {int((~(d['bsp'] > 1)).sum()):,}, no name {int(d['horse'].isna().sum())}; "
          f"scored from {start}: {len(s):,} runners, {s['market'].nunique():,} races, {s['day'].nunique()} days; "
          f"{(s['runs'] > 0).mean():.1%} with an earlier run in the record")
    e0, e1 = np.abs(np.log(s["p"] / s["bsp"])), np.abs(np.log(s["p_mem"] / s["bsp"]))
    one = np.ones(len(s))
    r1 = ratio(e1 - e0, one, s["day"])
    g = lambda c: 1 / c / (1 / c).groupby(s["market"]).transform("sum")  # noqa: E731
    won = s["result"].eq("WINNER").astype(float)
    b = -((g(s["p_mem"]) - won) ** 2 - (g(s["p"]) - won) ** 2)
    rb_ = ratio(b, (g(s["bsp"]) - won) ** 2, s["day"])
    print(f"\n1. PRICE: error {e0.mean():.4f} -> {e1.mean():.4f}, {r1[0]:+.4f} (90% {r1[1]:+.4f} to {r1[2]:+.4f}); Brier skill {rb_[0]:+.5f} "
          f"({rb_[1]:+.5f} to {rb_[2]:+.5f}) -> {'PASS' if r1[0] <= -.0007 and r1[2] < 0 and rb_[2] >= 0 else 'FAIL'}")
    s["d"] = e1 - e0
    for c, k in (("our price", pd.cut(s["p"], [1, 3, 5, 8, 13, 21, 50, 1e9])), ("earlier runs", s["runs"].clip(upper=4)), ("month", s["day"].str[:7])):
        print(f"by {c}\n" + s.groupby(k, observed=True)["d"].agg(["size", "mean"]).round(4).to_string())
    early = d[(d["day"] < start) & (d["bsp"] > 1)]
    print(f"warm-up days, not scored: {(np.abs(np.log(early['p_mem'] / early['bsp'])) - np.abs(np.log(early['p'] / early['bsp']))).mean():+.4f}")

    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(s["day"].unique())]))
    for x, _, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    ok = [x for x, a, _, n in res if not n]
    bets = pd.concat([b for _, _, b, _ in res if b is not None], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily = {}
    print("\n3. THE LIVE RULE, closed at the BSP after cuts")
    for a, b in bets.groupby("id"):
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        print(f"   {a}: {len(v):,} fills, GBP{v['stake'].sum() / len(ok):,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, "
              f"CLV {gbp.sum() / v['stake'].sum():+.2%}, GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    nt = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing")
    for p, q in (("layer_spread", "served_spread"), ("layer", "served"), ("served_spread", "served"), ("layer_spread", "served"), ("layer_spread", "layer")):
        x = (daily[p] - daily[q]).to_numpy(float)
        a, last = f(x), f(x[-20:])
        eq = (daily[p] * daily[q].std() / daily[p].std() - daily[q]).to_numpy(float)
        print(f"   {p} less {q}, GBP a day {a}; last 20 days {last}; at equal sd {f(eq)}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"DSR {overfit.dsr_check(x, nt, None)['dsr']}")
        if (p, q) == ("layer_spread", "served_spread"):
            print(f"   THE READING: {'PROMISING' if a[1] > 0 and last[0] > 0 else 'NOT PROMISING'}")
    pd.DataFrame(daily).to_csv(f"{OUT}/daily.csv")
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

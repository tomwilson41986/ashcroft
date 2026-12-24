"""memory-as-served-1224 (ledger, registered before its run; read-only): an attack on memory-layer-live-1224, which passed
(+GBP26.72 a day, 16.69 to 37.11). That test took each runner's jockey from the results, which know who rode and which
horses did not run. Here every day is priced as live would price it at 03:00 UTC:

    the serving code itself, model/miss_memory.maybe_apply, on every runner of the day's own predictions file;
    the jockey from the morning's card as fetched (S3 racecards/<day>_HHMM.csv, the first of the day);
    misses only from days two or more before it (the results load a day late), through the served predictions files.

Arms through the trader's Session on 29 Oct to 21 Dec 2026, ladder fills level by level, closed at the BSP after cuts:
    served    the live rule
    as_served the memory made as above
    placebo   the same shifts dealt to other runners of the same race at random (seed 1224): the harness must not pay
              for moving prices about
READING: the earlier pass STANDS if as_served less served, GBP a day, has its 90% day-bootstrap interval above zero and
the placebo's does not lie above zero. Else it falls, and no money is claimed. n_rules 1 (a re-reading of one layer).
Coefficients frozen: memory-layer-1224's (run 51552774592). Days from 22 Dec 2026 are never opened.
"""
from __future__ import annotations

import io
import json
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
from model import miss_memory as mm  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 10, 1), date(2026, 12, 21), 28
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to a registered forward test"
READS = ("05:16", "06:00", "07:00", "08:00", "09:00")
MODEL, OUT = "data/models/closing_model_novol.json", "out/memory_as_served_1224"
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


COEF = {"own": 0.8099451107914821, "riv": 0.7722498338740942, "jky": 0.766751139624226}
DB = "horse_racing.db"


def csv_of(key):
    raw = data_b._get(key)
    return pd.read_csv(io.BytesIO(raw), low_memory=False) if raw else pd.DataFrame()


def with_memory(d):
    d = d.reset_index(drop=True)
    d["k"] = d["horse"].map(mm.horse_key)
    con = sqlite3.connect("file:" + os.path.abspath(DB) + "?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, track, race_type, race_name, surface_type, going_description, dist_furlongs, horse_name "
                          "FROM race_results WHERE race_date >= ? AND race_date <= ?", con, params=(d["day"].min(), d["day"].max()))
    con.close()
    h["day"], h["k"] = h["race_date"].astype(str).str[:10], h["horse_name"].map(mm.horse_key)
    race = ["track", "race_type", "race_name", "surface_type", "going_description", "dist_furlongs"]
    d = d.merge(h.drop_duplicates(["day", "k"])[["day", "k"] + race], on=["day", "k"], how="left")
    for c in race:                                                    # facts of the RACE, the same for every runner on the card
        d[c] = d.groupby("market")[c].transform(lambda v: v.dropna().iloc[0] if v.notna().any() else np.nan)
    meta = os.path.abspath(f"{OUT}/coef.json")
    json.dump({"tag": "memory-layer-1224", "coef": COEF}, open(meta, "w"))
    files, cards, bad, rng = {}, 0, [], np.random.default_rng(1224)
    d["mem"], d["runs"], d["shuffled"] = 0.0, 0, 0.0
    for day in sorted(d["day"].unique()):
        i = d.index[d["day"] == day]
        keys = sorted(data_b._ls(f"racecards/{day}_"))
        card = csv_of(keys[0]) if keys else pd.DataFrame()
        jock = pd.Series(dtype=object)
        if len(card) and "jockey_name" in card.columns:
            card["k"] = card["horse_name"].map(mm.horse_key)
            jock = card.drop_duplicates("k").set_index("k")["jockey_name"]
            cards += 1
        t = d.loc[i].assign(race_date=day, race_time=d.loc[i, "market"], horse_name=d.loc[i, "horse"], jockey_name=d.loc[i, "k"].map(jock),
                            trainer="", predicted_bfsp=d.loc[i, "p"])
        t["track"] = t["track"].fillna("")
        last = (pd.Timestamp(day) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")

        def reader(x):
            if x > last:
                return pd.DataFrame()                                  # not loaded yet at 03:00 UTC
            if x not in files:
                files[x] = csv_of(f"predictions/{x}.csv")
            return files[x]
        out = mm.maybe_apply(t, db=DB, file=meta, replace=False, reader=reader)
        if "predicted_bfsp_memory" not in out.columns:
            bad.append(day)
            continue
        m = np.log(out["predicted_bfsp_memory"] / out["predicted_bfsp"])
        m = m - m.groupby(d.loc[i, "market"]).transform("mean")
        d.loc[i, "mem"] = m
        d.loc[i, "shuffled"] = m.groupby(d.loc[i, "market"]).transform(lambda v: rng.permutation(v.to_numpy()))
        d.loc[i, "runs"] = (m.abs() > 1e-9).astype(int)
    print(f"cards read {cards} of {d['day'].nunique()} days; days the serving code did not apply: {bad or 'none'}; runners with a shift "
          f"{(d['mem'].abs() > 1e-9).mean():.3f}")
    book = lambda c: (1 / c).groupby(d["market"]).transform("sum")  # noqa: E731
    for c, n in (("mem", "p_mem"), ("shuffled", "p_shuf")):
        x = d["p"] * np.exp(d[c])
        d[n] = np.maximum(x * book(x) / book(d["p"]), 1.01)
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
        q2 = {(m, int(s)): float(p) for m, s, p in new[["market", "sel", "p_shuf"]].itertuples(index=False)}
        D2, D3, bets, old = SimpleNamespace(**vars(D)), SimpleNamespace(**vars(D)), [], ac.ReplayExchange
        ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        ps["predicted_bfsp"] = [q1.get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
        D2.preds = ps
        pz = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        pz["predicted_bfsp"] = [q2.get((str(m), int(s)), p) for m, s, p in pz[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
        D3.preds = pz
        try:
            ac.ReplayExchange = LevelExchange
            for arm, X in (("served", D), ("as_served", D2), ("placebo", D3)):
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange = old
        bets = [b for b in bets if len(b)]
        return day, pd.DataFrame(rows, columns=["day", "market", "read", "n", "ce0", "ce1"]), pd.concat(bets, ignore_index=True) if bets else None, ""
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
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(prices, days))
    for d, x, n in got:
        if n:
            print(f"-- {d}: {n}")
    d = with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True))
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
    R = pd.concat([a for _, a, _, _ in res if a is not None], ignore_index=True)
    R.to_csv(f"{OUT}/reads.csv.gz", index=False)
    print("\n2. THE CLOSING FORECAST, race cross-entropy against the BSP book x 1000, layer less served")
    for hh, x in R.groupby("read"):
        q = np.array(ratio(x["ce1"] - x["ce0"], np.ones(len(x)), x["day"])) * 1e3
        print(f"   {hh}: {len(x):,} races, {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})" + ("  THE READING: " + ("PASS" if q[2] < 0 else "FAIL") if hh == READS[0] else ""))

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
    nt, R3 = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing"), {}
    for arm in ("as_served", "placebo"):
        x = (daily[arm] - daily["served"]).to_numpy(float)
        R3[arm], last = f(x), f(x[-20:])
        eq = (daily[arm] * daily["served"].std() / daily[arm].std() - daily["served"]).to_numpy(float)
        print(f"   {arm} less served, GBP a day {R3[arm]}; last 20 days {last}; at equal sd {f(eq)}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"without the best 3 days {np.sort(x)[:-3].mean():+.2f}; DSR {overfit.dsr_check(x, nt, None)['dsr']}")
    print(f"   THE READING: the earlier pass {'STANDS' if R3['as_served'][1] > 0 and not R3['placebo'][1] > 0 else 'FALLS'}")
    pd.DataFrame(daily).to_csv(f"{OUT}/daily.csv")
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

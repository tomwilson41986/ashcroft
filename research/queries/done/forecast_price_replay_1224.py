"""forecast-price-replay-1224 (ledger, registered before its run; read-only): the replay forecast-price-live-1224's pass earned.

Two prices through the trader's own Session, ladder fills level by level, closed at the BSP after cuts, 29 Oct - 21 Dec 2026:
    layer      our price with the miss memory (model/miss_memory.py, frozen)
    layer_fc   the same corrected by the published forecast price as forecast-price-live-1224 fitted it: log(price), log(forecast /
               price) and the same in maidens, novices, juveniles and bumpers, race-centred, each day on the days before it only
Rows (prices, forecasts, BSPs) are that run's own, 51566644932. The served closing model reads both.

READING (n_rules 1): GBP a day, layer_fc less layer, 90% day interval above zero and the last 20 days of the same sign. The morning market
already holds the forecast (weight about zero beside it), so the expected answer is nothing: then the forecast is a matter for the
printed price only, never for the bets. Days from 22 Dec 2026 are never opened. A replayed price is not a fill.
"""
from __future__ import annotations

import io
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

START, SOURCE, OUT = "2026-10-29", (51566644932, "research-query", "forecast_price_live_1224/rows.csv.gz"), "out/forecast_price_replay_1224"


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


def rows():
    from research.strat100 import data_a
    for _, zf in data_a._artifact_zips(SOURCE[0], SOURCE[1], {}):
        for n in zf.namelist():
            if n.endswith(SOURCE[2]):
                return pd.read_csv(io.BytesIO(zf.read(n)), compression="gzip", dtype={"market": str})
    raise SystemExit(f"no data found: {SOURCE}")


def corrected(d):
    """forecast-price-live-1224's price correction, each day fitted on the days before it; a race with a runner lacking a forecast keeps its price."""
    d = d[d["day"] < "2026-12-22"].reset_index(drop=True)
    c = lambda v: v - v.groupby(d["market"]).transform("mean")  # noqa: E731
    lp, lf = np.log(d["p_mem"]), np.log(d["F"].where(d["F"] > 1))
    whole = lf.notna().groupby(d["market"]).transform("all")
    d["b"], d["a"] = c(lp), c((lf - lp).where(whole)).fillna(0.0)
    d["ag"] = d["a"] * d["green"]
    ran = (d["bsp"] > 1) & whole
    s = d[ran]
    s = s[s.groupby("market")["sel"].transform("size") >= 2]
    k = lambda v: v - v.groupby(s["market"]).transform("mean")  # noqa: E731
    y, X = k(np.log(s["bsp"] / s["p_mem"])), pd.DataFrame({"b": k(np.log(s["p_mem"])), "a": k(np.log(s["F"] / s["p_mem"]))})
    X["ag"] = X["a"] * s["green"]
    f = pd.Series(0.0, index=d.index)
    for day in sorted(x for x in d["day"].unique() if x >= START):
        tr = (s["day"] < day).to_numpy()
        A = X[tr].to_numpy()
        w = np.linalg.solve(A.T @ A + 50 * np.eye(3), A.T @ y[tr].to_numpy())
        te = (d["day"] == day) & whole
        f[te] = d.loc[te, ["b", "a", "ag"]].to_numpy() @ w
    x = d["p_mem"] * np.exp(f)
    book = lambda v: (1 / v).groupby(d["market"]).transform("sum")  # noqa: E731
    d["p_fc"] = np.maximum(x * book(x) / book(d["p_mem"]), 1.01)
    return d[d["day"] >= START]


def day_job(job):
    day, new = job
    try:
        D, rem, written = load(day)
        if D is None:
            return day, None, "no data found"
        bets, old = [], ac.ReplayExchange
        try:
            ac.ReplayExchange = LevelExchange
            for arm, col in (("layer", "p_mem"), ("layer_fc", "p_fc")):
                q = {(m, int(s)): float(p) for m, s, p in new[["market", "sel", col]].itertuples(index=False)}
                ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
                ps["predicted_bfsp"] = [q.get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
                X = SimpleNamespace(**vars(D))
                X.preds = ps
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange = old
        bets = [b for b in bets if len(b)]
        return day, pd.concat(bets, ignore_index=True) if bets else pd.DataFrame(), ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=5)


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    os.makedirs(OUT, exist_ok=True)
    d = corrected(rows())
    e = {c: np.abs(np.log(d[c] / d["bsp"]))[d["bsp"] > 1].mean() for c in ("p", "p_mem", "p_fc")}
    print(f"{len(d):,} runners on {d['day'].nunique()} days; error {({k: round(float(v), 4) for k, v in e.items()})} (run 51566644932 read 0.3969, 0.3896, 0.3868)")
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1))) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique())]))
    for x, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    ok = [x for x, _, n in res if not n]
    bets = pd.concat([b for _, b, _ in res if b is not None and len(b)], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily = {}
    print("\nTHE LIVE RULE, closed at the BSP after cuts")
    for a, b in bets.groupby("id"):
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        print(f"   {a}: {len(v):,} fills, GBP{v['stake'].sum() / len(ok):,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, "
              f"CLV {gbp.sum() / v['stake'].sum():+.2%}, GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    x = (daily["layer_fc"] - daily["layer"]).to_numpy(float)
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    nt = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing")
    a, last = f(x), f(x[-20:])
    print(f"   layer_fc less layer, GBP a day {a}; last 20 days {last}; ahead {int((x > 0).sum())} of {len(x)}; DSR {overfit.dsr_check(x, nt, None)['dsr']}")
    print(f"   THE READING: {'PASS' if a[1] > 0 and last[0] > 0 else 'FAIL'}\ndone in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

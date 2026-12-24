"""residual-money-check-1224 (ledger, registered before its run; read-only): is the residual member's live money information, or its curve?

residual-live-1224 passed its three readings: resid_srv less layer GBP+10.12 a day (2.72 to 17.61). Two things make that reading weaker
than it looks: the curve-only control was read on the price and the morning but never on money, and the placebo (the same inputs dealt
to other runners of the race) beat the control on the 05:16 forecast by more than the real member did. Here the three forms it did not
price in money go through the same Session on the same days, 29 Oct - 21 Dec 2026, at that run's own prices (51573577764, prices.csv.gz):

    layer       the price with the miss memory, again (must equal that run's own daily figures to the penny)
    control     the member on the price's shape alone
    placebo     the member with its inputs shuffled inside the race
    nocurve     resid_srv with the control's correction taken off: the information alone

READING (n_rules 1), against that run's resid_srv: the member's money stands if resid_srv less control, GBP a day, has its 90% day interval
above zero AND the placebo less the layer does not. Beside: nocurve less layer, and every pair from 22 Nov on (the served recipe's
neighbour). If it falls, the member is a shadow for the price only and no money is claimed. Days from 22 Dec 2026 are never opened.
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
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

START, RUN, FROM, OUT = "2026-10-29", (51573577764, "research-query"), "residual_live_1224/", "out/residual_money_check_1224"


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


def held(name, **kw):
    from research.strat100 import data_a
    for _, zf in data_a._artifact_zips(RUN[0], RUN[1], {}):
        for n in zf.namelist():
            if n.endswith(FROM + name):
                return pd.read_csv(io.BytesIO(zf.read(n)), compression="gzip" if name.endswith(".gz") else None, **kw)
    raise SystemExit(f"no data found: {FROM}{name} in run {RUN[0]}")


def prices():
    d = held("prices.csv.gz", dtype={"market": str})
    d = d[(d["day"] >= START) & (d["day"] < "2026-12-22")].reset_index(drop=True)
    x = d["p_mem"] * d["p_srv"] / d["p_ctl"]
    book = lambda v: (1 / v).groupby(d["market"]).transform("sum")  # noqa: E731
    d["p_noc"] = np.maximum(x * book(x) / book(d["p_mem"]), 1.01)
    return d


def day_job(job):
    day, new = job
    try:
        D, rem, written = load(day)
        if D is None:
            return day, None, "no data found"
        bets, old = [], ac.ReplayExchange
        try:
            ac.ReplayExchange = LevelExchange
            for arm, col in (("layer", "p_mem"), ("control", "p_ctl"), ("placebo", "p_pla"), ("nocurve", "p_noc")):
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
    d, was = prices(), held("daily.csv", index_col=0)
    ran = d["bsp"] > 1
    e = {c: round(float(np.abs(np.log(d[c] / d["bsp"]))[ran].mean()), 4) for c in ("p_mem", "p_ctl", "p_pla", "p_noc", "p_srv")}
    print(f"{len(d):,} runners on {d['day'].nunique()} days; error {e}")
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1))) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique())]))
    for x, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    ok = [x for x, _, n in res if not n]
    bets = pd.concat([b for _, b, _ in res if b is not None and len(b)], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily = {k: was[k].reindex(ok) for k in ("resid", "resid_srv")}
    print("\nTHE LIVE RULE, closed at the BSP after cuts")
    for a, b in bets.groupby("id"):
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        print(f"   {a}: {len(v):,} fills, GBP{v['stake'].sum() / len(ok):,.0f} a day, CLV {gbp.sum() / v['stake'].sum():+.2%}, GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    print(f"   the layer against that run's own, largest difference on a day GBP{(daily['layer'] - was['layer'].reindex(ok)).abs().max():.2f}")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    late, read = np.array([x >= "2026-11-22" for x in ok]), {}
    for p, q in (("resid_srv", "control"), ("placebo", "layer"), ("control", "layer"), ("nocurve", "layer"), ("resid_srv", "layer"), ("resid_srv", "placebo")):
        x = (daily[p] - daily[q]).to_numpy(float)
        read[(p, q)] = f(x)
        print(f"   {p} less {q}, GBP a day {f(x)}; last 20 days {f(x[-20:])}; from 22 Nov {f(x[late])}; ahead {int((x > 0).sum())} of {len(x)}")
    stands = read[("resid_srv", "control")][1] > 0 and read[("placebo", "layer")][1] <= 0
    print(f"   THE READING: the member's money {'STANDS' if stands else 'DOES NOT STAND'}\ndone in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

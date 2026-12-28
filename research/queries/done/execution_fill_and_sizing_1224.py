"""execution-fill-and-sizing-1224 (the lead writes the ledger line BEFORE the run; read-only): two questions on the live
rule, replayed through the trader's own Session on the recorded books, days before 22 Dec 2026 only.

A. THE HARNESS. research/arms/core.py ReplayExchange.back books a ladder order's whole fill as taken at the order's
   LIMIT price. The dearer levels it also took stay on offer and are taken again at the next minute (toy check: GBP45
   matched of GBP15 on offer in four minutes). Every ladder replay since 20 Oct 2026 runs on it, the forward test
   spread-close-forward-1222 included. Here each arm is replayed twice: ``old`` (as the harness stands) and ``lvl``
   (each level taken comes out at its own price, and the real trader's ladder fills are netted level by level).
B. SIZING, on the ``lvl`` fills:
   C   to win GBP800 at 6 h+ to the off, 400 at 3 h+, else 200 (topup-fix-1130's arm, unchanged)
   AC  C with top-ups judged on the read before our own take (topup-fix-1130's arm, unchanged)
   (K1, K2, the growth-optimal stakes, dropped before the run: the 24 Dec review found their gain needs bigger bets at
   6 to 25 than are on offer)

REGISTERED READING (n_rules 2: C and AC on the ``lvl`` fills; the ``old`` arms decide nothing):
 1. Descriptive: base old less base lvl in GBP a day, and each one's top-up CLV beside the real fills'.
 2. C / AC PROMISING if the paired GBP a day against base (lvl) has its 90% day-bootstrap interval above zero on 29 Nov - 21 Dec
    alone, the days topup-fix-1130 did not read (about a 44% chance of resolving a real GBP9.40 a day). All days beside.
 Promising = a registered forward replay from the next day on, never a live change. DSR printed two ways.

The recorder's books are Betfair's delayed key's: a price taken here is not a fill. Nothing here reaches Betfair.
"""
from __future__ import annotations

import os
import re
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402
from research.strat100 import strategies_b_live as S  # noqa: E402

FIRST, LAST = date(2026, 10, 1), date(2026, 12, 21)        # never later: 22 Dec on is a forward test's window
UNSEEN = "2026-11-29"                                       # topup-fix-1130 read 1 Oct - 28 Nov
BY_HOURS = [[6.0, 800.0], [3.0, 400.0], [0.0, 200.0]]
ARMS = {"base": {}, "C": {"over": {"target_by_hours": BY_HOURS}},
        "AC": {"over": {"topup_pretake": True, "target_by_hours": BY_HOURS}}}
OLD = ("base", "C", "AC")
# E[c^2 B/(B-1)] at 5% expected CLV by our price, 28 Dec 2024 - 27 Mar 2026 (rev/execution/sizing.py), at band medians
V_PRICE = np.array([2.4, 4.6, 8.6, 16.7, 33.8, 82.7])
V_VALUE = np.array([0.143, 0.181, 0.237, 0.351, 0.635, 1.251])
OUT = "out/execution_fill_and_sizing_1224"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def v_of(price):
    return np.exp(np.interp(np.log(price), np.log(V_PRICE), np.log(V_VALUE)))


class LevelExchange(ac.ReplayExchange):
    """ReplayExchange with each level of a ladder fill taken out at its own price."""

    def back(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0):
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        levels = list(q.back) if q is not None else []
        key = (market_id, int(selection_id), round(float(price), 2))
        before = self.data.taken.get(key, 0.0)
        f = super().back(market_id, selection_id, price, size, ref, min_fill)
        if f.status == "SUCCESS":
            self.data.taken[key] = before
            left = f.matched
            for p, s in levels:
                if p + 1e-9 < price or left <= 1e-9:
                    break
                take = min(s, left)
                self.data.taken[(market_id, int(selection_id), round(float(p), 2))] += take
                left -= take
        return f


def real_by_level(D):
    """The real trader's fills by level: the best back's size first, the rest at the ladder's limit (the ledger's
    reason names it); the harness books the whole fill at the best back."""
    out, led = defaultdict(list), D.ledger
    if led is None or not len(led):
        return out
    r = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)]
    for x in r.itertuples(index=False):
        k, t, m = (str(x.market_id), int(x.selection_id)), pd.Timestamp(x.ts), float(x.matched)
        t = (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).to_pydatetime()
        lim = re.search(r"ladder to ([\d.]+)", str(getattr(x, "reason", "")))
        top = pd.to_numeric(getattr(x, "back_size", np.nan), errors="coerce")
        a = min(m, float(top)) if lim and np.isfinite(top) else m
        out[(*k, round(float(x.best_back), 2))].append((t, a))
        if m - a > 0.005:
            out[(*k, round(float(lim.group(1)), 2))].append((t, m - a))
    return out


def install_sessions():
    rule, lay = S.session_classes()
    if rule.__name__ != "SizedArm":
        class SizedArm(rule):
            def execute(self, m, book_, d, now):
                k = self.policy.get("kelly_scale")
                if k and d.price and d.price > 1 and np.isfinite(d.edge):
                    want = k * (400.0 / 9.0) * max(d.edge, 0.0) / 0.06 * v_of(10.0) / v_of(d.price)
                    d = replace(d, target=float(min(max(want, self.cfg.stake_floor), self.cfg.limits.max_stake)))
                super().execute(m, book_, d, now)
        S._CACHE["sessions"] = (SizedArm, lay)


def day_job(day: str):
    try:
        with data_b._memo_s3():
            written = data_b._modified(f"predictions/{day}.csv")
            if written is None or written > data_b.uk_time(day, data_b.PRED_LATEST_UK):
                return day, None, "no data found: a predictions file written in time"
            raw = data_b.read_raw(day)
            if raw.empty:
                return day, None, "no data found: the raw books"
            rem = data_b.removals_of(raw)
            del raw
            D = data_b.load_replay_day(day)
            if D is None:
                return day, None, "no data found: the price file or the books"
        install_sessions()
        out, old = [], ac.ReplayExchange
        out.append(data_b.replay_day(D, {k: ARMS[k] for k in OLD}, 20000, removals=rem, t_start=written)
                   .assign(fill="old"))
        D2 = SimpleNamespace(**vars(D))
        D2.real_fills = real_by_level(D)
        try:
            ac.ReplayExchange = LevelExchange
            out.append(data_b.replay_day(D2, ARMS, 20000, removals=rem, t_start=written).assign(fill="lvl"))
        finally:
            ac.ReplayExchange = old
        led = D.ledger if D.ledger is not None else pd.DataFrame()
        if len(led):
            r = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)]
            if len(r):
                out.append(data_b._orders_to_bets(r, D, "back", rem).assign(id="REAL", fill="live"))
        out = [b for b in out if len(b)]
        return day, pd.concat(out, ignore_index=True) if out else None, ""
    except Exception:  # noqa: BLE001 -- said and left out, never filled in
        return day, None, traceback.format_exc(limit=5)


def boot(x):
    return tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(x, float), None, 10_000, 7, 0.90))


def main():
    tic, days = time.time(), [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    lim = os.environ.get("EFS_DAYS")
    days = [d for d in days if not lim or d in lim.split(",")]
    assert max(days) <= "2026-12-21"
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1))) as ex:
        res = list(ex.map(day_job, days))
    for d, b, n in res:
        if n:
            print(f"-- {d}: {n}")
    ok = [d for d, b, n in res if not n]
    bets = [b for _, b, n in res if b is not None]
    if not bets:
        print("no data found: nothing replayed")
        return
    bets = pd.concat(bets, ignore_index=True)
    bets["arm"] = bets["fill"] + ":" + bets["id"]
    os.makedirs(OUT, exist_ok=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily, rows = {}, []
    for a, b in bets.groupby("arm"):
        ds = sc.daily_series(sc.check_bets(b.drop(columns=["id", "fill", "arm"])), days=ok).reindex(ok, fill_value=0.0)
        daily[a] = ds["pnl"]
        v = b[~b["void"].astype(bool)].sort_values("ts", kind="stable")
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        first = ~v.duplicated(["race_key", "selection"])
        st = v.groupby("race_date")["stake"].sum()
        rows.append({"arm": a, "bets": len(v), "horses": int(first.sum()), "stake_a_day": v["stake"].sum() / len(ok),
                     "days_at_limit": int((st > 3950).sum()), "gbp_a_day": ds["pnl"].mean(), "sd": ds["pnl"].std(ddof=1),
                     "sharpe": sc.daily_sharpe(ds["pnl"]), "worst": ds["pnl"].min(), "clv": gbp.sum() / v["stake"].sum(),
                     "first_clv": gbp[first].sum() / v.loc[first, "stake"].sum(),
                     "topup_clv": gbp[~first].sum() / max(v.loc[~first, "stake"].sum(), 1e-9)})
    print(f"\n{len(ok)} of {len(days)} days, {ok[0]}..{ok[-1]}\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    X = pd.DataFrame(daily).reindex(ok)
    X.to_csv(f"{OUT}/daily.csv")
    print("\nA. the harness: old less lvl, GBP a day " + str({a: boot(X[f"old:{a}"] - X[f"lvl:{a}"]) for a in OLD}))
    if "live:REAL" in X:
        for f in ("old", "lvl"):
            print(f"   {f}:base less the real fills {boot(X[f'{f}:base'] - X['live:REAL'])}, "
                  f"daily correlation {X[f'{f}:base'].corr(X['live:REAL']):.2f}")
    b = X["lvl:base"]
    lines, _ = trials.parse(trials.LEDGER.read_text())
    nt = trials.count_rules(lines, "horse_racing")
    test = [a for a in ARMS if a != "base"]
    sh = [sc.daily_sharpe(X[f"lvl:{a}"] - b) for a in test]
    un = np.array([d >= UNSEEN for d in ok])
    print("\nB. against lvl:base, GBP a day (estimate, 90% low, high)")
    for a in test:
        x = X[f"lvl:{a}"]
        d, s = x - b, x * (b.std(ddof=1) / x.std(ddof=1)) - b
        spread, null = overfit.dsr_check(d, nt, sh), overfit.dsr_check(d, nt, None)
        print(f"  {a}: all {boot(d)}; 29 Nov on {boot(d[un])} ({int(un.sum())} days); last 20 {boot(d[-20:])}; "
              f"at base's sd {boot(s)}, last 20 {boot(s[-20:])}; ahead {int((d > 0).sum())} of {len(d)}; "
              f"DSR {spread['dsr']} (SR* {spread['sr_star']}, the arms' spread), {null['dsr']} (SR* {null['sr_star']}, null)")
    for a in ("C", "AC"):
        print(f"  {a} on the old fills: {boot(X[f'old:{a}'] - X['old:base'])}")
    v = bets[~bets["void"].astype(bool) & bets["fill"].eq("lvl")].copy()
    v["gbp"] = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
    v["price"] = pd.cut(v["entry_price"], [1, 3, 6, 12, 25, 50, 201])
    v["expected"] = pd.cut(v["edge"], [-1, .05, .08, .12, .2, 9])
    for c in ("price", "expected"):
        t = v.groupby(["id", c], observed=True)[["stake", "gbp"]].sum()
        print(f"\nCLV after cuts by {c}\n" + (t["gbp"] / t["stake"]).unstack(0).round(4).to_string()
              + "\nstake\n" + t["stake"].unstack(0).round(0).to_string())
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

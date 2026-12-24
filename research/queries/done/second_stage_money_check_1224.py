"""second-stage-money-check-1224 (ledger, registered before its run; read-only): is the learned second stage's money made by what it knows of the
horse, or by re-reading the two prices and betting more?

second-stage-live-1224 (run 51578005422): learned less served GBP+38.04 a day (26.13 to 50.38), at equal stakes +13.26 (1.77 to 24.97). Its first
reading FAILED as written: the placebo, which shuffles the facts and keeps the prices' shape, forecast better than the served model at 05:16, because
the shape alone does. The facts add to the shape at every read (-1.46 at 05:16), but only the forecast was read that way, never the money.

The same frozen trees (outputs/model_review_1224/second_stage/), the same days, 1 Oct to 21 Dec 2026, the trader's own Session, ladder fills level by
level, closed at the BSP after cuts. Arms run here:
    shape     the trees on the prices' shape alone
    placebo   the learned trees with the facts dealt at random inside the race (the same deal as the earlier run)
    spread    the frozen spread-aware forecast (data/models/closing_spread.json), the change already waiting for 1 March; partly in-sample
served and learned are read from the earlier run's daily totals (daily.csv); both are run again on three days and must repeat them.

n_rules 1. 90% intervals by resampling days, seed 7. THE FACTS' MONEY STANDS when all three:
    a) learned less shape, GBP a day, interval above zero;
    b) the same at equal stakes (learned's day scaled by total stakes), interval above zero;
    c) placebo less shape, interval not above zero.
Else the second stage is a re-reading of two prices, which the spread-aware form on trial to 1 March already is, and goes no further on this form.
If it stands: a forward shadow is registered. Nothing here changes the trader, closing_model_novol.json or closing_spread.json. A replayed price is not
a fill. Days from 22 Dec 2026 are never opened; the locked holdout is a horse's history only.
"""
from __future__ import annotations

import lzma
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "research", "queries", "done"))
import second_stage_live_1224 as ss  # noqa: E402
from desk import trials  # noqa: E402
from model import race_book as rb  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402
from trading import strategy  # noqa: E402

FILES, OUT, SPREAD = "outputs/model_review_1224/second_stage", "out/second_stage_money_check_1224", "data/models/closing_spread.json"
AGAIN = ("2026-10-08", "2026-11-12", "2026-12-16")
FULL_SECOND = ss.second


def booster(name):
    import lightgbm as lgb
    return lgb.Booster(model_str=lzma.open(f"{FILES}/{name}.txt.xz").read().decode())


def by_shape(q, now, price, sel, shape_only=False):
    return FULL_SECOND(q, now, price, sel, shape_only=True)


def day_job(job):
    day, new = job
    try:
        D, rem, written = ss.load(day)
        if D is None:
            return day, None, "no data found"
        ss.CUR["booster"], ss.CUR["shape"] = booster("booster"), booster("booster_shape")
        true = {int(s): v for s, v in zip(new["sel"], new[ss.FACTS].to_numpy(float))}
        rng, shuf = np.random.default_rng(1224), {}                                     # the earlier run's own deal
        for _, z in new.groupby("market"):
            shuf.update({int(s): v for s, v in zip(z["sel"], z[ss.FACTS].to_numpy(float)[rng.permutation(len(z))])})
        bets, old, plan, rule = [], ac.ReplayExchange, strategy._plan_closing_clv, data_b.RULE

        def known(live, cfg):
            ss.CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        arms = [("shape", true, True, None), ("placebo", shuf, False, None), ("spread", None, False, SPREAD)]
        if day in AGAIN:
            arms += [("served_again", None, False, None), ("learned_again", true, False, None)]
        try:
            ac.ReplayExchange, strategy._plan_closing_clv = ss.LevelExchange, known
            for arm, facts, only_shape, spread in arms:
                ss.CUR["facts"], ss.second = facts, by_shape if only_shape else FULL_SECOND
                rb.race_expected_clv = ss.ORIG if facts is None else ss.boosted
                data_b.RULE = {**rule, "closing_spread": spread} if spread else dict(rule)
                bets.append(data_b.replay_day(D, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange, strategy._plan_closing_clv, rb.race_expected_clv, data_b.RULE, ss.second = old, plan, ss.ORIG, rule, FULL_SECOND
        bets = [b for b in bets if len(b)]
        return day, pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=5)


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    os.makedirs(OUT, exist_ok=True)
    first = pd.read_csv(f"{FILES}/daily.csv", index_col=0)
    days, w = [str(d) for d in first.index], min(3, max(1, (os.cpu_count() or 2) - 1))
    assert max(days) < "2026-12-22" and len(days) == 82
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(ss.prices, days))
    d = pd.concat([x for _, x, _ in got if x is not None], ignore_index=True)
    d[ss.FACTS] = ss.live_facts(d, ss.history()).to_numpy()
    print(f"{len(d):,} priced runners on {d['day'].nunique()} days; facts made at {(time.time() - tic) / 60:.0f} min", flush=True)
    with ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique())]))
    for x, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    ok = [x for x, _, n in res if not n]
    bets = pd.concat([b for _, b, _ in res if b is not None], ignore_index=True)
    pnl, stake = {a: first.loc[ok, f"pnl_{a}"] for a in ("served", "learned")}, {a: first.loc[ok, f"stake_{a}"] for a in ("served", "learned")}
    for a, b in bets.groupby("id"):
        on = [x for x in ok if x in AGAIN] if a.endswith("_again") else ok
        v = b[~b["void"].astype(bool)]
        p = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=on).reindex(on, fill_value=0.0)["pnl"]
        s = v.groupby("race_date")["stake"].sum().reindex(on, fill_value=0.0)
        if a.endswith("_again"):
            e = a.removesuffix("_again")
            gap = (p - pnl[e].reindex(on)).abs().max()
            print(f"{e} on {len(on)} days again: largest difference GBP{gap:.2f} {'(repeats)' if gap < 0.05 else '!! DOES NOT REPEAT: read nothing below as registered'}")
            continue
        pnl[a], stake[a] = p, s
    print(f"\n{len(ok)} days")
    for a in ("served", "spread", "shape", "placebo", "learned"):
        print(f"   {a}: GBP{pnl[a].mean():+.2f} a day (sd {pnl[a].std(ddof=1):.0f}), GBP{stake[a].mean():,.0f} staked a day, {100 * pnl[a].sum() / stake[a].sum():.2f} per 100")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(z, float), None, 10_000, 7, 0.90))  # noqa: E731
    nt, r = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing"), {}
    for p, q in (("learned", "shape"), ("placebo", "shape"), ("shape", "served"), ("learned", "placebo"), ("learned", "spread"), ("spread", "served"), ("learned", "served")):
        x = pnl[p] - pnl[q]
        e = pnl[p] * stake[q].sum() / stake[p].sum() - pnl[q]
        r[(p, q)] = f(x), f(e)
        print(f"   {p} less {q}: GBP a day {f(x)}; at equal stakes {f(e)}; last 20 days {f(x.iloc[-20:])}; from 24 Oct {f(x[x.index >= '2026-10-24'])}; "
              f"from 22 Nov {f(x[x.index >= '2026-11-22'])}; ahead {int((x > 0).sum())} of {len(x)}; DSR {overfit.dsr_check(x.to_numpy(float), nt, None)['dsr']}")
    a, b, c = r[("learned", "shape")][0][1] > 0, r[("learned", "shape")][1][1] > 0, r[("placebo", "shape")][0][1] <= 0
    print(f"READING: a) {a}, b) {b}, c) {c}: THE FACTS' MONEY {'STANDS' if a and b and c else 'DOES NOT STAND'}")
    pd.concat([pd.DataFrame(pnl).add_prefix("pnl_"), pd.DataFrame(stake).add_prefix("stake_")], axis=1).to_csv(f"{OUT}/daily.csv")
    print(f"done in {(time.time() - tic) / 60:.0f} min")


assert ss.LAST + timedelta(days=1) == ss.date(2026, 12, 22)
if __name__ == "__main__":
    main()

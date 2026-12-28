"""second-stage-facts-forward-1224 (ledger, registered 24 Dec 2026 before any of its days was raced; read-only; to be run ONCE, on or after 1 Mar 2027, by
copying this file into research/queries/): the facts' part of the learned second stage (second-stage-facts-1224, form layer_facts), frozen, on unseen days.

    served   the live rule at the price served that day (from 26 Dec 2026 it carries the miss memory)
    facts    the same with q = the closing forecast x exp(g), renormalised in the race, g = the frozen learned trees less the frozen shape trees
             (outputs/model_review_1224/second_stage/), on the 19 card and history facts as the morning has them (history two days back or older)
    placebo  facts with the facts dealt at random inside the race

Racing days 26 Dec 2026 to 28 Feb 2027 with books, a price file and a predictions file written in time, through the trader's Session, ladder fills level by
level, closed at the BSP after cuts. n_rules 1, 90% intervals by resampling days, seed 7.
READING: PASS if GBP a day (facts less served) AND the same at equal stakes both have intervals above zero, placebo less served has not, and the deflated
Sharpe with every trial counted is at least 0.95 (the owner's rule); PROMISING if all but the last; else closed. A replayed price is not a fill. The trees
were fitted on 28 Dec 2024 to 27 Mar 2026 and will be nine to eleven months old: a PROMISING reading earns a refit as its own registration.
VOID if the live rule's window, bar, cap, guard or closing model changes inside the window; a change of the price model is noted (all arms read one price).
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "research", "queries", "done"))
import second_stage_facts_1224 as sf  # noqa: E402

ss, rb, ac, sc, data_b, strategy = sf.ss, sf.rb, sf.ac, sf.sc, sf.data_b, sf.strategy
ss.FIRST, ss.LAST = date(2026, 12, 26), date(2027, 2, 28)            # history() and live_facts() read them
OUT = "out/second_stage_facts_0301"


def day_job(job):
    day, new = job
    try:
        D, rem, written = ss.load(day)
        if D is None:
            return day, None, "no data found"
        sf.CUR["learned"], sf.CUR["shape"] = sf.booster("booster"), sf.booster("booster_shape")
        true = {int(s): v for s, v in zip(new["sel"], new[ss.FACTS].to_numpy(float))}
        rng, shuf = np.random.default_rng(1224), {}
        for _, z in new.groupby("market"):
            shuf.update({int(s): v for s, v in zip(z["sel"], z[ss.FACTS].to_numpy(float)[rng.permutation(len(z))])})
        bets, old, plan = [], ac.ReplayExchange, strategy._plan_closing_clv

        def known(live, cfg):
            sf.CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        try:
            ac.ReplayExchange, strategy._plan_closing_clv = ss.LevelExchange, known
            for arm, facts in (("served", None), ("facts", true), ("placebo", shuf)):
                sf.CUR["facts"] = facts
                rb.race_expected_clv = ss.ORIG if facts is None else sf.with_facts
                bets.append(data_b.replay_day(D, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange, strategy._plan_closing_clv, rb.race_expected_clv = old, plan, ss.ORIG
        bets = [b for b in bets if len(b)]
        return day, pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=5)


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    assert date.today() > ss.LAST, f"read once, after {ss.LAST}"
    os.makedirs(OUT, exist_ok=True)
    days, w = [(ss.FIRST + timedelta(n)).isoformat() for n in range((ss.LAST - ss.FIRST).days + 1)], min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(ss.prices, days))
    for d, _, n in got:
        if n:
            print(f"-- {d}: {n}")
    d = pd.concat([x for _, x, _ in got if x is not None], ignore_index=True)
    d[ss.FACTS] = ss.live_facts(d, ss.history()).to_numpy()
    with ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique())]))
    for x, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    ok, bets = [x for x, _, n in res if not n], pd.concat([b for _, b, _ in res if b is not None], ignore_index=True)
    pnl, stake = {}, {}
    for a, b in bets.groupby("id"):
        v = b[~b["void"].astype(bool)]
        pnl[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)["pnl"]
        stake[a] = v.groupby("race_date")["stake"].sum().reindex(ok, fill_value=0.0)
        clv = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        print(f"   {a}: {len(ok)} days, GBP{pnl[a].mean():+.2f} a day (sd {pnl[a].std(ddof=1):.0f}), GBP{stake[a].mean():,.0f} staked a day, expected "
              f"{np.average(v['edge'], weights=v['stake']):+.2%}, CLV {clv.sum() / v['stake'].sum():+.2%}")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(z, float), None, 10_000, 7, 0.90))  # noqa: E731
    nt, r = sf.trials.count_rules(sf.trials.parse(sf.trials.LEDGER.read_text())[0], "horse_racing"), {}
    for p in ("facts", "placebo"):
        x = pnl[p] - pnl["served"]
        e = pnl[p] * stake["served"].sum() / stake[p].sum() - pnl["served"]
        r[p] = f(x), f(e), float(sf.overfit.dsr_check(x.to_numpy(float), nt, None)["dsr"])
        print(f"   {p} less served: GBP a day {r[p][0]}; at equal stakes {r[p][1]}; last 20 days {f(x.iloc[-20:])}; ahead {int((x > 0).sum())} of {len(x)}; DSR {r[p][2]:.3f}")
    good = r["facts"][0][1] > 0 and r["facts"][1][1] > 0 and r["placebo"][0][1] <= 0
    print(f"READING: {'PASS' if good and r['facts'][2] >= .95 else 'PROMISING' if good else 'CLOSED'}")
    pd.concat([pd.DataFrame(pnl).add_prefix("pnl_"), pd.DataFrame(stake).add_prefix("stake_")], axis=1).to_csv(f"{OUT}/daily.csv")
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

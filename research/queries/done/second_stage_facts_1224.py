"""second-stage-facts-1224 (ledger, registered before its run; read-only): the learned second stage without its reading of the prices, on the price now
served.

second-stage-money-check-1224: the trees that know the horse beat the same trees on the prices alone by GBP52.61 a day (41.56 to 63.68), and the
prices' part by itself LOSES GBP14.57 a day (-22.50 to -6.50) against the live rule: it was fitted on morning average prices and is wrong for the thin
05:16 book. So the part to keep is what the facts add:

    g = f_learned(prices' shape, facts) - f_shape(prices' shape)          the two frozen sets of trees, nothing refitted
    q = the closing forecast x exp(g), renormalised in the race

From 26 December our price carries the miss memory, so that is the price read here. 29 October to 21 December 2026 (54 days), the trader's own Session,
ladder fills level by level, closed at the BSP after cuts:
    layer                 the live rule from 26 Dec: the memory's price, the served closing model          (earlier runs' daily totals)
    layer_facts           the same with g
    layer_spread          the memory's price, the frozen spread-aware forecast (on trial to 1 March)       (earlier runs' daily totals)
    layer_spread_facts    the same with g
    layer_placebo         layer_facts with the facts dealt at random inside the race
Beside, 1 October to 21 December (82 days): served_facts, the price served then with g, against the live rule. layer and layer_spread are run again on
three days and must repeat their totals.

n_rules 2. 90% intervals by resampling days, seed 7. Each PASSES when its GBP a day AND its money at equal stakes both have intervals above zero:
    R1  layer_facts less layer                 R2  layer_spread_facts less layer_spread
and layer_placebo less layer is not above zero. The form to freeze for a forward test read once on or after 1 March 2027: layer_spread_facts if R2
passes and it is not worse than layer_facts at equal stakes, else layer_facts if R1 passes, else none. The deflated Sharpe is printed against layer; 0.95
is the owner's bar. These days have been read before and the trees are six to nine months old on them: support, not confirmation. Nothing here changes
the trader, closing_model_novol.json or closing_spread.json. A replayed price is not a fill. Days from 22 December 2026 are never opened.
"""
from __future__ import annotations

import lzma
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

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

FILES, OUT, SPREAD = "outputs/model_review_1224/second_stage", "out/second_stage_facts_1224", "data/models/closing_spread.json"
AGAIN, START = ("2026-11-03", "2026-11-26", "2026-12-16"), "2026-10-29"
ORIG_SPREAD = rb.race_expected_clv_spread
CUR = {"facts": None, "sel": None, "learned": None, "shape": None}


def booster(name):
    import lightgbm as lgb
    return lgb.Booster(model_str=lzma.open(f"{FILES}/{name}.txt.xz").read().decode())


def g(now, price) -> np.ndarray:
    """What the facts add to the log share of every runner of one race, the prices' own reading taken off."""
    s = ss.shape(np.zeros(len(now), int), now, price).to_numpy(float)
    empty = np.full(len(ss.FACTS), np.nan)
    x = np.column_stack([s, np.array([CUR["facts"].get(int(i), empty) for i in CUR["sel"]])])
    return CUR["learned"].predict(x, raw_score=True, num_threads=1) - CUR["shape"].predict(s, raw_score=True, num_threads=1)


def renorm(u):
    return np.exp(rb.group_log_softmax(u, np.zeros(len(u), int)))


def with_facts(back, lay, model_price, matched, model, n_draws=50000, rng=None, market=None):
    """race_book.race_expected_clv with g in the forecast; nothing else changes."""
    back = np.asarray(back, float)
    now = rb.market_now(back, lay) if market is None else np.asarray(market, float)
    inputs = rb.closing_inputs(pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": np.asarray(model_price, float), "morning_vol": np.asarray(matched, float)}))
    q = renorm(np.log(model.predict(inputs, np.zeros(len(now), int))) + g(now, model_price))
    inv = rb.closing_draws(q, model.sigma(inputs), book=model.book, n_draws=n_draws, rng=np.random.default_rng(0) if rng is None else rng).mean(axis=0)
    return back * inv - 1.0, 1.0 / inv


def spread_with_facts(back, lay, model_price, market, beta):
    """race_book.race_expected_clv_spread with g in the forecast."""
    market = np.asarray(market, float)
    q = renorm(rb.spread_inputs(back, lay, model_price, market) @ np.asarray(beta, float) + g(market, model_price))
    return np.asarray(back, float) * q - 1.0, 1.0 / q


def day_job(job):
    day, new = job
    try:
        D, rem, written = ss.load(day)
        if D is None:
            return day, None, "no data found"
        CUR["learned"], CUR["shape"] = booster("booster"), booster("booster_shape")
        true = {int(s): v for s, v in zip(new["sel"], new[ss.FACTS].to_numpy(float))}
        rng, shuf = np.random.default_rng(1224), {}
        for _, z in new.groupby("market"):
            shuf.update({int(s): v for s, v in zip(z["sel"], z[ss.FACTS].to_numpy(float)[rng.permutation(len(z))])})
        mem = {(str(m), int(s)): float(p) for m, s, p in new[["market", "sel", "p_mem"]].itertuples(index=False)}
        ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        ps["predicted_bfsp"] = [mem.get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
        L = SimpleNamespace(**vars(D))
        L.preds = ps
        arms = [("served_facts", D, true, None)]
        if day >= START:
            arms += [("layer_facts", L, true, None), ("layer_spread_facts", L, true, SPREAD), ("layer_placebo", L, shuf, None)]
        if day in AGAIN:
            arms += [("layer_again", L, None, None), ("layer_spread_again", L, None, SPREAD)]
        bets, old, plan, rule = [], ac.ReplayExchange, strategy._plan_closing_clv, data_b.RULE

        def known(live, cfg):
            CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        try:
            ac.ReplayExchange, strategy._plan_closing_clv = ss.LevelExchange, known
            for arm, X, facts, spread in arms:
                CUR["facts"] = facts
                rb.race_expected_clv = ss.ORIG if facts is None else with_facts
                rb.race_expected_clv_spread = ORIG_SPREAD if facts is None else spread_with_facts
                data_b.RULE = {**rule, "closing_spread": spread} if spread else dict(rule)
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange, strategy._plan_closing_clv, data_b.RULE = old, plan, rule
            rb.race_expected_clv, rb.race_expected_clv_spread = ss.ORIG, ORIG_SPREAD
        bets = [b for b in bets if len(b)]
        return day, pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=5)


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    os.makedirs(OUT, exist_ok=True)
    first = pd.read_csv(f"{FILES}/daily_all.csv", index_col=0)
    days, w = [str(d) for d in first.index], min(3, max(1, (os.cpu_count() or 2) - 1))
    assert max(days) < "2026-12-22" and len(days) == 82
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(ss.prices, days))
    d = ss.with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True), ss.COEF)
    d[ss.FACTS] = ss.live_facts(d, ss.history()).to_numpy()
    print(f"{len(d):,} priced runners on {d['day'].nunique()} days; facts made at {(time.time() - tic) / 60:.0f} min", flush=True)
    with ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique())]))
    for x, _, n in res:
        if n:
            print(f"-- {x}: {n}")
    ok = [x for x, _, n in res if not n]
    bets = pd.concat([b for _, b, _ in res if b is not None], ignore_index=True)
    pnl = {a: first.loc[ok, f"pnl_{a}"].dropna() for a in ("served", "learned", "layer", "layer_learned", "layer_spread")}
    stake = {a: first.loc[pnl[a].index, f"stake_{a}"] for a in pnl}
    exp = {}
    for a, b in bets.groupby("id"):
        on = [x for x in ok if x in AGAIN] if a.endswith("_again") else [x for x in ok if x >= START] if a.startswith("layer") else ok
        v = b[~b["void"].astype(bool)]
        p = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=on).reindex(on, fill_value=0.0)["pnl"]
        if a.endswith("_again"):
            gap = (p - pnl[a.removesuffix("_again")].reindex(on)).abs().max()
            print(f"{a.removesuffix('_again')} on {len(on)} days again: largest difference GBP{gap:.2f} {'(repeats)' if gap < 0.05 else '!! DOES NOT REPEAT: read nothing below as registered'}")
            continue
        clv = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        pnl[a], stake[a], exp[a] = p, v.groupby("race_date")["stake"].sum().reindex(on, fill_value=0.0), (np.average(v["edge"], weights=v["stake"]), clv.sum() / v["stake"].sum())
    print(f"\n{len(ok)} days")
    for a in ("served", "learned", "served_facts", "layer", "layer_learned", "layer_facts", "layer_placebo", "layer_spread", "layer_spread_facts"):
        e = f"; expected {exp[a][0]:+.2%}, got {exp[a][1]:+.2%}" if a in exp else ""
        print(f"   {a}: {len(pnl[a])} days, GBP{pnl[a].mean():+.2f} a day (sd {pnl[a].std(ddof=1):.0f}), GBP{stake[a].mean():,.0f} staked a day, {100 * pnl[a].sum() / stake[a].sum():.2f} per 100{e}")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(z, float), None, 10_000, 7, 0.90))  # noqa: E731
    nt, r = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing"), {}
    for p, q in (("layer_facts", "layer"), ("layer_spread_facts", "layer_spread"), ("layer_placebo", "layer"), ("layer_spread_facts", "layer"), ("layer_spread_facts", "layer_facts"),
                 ("layer_facts", "layer_learned"), ("layer_spread", "layer"), ("served_facts", "served"), ("served_facts", "learned")):
        i = pnl[p].index.intersection(pnl[q].index)
        x, sp, sq = (pnl[p] - pnl[q]).loc[i], stake[p].loc[i].sum(), stake[q].loc[i].sum()
        e, k = pnl[p].loc[i] * sq / sp - pnl[q].loc[i], pnl[q].loc[i].std() / pnl[p].loc[i].std()
        r[(p, q)] = f(x), f(e)
        print(f"   {p} less {q}: GBP a day {f(x)}; at equal stakes {f(e)}; at equal risk {f(pnl[p].loc[i] * k - pnl[q].loc[i])}; last 20 days {f(x.iloc[-20:])}; "
              f"from 22 Nov {f(x[x.index >= '2026-11-22'])}; ahead {int((x > 0).sum())} of {len(x)}; DSR {overfit.dsr_check(x.to_numpy(float), nt, None)['dsr']}")
    good = {k: r[k][0][1] > 0 and r[k][1][1] > 0 for k in (("layer_facts", "layer"), ("layer_spread_facts", "layer_spread"))}
    clean = r[("layer_placebo", "layer")][0][1] <= 0
    r1, r2 = (v and clean for v in good.values())
    form = "layer_spread_facts" if r2 and r[("layer_spread_facts", "layer_facts")][1][0] >= 0 else "layer_facts" if r1 else "none"
    print(f"READING: R1 {'PASS' if r1 else 'FAIL'}, R2 {'PASS' if r2 else 'FAIL'} (placebo {'not above zero' if clean else 'ABOVE ZERO'}); the form to freeze: {form}")
    pd.concat([pd.DataFrame(pnl).add_prefix("pnl_"), pd.DataFrame(stake).add_prefix("stake_")], axis=1).to_csv(f"{OUT}/daily.csv")
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

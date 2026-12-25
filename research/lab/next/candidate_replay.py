"""candidate_replay (ledger candidate-live-1225, registered before its run): tonight's candidate on the books the trader really saw, 29 October to
21 December 2026, through the trader's own Session, ladder fills level by level, closed at the BSP after cuts. Read once.

    served     the price served that morning (older blends to 21 November, the gate from 22 November; the all-weather correction from 8 December)
    memory     with the miss memory exactly as served from 26 December (memory-as-served-1224's code). THE BASE
    cand       the candidate: the boosters of CAND, fitted once to 27 March 2026 (done/live_prices.py, blind), joined by weights learnt on the folds, with the
               memory of its own misses two days old; no rider in it, for the results know who rode
    twin       today's way of learning and the features served, the same rounds and training days, with the memory of its own misses: what the candidate
               gains on it is not the training date
    memory_g   the memory's price, and the market blend's features' part as one weighted sum (stage2_sum, frozen to 27 March 2026) in the trader's forecast
    cand_g     the same sum on the candidate's price
A runner without a price from the candidate (withdrawn, unmatched) keeps the memory's price and the others share the rest of the book; without a number it
stays where the market has it. The live rows' features are the results table's and not the 03:00 card's (residual-member-parity-1224: card less table -0.0005
of error on 118 features; the newer blocks were not looked at). The candidate has not seen a race since 27 March 2026: the served models had.

The four jobs write each day's prices, forecasts and bets and print no reading; read() joins them, once:  python research/lab/done/candidate_replay.py <folder>
"""
# needs: db
# needs: books
# live: yes
# parts: a b c d
import glob
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research.lab import core, leftover as lo, pool, score  # noqa: E402

for _ in ("research/queries/done", "research/queries"):
    sys.path.insert(0, str(core.ROOT / _))
import leftover_live_1224 as ll  # noqa: E402
import second_stage_facts_1224 as sf  # noqa: E402

mas, mm, ac, rb, data_b, strategy, sc = ll.mas, ll.mm, ll.ac, ll.rb, ll.data_b, sf.strategy, ll.sc
LEDGER_TAG, START, LAST, READS = "candidate-live-1225", "2026-10-29", "2026-12-21", ("05:16", "08:00")
LIVE_RUN = 51692347562
CAND = {"main": ("live_prices_m", "long_race_lin", 51690303444)}                     # member: its live file, its tag on the folds, that run
TWIN = {"twin": ("live_prices_t", "gate_fxhm", 0)}                                   # its misses before 28 March: the served gate's, the same way of learning
FORMS = {}                                                                          # {"g": the text file of the frozen sum on the memory's price, "c": on the candidate's}
ARMS = {"served": ("p", None), "memory": ("p_mem", None), "cand": ("p_cand", None), "twin": ("p_twin", None)}
if FORMS:
    ARMS |= {"memory_g": ("p_mem", "g"), "cand_g": ("p_cand", "c")}


def part_of(days, k) -> list:
    return [x for i, x in enumerate(days) if i % 4 == "abcd".index(k)]               # every fourth day, so that each job has every month


# ---------------------------------------------------------------------------------------------- the candidate's prices
def priced(lab, members, live) -> np.ndarray:
    """The joined price with the memory of its own misses, a log share over the lab's rows (live rows only; NaN elsewhere)."""
    from research.lab import candidate as cand
    U = []
    for name, (tag, fold_tag, run) in members.items():
        u = cand.price(lab, fold_tag, [run])
        new = cand.place(lab, [core._lab_csv(LIVE_RUN, tag, os.environ.get("LAB_EARLIER_DIR"), True).astype({k: str for k in core.KEY})], name)
        U.append(np.where(lab.fold == -2, new, np.where(lab.fold >= 0, u, np.nan)))
    ok = np.logical_and.reduce([np.isfinite(u) for u in U])
    rows = np.flatnonzero(ok & (np.bincount(lab.race, ~ok, lab.R) == 0)[lab.race])
    c = {"pool": "pos", "layer": None, "last": None}
    raw = cand.walk(lab, c, rows, np.column_stack(U)[rows], np.where(lab.fold[rows] == -2, cand.NEW, lab.fold[rows]))
    core.say(f"   {', '.join(members)}: {len(rows):,} rows; weights {({k: np.round(w, 2).tolist() for k, w in raw['w'].get('pool', {}).items() if k == cand.NEW})}")
    M = pool.Memory(lab.meta.iloc[rows].drop(columns="jockey", errors="ignore").reset_index(drop=True), lag=2)
    out = np.full(lab.n, np.nan)
    out[rows] = M.on(raw["raw"])
    core.say(f"   the memory reads {', '.join(M.coef)}; mean |shift| on the live rows {np.abs(M.shift[lab.fold[rows] == -2]).mean():.4f}")
    return np.where(lab.fold == -2, out, np.nan)


def joined(d, lab, live, cols: dict) -> pd.DataFrame:
    """Each priced runner with its lab row's columns, by day and horse; one declared here and run in another race has none."""
    t = lab.meta.iloc[live]
    n = pd.DataFrame({"day": t["race_date"].to_numpy(), "k": t["horse_name"].map(mm.horse_key).to_numpy(), "race": lab.race[live], **{c: x[live] for c, x in cols.items()}})
    n = n[~n.duplicated(["day", "k"], keep=False)]
    x = d[["day", "k", "market", "bsp"]].merge(n, on=["day", "k"], how="left")
    main = x.dropna(subset="race").groupby("market")["race"].agg(lambda v: v.mode().iloc[0])
    stray = (x["race"].notna() & (x["race"] != x["market"].map(main))).to_numpy()
    x.loc[stray, list(cols)] = np.nan
    has, ran = x[list(cols)].notna().all(axis=1).to_numpy(), (d["bsp"] > 1).to_numpy()
    core.say(f"joined: {has.sum():,} of {len(d):,} priced runners; of the {ran.sum():,} that ran {has[ran].mean():.4f}, of the {(~ran).sum():,} that did not "
             f"{has[~ran].mean() if (~ran).any() else 0:.4f}; {int(stray.sum())} strays")
    if has[ran].mean() < .9 or stray.sum() > .01 * len(d):
        raise SystemExit("the lab's runners do not join the served ones: nothing was priced")
    return x.assign(has=has)


# ---------------------------------------------------------------------------------------------- a day
def numbers(now, price) -> np.ndarray:
    """The features' part of the forecast for the runners asked, one without a number held at the market's share."""
    v = np.array([sf.CUR["facts"].get(int(i), np.nan) for i in sf.CUR["sel"]], float)
    has = np.isfinite(v)
    if not has.all():
        v[~has] = np.log(np.average(np.exp(v[has]), weights=1 / np.asarray(now, float)[has])) if has.any() else 0.0
    return v


def day_job(job):
    import logging
    day, new, arms = job
    logging.disable(logging.INFO)
    try:
        D, rem, written = mas.load(day)
        if D is None:
            return day, None, None, "no data found"
        sf.g, orig, model, rows = numbers, rb.race_expected_clv, rb.load_closing_model(mas.MODEL), []
        keys = list(new[["market", "sel"]].itertuples(index=False, name=None))
        price = {c: {(str(m), int(s)): float(p) for (m, s), p in zip(keys, new[c])} for c in {c for c, _ in arms.values()}}
        num = {g: {int(s): float(v) for (_, s), v in zip(keys, new["n_" + g]) if np.isfinite(v)} for g in {g for _, g in arms.values() if g}}
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                at = datetime(D.day.year, D.day.month, D.day.day, *map(int, hh.split(":")), tzinfo=mas.UK).astimezone(timezone.utc)
                z = [b for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                r = [(s, v) for s, v in z[0].runners.items() if v.status == "ACTIVE"] if z else []
                bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
                ran = bsp > 1
                if ran.sum() < 2 or any(not v.back or (m.market_id, s) not in price["p_mem"] for s, v in r):
                    continue
                now, tgt, out = rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r]), 1 / bsp[ran], []
                sf.CUR["sel"] = [int(s) for s, _ in r]
                for c, g in arms.values():
                    f = pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": [price[c][(m.market_id, s)] for s, _ in r], "morning_vol": 0.0})
                    e = model.predict(rb.closing_inputs(f), np.zeros(len(r), int))
                    if g:
                        sf.CUR["facts"] = num[g]
                        e = sf.renorm(np.log(e) + numbers(now, None))
                    out.append(float(-(tgt / tgt.sum() * np.log(e[ran] / e[ran].sum())).sum()))
                rows.append((day, m.market_id, hh, *out))
        bets, old, plan = [], ac.ReplayExchange, strategy._plan_closing_clv

        def known(live, cfg):
            sf.CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        try:
            ac.ReplayExchange, strategy._plan_closing_clv = mas.LevelExchange, known
            for a, (c, g) in arms.items():
                X = SimpleNamespace(**vars(D))
                X.preds = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
                X.preds["predicted_bfsp"] = [price[c].get((str(m), int(s)), p) for m, s, p in X.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
                sf.CUR["facts"], rb.race_expected_clv = num.get(g), sf.with_facts if g else orig
                bets.append(data_b.replay_day(X, {a: {}}, ll.DRAWS, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange, strategy._plan_closing_clv, rb.race_expected_clv = old, plan, orig
        bets = [b for b in bets if len(b)]
        return day, pd.DataFrame(rows, columns=["day", "market", "read", *arms]), pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, None, traceback.format_exc(limit=6)


def run(lab):
    lo.registered(LEDGER_TAG, arms=list(ARMS))                                          # one read: refused when not registered so, or read already
    k, tic = os.environ["LAB_FOLD"], time.time()
    days = [x.strftime("%Y-%m-%d") for x in pd.date_range(START, LAST)]
    assert len(days) == 54 and LAST < "2026-12-22", "days from 22 Dec 2026 belong to registered forward tests"
    mine, (_, live) = part_of(days, k), lab.live_rows()
    cols = {"cand": priced(lab, CAND, live), "twin": priced(lab, TWIN, live)}
    for g, f in FORMS.items():
        cols[f"n_{g}"] = np.full(lab.n, np.nan)
        cols[f"n_{g}"][live] = lo.number(lab, live, pd.read_csv(core.ROOT / f))
    code = pd.Series(lab.meta["code"].to_numpy(), index=lab.race).groupby(level=0).first()
    del lab._x
    mas.OUT = str(core.out_dir())
    ctx = multiprocessing.get_context("spawn")
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        got = list(ex.map(mas.prices, mine))
    if bad := {x: n for x, y, n in got if y is None}:
        raise SystemExit(f"nothing was priced: {bad}")
    d = mas.with_memory(pd.concat([x for _, x, _ in got], ignore_index=True))
    d = d.sort_values(["day", "market", "sel"], kind="stable").reset_index(drop=True)
    x = joined(d, lab, live, cols)
    d["placing"] = d[["day", "k"]].merge(lab.meta.iloc[live][["race_date", "horse_name", "placing"]].assign(k=lambda t: t["horse_name"].map(mm.horse_key)).rename(
        columns={"race_date": "day"}).drop_duplicates(["day", "k"]), on=["day", "k"], how="left")["placing"].to_numpy()
    d["has"], d["code"] = x["has"].to_numpy(), d["market"].map(x.dropna(subset="race").groupby("market")["race"].agg(lambda v: v.mode().iloc[0]).map(code))
    for a in ("cand", "twin"):
        shift = -x[a].to_numpy(float) - np.log(d["p_mem"].to_numpy())                    # its log price less the base's, up to a number a race
        d[f"p_{a}"] = ll.moved(d, d["p_mem"].to_numpy(), np.where(d["has"], shift, 0.0), d["has"].to_numpy())
    for g in FORMS:
        d[f"n_{g}"] = x[f"n_{g}"].to_numpy(float)
    keep = ["day", "market", "sel", "k", "bsp", "result", "placing", "has", "code", *dict.fromkeys(c for c, _ in ARMS.values()), *[f"n_{g}" for g in FORMS]]
    d[keep].to_csv(core.out_dir() / f"candidate_replay_{k}.csv", index=False)
    jobs = [(day, d[d["day"] == day], ARMS) for day in mine]
    F, B = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        for day, f, b, note in ex.map(day_job, jobs):
            core.say(f"   {day}: {note or 'done'} [{(time.time() - tic) / 60:.0f} min]")
            if note:
                raise SystemExit(f"{day} was not replayed: no reading")
            F.append(f)
            B += [b] if b is not None else []
    pd.concat(F).to_csv(core.out_dir() / f"candidate_forecast_{k}.csv", index=False)
    pd.concat(B, ignore_index=True).to_csv(core.out_dir() / f"candidate_bets_{k}.csv", index=False)


# ---------------------------------------------------------------------------------------------- the reading, once
def read(folder):
    lo.registered(LEDGER_TAG, arms=list(ARMS))
    get = lambda n: pd.concat([pd.read_csv(f, dtype={"market": str, "market_id": str, "race_key": str}) for f in sorted(glob.glob(f"{folder}/**/candidate_{n}_[abcd].csv", recursive=True))], ignore_index=True)  # noqa: E731
    d, F, B = get("replay"), get("forecast"), get("bets")
    days = sorted(d["day"].unique())
    if len(days) != 54 or d.duplicated(["market", "sel"]).any():
        raise SystemExit(f"{len(days)} of 54 days, or a runner twice: no reading")
    s = d[d["bsp"] > 1]
    s = s[s.groupby("market")["bsp"].transform("size") > 1].sort_values(["day", "market", "sel"]).reset_index(drop=True)
    n = s.groupby("market")["bsp"].transform("size")
    meta = s.assign(race=pd.factorize(s["market"])[0], bfsp=s["bsp"], won=s["result"].eq("WINNER"), code=s["code"].fillna("unknown"), n=n, race_date=s["day"])
    R = score.Races(SimpleNamespace(meta=meta, fold=np.zeros(len(s), int)), np.arange(len(s)))
    day, of = pd.factorize(s["day"])[0], np.zeros(R.G, int)
    of[R.g] = day
    R.W = np.stack([np.bincount(i, minlength=len(days)) for i in np.random.default_rng(7).integers(0, len(days), (10_000, len(days)))]).astype(float)[:, of]
    P = {c: R.stats(R.soft(-np.log(s[c].to_numpy()))) for c in dict.fromkeys(c for c, _ in ARMS.values())}
    print(f"1. THE PRICE, {len(s):,} runners that ran, {R.G:,} races, {len(days)} days (days resampled)")
    for c, x in P.items():
        v = R.level(x)
        print(f"   {c:8s} error {v['error']:.4f}  race cross-entropy to the BSP x1000 {v['ce']:.2f}  Brier skill {v['brier_skill']:+.4f}  concordance {v['concordance']:.4f}")
    r1 = {}
    for a, b in (("p_cand", "p_mem"), ("p_cand", "p_twin"), ("p_twin", "p_mem"), ("p_mem", "p")):
        x = r1[a, b] = R.paired(P[a], P[b])
        print(f"   {a} less {b}: error {pool._iv(x['error'])}; CE {pool._iv(x['ce'], '+.2f')}; Brier skill {pool._iv(x['brier_skill'], '+.5f')}; concordance {pool._iv(x['concordance'])}")
        for cut in ((s["code"].fillna("unknown")), pd.cut(s["p_mem"], ll.BANDS, labels=ll.NAMES, right=False).astype(str), s["day"].str[:7]):
            print("       " + " | ".join(f"{k} ({q.sum():,}) {e[0]:+.4f}{'*' if e[1] * e[2] > 0 else ''}" for k in sorted(cut.unique()) if (q := cut.eq(k)).any() for e in [R.within(P[a], P[b], q.to_numpy())[0]]))
    print("\n2. THE TRADER'S FORECAST, race cross-entropy to the BSP book x 1000")
    for a in ARMS:
        if a != "memory":
            print(f"   {a} less memory: " + "; ".join(f"{hh}, {len(x):,} races {ll.iv(np.array(mas.ratio(x[a] - x['memory'], np.ones(len(x)), x['day'])) * 1e3, '+.3f')}" for hh, x in F.groupby("read")))
    print("\n3. THE LIVE RULE on the recorded books, closed at the BSP after cuts")
    daily, stake, f = {}, {}, lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))
    for a in ARMS:
        b = B[B["id"] == a]
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=days).reindex(days, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        got = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        stake[a] = v["stake"].sum() / len(days)
        print(f"   {a}: {len(v):,} fills, GBP{stake[a]:,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, got {got.sum() / v['stake'].sum():+.2%}, "
              f"GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    pd.DataFrame(daily).to_csv(f"{folder}/candidate_daily.csv")
    nt, up = ll.trials.count_rules(ll.trials.parse(ll.trials.LEDGER.read_text())[0], "horse_racing"), {}
    for a, b in [(a, "memory") for a in ARMS if a != "memory"] + [(a, b) for a, b in (("cand", "twin"), ("cand", "served"), ("cand_g", "cand"), ("cand_g", "memory_g"), ("cand_g", "served")) if a in ARMS and b in ARMS]:
        x, eq = (daily[a] - daily[b]).to_numpy(float), (daily[a] * stake[b] / stake[a] - daily[b]).to_numpy(float)
        up[a, b] = f(x), f(eq)
        late = x[np.array(days) >= ll.MODEL_FROM]
        print(f"   {a} less {b}, GBP a day {up[a, b][0]}; at equal stakes {up[a, b][1]}; last 20 days {f(x[-20:])}; from 22 Nov {f(late)}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"without the best 3 days {np.sort(x)[:-3].mean():+.2f}; DSR {ll.overfit.dsr_check(x, nt, None)['dsr']} ({nt:,} trials)")
    return r1, up


if __name__ == "__main__" and len(sys.argv) > 1:
    read(sys.argv[1])
elif __name__ == "__main__":                                                          # a spawned worker imports this file again
    core.main(run)

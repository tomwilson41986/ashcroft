"""candidate_replay (ledger candidate-live-1225, registered before its run): tonight's candidate on the books the trader really saw, 29 October to
21 December 2026, through the trader's own Session, ladder fills level by level, closed at the BSP after cuts. Read once.

    memory     the price served that morning with the miss memory exactly as served from 26 December (memory-as-served-1224's code). THE BASE
    cand       the candidate: the boosters of CAND, fitted once to 27 March 2026 (done/live_prices.py, blind), joined by weights learnt on the folds, with LAYER
               (the sequence layer, trees and nets as they passed, taught by its own out-of-sample misses; or the miss memory of its own misses) on it
    twin       today's way of learning and the features served, the same rounds and training days, and the same layer: what the candidate gains on it is not
               the training date and not the layer
    memory_g   the memory's price, and the market blend's features' part as one weighted sum (lab-stage2-sum-1225's g24 with
               its penalty chosen over all the months held out, cand_sum's "live", frozen to 27 March 2026) in the
               trader's forecast
    seq_g      the same sum on the price with the sequence layer that passed (seq-layer-live-1224, its own prices): no booster retrained
    cand_g     the candidate's own sum on the candidate's price
    seq_s      the price with the sequence layer that passed, moved by the frozen sum that passed (leftover-live-1224's all_old, one number a runner): both put on
               today's boosters, nothing retrained
Not replayed again but read beside, from their own daily totals: served and seq (seq-layer-live-1224), and sum, the memory's price moved by all_old
(leftover-live-1224: GBP+53.81 a day over the memory, the one to beat). The memory must repeat its own there within GBP1 on every day.

A runner without a price from the candidate (withdrawn, unmatched) is taken at the served price, its part of the race's book kept, and the layer goes on it as on
the others; without a number it stays where the market has it. As in the test it follows, riders are the morning card's and misses two days old or older, and the runs of 28 March to
30 September 2026 are a horse's history only. The live rows' features are the results table's and not the 03:00 card's (residual-member-parity-1224: card less
table -0.0005 of error on 118 features; the newer blocks were not looked at). The candidate has not learnt from a race since 27 March 2026: the served
models had.

PASS, money, one rule each of cand, memory_g, seq_g, cand_g and seq_s: less the memory, GBP a day above zero as staked and at equal stakes, 90% day intervals, the memory
repeating. Price, cand: less the memory at least 0.0007 lower in error, interval below zero, Brier skill not resolved worse. What a retrained model is
worth over today's with the sum on it is cand less sum and cand_g less sum; over the layer alone cand less seq; over a refit cand less twin. The trees and the sums read the results table's rider, field, going and the day before's results:
the races where every runner has its price and the morning's rider are read apart. The candidate's layer knows our misses since 30 September 2023; the base's
memory starts on 1 October 2026, as served.

The four jobs write each day's prices, forecasts and bets and print no reading; read() joins them, once:  python research/lab/done/candidate_replay.py <folder>
"""
# needs: db
# pip: torch==2.16.0
# needs: books
# live: yes
# parts: a b c d
import glob
import io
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
import seq_layer_live_1224 as sq  # noqa: E402  (its have_torch installs torch for the layer's fit)

mas, mm, ac, rb, data_b, strategy, sc = ll.mas, ll.mm, ll.ac, ll.rb, ll.data_b, sf.strategy, ll.sc
LEDGER_TAG, START, LAST, READS = "candidate-live-1225", "2026-10-29", "2026-12-21", ("05:16", "08:00")
SEQ_RUN, SUM_RUN = 51678136208, 51686241102
CAND = {"main": ("live_prices_m", 51692347562, "long_race_lin", 51690303444), "ce": ("live_prices_c", 51692347562, "long_ce", 51684933880)}
                                                                                     # member: its live file and that run, its tag on the folds and that run
TWIN = {"twin": ("live_prices_t", 51692347562, "gate_fxhm", 0)}                                   # its misses before 28 March: the served gate's, the same way of learning
LAYER = "seq"                                                                        # or "memory"
SECOND = "outputs/model_review_1224/second_stage"
SUM = "outputs/model_review_1224/leftover/daily_leftover.csv"
FORMS = {"g": f"{SECOND}/cand_sum_form_live.txt", "c": f"{SECOND}/cand_sum_form_c2.txt"}       # the frozen sums: on the live price, on the candidate's
ARMS = {"memory": ("p_mem", None), "cand": ("p_cand", None), "twin": ("p_twin", None), "memory_g": ("p_mem", "g"), "seq_g": ("p_seq", "g"), "cand_g": ("p_cand", "c"),
        "seq_s": ("p_seqs", None)}


FROZEN = {"arms": list(ARMS), "layer": LAYER, "cand": {k: list(v) for k, v in CAND.items()}, "twin": {k: list(v) for k, v in TWIN.items()}, "forms": FORMS}


def part_of(days, k) -> list:
    return [x for i, x in enumerate(days) if i % 4 == "abcd".index(k)]               # every fourth day, so that each job has every month


# ---------------------------------------------------------------------------------------------- the candidate's prices
def raw_price(lab, members) -> np.ndarray:
    """The members joined, a log share over the lab's rows: the folds' out-of-sample price and the live rows' (weights from the folds), wf_history's before them."""
    from research.lab import candidate as cand
    U = []
    for name, (tag, live_run, fold_tag, run) in members.items():
        u = cand.price(lab, fold_tag, [run])
        new = cand.place(lab, [core._lab_csv(live_run, tag, os.environ.get("LAB_EARLIER_DIR"), True)], name)
        U.append(np.where(lab.fold == -2, new, np.where(lab.fold >= 0, u, np.nan)))
        if thin := {int(k): round(float(q), 3) for k in np.unique(lab.fold[lab.fold != -1]) if (q := np.isfinite(U[-1][lab.fold == k]).mean()) < .99}:
            raise SystemExit(f"{name}: share of the runners priced, by fold {thin}: a file is missing, nothing was priced")
    ok = np.logical_and.reduce([np.isfinite(u) for u in U])
    rows = np.flatnonzero(ok & (np.bincount(lab.race, ~ok, lab.R) == 0)[lab.race])
    got = cand.walk(lab, {"pool": "pos"}, rows, np.column_stack(U)[rows], np.where(lab.fold[rows] == -2, cand.NEW, lab.fold[rows]))
    core.say(f"   {', '.join(members)}: {len(rows):,} rows priced whole; weights {({k: np.round(w, 2).tolist() for k, w in got['w'].get('pool', {}).items() if k == cand.NEW}) or 'one member'}")
    out = np.where(lab.fold == -1, lab.history(), np.nan)
    out[rows] = got["raw"]
    return out


def layered(d, lab, name, u) -> np.ndarray:
    """The price of every runner of d: the lab's share u where it has one, in the served price's book, and the layer on that, its history our own past misses
    at the same prices. d has seq_layer_live_1224.card_rows' columns: the whole card, the morning's riders."""
    from model import seq_layer as sl
    h, held = sq.results(), pd.Series(np.exp(-u), index=pd.MultiIndex.from_frame(lab.meta[core.KEY].astype(str)))
    held = held[~held.index.duplicated(keep="last")]
    price = held.reindex(pd.MultiIndex.from_frame(h[core.KEY].astype(str))).to_numpy()
    price = np.where((h["race_date"] >= "2023-09-30").to_numpy(), price, np.nan)
    if np.isfinite(price[((h["race_date"] >= core.HOLDOUT) & (h["race_date"] < core.LIVE_FROM)).to_numpy()]).any():
        raise ValueError("a price of ours in the locked days")
    past = sl.facts(h, price, pd.to_numeric(h["bfsp"], errors="coerce"))
    base = ll.moved(d, d["p"].to_numpy(), np.where(d["has"], -d[f"u_{name}"] - np.log(d["p"]), 0.0), d["has"].to_numpy())
    t = sl.facts(d, base)
    H = sl.History(past)
    if LAYER == "seq":
        dev = past[(past["date"] < core.HOLDOUT) & (past["bsp"] > 1)]
        dev = dev[(dev["price"] > 1).groupby([dev["date"], dev["race"]]).transform("all") & (dev.groupby(["date", "race"])["bsp"].transform("size") > 1)]
        s = sl.shift(t, H, sl.fit(dev, H, net=True, holes=sq.HOLES, threads=os.cpu_count() or 2))
    else:
        dev, s = past.iloc[:0], sl.columns(t, H)["mem"].to_numpy(float)               # the memory's shift, a log share, at the same two-day cut
    core.say(f"   {name}: {LAYER}, learnt from {len(dev):,} runners; mean |shift| {np.abs(s).mean():.4f}")
    return sq.moved(d.assign(p=base), s).to_numpy()


def joined(d, lab, live, cols: dict) -> pd.DataFrame:
    """Each priced runner with its lab row's columns, by day and horse; one declared here and run in another race has none."""
    t = lab.meta.iloc[live]
    n = pd.DataFrame({"day": t["race_date"].to_numpy(), "k": t["horse_name"].map(mm.horse_key).to_numpy(), "race": lab.race[live], "placing": t["placing"].to_numpy(), **{c: x[live] for c, x in cols.items()}})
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
    lo.registered(LEDGER_TAG, **FROZEN)          # one read: refused when not registered so, or read already
    k, tic = os.environ["LAB_FOLD"], time.time()
    days = [x.strftime("%Y-%m-%d") for x in pd.date_range(START, LAST)]
    assert len(days) == 54 and LAST < "2026-12-22", "days from 22 Dec 2026 belong to registered forward tests"
    mine, (_, live) = part_of(days, k), lab.live_rows()
    if LAYER == "seq" and not sq.have_torch():
        raise SystemExit("no torch: the layer that passed has nets")
    U = {"cand": raw_price(lab, CAND), "twin": raw_price(lab, TWIN)}
    cols = {f"u_{a}": u for a, u in U.items()}
    for g, f in FORMS.items():
        cols[f"n_{g}"] = np.full(lab.n, np.nan)
        cols[f"n_{g}"][live] = lo.number(lab, live, pd.read_csv(core.ROOT / f))
    lab._x = None                                                                       # the matrix is not needed again
    ctx = multiprocessing.get_context("spawn")
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        got = list(ex.map(sq.prices, mine))
    if bad := {x: n for x, y, n in got if y is None}:
        raise SystemExit(f"nothing was priced: {bad}")
    d = sq.with_memory(sq.card_rows(pd.concat([x for _, x, _ in got], ignore_index=True)))
    if still := [x for x, v in d.groupby("day")["mem"] if not v.abs().max() > 1e-9]:
        raise SystemExit(f"the memory was not applied on {still}: the base would be the served price there")
    d = d.sort_values(["day", "market", "sel"], kind="stable").reset_index(drop=True)
    rode = sq.results().assign(k=lambda t: t["horse_name"].map(mm.horse_key)).drop_duplicates(["race_date", "k"]).set_index(["race_date", "k"])["jockey_name"]
    then, now = d["jockey_name"].fillna("").map(mm.name_key), rode.reindex(pd.MultiIndex.from_frame(d[["day", "k"]])).fillna("").map(mm.name_key).to_numpy()
    d["rider"] = ((then != "") & (then == now)).to_numpy()
    core.say(f"riders: the morning's is the one who rode for {d.loc[(now != '') & (then != ''), 'rider'].mean():.4f} of the runners with both")
    x = joined(d, lab, live, cols)
    main = d["market"].map(x.dropna(subset="race").groupby("market")["race"].agg(lambda v: v.mode().iloc[0]))
    d = d.assign(has=x["has"].to_numpy(), code=main.map(pd.Series(lab.meta["code"].to_numpy(), index=lab.race).groupby(level=0).first()), placing=x["placing"].to_numpy(),
                 **{c: x[c].to_numpy(float) for c in cols})
    from research.strat100 import data_a
    z = [z for a, z in data_a._artifact_zips(SEQ_RUN, "research-query", {}) if any(n.endswith("seq_layer_live_1224/prices.csv.gz") for n in z.namelist())][0]
    was = pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if n.endswith("seq_layer_live_1224/prices.csv.gz")][0])), compression="gzip", dtype={"market": str})
    got = d[["day", "market", "sel"]].merge(was.drop_duplicates(["day", "market", "sel"]), on=["day", "market", "sel"], how="left")
    off = np.abs(np.log(got["p_mem"].to_numpy() / d["p_mem"].to_numpy()))
    core.say(f"the memory's price against run {SEQ_RUN}'s: mean |log| {np.nanmean(off):.2e}, largest {np.nanmax(off):.2e}; {int(got['p_seq'].isna().sum())} runners without the tested layer's price")
    if got["p_seq"].isna().any() or np.nanmean(off > 1e-3) > .001:
        raise SystemExit("not the prices of the test it follows: nothing was replayed")
    d["p_seq"] = got["p_seq"].to_numpy()
    z = [z for a, z in data_a._artifact_zips(SUM_RUN, "lab-leftover_export", {}) if a == "lab-leftover_export"][0]
    n = pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if os.path.basename(n) == "leftover_live.csv"][0])), dtype={"race_time": str})
    n = n.assign(day=n["race_date"], k=n["horse_name"].map(mm.horse_key))
    v = d[["day", "k"]].merge(n[~n.duplicated(["day", "k"], keep=False)][["day", "k", "all_old"]], on=["day", "k"], how="left")["all_old"].where(d["has"]).to_numpy(float)
    core.say(f"the passed sum's number for {np.isfinite(v).mean():.4f} of the priced runners, {np.isfinite(v)[d['has']].mean():.4f} of those in the lab")
    d["p_seqs"] = ll.moved(d, d["p_seq"].to_numpy(), -np.nan_to_num(v), np.isfinite(v))
    for a, u in U.items():
        d[f"p_{a}"] = layered(d, lab, a, u)
    keep = ["day", "market", "sel", "k", "bsp", "result", "placing", "has", "rider", "code", "p", *dict.fromkeys(c for c, _ in ARMS.values()), *[f"n_{g}" for g in FORMS]]
    jobs = [(day, d.loc[d["day"] == day, keep], ARMS) for day in mine]
    F, B = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        for day, f, b, note in ex.map(day_job, jobs):
            core.say(f"   {day}: {note or 'done'} [{(time.time() - tic) / 60:.0f} min]")
            if note:
                raise SystemExit(f"{day} was not replayed: no reading")
            F.append(f)
            B += [b] if b is not None else []
    d[keep].to_csv(core.out_dir() / f"candidate_replay_{k}.csv", index=False)                # only now: a job cut short leaves nothing that could be read
    pd.concat(F).to_csv(core.out_dir() / f"candidate_forecast_{k}.csv", index=False)
    pd.concat(B, ignore_index=True).to_csv(core.out_dir() / f"candidate_bets_{k}.csv", index=False)


# ---------------------------------------------------------------------------------------------- the reading, once
def read(folder):
    lo.registered(LEDGER_TAG, **FROZEN)
    held = {n: sorted(glob.glob(f"{folder}/**/candidate_{n}_[abcd].csv", recursive=True)) for n in ("replay", "forecast", "bets")}
    if any([f[-5] for f in fs] != list("abcd") for fs in held.values()):
        raise SystemExit(f"not one file of each kind a job: {({n: len(fs) for n, fs in held.items()})}: no reading")
    d, F, B = (pd.concat([pd.read_csv(f, dtype={"market": str, "market_id": str, "race_key": str}) for f in fs], ignore_index=True) for fs in held.values())
    days = sorted(d["day"].unique())
    if len(days) != 54 or d.duplicated(["market", "sel"]).any() or F.duplicated(["market", "read"]).any() or set(F["day"]) != set(days) or not set(B["race_date"]) <= set(days):
        raise SystemExit(f"{len(days)} of 54 days, or a runner or a race twice, or a day without its forecast: no reading")
    s = d[d["bsp"] > 1]
    s = s[s.groupby("market")["bsp"].transform("size") > 1].sort_values(["day", "market", "sel"]).reset_index(drop=True)
    n = s.groupby("market")["bsp"].transform("size")
    meta = s.assign(race=pd.factorize(s["market"])[0], bfsp=s["bsp"], won=s["result"].eq("WINNER"), code=s["code"].fillna("unknown"), n=n, race_date=s["day"])
    R = score.Races(SimpleNamespace(meta=meta, fold=np.zeros(len(s), int)), np.arange(len(s)))
    day, of = pd.factorize(s["day"])[0], np.zeros(R.G, int)
    of[R.g] = day
    R.W = np.stack([np.bincount(i, minlength=len(days)) for i in np.random.default_rng(7).integers(0, len(days), (10_000, len(days)))]).astype(float)[:, of]
    P = {c: {**R.stats(R.soft(-np.log(s[c].to_numpy()))), "err": np.abs(np.log(s[c] / s["bsp"]).to_numpy())} for c in dict.fromkeys(["p", *(c for c, _ in ARMS.values())])}          # the error is the price's as served, as in the test it follows
    print(f"1. THE PRICE, {len(s):,} runners that ran, {R.G:,} races, {len(days)} days (days resampled)")
    for c, x in P.items():
        v = R.level(x)
        print(f"   {c:8s} error {v['error']:.4f}  race cross-entropy to the BSP x1000 {v['ce']:.2f}  Brier skill {v['brier_skill']:+.4f}  concordance {v['concordance']:.4f}")
    r1 = {}
    for a, b in (("p_cand", "p_mem"), ("p_cand", "p_twin"), ("p_cand", "p_seq"), ("p_cand", "p_seqs"), ("p_seqs", "p_seq"), ("p_seqs", "p_mem"), ("p_twin", "p_seq"), ("p_twin", "p_mem"), ("p_seq", "p_mem"), ("p_mem", "p")):
        x = r1[a, b] = R.paired(P[a], P[b])
        print(f"   {a} less {b}: error {pool._iv(x['error'])}; CE {pool._iv(x['ce'], '+.2f')}; Brier skill {pool._iv(x['brier_skill'], '+.5f')}; concordance {pool._iv(x['concordance'])}")
        for cut in ((s["code"].fillna("unknown")), pd.cut(s["p_mem"], ll.BANDS, labels=ll.NAMES, right=False).astype(str), s["day"].str[:7]):
            print("       " + " | ".join(f"{k} ({q.sum():,}) {e[0]:+.4f}{'*' if e[1] * e[2] > 0 else ''}" for k in sorted(cut.unique()) if (q := cut.eq(k)).any() for e in [R.within(P[a], P[b], q.to_numpy())[0]]))
    clean = d.groupby("market")[["has", "rider"]].all().all(axis=1)
    q = s["market"].map(clean).to_numpy(bool)
    print(f"   beside, the {clean.mean():.3f} of the races whose every priced runner has the candidate's price and rode with the morning's rider, then the others: "
          + "; ".join(f"{a} less {b} {pool._iv(R.within(P[a], P[b], q)[0])}, {pool._iv(R.within(P[a], P[b], ~q)[0])}" for a, b in (("p_cand", "p_mem"), ("p_cand", "p_twin"), ("p_twin", "p_mem"))))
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
    was = pd.read_csv(core.ROOT / SECOND / "daily_seq.csv", index_col=0).reindex(days)
    off = (daily["memory"] - was["memory"]).abs()
    same = len(off) == 54 and off.max() <= 1
    print(f"   memory beside its own daily totals of run {SEQ_RUN} (GBP{was['memory'].mean():+.2f} a day): largest difference GBP{off.max():.2f}: "
          f"{'IT REPEATS' if same else 'IT DOES NOT REPEAT, the money is not as registered'}; beside: served GBP{was['served'].mean():+.2f}, seq GBP{was['seq'].mean():+.2f} a day")
    was["sum"] = pd.read_csv(core.ROOT / SUM, index_col=0)["sum_all_old"].reindex(days)
    for a, staked in (("served", 2281.0), ("seq", 2153.0), ("sum", 2152.0)):         # GBP a day staked, those runs' prints
        daily[a], stake[a] = was[a], staked
    pd.DataFrame(daily).to_csv(f"{folder}/candidate_daily.csv")
    nt, up = ll.trials.count_rules(ll.trials.parse(ll.trials.LEDGER.read_text())[0], "horse_racing"), {}
    for a, b in [(a, "memory") for a in ARMS if a != "memory"] + [("seq", "memory"), ("sum", "memory"), ("cand", "sum"), ("cand_g", "sum"), ("memory_g", "sum"), ("seq_g", "sum"), ("seq_s", "sum"), ("cand", "twin"), ("cand", "seq"), ("twin", "seq"), ("seq_g", "seq"), ("seq_g", "memory_g"),
                 ("cand_g", "cand"), ("cand_g", "seq_g"), ("cand_g", "memory_g"), ("memory", "served"), ("cand", "served"), ("seq_g", "served"), ("cand_g", "served")]:
        x, eq = (daily[a] - daily[b]).to_numpy(float), (daily[a] * stake[b] / stake[a] - daily[b]).to_numpy(float)
        up[a, b] = f(x), f(eq)
        late = x[np.array(days) >= ll.MODEL_FROM]
        print(f"   {a} less {b}, GBP a day {up[a, b][0]}; at equal stakes {up[a, b][1]}; last 20 days {f(x[-20:])}; from 22 Nov {f(late)}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"without the best 3 days {np.sort(x)[:-3].mean():+.2f}; DSR {ll.overfit.dsr_check(x, nt, None)['dsr']} ({nt:,} trials)")
    part = lambda a, on: sc.daily_series(sc.check_bets(B[(B["id"] == a) & (B["race_key"].map(clean).fillna(False).astype(bool) == on)].drop(columns="id")), days=days).reindex(  # noqa: E731
        days, fill_value=0.0)["pnl"]
    for a, b in (("cand", "memory"), ("cand", "twin"), ("memory_g", "memory"), ("cand_g", "memory")):
        print(f"   beside, {a} less {b} in the races with every price and the morning's riders {f((part(a, True) - part(b, True)).to_numpy(float))}, in the others "
              f"{f((part(a, False) - part(b, False)).to_numpy(float))}")
    ok1 = r1["p_cand", "p_mem"]["error"][0] <= -.0007 and r1["p_cand", "p_mem"]["error"][2] < 0 and r1["p_cand", "p_mem"]["brier_skill"][2] >= 0
    for a in ("cand", "memory_g", "seq_g", "cand_g", "seq_s"):
        ok = up[a, "memory"][0][1] > 0 and up[a, "memory"][1][1] > 0 and same
        print(f"READING {a}: money {'PASS' if ok else 'FAIL'}" + (f", price {'PASS' if ok1 else 'FAIL'}" if a == "cand" else ""))
    return r1, up


if __name__ == "__main__" and len(sys.argv) > 1:
    read(sys.argv[1])
elif __name__ == "__main__":                                                          # a spawned worker imports this file again
    core.main(run)

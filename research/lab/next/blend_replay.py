"""blend_replay (ledger blend-systems-live-1225, registered before its run): the market blend's trees on three prices, on the books the trader really saw,
29 October to 21 December 2026. Read once.

    memory_a   the memory's price as served from 26 December (the morning's riders) with the trees that passed (stage2-all-live-1224), the same files
    seq_a      the price with the last-five-runs layer that passed (seq-layer-live-1224) in the memory's place, the same trees: no booster retrained
    cand_a     the retrained candidate's price (candidate-live-1225) with the trees fitted on its own out-of-sample price (done/blend_fit.py), frozen to 27 March 2026
Prices are those done/candidate_replay.py wrote (run PRICES); the features' rows are the lab's, as in stage2_live.py, a runner without one held at the market's
share. Read beside, from their own daily totals: memory, served, seq, sum, and the candidate's arms. Through the trader's own Session, ladder fills level by
level, closed at the BSP after cuts.

PASS, one rule each of memory_a, seq_a and cand_a: less the memory, GBP a day above zero as staked and at equal stakes, 90% day intervals. The choice among
systems is by seq_a less memory_a and cand_a less seq_a: a retrain has to be resolved above what needs none, else it is not worth its risk.

Four jobs write bets, read() joins them, once:  python research/lab/done/blend_replay.py <folder of these artifacts> <folder of the candidate's>
"""
# needs: db
# needs: books
# live: yes
# parts: a b c d
import glob
import io
import logging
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
from research.lab import core, leftover as lo  # noqa: E402

sys.path.insert(0, str(core.ROOT / "research/lab/done"))
import candidate_replay as cr  # noqa: E402
import stage2_live as sl  # noqa: E402

LEDGER_TAG, PRICES, FIT = "blend-systems-live-1225", 51710169535, 51712735452
ARMS = {"memory_a": ("p_mem", "live"), "seq_a": ("p_seq", "live"), "cand_a": ("p_cand", "c2")}
SECOND = "outputs/model_review_1224/second_stage"
TREES = {"live": f"{SECOND}/stage2_all_%s.txt.xz", "c2": "blend_fit_c2_%s.txt"}
FROZEN = {"arms": {k: list(v) for k, v in ARMS.items()}, "trees": TREES, "prices": PRICES, "fit": FIT}


def artifact(run, name, file):
    from research.strat100 import data_a
    z = [z for a, z in data_a._artifact_zips(run, name, {}) if a == name][0]
    return z.read([n for n in z.namelist() if os.path.basename(n) == file][0])


def trees(folder) -> dict:
    """{set: {"A": file, "S": file}}, as text on this machine."""
    out = {}
    for k, at in TREES.items():
        out[k] = {}
        for s in "AS":
            raw = lzma.decompress((core.ROOT / (at % s)).read_bytes()) if at.endswith(".xz") else artifact(FIT, "lab-blend_fit", at % s)
            out[k][s] = os.path.join(folder, f"{k}_{s}.txt")
            with open(out[k][s], "wb") as f:
                f.write(raw)
    return out


def day_job(job):
    day, new, X, path = job
    logging.disable(logging.INFO)
    try:
        import lightgbm as lgb
        D, rem, written = cr.mas.load(day)
        if D is None:
            return day, None, "no data found"
        B = {k: {s: lgb.Booster(model_file=f) for s, f in p.items()} for k, p in path.items()}
        sel, has = new["sel"].to_numpy(int), new["at"].to_numpy() >= 0
        facts = {s: x for s, x, h in zip(sel.tolist(), X, has) if h}
        cr.sf.g, orig, bets, old, plan = sl.g, cr.rb.race_expected_clv, [], cr.ac.ReplayExchange, cr.strategy._plan_closing_clv

        def known(live, cfg):
            cr.sf.CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        try:
            cr.ac.ReplayExchange, cr.strategy._plan_closing_clv, cr.rb.race_expected_clv = cr.mas.LevelExchange, known, cr.sf.with_facts
            for a, (c, t) in ARMS.items():
                sl.CUR.update(facts=facts, level=True, A=B[t]["A"], S=B[t]["S"])
                price = {(str(m), int(s)): float(p) for m, s, p in new[["market", "sel", c]].itertuples(index=False)}
                Y = SimpleNamespace(**vars(D))
                Y.preds = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
                Y.preds["predicted_bfsp"] = [price.get((str(m), int(s)), p) for m, s, p in Y.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
                bets.append(cr.data_b.replay_day(Y, {a: {}}, cr.ll.DRAWS, removals=rem, t_start=written))
        finally:
            cr.ac.ReplayExchange, cr.strategy._plan_closing_clv, cr.rb.race_expected_clv = old, plan, orig
        bets = [b for b in bets if len(b)]
        return day, pd.concat(bets, ignore_index=True) if bets else pd.DataFrame(columns=["id"]), ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=6)


def run(lab):
    lo.registered(LEDGER_TAG, **FROZEN)
    k, tic = os.environ["LAB_FOLD"], time.time()
    d = pd.read_csv(io.BytesIO(artifact(PRICES, f"lab-candidate_replay_{k}", f"candidate_replay_{k}.csv")), dtype={"market": str})
    days = [x.strftime("%Y-%m-%d") for x in pd.date_range(cr.START, cr.LAST)]
    if sorted(d["day"].unique()) != cr.part_of(days, k):
        raise SystemExit("not this part's days")
    d["at"] = sl.live_rows(lab, d)
    has = d["at"].to_numpy() >= 0
    X = np.full((len(d), len(lab.names) + 1), np.nan, np.float32)
    X[has, :-1], X[has, -1] = lab.X(d.loc[has, "at"].to_numpy()), 0.0                  # 0: not a row of 2024
    path = trees(str(core.lab_dir()))
    jobs = [(day, d.loc[d["day"] == day, ["market", "sel", "at", *(c for c, _ in ARMS.values())]], X[(d["day"] == day).to_numpy()], path) for day in sorted(d["day"].unique())]
    os.environ["OMP_NUM_THREADS"], B = "1", []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as ex:
        for day, b, note in ex.map(day_job, jobs):
            core.say(f"   {day}: {note or 'done'} [{(time.time() - tic) / 60:.0f} min]")
            if note:
                raise SystemExit(f"{day} was not replayed: no reading")
            B.append(b)
    pd.concat(B, ignore_index=True).to_csv(core.out_dir() / f"blend_bets_{k}.csv", index=False)
    pd.Series(sorted(d["day"].unique()), name="day").to_csv(core.out_dir() / f"blend_days_{k}.csv", index=False)


def read(folder, cand):
    lo.registered(LEDGER_TAG, **FROZEN)
    fs = {n: sorted(glob.glob(f"{folder}/**/blend_{n}_[abcd].csv", recursive=True)) for n in ("bets", "days")}
    if any([f[-5] for f in x] != list("abcd") for x in fs.values()):
        raise SystemExit("not one file of each kind a job: no reading")
    B = pd.concat([pd.read_csv(f, dtype={"race_key": str}) for f in fs["bets"]], ignore_index=True)
    days = sorted(pd.concat([pd.read_csv(f) for f in fs["days"]])["day"])
    beside = pd.read_csv(glob.glob(f"{cand}/**/candidate_daily.csv", recursive=True)[0], index_col=0)
    if len(days) != 54 or list(beside.index) != days or not set(B["race_date"]) <= set(days):
        raise SystemExit(f"{len(days)} of 54 days: no reading")
    C = pd.concat([pd.read_csv(f, dtype={"race_key": str}) for f in sorted(glob.glob(f"{cand}/**/candidate_bets_[abcd].csv", recursive=True))], ignore_index=True)
    f, sc = lambda z: tuple(round(float(v), 2) for v in cr.sc.day_bootstrap(z, None, 10_000, 7, 0.90)), cr.sc
    daily = {a: beside[a] for a in beside}
    stake = {"served": 2281.0, "seq": 2153.0, "sum": 2152.0}                           # GBP a day staked, those runs' prints
    for a, b in [(a, B[B["id"] == a]) for a in ARMS] + [(a, C[C["id"] == a]) for a in C["id"].unique()]:
        v = b[~b["void"].astype(bool)]
        stake[a] = v["stake"].sum() / len(days)
        if a in ARMS:
            daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=days).reindex(days, fill_value=0.0)["pnl"]
        got = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        print(f"   {a:9s} {len(v):,} fills, GBP{stake[a]:,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, got {got.sum() / v['stake'].sum():+.2%}, "
              f"GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f}), worst day {daily[a].min():+.0f}, days below zero {int((daily[a] < 0).sum())}")
    pd.DataFrame(daily).to_csv(f"{folder}/blend_daily.csv")
    nt, up = cr.ll.trials.count_rules(cr.ll.trials.parse(cr.ll.trials.LEDGER.read_text())[0], "horse_racing"), {}
    for a, b in [(a, "memory") for a in ARMS] + [("seq_a", "memory_a"), ("cand_a", "seq_a"), ("cand_a", "memory_a"), ("memory_a", "sum"), ("seq_a", "sum"), ("cand_a", "sum"), ("memory_a", "memory_g"),
                 ("cand_a", "cand_g"), ("cand_a", "cand"), *((a, "served") for a in ARMS)]:
        x, eq = (daily[a] - daily[b]).to_numpy(float), (daily[a] * stake[b] / stake[a] - daily[b]).to_numpy(float)
        up[a, b] = f(x), f(eq)
        print(f"   {a} less {b}, GBP a day {up[a, b][0]}; at equal stakes {up[a, b][1]}; last 20 days {f(x[-20:])}; from 22 Nov {f(x[np.array(days) >= cr.ll.MODEL_FROM])}; "
              f"ahead {int((x > 0).sum())} of {len(x)}; without the best 3 days {np.sort(x)[:-3].mean():+.2f}; DSR {cr.ll.overfit.dsr_check(x, nt, None)['dsr']} ({nt:,} trials)")
    for a in ARMS:
        print(f"READING {a}: {'PASS' if up[a, 'memory'][0][1] > 0 and up[a, 'memory'][1][1] > 0 else 'FAIL'}")
    return up


if __name__ == "__main__" and len(sys.argv) > 1:
    read(*sys.argv[1:3])
elif __name__ == "__main__":
    core.main(run)

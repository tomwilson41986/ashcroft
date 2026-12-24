"""leftover-live-1224 (ledger, registered before its run; read-only), part 2: one weighted sum of features on the prices really served.

lab-last-ridge-gate-1224: the served gate with the miss memory, its curve redrawn, plus one ridge-weighted sum of race-centred features fitted on that
price's own past misses, makes GBP+42.49 a day more at morning averages on the development folds. Part 1 (research/lab/next/leftover_export.py, a job of
the lab) fitted it once on 1 October 2023 to 27 March 2026, froze it, and wrote one number a runner a set for 1 October to 21 December 2026. RUN is that job's.

    served    the price served that morning
    memory    with the miss memory exactly as served from 26 December (memory-as-served-1224's own code: model/miss_memory.maybe_apply, the riders of the
              morning's first card, misses two days old or older). THE BASE
    curve     the memory's price, its curve redrawn by the frozen terms (over the TRAINING spread)
    sum_<set> the curve and the sum on that set of columns; the primary set is the one the test is about
    placebo   the curve and the primary set's true weights on another runner of the race

A runner without a number (withdrawn, a reserve, unmatched, declared here and run elsewhere, not in the results table) keeps the curve's price to the penny
and its rivals share the rest of the book, so that nothing is said about it; they are counted, and the races with one are read apart: the numbers know who ran.
What flatters, and what does not. The live rows' features are the results table's and not the morning card's: the final field, rider and going, and
yesterday's results, which the 03:00 run does not hold yet. residual-member-parity-1224 read eight of these days through the first stored card for a member on
118 served features: card less table -0.0005 (-0.0010 to 0.0000), the two shifts correlate 0.981, no input missing. It did not look at the nine newer
blocks. The composite block's own ridges are refitted twice a year on the days before, the locked holdout's results among them for these rows, as serving
would; nothing here is fitted, scored or printed on the holdout. The sum was taught by the misses of gate_fxhm, which has been served only since 22 December:
these days were priced by older blends (another on 14, 15 and 22 November), so the reading may be too low, and the days from 22 November are printed apart.
From 8 December the served all-weather price holds the all-weather correction (model/aw_member.py): every arm starts from it, where serving would put the
memory and the sum before the correction, so the all-weather is read apart. At least nine tests of this review have read these days: support, not confirmation.

n_rules 2 (the primary set and the other), 29 Oct to 21 Dec 2026 (1-28 Oct warm the memory), 54 days, 90% intervals by resampling days, seed 7. A set PASSES:
READING 1 (price): less the memory at least 0.0007 lower in error, interval below zero, Brier skill against the BSP not resolved worse; and less the curve,
   interval below zero: a redrawn curve alone may lower the error, and is not the sum.
READING 2 (money, the trader's own Session at the recorded books, ladder fills level by level, closed at the BSP after cuts): less the curve at equal stakes,
   GBP a day, interval above zero; less the memory as staked, interval above zero and the last 20 days above zero; the placebo less the curve at equal stakes not above zero.
Both: a forward shadow and the owner's word, no more; 1 alone is a price change for the owner. The deflated Sharpe with every trial counted is printed, 0.95
the owner's bar. A replayed price is not a fill. Days from 22 Dec 2026 are never opened.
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
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from research import overfit  # noqa: E402
from research.lab import core, leftover as lo, pool, score  # noqa: E402
from research.strat100 import core as sc, data_a, data_b  # noqa: E402

sys.path.insert(0, str(core.ROOT / "research/queries/done"))
import memory_as_served_1224 as mas  # noqa: E402  the day's books, the memory's price, the exchange: the code of the run it must repeat

RUN = 51686241102                                     # the lead: the research-lab run of part 1 (its artifact lab-leftover_export)
TAG, OUT, START, LAST, DAYS = "leftover-live-1224", "out/leftover_live_1224", "2026-10-29", "2026-12-21", 54
assert LAST < "2026-12-22" and mas.LAST.isoformat() == LAST, "days from 22 Dec 2026 belong to registered forward tests"
AW_FROM, MODEL_FROM, AGAIN = "2026-12-08", "2026-11-22", "outputs/model_review_1224/second_stage/daily_all.csv"
MEMORY_LESS_SERVED = 24.56                  # memory-as-served-1224, run 51563787209 (its daily totals are not committed; the ledger's line)
READS, DRAWS = ("05:16", "08:00"), 20000
BANDS, NAMES = [1, 4, 8, 16, 40, 1e9], ["1-4", "4-8", "8-16", "16-40", "40+"]
FIELD = ["every runner numbered", "one or more without"]           # the numbers know who ran: a gain only where a runner left would be that knowledge
CODES = ["flat", "aw to 7 Dec", "aw from 8 Dec", "hurdle", "chase", "nhflat", "unknown"]
mm, ac, rb = mas.mm, mas.ac, mas.rb


def say(*a):
    print(*a, flush=True)


def part_one() -> tuple:
    """(the frozen curve and sets, a frame of the numbers), from part 1's artifact or the folder LEFTOVER_DIR."""
    files, at = ("leftover_live.json", "leftover_live.csv"), os.environ.get("LEFTOVER_DIR")
    if at:
        raw = [open(os.path.join(at, f), "rb").read() for f in files]
    else:
        if not RUN:
            raise SystemExit("no run named: the lead sets RUN to part 1's")
        z = [z for a, z in data_a._artifact_zips(RUN, "lab-leftover_export", {}) if a == "lab-leftover_export"][0]            # the newest first
        raw = [z.read([n for n in z.namelist() if os.path.basename(n) == f][0]) for f in files]
    J, N = json.loads(raw[0]), pd.read_csv(io.BytesIO(raw[1]), dtype={"race_time": str})
    if J["tag"] != TAG or J["rows"]["last"] >= core.HOLDOUT or not N["race_date"].between(core.LIVE_FROM, LAST).all() or not (at or J["run"] == str(RUN)):
        raise SystemExit(f"not part 1's files: {J['tag']}, run {J['run']}, taught to {J['rows']['last']}, numbers {N['race_date'].min()} to {N['race_date'].max()}")
    lo.registered(TAG, primary=J["primary"], sets=list(J["sets"]))
    say(f"part 1: run {J['run']}, matrix {J['matrix']}; {J['rows']['teach']:,} rows teach, {J['rows']['first']} to {J['rows']['last']}; primary {J['primary']}; "
        + "; ".join(f"{k}: {v['columns']:,} columns, penalty {v['penalty']:g}" for k, v in J["sets"].items()))
    return J, N


def moved(d, price, shift, on=None) -> np.ndarray:
    """`price` times exp(shift) on the runners `on`, their part of the race's book kept; the others stay where they are."""
    on = np.ones(len(d), bool) if on is None else on
    x = price * np.exp(np.where(on, shift, 0.0))
    book = lambda c: pd.Series(np.where(on, 1 / c, 0.0)).groupby(d["market"].to_numpy()).transform("sum").to_numpy()  # noqa: E731
    return np.maximum(np.where(on, x * book(x) / np.where(on, book(price), 1.0), price), 1.01)


def with_sums(d, J, N):
    """The curve, each set's sum and the placebo on the memory's price, d a runner a row, its market's together."""
    s, C = pool.starts(d["market"].to_numpy()), J["curve"]
    d["p_curve"] = moved(d, d["p_mem"].to_numpy(), -(lo.terms(pool.soft(-np.log(d["p_mem"].to_numpy()), s), s) / C["spread"]) @ np.array(C["weights"]))
    cols = [*J["sets"], "placebo"]
    n = N.assign(day=N["race_date"], k=N["horse_name"].map(mm.horse_key), race=N["track"] + "|" + N["race_time"])
    twice = n.duplicated(["day", "k"], keep=False)
    x = d[["day", "k", "market", "bsp"]].merge(n.loc[~twice, ["day", "k", "race", *cols]], on=["day", "k"], how="left")
    has, main = x[cols].notna().all(axis=1).to_numpy(), x.dropna(subset="race").groupby("market")["race"].agg(lambda v: v.mode().iloc[0])
    stray = has & (x["race"] != x["market"].map(main)).to_numpy()                      # declared here, its number made in the race it ran in: no number here
    d["has"] = has = has & ~stray
    d["field"] = np.where(d.groupby("market")["has"].transform("all"), *FIELD)
    ran = (d["bsp"] > 1).to_numpy()
    say(f"numbers: {has.sum():,} of {len(d):,} priced runners have one; of the {ran.sum():,} that ran {has[ran].mean():.4f}, of the {(~ran).sum():,} that did not "
        f"{has[~ran].mean() if (~ran).any() else 0:.4f}. {(~has).sum():,} keep the curve alone, {(~has & ran).sum():,} of them ran, in {d.loc[~has & ran, 'market'].nunique():,} races; "
        f"{int(twice.sum())} numbers for a name twice in a day left out, {int(stray.sum())} of a horse that ran in another race; whole fields {(d['field'] == FIELD[0]).mean():.3f}")
    if has[ran].mean() < .9 or stray.sum() > .01 * len(d):
        raise SystemExit("part 1's runners do not join the served ones: nothing was scored")
    for c in cols:
        d[f"p_{c}"] = moved(d, d["p_curve"].to_numpy(), -x[c].fillna(0.0).to_numpy(), has)
    say("mean |log move| from the curve: " + ", ".join(f"{c} {np.abs(np.log(d[f'p_{c}'] / d['p_curve']))[has].mean():.4f}" for c in cols)
        + f"; the curve from the memory {np.abs(np.log(d['p_curve'] / d['p_mem'])).mean():.4f}")
    return d


def with_facts(d):
    """The finishing position, and the race's code (the all-weather before and after its correction went live)."""
    con = sqlite3.connect(f"file:{os.path.abspath(mas.DB)}?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, horse_name, placing_numerical, race_code FROM race_results WHERE race_date >= ? AND race_date <= ?", con, params=(START, LAST + "~"))
    con.close()
    h["day"], h["k"] = h["race_date"].astype(str).str[:10], h["horse_name"].map(mm.horse_key)
    d = d.merge(h.drop_duplicates(["day", "k"])[["day", "k", "placing_numerical", "race_code"]], on=["day", "k"], how="left")
    d["placing"] = pd.to_numeric(d["placing_numerical"], errors="coerce").where(lambda v: v > 0)
    d["race_code"] = d["race_code"].where(d["bsp"] > 1).groupby(d["market"]).transform("first")          # of a horse that ran in this one
    c = mm._facts(d.assign(race_date=d["day"], race_time=d["market"], horse_name=d["horse"], track=d["track"].fillna("")), d["p"])["code"]
    d["code"] = c.mask(c.eq("aw"), np.where(d["day"] < AW_FROM, "aw to 7 Dec", "aw from 8 Dec")).where(d["race_type"].notna(), "unknown")
    return d


# ---------------------------------------------------------------------------------------------- a day
def day_job(job):
    """The served closing model's forecast at READS and the live rule, on every arm's price."""
    day, new, arms = job
    try:
        D, rem, written = mas.load(day)
        if D is None:
            return day, None, None, "no data found"
        price = {a: {(str(m), int(s)): float(p) for m, s, p in new[["market", "sel", c]].itertuples(index=False)} for a, c in arms.items()}
        model, rows = rb.load_closing_model(mas.MODEL), []
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                at = datetime(D.day.year, D.day.month, D.day.day, *map(int, hh.split(":")), tzinfo=mas.UK).astimezone(timezone.utc)
                z = [b for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                r = [(s, v) for s, v in z[0].runners.items() if v.status == "ACTIVE"] if z else []          # the whole card as the trader saw it
                bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
                ran = bsp > 1
                if ran.sum() < 2 or any(not v.back or (m.market_id, s) not in price["served"] for s, v in r):
                    continue
                f = pd.DataFrame({"race": 0, "morningwap": rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r]), "morning_vol": 0.0})
                ce = lambda e: float(-(1 / bsp[ran] / (1 / bsp[ran]).sum() * np.log(e / e.sum())).sum())  # noqa: E731, B023 - given the horses that ran
                rows.append((day, m.market_id, hh, *(ce(model.predict(rb.closing_inputs(f.assign(predicted_bfsp=[price[a][(m.market_id, s)] for s, _ in r])),
                                                                      np.zeros(len(r), int))[ran]) for a in arms)))
        bets, old = [], ac.ReplayExchange
        try:
            ac.ReplayExchange = mas.LevelExchange
            for a in arms:
                X = SimpleNamespace(**vars(D))
                X.preds = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
                X.preds["predicted_bfsp"] = [price[a].get((str(m), int(s)), p) for m, s, p in X.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
                bets.append(data_b.replay_day(X, {a: {}}, DRAWS, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange = old
        return day, pd.DataFrame(rows, columns=["day", "market", "read", *arms]), pd.concat([b for b in bets if len(b)] or bets[:1], ignore_index=True), ""
    except Exception:  # noqa: BLE001
        return day, None, None, traceback.format_exc(limit=5)


# ---------------------------------------------------------------------------------------------- the readings
iv = lambda t, f="+.4f": f"{t[0]:{f}} ({t[1]:{f}} to {t[2]:{f}})"  # noqa: E731


def the_price(d, arms, sums) -> dict:
    """Reading 1 with research/lab/score.Races' arithmetic, days resampled and not races; the error is the price's as served, its book not put to one."""
    s = d[d["bsp"] > 1]
    s = s[s.groupby("market")["bsp"].transform("size") > 1].reset_index(drop=True)
    R = score.Races(SimpleNamespace(meta=s.assign(race=s["market"], bfsp=s["bsp"], won=s["result"].eq("WINNER")), fold=np.zeros(len(s), int)), np.arange(len(s)))
    day, of = pd.factorize(s["day"])[0], np.zeros(R.G, int)
    of[R.g], n = day, day.max() + 1
    R.W = np.stack([np.bincount(i, minlength=n) for i in np.random.default_rng(7).integers(0, n, (10_000, n))]).astype(float)[:, of]
    S = {a: {**R.stats(R.soft(-np.log(s[c].to_numpy()))), "err": np.abs(np.log(s[c] / s["bsp"]).to_numpy())} for a, c in arms.items()}
    say(f"\n1. THE PRICE: {len(s):,} runners that ran, {R.G:,} races, {n} days, {s['day'].min()} to {s['day'].max()} "
        "(memory-as-served-1224: 17,089, 1,804, 54; served 0.3971, memory 0.3904)")
    for a, x in S.items():
        v = R.level(x)
        say(f"   {a:14s} error {v['error']:.4f}  race cross-entropy to the BSP x1000 {v['ce']:.2f}  Brier skill {v['brier_skill']:+.4f}  concordance {v['concordance']:.4f}")
    band = pd.cut(s["p_mem"], BANDS, labels=NAMES, right=False).astype(str)
    cuts = [[(c, s["code"].eq(c)) for c in CODES], [(b, band.eq(b)) for b in NAMES], [("to 21 Nov", s["day"] < MODEL_FROM), ("from 22 Nov", s["day"] >= MODEL_FROM)],
            [("no number", ~s["has"]), ("a number", s["has"])], [(k, s["field"].eq(k)) for k in FIELD]]
    got = {}
    for a, b in [(x, y) for x in sums for y in ("memory", "curve")] + [("curve", "memory"), ("placebo", "curve"), ("memory", "served")]:
        r = got[a, b] = R.paired(S[a], S[b])
        say(f"   {a} less {b}: error {iv(r['error'])}; CE {iv(r['ce'], '+.2f')}; Brier skill {iv(r['brier_skill'], '+.5f')}; concordance {iv(r['concordance'])}")
        for c in cuts if a in sums else []:
            z = [(k, q, R.within(S[a], S[b], q.to_numpy())[0]) for k, q in c if q.any()]
            say("       " + " | ".join(f"{k} ({q.sum():,}) {e[0]:+.4f}{'*' if e[1] * e[2] > 0 else ''}" for k, q, e in z))
    say("       (* the interval excludes zero; bands by the memory's price)")
    return {a: (r := got[a, "memory"])["error"][0] <= -.0007 and r["error"][2] < 0 and r["brier_skill"][2] >= 0 and got[a, "curve"]["error"][2] < 0 for a in sums}


def repeats(daily) -> bool:
    """The two arms run before against what those runs gave."""
    was = pd.read_csv(core.ROOT / AGAIN, index_col=0).reindex(daily["served"].index)
    off, less = (daily["served"] - was["pnl_served"]).abs(), daily["memory"].mean() - daily["served"].mean()
    same = len(off) == DAYS and off.le(1).all() and abs(less - MEMORY_LESS_SERVED) <= .05
    say(f"   repeats: served against {AGAIN} (GBP{was['pnl_served'].mean():.2f} a day on {was['stake_served'].mean():,.0f}): largest difference on a day GBP{off.max():.2f}; memory less "
        f"served GBP{less:+.2f} a day where memory-as-served-1224 (run 51563787209) had {MEMORY_LESS_SERVED:+.2f}; that file's pnl_layer, the memory with the riders of the "
        f"results table, GBP{was['pnl_layer'].mean():.2f} against {daily['memory'].mean():.2f}, largest difference on a day {(daily['memory'] - was['pnl_layer']).abs().max():.2f}: "
        f"{'THEY REPEAT' if same else 'THEY DO NOT REPEAT, and the readings are not as registered'}")
    return same


def the_money(res, d, arms, sums, ok1):
    days = [x for x, _, b, _ in res if b is not None]
    bets = pd.concat([b for _, _, b, _ in res if b is not None and len(b)], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily, stake, table = {}, {}, {}
    say(f"\n2. THE LIVE RULE on the recorded books, closed at the BSP after cuts, {len(days)} of {DAYS} days")
    of = d.drop_duplicates("market").set_index("market")
    for a in arms:
        b = bets[bets["id"] == a]
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=days).reindex(days, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        v = v.assign(gbp=v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1))
        stake[a] = v["stake"].sum() / len(days)
        table[a] = pd.concat([v.groupby(k)[["gbp", "stake"]].sum() / len(days) for k in (
            pd.cut(v["entry_price"], BANDS, labels=NAMES, right=False).astype(str), v["race_key"].astype(str).map(of["code"]).fillna("unknown"),
            v["race_key"].astype(str).map(of["field"]).fillna(FIELD[1]))])
        say(f"   {a}: {len(v):,} fills, GBP{stake[a]:,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, got {v['gbp'].sum() / v['stake'].sum():+.2%}, "
            f"GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    pd.DataFrame(daily).to_csv(f"{OUT}/daily.csv")
    same = repeats(daily)
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    nt, r = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing"), {}
    for p, q in [(x, y) for x in sums for y in ("memory", "curve")] + [("placebo", "curve"), ("curve", "memory"), ("memory", "served"), (sums[0], "served")] + [(x, sums[0]) for x in sums[1:]]:
        x, eq = (daily[p] - daily[q]).to_numpy(float), (daily[p] * stake[q] / stake[p] - daily[q]).to_numpy(float)
        r[p, q] = f(x), f(eq), f(x[-20:])
        late = x[np.array(days) >= MODEL_FROM]
        say(f"   {p} less {q}, GBP a day {r[p, q][0]}; at equal stakes {r[p, q][1]}; last 20 days {r[p, q][2]}; from 22 Nov {f(late)}; ahead {int((x > 0).sum())} of {len(x)}; "
            f"without the best 3 days {np.sort(x)[:-3].mean():+.2f}; DSR {overfit.dsr_check(x, nt, None)['dsr']} ({nt:,} trials)")
    t = pd.DataFrame({a: x["gbp"] for a, x in table.items()}).reindex([k for k in NAMES + CODES + FIELD if any(k in x.index for x in table.values())]).fillna(0.0)
    for x in sums:
        t[f"{x} less memory"], t[f"{x} less curve"] = t[x] - t["memory"], t[x] - t["curve"]
    say("   GBP a day before commission by the price taken, by code and by field\n" + t.round(2).to_string())
    clean = not r["placebo", "curve"][1][1] > 0
    for i, x in enumerate(sums):
        ok2 = r[x, "curve"][1][1] > 0 and r[x, "memory"][0][1] > 0 and r[x, "memory"][2][0] > 0 and clean
        say(f"   {x} ({'the primary set' if not i else 'the other'}): READING 1 {'PASS' if ok1[x] else 'FAIL'}, READING 2 {'PASS' if ok2 else 'FAIL'}"
            f"{'' if clean else ' (the placebo is above the curve)'}{'' if same else ' - NOT AS REGISTERED: a repeated arm or a day is off'}")


def main():
    tic, os.environ["OMP_NUM_THREADS"], mas.OUT = time.time(), "1", OUT
    os.makedirs(OUT, exist_ok=True)
    J, N = part_one()
    sums = [f"sum_{k}" for k in sorted(J["sets"], key=lambda k: k != J["primary"])]
    arms = {"served": "p", "memory": "p_mem", "curve": "p_curve", **{x: f"p_{x[4:]}" for x in sums}, "placebo": "p_placebo"}
    days, w = [x.strftime("%Y-%m-%d") for x in pd.date_range(START, LAST)], min(3, max(1, (os.cpu_count() or 2) - 1))
    assert len(days) == DAYS and mas.COEF == json.load(open(core.ROOT / "data/models/miss_memory.json"))["coef"], "the memory served is not the one read"
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(mas.prices, days))
    for x, _, n in got:
        if n:
            say(f"-- {x}: {n}")
    d = mas.with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True))
    d = with_sums(d.sort_values(["day", "market", "sel"], kind="stable").reset_index(drop=True), J, N)
    d = with_facts(d)
    d[["day", "market", "sel", "bsp", "result", "code", "field", *arms.values()]].to_csv(f"{OUT}/prices.csv.gz", index=False)          # prices only: no input goes out
    ok1 = the_price(d, arms, sums)
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(day_job, [(x, d.loc[d["day"] == x, ["market", "sel", *arms.values()]], arms) for x in sorted(d["day"].unique())]))
    for x, _, _, n in res:
        if n:
            say(f"-- {x}: {n}")
    F = pd.concat([a for _, a, _, _ in res if a is not None and len(a)], ignore_index=True)
    say("\nBESIDE, no reading: the served closing model's race cross-entropy against the BSP book x 1000 (05:16 rewards a stretched price: 08:00 is the one to look at)")
    for a, b in [(x, y) for x in sums for y in ("memory", "curve")] + [("curve", "memory"), ("placebo", "curve")]:
        say(f"   {a} less {b}: " + "; ".join(f"{hh}, {len(x):,} races {iv(np.array(mas.ratio(x[a] - x[b], np.ones(len(x)), x['day'])) * 1e3, '+.3f')}" for hh, x in F.groupby("read")))
    the_money(res, d, arms, sums, ok1)
    say(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

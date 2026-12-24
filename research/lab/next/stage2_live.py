"""stage2_live (ledger stage2-all-live-1224, registered before its run): the market blend on every feature, replayed on the books the trader really saw.

lab-stage2-all-features-1224 and -long-1224 read it at the morning average price, which nobody was offered. Here the trees are fitted once on the development
rows (to 27 Mar 2026; our price the gate with the miss memory two days old; stage2_long's form FORM; the number of trees from the last two months, then
all rows) and frozen, and only the features' part goes to the trader:
    g = A(prices' shape, every feature) - S(prices' shape)          q = the served closing model's forecast x exp(g), renormalised in the race
at each book the trader's own Session reads (the book's prices in the shape's columns), ladder fills level by level, closed at the BSP after cuts, as
second_stage_facts_1224.py did with 19 facts (GBP+18.18 a day, 4.42 to 32.17, on the memory's price).
    layer           the price with the miss memory (live from 26 Dec) and the live rule                        29 Oct to 21 Dec 2026
    layer_all       the same with g; a runner the lab has no row for is held level (see below)
    layer_placebo   layer_all with each race's features dealt among its runners
    served_all      the price served that morning and g                                                        1 Oct to 21 Dec 2026
    layer_facts, served, served_facts: the committed daily totals; layer must repeat its own within GBP1 on every day, else R2 is not as registered

READING, n_rules 2, 90% intervals by resampling days, seed 7:
    R1  layer_all less layer          GBP a day AND at equal stakes both above zero, and layer_placebo less layer not above zero
    R2  layer_all less layer_facts    the same way
A replayed price is not a fill; these days have been read before (support, not confirmation); 0.95 of the deflated Sharpe stays the owner's bar. Nothing
here changes the trader. Days from 22 Dec 2026 are never opened. No race of the locked holdout is fitted on, priced or scored here; its days are in the live
rows' features as earlier days (a horse's runs, and the composite's own line, which its block refits every 182 days on the four years before).

WHERE THE FEATURES COME FROM. The live rows' features are the lab's: made from the RESULTS TABLE, not from the 03:00 card, so a field is the horses that ran,
the jockey, going and ground are those of the race, and yesterday's results are in, which the 03:00 run does not hold yet. residual-member-parity-1224 put the
two side by side for a tree member on 118 served features: eight days, 2,572 runners, card less table -0.0005 (-0.0010 to 0.0000) of error, the shifts
correlated 0.981, no input missing on a card. It did not look at the nine blocks the served recipe lacks (composite, class_move and the rest). The shape's
`book`, the sum of 1 / price, is the trader's thin early book here and Betfair's morning average in the fit; both medians are printed.
A horse withdrawn after the morning has no row at all (7.4% of the priced runners had none in second_stage_facts_1224's log). A row of NaN would be a look
ahead, and not even an unknown one: a column that was never missing in the fit reads NaN as 0. So such a runner is held at the market's share in every arm;
the forecast is printed with the row of NaN too (layer_nan), and the money on the races whose whole field has its features and the riders of the morning's
first card (a rider changed since is another look ahead: the change of rider is among the columns stage2_all read most).
"""
# needs: db
# needs: books
# live: yes
import logging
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

from research.lab import core, pool, stage2 as s2
from model import race_book as rb

sys.path.insert(0, str(core.ROOT / "research/queries/done"))
import second_stage_facts_1224 as sf  # noqa: E402

FORM = "y24"                    # the lead: y24 if lab-stage2-long-1224 passed, else ref
FORMS = {"ref": (False, {}, 500, 25), "y24": (True, {"learning_rate": 0.06}, 1600, 50)}          # 2024's races too, parameters, most trees, grid
ss, ac, sc, data_b, strategy = sf.ss, sf.ac, sf.sc, sf.data_b, sf.strategy
TAG, LEDGER_TAG, START, DRAWS = "stage2_live", "stage2-all-live-1224", sf.START, 20000
DAILY = "outputs/model_review_1224/second_stage/daily_facts.csv"                                  # run 51641826932's, layer and served as in daily_all.csv
READS = ("05:16", "08:00", "09:00")
PERIODS = (("2026-10-01", "2026-10-23"), ("2026-10-24", "2026-11-21"), ("2026-11-22", "2026-12-21"))     # by the price model then served
SHAPE = ["lm", "lf", "gap", "n", "book", "rk_m", "rk_f", "fav_m", "fav_f", "disagree", "gap_fav"]        # stage2.shape's columns
CUR = {"facts": None, "level": True, "A": None, "S": None}


# ---------------------------------------------------------------------------------------------- the fit
def dev_frame(lab, both):
    """stage2_long's rows: the gate's out-of-sample price (2024: the older one) with the miss memory two days old, whole races with a morning price."""
    te, old = np.flatnonzero(lab.fold >= 0), s2.earlier(lab, 43713746163, "research-iter124b", "oos_stack_b.csv")
    z = np.where(lab.fold >= 0, np.nan, old)
    z[te] = lab.base("gate_fxhm")[te]
    at, P = np.flatnonzero(np.isfinite(z)), np.full(lab.n, np.nan)
    P[at] = pool.Memory(lab.meta.iloc[at].reset_index(drop=True), lag=2).on(z[at])
    w = s2.frame(lab, {"gate": P})
    return w if both else w[w["race_date"] >= "2024-12-28"].reset_index(drop=True)


def fit(w, X, params, cap, step) -> dict:
    """{'S', 'A': the trees}, as stage2.walk would fit them for the month after w's last one."""
    S, q, mo = s2.shape(w, "gate"), rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"])), w["month"].to_numpy()
    inp, bsp, race = rb.closing_inputs(w.assign(morning_vol=0.0), model_col="gate"), w["bsp"].to_numpy(), w["race"].to_numpy()
    a, b, al = np.flatnonzero(mo < sorted(set(mo))[-2]), np.flatnonzero(mo >= sorted(set(mo))[-2]), np.arange(len(w))
    codes, two = lambda i: rb.race_codes(race[i]), lambda i: rb.fit_closing_model(inp.iloc[i], bsp[i], codes(i))  # noqa: E731
    lin = lambda m, i: m.design(inp.iloc[i]) @ m.beta  # noqa: E731
    c0, c, out = two(a), two(al), {}
    live = rb.load_closing_model(ss.MODEL)
    core.say(f"the two weights under the trees {np.round(c.beta[:2], 3)}, the served closing model's {np.round(live.beta[:2], 3)}")
    for k, M, few in (("S", S, 0.5), ("A", np.column_stack([S, X]).astype(np.float32), 0.1)):
        p = {**params, "feature_fraction": few}
        n = s2.grow(M[a], lin(c0, a), q[a], codes(a), cap, p, (M[b], lin(c0, b), q[b], codes(b)), step)
        core.say(f"{k}: {n} trees by {', '.join(sorted(set(mo))[-2:])} (at most {cap})")
        out[k] = s2.grow(M, lin(c, al), q, codes(al), n, p) if n else None
    if out["A"] is None:
        raise SystemExit("no trees chosen: the blend is the live rule, nothing to read")
    return out


def save(b, names) -> dict:
    """The trees as text under out/, their sizes, the features by gain."""
    path = {}
    for k, m in b.items():
        if m is not None:
            path[k] = str(core.out_dir() / f"{TAG}_{FORM}_{k}.txt")
            m.save_model(path[k])
            core.say(f"{path[k]}: {m.num_trees()} trees, {os.path.getsize(path[k]) / 1e6:.1f} MB")
            assert os.path.getsize(path[k]) < 60e6
    g = pd.Series(b["A"].feature_importance("gain"), index=names).sort_values(ascending=False)
    (g / g.sum()).round(6).rename("share").rename_axis("feature").reset_index().assign(column=lambda t: t["feature"].map({n: i for i, n in enumerate(names)})).to_csv(
        core.out_dir() / f"{TAG}_{FORM}_gain.csv", index=False)
    core.say(f"A: share of the gain on the shape {g[SHAPE].sum() / g.sum():.2f}, {int((g > 0).sum()):,} of {len(g):,} columns used; the first sixty (all in the csv): "
             + ", ".join(f"{n} {v / g.sum():.3f}" for n, v in g.iloc[:60].items()))
    return path


# ---------------------------------------------------------------------------------------------- the features' part at a book
def one(now, price) -> np.ndarray:
    """stage2.shape for one race, without pandas."""
    im, io = 1 / np.asarray(now, float), 1 / np.asarray(price, float)
    lm, lf = np.log(im / im.sum()), np.log(io / io.sum())
    rank = lambda v: (v > v[:, None]).sum(1) + ((v == v[:, None]).sum(1) + 1) / 2  # noqa: E731
    gap, rk, f = lf - lm, rank(lm), np.full(len(lm), 1.0)
    fav = gap[rk == 1]
    return np.column_stack([lm, lf, gap, f * len(lm), f * im.sum(), rk, rank(lf), f * lm.max(), f * lf.max(), f * np.abs(gap).mean(),
                            f * (fav[0] if len(fav) else np.nan)]).astype(np.float32)


def g(now, price) -> np.ndarray:
    s = one(now, price)
    got = [CUR["facts"].get(int(i)) for i in sf.CUR["sel"]]
    has = np.array([x is not None for x in got])
    empty = np.full(CUR["A"].num_feature() - s.shape[1], np.nan, np.float32)
    v = CUR["A"].predict(np.column_stack([s, np.array([empty if x is None else x for x in got])]), raw_score=True, num_threads=1)
    if CUR["S"] is not None:
        v = v - CUR["S"].predict(s, raw_score=True, num_threads=1)
    if CUR["level"] and not has.all():                         # the lab has no row for it: its own share stays where the market has it
        v[~has] = np.log(np.average(np.exp(v[has]), weights=1 / np.asarray(now, float)[has])) if has.any() else 0.0
    return v


sf.g = g                        # second_stage_facts_1224.with_facts, the trader's forecast with a features' part, reads this one


def live_rows(lab, d) -> np.ndarray:
    """The lab's row of every priced runner of the live days (-1: none), by day and horse as second_stage_live_1224.live_facts matches its facts."""
    at = lab.live_rows()[1]
    t = pd.DataFrame({"day": lab.meta["race_date"].to_numpy()[at], "k": lab.meta["horse_name"].iloc[at].map(ss.mm.horse_key).to_numpy(), "at": at})
    twice = t.duplicated(["day", "k"])
    x = d[["day", "market", "k", "bsp"]].merge(t[~twice], on=["day", "k"], how="left")
    has, ran = x["at"].notna().to_numpy(), (x["bsp"] > 1).to_numpy()
    b = lab.meta["bfsp"].to_numpy(float)[x["at"].fillna(0).astype(int)]
    n = x[has].assign(race=lab.race[x.loc[has, "at"].astype(int)]).groupby("market")["race"].nunique()
    core.say(f"live rows: {len(x):,} priced runners on {x['day'].nunique()} days, {has.sum():,} ({has.mean():.3f}) have the lab's features; of the {ran.sum():,} that ran "
             f"{(has & ran).sum() / max(ran.sum(), 1):.4f}, of the {(~ran).sum():,} that did not {(has & ~ran).sum() / max((~ran).sum(), 1):.4f}; the rest are held level; "
             f"{int(twice.sum())} lab rows a horse twice in a day, {int((n > 1).sum())} markets matched to more than one race; "
             f"the BSP of both sources within 2% on {(np.abs(np.log(x['bsp'].to_numpy()[has & ran] / b[has & ran])) < .02).mean():.4f}")
    if (has & ran).sum() < .9 * ran.sum() or (np.abs(np.log(x["bsp"].to_numpy()[has & ran] / b[has & ran])) < .02).mean() < .9:
        raise ValueError("the live runners do not join the lab's rows: nothing was priced or scored")
    return x["at"].fillna(-1).to_numpy(int)


def riders_kept(d) -> np.ndarray:
    """Whose rider in the results table is the one on the morning's first card."""
    card = [pd.DataFrame(columns=["day", "k", "then"])]
    for day in sorted(d["day"].unique()):
        c = data_b._csv(sorted(k)[0], dtype=str) if (k := data_b._ls(f"racecards/{day}_")) else pd.DataFrame()
        if "jockey_name" in c:
            card.append(pd.DataFrame({"day": day, "k": c["horse_name"].map(ss.mm.horse_key), "then": c["jockey_name"]}).drop_duplicates("k"))
    x = d[["day", "k"]].merge(ss.results(d["day"].min(), d["day"].max())[["day", "k", "jockey_name"]], on=["day", "k"], how="left").merge(pd.concat(card), on=["day", "k"], how="left")
    then, now = (x[c].fillna("").map(ss.mm.name_key) for c in ("then", "jockey_name"))
    both, same = (then != "") & (now != ""), then == now
    core.say(f"riders: {len(card) - 1} days with a card, {both.sum():,} of {len(x):,} runners with a rider on the card and in the results, {(both & same).sum() / max(both.sum(), 1):.4f} the same")
    return (both & same).to_numpy()


# ---------------------------------------------------------------------------------------------- a day
def forecasts(D, written, price, ways, model) -> list:
    """The race cross-entropy to the BSP book of every way at the first whole book from each time of READS, once the day's prices were out."""
    rows = []
    for m in D.markets:
        polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED" and t >= pd.Timestamp(written)]
        for hh in READS:
            at = datetime(D.day.year, D.day.month, D.day.day, *map(int, hh.split(":")), tzinfo=ss.UK).astimezone(timezone.utc)
            z = [b for t, b in polls if at <= t <= at + timedelta(minutes=12)]
            r = [(s, v) for s, v in z[0].runners.items() if v.status == "ACTIVE"] if z else []
            bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
            ran = bsp > 1
            if len(r) < 2 or ran.sum() < 2 or any(not v.back or (m.market_id, s) not in price["p"] for s, v in r):
                continue
            now, tgt, out = rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r]), 1 / bsp[ran], []
            sf.CUR["sel"] = [int(s) for s, _ in r]
            miss, sd, push = ~np.array([s in ways["layer_all"][1] for s in sf.CUR["sel"]]), np.nan, np.nan
            for a, (c, facts, level) in ways.items():
                q = np.array([price[c][(m.market_id, s)] for s, _ in r])
                e = model.predict(rb.closing_inputs(pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": q, "morning_vol": 0.0})), np.zeros(len(r), int))
                if facts is not None:
                    CUR["facts"], CUR["level"] = facts, level
                    v = g(now, q)
                    e = sf.renorm(np.log(e) + v)
                    sd = v.std() if a == "layer_all" else sd
                    push = v[miss].mean() - v[~miss].mean() if a == "layer_nan" and miss.any() and not miss.all() else push
                out.append(float(-(tgt / tgt.sum() * np.log(e[ran] / e[ran].sum())).sum()))          # given the horses that ran
            rows.append((str(D.day), m.market_id, hh, len(r), int(miss.sum()), (1 / now).sum(), sd, push, *out))
    return rows


def day_job(job):
    """(day, the forecast's rows, the arms' bets, what went wrong)."""
    day, new, X, path = job
    logging.disable(logging.INFO)                                                         # the Session's own, a line a session
    try:
        D, rem, written = ss.load(day)
        if D is None:
            return day, None, None, "no data found"
        import lightgbm as lgb
        CUR["A"], CUR["S"] = (lgb.Booster(model_file=path[k]) if k in path else None for k in "AS")
        sel, has = new["sel"].to_numpy(int), new["at"].to_numpy() >= 0
        true, rng, shuf = {s: x for s, x, h in zip(sel.tolist(), X, has) if h}, np.random.default_rng(1224), {}
        for _, i in new.reset_index(drop=True).groupby("market").groups.items():
            i = np.asarray(i)[has[np.asarray(i)]]                                         # dealt among the runners who have some
            shuf.update({int(s): X[j] for s, j in zip(sel[i], i[rng.permutation(len(i))])})
        price = {c: {(str(m), int(s)): float(p) for m, s, p in new[["market", "sel", c]].itertuples(index=False)} for c in ("p", "p_mem")}
        L = SimpleNamespace(**vars(D))
        L.preds = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        L.preds["predicted_bfsp"] = [price["p_mem"].get((str(m), int(s)), p) for m, s, p in L.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
        ways = {"served": ("p", None, True), "served_all": ("p", true, True), "layer": ("p_mem", None, True), "layer_all": ("p_mem", true, True),
                "layer_placebo": ("p_mem", shuf, True), "layer_nan": ("p_mem", true, False)}
        rows = forecasts(D, written, price, ways, rb.load_closing_model(ss.MODEL))
        bets, old, plan = [], ac.ReplayExchange, strategy._plan_closing_clv

        def known(live, cfg):
            sf.CUR["sel"] = [int(r.selection_id) for r in live]
            return plan(live, cfg)
        try:
            ac.ReplayExchange, strategy._plan_closing_clv = ss.LevelExchange, known
            for a in ("served_all", "layer_all", "layer_placebo", "layer")[:4 if day >= START else 1]:
                c, CUR["facts"], CUR["level"] = ways[a]
                rb.race_expected_clv = ss.ORIG if CUR["facts"] is None else sf.with_facts
                bets.append(data_b.replay_day(L if c == "p_mem" else D, {a: {}}, DRAWS, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange, strategy._plan_closing_clv, rb.race_expected_clv = old, plan, ss.ORIG
        bets = [b for b in bets if len(b)]
        return day, rows, pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, None, traceback.format_exc(limit=5)


def replay(d, X, path, days):
    """Every day through day_job, three at a time; (rows, bets, the days read)."""
    tic, res = time.time(), []
    jobs = ((x, d[d["day"] == x], X[(d["day"] == x).to_numpy()], path) for x in days)
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1)), mp_context=multiprocessing.get_context("spawn")) as ex:
        for r in ex.map(day_job, jobs):
            res.append(r)
            if r[3] or len(res) % 10 == 0:
                core.say(f"   {r[0]}: {r[3] or f'{len(res)} of {len(days)} days in {(time.time() - tic) / 60:.0f} min'}")
    bets = [b for _, _, b, _ in res if b is not None]
    return [x for _, a, _, _ in res for x in a or []], pd.concat(bets, ignore_index=True) if bets else pd.DataFrame(columns=["id"]), [x for x, _, _, n in res if not n]


# ---------------------------------------------------------------------------------------------- the reading
def net(b, on):
    return sc.daily_series(sc.check_bets(b.drop(columns="id")), days=on).reindex(on, fill_value=0.0)["pnl"]


def total(b, on):
    """(GBP a day, staked a day, expected and got) of one arm's bets on the days `on`."""
    v = b[~b["void"].astype(bool)]
    got = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
    return (net(b, on), v.groupby("race_date")["stake"].sum().reindex(on, fill_value=0.0),
            (np.average(v["edge"], weights=v["stake"]), got.sum() / v["stake"].sum()))


def read_forecast(rows):
    R = pd.DataFrame(rows, columns=["day", "market", "read", "n", "missing", "book", "g_sd", "g_missing", "served", "served_all", "layer", "layer_all", "layer_placebo", "layer_nan"])
    R.to_csv(core.out_dir() / f"{TAG}_reads.csv", index=False)
    core.say("\nTHE CLOSING FORECAST, race cross-entropy against the BSP book x 1000, reads after the day's price file was written")
    for a, b, z, say in (("layer_all", "layer", R, ""), ("layer_placebo", "layer", R, ""), ("layer_nan", "layer", R, ""), ("served_all", "served", R, ""),
                         ("layer_all", "layer", R[R["missing"] == 0], ", every runner with features"), ("layer_all", "layer", R[R["missing"] > 0], ", a runner or more without")):
        for hh, x in z[z["day"] >= (START if b == "layer" else "2026")].groupby("read"):
            q = np.array(ss.ratio(x[a] - x[b], np.ones(len(x)), x["day"])) * 1e3
            core.say(f"   {a} less {b} at {hh}{say}: {len(x):,} races, {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f}); level {1e3 * x[b].mean():.1f}")
    x = R.groupby("read").agg(races=("n", "size"), runners=("n", "mean"), missing=("missing", "mean"), book_median=("book", "median"), g_sd=("g_sd", "mean"), g_missing=("g_missing", "mean"))
    core.say("   the books read, the features' part, and the push a row of NaN would have on a runner without features:\n" + x.round(3).to_string())


def read_money(pnl, stake, exp, same=True) -> dict:
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(z, float), None, 10_000, 7, 0.90))  # noqa: E731
    core.say("\nTHE LIVE RULE on the recorded books, closed at the BSP after cuts")
    for a in pnl:
        e = f"; expected {exp[a][0]:+.2%}, got {exp[a][1]:+.2%}" if a in exp else ""
        core.say(f"   {a}: {len(pnl[a])} days, GBP{pnl[a].mean():+.2f} a day (sd {pnl[a].std(ddof=1):.0f}), GBP{stake[a].mean():,.0f} staked a day, {100 * pnl[a].sum() / stake[a].sum():.2f} per 100{e}")
    nt, r = sf.trials.count_rules(sf.trials.parse(sf.trials.LEDGER.read_text())[0], "horse_racing"), {}
    for p, q in (("layer_all", "layer"), ("layer_all", "layer_facts"), ("layer_placebo", "layer"), ("served_all", "served"), ("served_all", "served_facts")):
        i = pnl[p].index.intersection(pnl[q].index)
        x, sp, sq = (pnl[p] - pnl[q]).loc[i], stake[p].loc[i].sum(), stake[q].loc[i].sum()
        e = pnl[p].loc[i] * sq / sp - pnl[q].loc[i]
        r[p, q] = f(x), f(e)
        core.say(f"   {p} less {q}: GBP a day {r[p, q][0]}; at equal stakes {r[p, q][1]}; last 20 days {f(x.iloc[-20:])}; ahead {int((x > 0).sum())} of {len(x)}; "
                 f"DSR {sf.overfit.dsr_check(x.to_numpy(float), nt, None)['dsr']} ({nt:,} trials)")
        core.say("      by the price model then served: " + "; ".join(f"{a[5:]} to {b[5:]} {f(z)} on {len(z)}" for a, b in PERIODS if len(z := x[(x.index >= a) & (x.index <= b)]) > 1))
    up = lambda k: r[k][0][1] > 0 and r[k][1][1] > 0  # noqa: E731
    clean = r["layer_placebo", "layer"][0][1] <= 0
    for name, q in (("R1", "layer"), ("R2", "layer_facts")):
        core.say(f"READING {name}, layer_all less {q}: {'PASS' if up(('layer_all', q)) and clean else 'FAIL'}{'' if same or q == 'layer' else ', NOT AS REGISTERED (layer did not repeat on every day)'} "
                 f"(placebo {'not above zero' if clean else 'ABOVE ZERO'})")
    return r


def registered():
    """One read: refuses before the test is in the ledger and after its result."""
    kinds = [x.get("kind") for x in sf.trials.parse(sf.trials.LEDGER.read_text())[0] if x.get("tag") == LEDGER_TAG]
    if "preregistration" not in kinds or "result" in kinds:
        raise SystemExit(f"{LEDGER_TAG}: {'read already' if 'result' in kinds else 'not registered'}; the live days stay shut")


def run(lab):
    registered()
    lab.live_rows()                                                                       # refuses without LAB_LIVE=1
    first = pd.read_csv(core.ROOT / DAILY, index_col=0)
    again = pd.read_csv(core.ROOT / sf.FILES / "daily_all.csv", index_col=0)
    assert np.allclose(first[["pnl_layer", "pnl_served"]], again[["pnl_layer", "pnl_served"]], equal_nan=True) and len(first) == 82 and first.index.max() < "2026-12-22"
    if data_b._modified(f"predictions/{sf.AGAIN[-1]}.csv") is None or not os.path.getsize("horse_racing.db"):
        raise SystemExit("no data found: S3 or horse_racing.db cannot be read")          # before the fit, not after it
    both, *how = FORMS[FORM]
    w = dev_frame(lab, both)
    X = np.column_stack([lab.X(w["at"].to_numpy()), w["race_date"] < "2024-12-28"]).astype(np.float32)
    core.say(f"\nfit {FORM}: {len(w):,} runners in {w['race'].nunique():,} whole races, {w['race_date'].min()} to {w['race_date'].max()}, {X.shape[1]:,} columns beside the shape")
    names = [*SHAPE, *lab.names, "price_of_2024"]
    path = save(fit(w, X, *how), names)
    nan, book = np.isnan(X).mean(0), (1 / w["morningwap"]).groupby(w["race"]).sum()
    del w, X
    os.environ["OMP_NUM_THREADS"] = "1"                                                   # the workers'
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as ex:       # LightGBM hangs in a fork after a fit
        got = list(ex.map(ss.prices, [str(x) for x in first.index]))
    bad = {x: n for x, y, n in got if y is None}
    if bad:                                                                               # every one of these days has been replayed before
        raise SystemExit(f"nothing was scored: {bad}")
    d = ss.with_memory(pd.concat([x for _, x, _ in got], ignore_index=True), ss.COEF)
    d["at"] = live_rows(lab, d)
    has = d["at"].to_numpy() >= 0
    X = np.full((len(d), len(lab.names) + 1), np.nan, np.float32)
    X[has, :-1], X[has, -1] = lab.X(d.loc[has, "at"].to_numpy()), 0.0
    gap = pd.Series(np.isnan(X[has]).mean(0) - nan, index=names[len(SHAPE):])
    core.say("share missing, live less fit, the ten furthest apart: " + ", ".join(f"{n} {gap[n]:+.3f}" for n in gap.abs().sort_values(ascending=False).index[:10])
             + f"; the fit's book of morning average prices, median {book.median():.3f} (5% to 95% {book.quantile(.05):.3f} to {book.quantile(.95):.3f})")
    days = sorted(d["day"].unique())
    rows, bets, ok = replay(d, X, path, days)
    late, iv = [x for x in ok if x >= START], lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(z, float), None, 10_000, 7, 0.90))
    pnl = {a: first[f"pnl_{a}"].reindex(ok).dropna() for a in ("served", "served_facts", "layer_facts")}
    stake, exp = {a: first.loc[pnl[a].index, f"stake_{a}"] for a in pnl}, {}
    for a, b in bets.groupby("id"):
        pnl[a], stake[a], exp[a] = total(b, ok if a[0] == "s" else late)
    off, held = (pnl["layer"] - first["pnl_layer"].reindex(late)).abs(), int(first["pnl_layer"].notna().sum())
    same = off.max() < 1 and len(late) == held
    core.say(f"layer on {len(late)} of {held} days beside its committed totals: largest difference GBP{off.max():.4f}, {int((off >= 0.01).sum())} days apart "
             f"{'(repeats)' if same else '!! DOES NOT REPEAT: layer_facts, served and served_facts are of another replay'}")
    bets.to_csv(core.out_dir() / f"{TAG}_bets.csv", index=False, float_format="%.6g")
    pd.concat([pd.DataFrame(pnl).add_prefix("pnl_"), pd.DataFrame(stake).add_prefix("stake_")], axis=1).to_csv(core.out_dir() / f"{TAG}_daily.csv")
    read_forecast(rows)
    read_money(pnl, stake, exp, same)
    whole = pd.Series(has & riders_kept(d)).groupby(d["market"].astype(str)).all()
    b = bets[bets["race_key"].astype(str).isin(whole.index[whole])]
    x, y = (net(b[b["id"] == a], late) for a in ("layer_all", "layer"))
    core.say(f"beside, the {whole.mean():.3f} of the races whose every priced runner has its features and the morning's rider: layer_all less layer GBP a day {iv(x - y)}, in the others "
             f"{iv(pnl['layer_all'] - pnl['layer'] - (x - y))}")


if __name__ == "__main__":          # a spawned worker imports this file again
    core.main(run)

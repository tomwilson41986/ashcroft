"""ev-draws-replay-1224 (to be registered in the ledger before the run; read-only): the served expected CLV without the
tilt its own draws add, through the trader's own Session.

model/race_book.py race_expected_clv forecasts the closing probabilities q_hat by a conditional logit whose fit already
makes q_hat the MEAN of the BSP book, then averages 20,000 log-normal draws around q_hat (sigma 0.347 for every runner
without volume), each renormalised to the race. That average is not q_hat: to second order it is
q_hat x (1 + (exp(sigma^2) - 1) x (sum q^2 - q_hat)), so a favourite loses and an outsider gains expected CLV that no
data put there. The spread-aware forecast (closing_spread.json) uses no draws, so it does not have the fault.

Part A (reads at 05:16, 06:00, 07:00, 08:00, 09:00 UK): expected CLV at the best back under `served` and `nodraw`
(back x q_hat x book - 1) against back / BSP - 1, by price and by expected-CLV band; the runners each calls a bet at 3%.
Part B (the live rule, research/strat100/data_b.RULE): arms base (served, 3%), nodraw_30 (3%) and nodraw_m (the bar at
which nodraw asks the served number of runner-reads over the bar, from the days before only): a better ranking and a
smaller book are told apart. Closed at the BSP, cut by the non-runners' factors, 2% on each market's net.

Part A drops later non-runners the trader could not know of, so it is descriptive; part B decides. Days 5 Nov - 21 Dec 2026 only. Days from 22 Dec belong to spread-close-forward-1222 and are never opened here.
Reading: ADOPTION IS NOT DECIDED HERE (the days are not blind). PROMISING if nodraw_30 less base, GBP a day, has its 90%
day-bootstrap interval above zero and the last 15 days the same sign; NEUTRAL FIX if the interval includes zero and part
A shows nodraw's bias (expected less realised) by price nearer zero in at least 5 of 7 price bands; else CLOSED.

Part C (dropped before the run: race-types-1022 already read race-type weights): do non-handicaps want other weights? Our price's error has a spread of 0.55 in log
price there against 0.40 in handicaps (development window). Conditional logit to the BSP book on the market as read, our
price and the mid, with and without each times non-handicap (the race's name), fitted on the days before (at least 10):
race cross-entropy, 90% day interval. WORTH REGISTERING only if the interval is below zero. It is not the frozen
spread-aware forecast and changes nothing in it.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from model import race_book as rb  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 11, 5), date(2026, 12, 21), 10
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to the registered forward test"
READS = ("05:16", "06:00", "07:00", "08:00", "09:00")
SERVED = rb.race_expected_clv
MODEL = "data/models/closing_model_novol.json"
PB = [1, 3, 5, 8, 13, 21, 50, 201]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def at(d, hhmm):
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime(d.year, d.month, d.day, h, m, tzinfo=UK).astimezone(timezone.utc)


def nodraw(back, lay, model_price, matched, model, n_draws=0, rng=None, market=None):
    """race_expected_clv with q_hat itself as the mean of the closing book."""
    back = np.asarray(back, float)
    now = rb.market_now(back, lay) if market is None else np.asarray(market, float)
    d = pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": np.asarray(model_price, float),
                      "morning_vol": np.asarray(matched, float)})
    inv = model.book * model.predict(rb.closing_inputs(d), np.zeros(len(d), int))
    return back * inv - 1.0, 1.0 / inv


def load(day):
    from research.arms import core as ac
    with data_b._memo_s3():
        D = ac.load_day(date.fromisoformat(day), "win")
        rem = data_b.removals_of(data_b.read_raw(day)) if D is not None else None
    return D, rem


def reads(day):
    """Every whole race at the five reads: one row a runner."""
    try:
        D, _ = load(day)
        if D is None:
            return day, None, "no data found"
        model = rb.load_closing_model(MODEL)
        price = {(str(m), int(s)): float(p) for m, s, p in
                 D.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)}
        rows = []
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                x = [(t, b) for t, b in polls if at(D.day, hh) <= t <= at(D.day, hh) + timedelta(minutes=12)]
                if not x:
                    continue
                r = [(s, z) for s, z in x[0][1].runners.items() if z.status == "ACTIVE"
                     and D.settled.get((m.market_id, s), (0,))[0] > 1]
                if len(r) < 2 or any(not z.back or (m.market_id, s) not in price for s, z in r):
                    continue
                back = np.array([z.back[0][0] for _, z in r], float)
                lay = np.array([z.lay[0][0] if z.lay else np.nan for _, z in r], float)
                ours = np.array([price[(m.market_id, s)] for s, _ in r], float)
                now, zero = rb.market_now(back, lay), np.zeros(len(r))
                seed = np.random.default_rng(sum(int(s) for s, _ in r) % 2 ** 32)
                e0, _ = SERVED(back, lay, ours, zero, model, n_draws=20000, rng=seed, market=now)
                e1, _ = nodraw(back, lay, ours, zero, model, market=now)
                for i, (s, _) in enumerate(r):
                    rows.append((day, m.market_id, hh, s, back[i], lay[i], ours[i], len(r), e0[i], e1[i],
                                 D.settled[(m.market_id, s)][0], now[i],
                                 not any(k in m.name.lower() for k in ("hcap", "handicap", "nursery"))))
        return day, pd.DataFrame(rows, columns=["day", "market", "read", "sel", "back", "lay", "ours", "n", "served",
                                                "nodraw", "bsp", "now", "nonhcap"]), ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=3)


def replay(job):
    day, bar_m = job
    try:
        from research.arms import core as ac
        from research.strat100 import strategies_b_live as S
        rule_cls, _ = S.session_classes()
        D, rem = load(day)
        d, out = date.fromisoformat(day), []
        for arm, (fn, bar) in {"base": (SERVED, 0.03), "nodraw_30": (nodraw, 0.03), "nodraw_m": (nodraw, bar_m)}.items():
            rb.race_expected_clv = fn
            if arm in ("base", "nodraw_30"):
                ac.set_plan_cfg(ac.make_cfg(**{**data_b.RULE, "clv_bar": 0.0, "clv_draws": 20000}), reset=True)
            cfg = ac.make_cfg(**{**data_b.RULE, "clv_draws": 20000, "clv_bar": bar})
            led, _, _ = ac.run_session(D, rule_cls, cfg, {"_D": D}, at(d, "05:13"), t_end=at(d, "10:03"))
            b = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)] \
                if len(led) and "event" in led.columns else pd.DataFrame()
            out.append(data_b._orders_to_bets(b, D, "back", rem).assign(id=arm))
        out = [b for b in out if len(b)]
        return day, pd.concat(out, ignore_index=True) if out else None, ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=5)
    finally:
        rb.race_expected_clv = SERVED


def boot(x):
    return tuple(round(v, 2) for v in sc.day_bootstrap(np.asarray(x, float), None, 10_000, 7, 0.90))


def part_a(R):
    a = pd.concat(R.values(), ignore_index=True)
    a["real"] = a["back"] / a["bsp"] - 1.0
    a = a[a["back"] <= 200]
    a["stake"] = np.minimum(np.maximum(400 / (a["back"] - 1), 15), 200)
    a["band"] = pd.cut(a["back"], PB)
    print(f"\nPart A: {len(a):,} runner-reads, {a['market'].nunique():,} races. Every runner: mean expected and realised "
          "CLV at the back (no cuts)")
    t = a.groupby("band", observed=True)[["served", "nodraw", "real"]].mean()
    t["tilt"] = t["served"] - t["nodraw"]
    t["n"] = a.groupby("band", observed=True).size()
    print(t.round(4).to_string())
    print("nodraw nearer the realised in", int(((t["nodraw"] - t["real"]).abs() < (t["served"] - t["real"]).abs()).sum()),
          "of", len(t), "bands")
    over = a["back"] >= a["ours"]
    for nm, sel in {"bets under both": (a["served"] >= .03) & (a["nodraw"] >= .03),
                    "served only (the tilt's bets)": (a["served"] >= .03) & (a["nodraw"] < .03),
                    "nodraw only": (a["served"] < .03) & (a["nodraw"] >= .03)}.items():
        z = a[sel & over]
        if len(z):
            print(f"{nm}: {len(z):,} runner-reads, stake {z['stake'].sum():,.0f}, median back {z['back'].median():.1f}, expected "
                  f"served {np.average(z['served'], weights=z['stake']):+.2%}, nodraw {np.average(z['nodraw'], weights=z['stake']):+.2%}, "
                  f"realised {np.average(z['real'], weights=z['stake']):+.2%} (level {z['real'].mean():+.2%})")
    b = a[over & (a["served"] >= .0)].copy()
    for c in ("served", "nodraw"):
        b["e"] = pd.cut(b[c], [0, .015, .03, .05, .08, .12, .2, 9])
        g = b.groupby("e", observed=True)
        print(f"\nby {c} expected CLV, stake-weighted\n" + pd.DataFrame({
            "n": g.size(), "expected": g.apply(lambda x: np.average(x[c], weights=x["stake"])),  # noqa: B023
            "realised": g.apply(lambda x: np.average(x["real"], weights=x["stake"]))}).round(4).to_string())


def part_c(R):
    a = pd.concat(R.values(), ignore_index=True)
    g = pd.factorize(a["day"] + a["market"] + a["read"])[0]
    lsm = lambda x: rb.group_log_softmax(-np.log(x), g)  # noqa: E731
    mid = np.sqrt(a["back"] * np.where(a["lay"] > 1, a["lay"], a["back"])).to_numpy(float)
    X0 = np.column_stack([lsm(a["now"].to_numpy(float)), lsm(a["ours"].to_numpy(float)), lsm(mid)])
    X1 = np.column_stack([X0, X0 * a["nonhcap"].to_numpy(float)[:, None]])
    q = rb.normalise_within(1 / a["bsp"].to_numpy(float), g)
    days = np.array(sorted(R))

    def fit(X, t):
        gt = pd.factorize(g[t])[0]
        n = gt.max() + 1

        def f(b):
            lp = rb.group_log_softmax(X[t] @ b, gt)
            return -(q[t] @ lp) / n + 5e-4 * b @ b, -((q[t] - np.exp(lp))[:, None] * X[t]).sum(0) / n + 1e-3 * b
        return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
    gain = []
    for d in days[WARM:]:
        t, v = (a["day"] < d).to_numpy(), (a["day"] == d).to_numpy()
        gv = pd.factorize(g[v])[0]
        ce = [-(q[v] @ rb.group_log_softmax(X[v] @ fit(X, t), gv)) / (gv.max() + 1) for X in (X0, X1)]
        gain.append(ce[1] - ce[0])
    print(f"\nPart C: non-handicap weights, race cross-entropy less without them, by day: mean {np.mean(gain):+.5f}, 90% "
          f"({np.percentile(np.random.default_rng(7).choice(gain, (10000, len(gain))).mean(1), [5, 95]).round(5)}), better on "
          f"{sum(x < 0 for x in gain)} of {len(gain)} days; {a.loc[a['nonhcap'], 'market'].nunique()} non-handicaps of "
          f"{a['market'].nunique()} races; last weights {fit(X1, np.ones(len(a), bool)).round(3)}")


def main():
    tic = time.time()
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        R = {d: p for d, p, n in ex.map(reads, days) if (p is not None and len(p)) or print(f"-- {d}: {n}")}
    use = sorted(R)
    print(f"{len(use)} of {len(days)} days read, {(time.time() - tic) / 60:.0f} min")
    part_a(R)
    jobs = []
    for k, d in enumerate(use):
        if k >= WARM:
            p = pd.concat([R[x] for x in use[:k]])
            p = p[(p["back"] >= p["ours"]) & (p["back"] <= 200)]
            jobs.append((d, float(np.quantile(p["nodraw"], 1 - (p["served"] >= .03).mean()))))
    print(f"\nPart B: the matched bar runs {min(j[1] for j in jobs):.4f} to {max(j[1] for j in jobs):.4f}")
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(replay, jobs))
    for d, b, n in res:
        if n:
            print(f"-- {d}: {n}")
    ok = [d for d, b, n in res if not n]
    bets = pd.concat([b for _, b, n in res if b is not None], ignore_index=True)
    os.makedirs("out/ev_draws_1224", exist_ok=True)
    bets.to_csv("out/ev_draws_1224/bets.csv.gz", index=False)
    arms, daily, rows = ("base", "nodraw_30", "nodraw_m"), {}, []
    for a in arms:
        b = bets[bets["id"].eq(a)]
        ds = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)
        daily[a] = ds["pnl"]
        v = b[~b["void"].astype(bool)].sort_values("ts")
        cl = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        first = ~v.duplicated(["race_key", "selection"])
        rows.append({"arm": a, "bets": len(v), "horses": int(first.sum()), "stake_a_day": v["stake"].sum() / len(ok),
                     "gbp_a_day": ds["pnl"].mean(), "sd": ds["pnl"].std(ddof=1), "clv": cl.sum() / v["stake"].sum(),
                     "expected": (v["stake"] * v["edge"]).sum() / v["stake"].sum(),
                     "first_clv": cl[first].sum() / v.loc[first, "stake"].sum(),
                     "topup_expected": (v["stake"] * v["edge"])[~first].sum() / max(v.loc[~first, "stake"].sum(), 1e-9),
                     "topup_clv": cl[~first].sum() / max(v.loc[~first, "stake"].sum(), 1e-9)})
    print(f"\n{len(ok)} days {ok[0]}..{ok[-1]}\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    lines, _ = trials.parse(trials.LEDGER.read_text())
    nt = trials.count_rules(lines, "horse_racing")
    sh = [sc.daily_sharpe(daily[a] - daily["base"]) for a in arms[1:]]
    for a in arms[1:]:
        x = (daily[a] - daily["base"]).to_numpy(float)
        print(f"{a} less base, GBP a day {boot(x)}; last 15 days {boot(x[-15:])}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"DSR {overfit.dsr_check(x, nt, sh)}")
    v = bets[~bets["void"].astype(bool)].copy()
    v["gbp"] = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
    v["exp"] = v["stake"] * v["edge"]
    v["band"] = pd.cut(v["entry_price"], PB)
    t = v.groupby(["id", "band"], observed=True)[["stake", "exp", "gbp"]].sum()
    t["expected"], t["clv"] = t["exp"] / t["stake"], t["gbp"] / t["stake"]
    print("\nexpected and realised CLV after cuts by price\n" + t[["stake", "expected", "clv"]].unstack(0).round(4).to_string())
    print("\nby day\n" + pd.DataFrame(daily).round(1).T.to_string())
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

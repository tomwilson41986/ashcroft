"""spread-close-replay-1221 (ledger, registered before the run; read-only): the spread-aware BSP forecast of
second-stage-1221 (A2: the served market read, our price, the mid of back and lay, and the spread's interactions)
in place of the trader's served closing model, through the trader's own Session, at bars of 3%, 1.5% and 0%.

Pass 1 reads each day's books at 05:16, 06:00, 07:00, 08:00 and 09:00 UK (whole races, every runner priced, a BSP).
Pass 2 replays each day from the 11th on with the forecast fitted on the days before it only. Expected CLV is back x
q_hat - 1 (q_hat the fitted share of a book of 1). Everything else is the live rule (research/strat100/data_b.RULE).
Closed at the BSP, cut by the non-runners' factors after each fill, 2% on each market's net.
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
FIRST, LAST, WARM = date(2026, 11, 5), date(2026, 12, 19), 10
READS = ("05:16", "06:00", "07:00", "08:00", "09:00")
ARMS = {"base": (None, 0.03), "A2_30": ("A2", 0.03), "A2_15": ("A2", 0.015), "A2_00": ("A2", 0.0)}
SERVED = rb.race_expected_clv
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def at(d, hhmm):
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime(d.year, d.month, d.day, h, m, tzinfo=UK).astimezone(timezone.utc)


def lsm(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def design(back, lay, model_price, market):
    """The forecast's inputs for one race, as at a live read (a runner with no back is read at ``market``)."""
    back, lay = np.asarray(back, float), np.asarray(lay, float)
    b = np.where(np.isfinite(back), back, market)
    haslay = np.isfinite(lay) & (lay > 1)
    mid = np.sqrt(b * np.where(haslay, lay, b))
    spr = np.clip(np.where(haslay, np.log(np.where(haslay, lay, 1.0) / b), np.log(2.0)), 0, 1.5)
    lm, lf, lmid = lsm(-np.log(market)), lsm(-np.log(np.asarray(model_price, float))), lsm(-np.log(mid))
    return np.column_stack([lm, lf, lmid, lmid * spr, lf * spr])


def load(day):
    from research.arms import core as ac
    with data_b._memo_s3():
        D = ac.load_day(date.fromisoformat(day), "win")
        rem = data_b.removals_of(data_b.read_raw(day)) if D is not None else None
    return D, rem


def reads(day):
    try:
        D, _ = load(day)
        if D is None:
            return day, None, "no data found"
        price = {(str(m), int(s)): float(p) for m, s, p in
                 D.preds[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)}
        X, q, g, n = [], [], [], 0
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
                X.append(design(back, lay, [price[(m.market_id, s)] for s, _ in r], rb.market_now(back, lay)))
                iv = 1 / np.array([D.settled[(m.market_id, s)][0] for s, _ in r])
                q.append(iv / iv.sum())
                g.append(np.full(len(r), n))
                n += 1
        return day, (np.vstack(X), np.concatenate(q), np.concatenate(g)) if X else None, ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=3)


def fit(parts, l2=1e-3):
    X, q = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    off = np.cumsum([0] + [p[2].max() + 1 for p in parts[:-1]])
    g = np.concatenate([p[2] + o for p, o in zip(parts, off)])
    n = g.max() + 1

    def f(b):
        z = X @ b
        m = np.full(n, -np.inf)
        np.maximum.at(m, g, z)
        e = np.exp(z - m[g])
        p = e / np.bincount(g, weights=e)[g]
        return -np.sum(q * np.log(np.clip(p, 1e-12, 1))) / n + l2 * b @ b / 2, -((q - p)[:, None] * X).sum(0) / n + l2 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def replay(job):
    day, beta = job
    try:
        from research.arms import core as ac
        from research.strat100 import strategies_b_live as S
        rule_cls, _ = S.session_classes()
        D, rem = load(day)
        d = date.fromisoformat(day)

        def spread_clv(back, lay, model_price, matched, model, n_draws=0, rng=None, market=None):
            now = rb.market_now(np.asarray(back, float), np.asarray(lay, float)) if market is None else np.asarray(market, float)
            p = np.exp(lsm(design(back, lay, model_price, now) @ beta))
            return np.asarray(back, float) * p - 1.0, 1.0 / p
        out = []
        for arm, (kind, bar) in ARMS.items():
            rb.race_expected_clv = spread_clv if kind else SERVED
            if arm in ("base", "A2_30"):
                ac.set_plan_cfg(ac.make_cfg(**{**data_b.RULE, "clv_bar": 0.0, "clv_draws": 20000}), reset=True)
            cfg = ac.make_cfg(**{**data_b.RULE, "clv_draws": 20000, "clv_bar": bar})
            led, _, _ = ac.run_session(D, rule_cls, cfg, {"_D": D}, at(d, "05:13"), t_end=at(d, "10:03"))
            b = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)] \
                if len(led) and "event" in led.columns else pd.DataFrame()
            out.append(data_b._orders_to_bets(b, D, "back", rem).assign(id=arm))
        rb.race_expected_clv = SERVED
        out = [b for b in out if len(b)]
        return day, pd.concat(out, ignore_index=True) if out else None, ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=5)


def boot(x):
    return tuple(round(v, 2) for v in sc.day_bootstrap(np.asarray(x, float), None, 10_000, 7, 0.90))


def main():
    tic = time.time()
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        R = {d: p for d, p, n in ex.map(reads, days) if p is not None or print(f"-- {d}: {n}")}
    use = sorted(R)
    print(f"pass 1: {len(use)} of {len(days)} days, {sum(p[2].max() + 1 for p in R.values()):,} race reads, "
          f"{(time.time() - tic) / 60:.0f} min")
    jobs = [(d, fit([R[x] for x in use[:k]])) for k, d in enumerate(use) if k >= WARM]
    print("weights (lm, lf, lmid, lmid x spread, lf x spread): first " + str(jobs[0][1].round(3)) + ", last "
          + str(jobs[-1][1].round(3)))
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(replay, jobs))
    for d, b, n in res:
        if n:
            print(f"-- {d}: {n}")
    ok = [d for d, b, n in res if not n]
    bets = pd.concat([b for _, b, n in res if b is not None], ignore_index=True)
    os.makedirs("out/spread_close_1221", exist_ok=True)
    bets.to_csv("out/spread_close_1221/bets.csv.gz", index=False)
    daily, rows = {}, []
    for a in ARMS:
        b = bets[bets["id"].eq(a)]
        ds = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)
        daily[a] = ds["pnl"]
        v = b[~b["void"].astype(bool)].sort_values("ts")
        cl = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        first = ~v.duplicated(["race_key", "selection"])
        daily[a + "_stake"] = v.groupby("race_date")["stake"].sum().reindex(ok, fill_value=0.0)
        rows.append({"arm": a, "bets": len(v), "horses": int(first.sum()), "stake_a_day": v["stake"].sum() / len(ok),
                     "gbp_a_day": ds["pnl"].mean(), "sd": ds["pnl"].std(ddof=1), "sharpe": ds["pnl"].mean() / ds["pnl"].std(ddof=1),
                     "worst": ds["pnl"].min(), "down_days": int((ds["pnl"] < 0).sum()), "clv": cl.sum() / v["stake"].sum(),
                     "expected": (v["stake"] * v["edge"]).sum() / v["stake"].sum(),
                     "first_clv": cl[first].sum() / v.loc[first, "stake"].sum(),
                     "topup_clv": cl[~first].sum() / max(v.loc[~first, "stake"].sum(), 1e-9)})
    print(f"\n{len(ok)} days {ok[0]}..{ok[-1]}\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    lines, _ = trials.parse(trials.LEDGER.read_text())
    nt = trials.count_rules(lines, "horse_racing")
    sh = [sc.daily_sharpe(daily[a] - daily["base"]) for a in ARMS if a != "base"]
    for a in ARMS:
        if a == "base":
            continue
        x = (daily[a] - daily["base"]).to_numpy(float)
        print(f"{a} less base, GBP a day {boot(x)}; last 15 days {boot(x[-15:])}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"DSR {overfit.dsr_check(x, nt, sh)}")
    v = bets[~bets["void"].astype(bool)].copy()
    v["gbp"] = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
    v["band"] = pd.cut(v["entry_price"], [1, 3, 5, 8, 13, 21, 50, 201])
    v["e"] = pd.cut(v["edge"], [-1, .015, .03, .05, .08, .12, .2, 9])
    for c in ("band", "e"):
        t = v.groupby(["id", c], observed=True)[["stake", "gbp"]].sum()
        t["clv"] = t["gbp"] / t["stake"]
        print(f"\nCLV after cuts by {'price' if c == 'band' else 'expected CLV'}\n" + t["clv"].unstack(0).round(4).to_string()
              + "\nstake\n" + t["stake"].unstack(0).round(0).to_string())
    k = ["race_date", "race_key", "selection"]
    a, b = (set(map(tuple, v.loc[v["id"].eq(i), k].drop_duplicates().to_numpy())) for i in ("base", "A2_30"))
    print(f"\nhorses: both {len(a & b)}, served only {len(a - b)}, spread-aware only {len(b - a)}")
    for nm, i, sset in (("served only", "base", a - b), ("spread-aware only", "A2_30", b - a), ("both, served", "base", a & b),
                       ("both, spread-aware", "A2_30", a & b)):
        z = v[v["id"].eq(i)]
        z = z[[t in sset for t in map(tuple, z[k].to_numpy())]]
        print(f"   {nm}: stake {z['stake'].sum():,.0f}, CLV x stake {z['gbp'].sum():,.2f}, {z['gbp'].sum() / max(z['stake'].sum(), 1):+.2%}")
    print("\nby day\n" + pd.DataFrame({i: daily[i] for i in ARMS}).round(1).T.to_string())
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()

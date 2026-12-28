"""spread-close-forward-1222 (ledger, registered 21 Dec 2026 before any of its days was raced; read-only).

The spread-aware BSP forecast of spread-close-replay-1221 (arm A2_30), FROZEN: the weights below were fitted on 5 Nov -
18 Dec 2026 and are never refitted here. Replayed through the trader's own Session against the served closing model at
the same 3% bar, on racing days 22 Dec 2026 to 28 Feb 2027. Read ONCE, on 1 or 2 Mar 2027, by copying this file into
research/queries/. The live rule (research/strat100/data_b.RULE) in both arms. Nothing here reaches Betfair.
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

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from model import race_book as rb  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, LAST = date(2026, 12, 22), date(2027, 2, 28)
BETA = np.array([0.286, 0.191, 0.540, -0.351, 0.387])        # lm, lf, lmid, lmid x spread, lf x spread: frozen
READS = ("05:16", "06:00", "07:00", "08:00", "09:00")
ARMS = {"base": (None, 0.03), "A2_30": ("A2", 0.03)}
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


def replay(job):
    day, beta = job
    try:
        from research.arms import core as ac
        from research.strat100 import strategies_b_live as S
        rule_cls, _ = S.session_classes()
        D, rem = load(day)
        if D is None:
            return day, None, "no data found: price file or books (no racing, or not archived yet)"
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
    jobs = [(d, BETA) for d in days]
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(replay, jobs))
    for d, b, n in res:
        if n:
            print(f"-- {d}: {n}")
    ok = [d for d, b, n in res if not n]
    bets = pd.concat([b for _, b, n in res if b is not None], ignore_index=True)
    os.makedirs("out/spread_close_forward", exist_ok=True)
    bets.to_csv("out/spread_close_forward/bets.csv.gz", index=False)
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
        print(f"{a} less base, GBP a day {boot(x)}; last 20 days {boot(x[-20:])}; ahead {int((x > 0).sum())} of {len(x)}; "
              f"DSR, every ledger rule counted {overfit.dsr_check(x, nt, sh)}")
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

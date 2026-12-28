"""overnight-entry-1221 and second-stage-1221 (ledger, registered before the run; read-only).

The owner, 21 Dec 2026: "Can we improve the existing model? Any new strategies we can try?" Two tests on one pass over
the recorded days (books_overnight from 5 Nov 2026).

A. overnight-entry-1221: the live rule (research/strat100/data_b.RULE) replayed through the trader's own Session with
   the overnight books in front of the morning's. Arms: base (from 05:15 UK, as live), N0130 (from 01:30 UK, after the
   night-before run writes its prices), N0400 (from 04:00 UK), N0130ng (from 01:30, no GBP100-matched-on-the-runner
   guard before 05:15 or after). Same day limit, stake, bar, ladder, cap of 3 top-ups, same staleness (12 minutes, the
   overnight books are ten minutes apart) for every arm. The morning's predictions file is used for the night too: on 19
   and 20 Dec the night-before run gave the same prices to 0.000 (night-before-1219, -1220); before 19 Dec it did not
   (the jumps stall), so this reads the pipeline as it stands now. Closed at the BSP, cut by the non-runners' factors
   after each fill, 2% on each market's net. HAIRCUT: the same with every fill before 05:15 UK priced 2% worse.
B. second-stage-1221: at the trader's first read (05:16-05:40 UK) a conditional logit forecasts the BSP book.
   A0 the served closing model; A1 its two inputs refitted; A2 + the mid and the spread; A3 + the overnight drift;
   A4 + the runner's share of the money matched so far and the last traded price. Walk-forward by day (at least 14
   earlier days). Scored on race cross-entropy against the BSP book, and in pounds at that one read under the rule.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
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
FIRST, LAST = date(2026, 11, 5), date(2026, 12, 20)
DRAWS = 20000
STALE = timedelta(minutes=12)
ARMS = {"base": ("05:15", {}), "N0130": ("01:30", {}), "N0400": ("04:00", {}),
        "N0130ng": ("01:30", {"limits.min_runner_matched": 0.0})}
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)


def at(d, hhmm):
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime(d.year, d.month, d.day, h, m, tzinfo=UK).astimezone(timezone.utc)


def snap(polls, lo, hi, first=True):
    x = [(t, b) for t, b in polls if lo <= t <= hi and b.status != "CLOSED"]
    return (x[0] if first else x[-1]) if x else None


def panel(D, rem):
    """One row a runner at the trader's first read, with the night's read and the BSP."""
    price = {(str(m), int(s)): float(p) for m, s, p in D.preds[["market_id", "selection_id", "predicted_bfsp"]]
             .itertuples(index=False)}
    rows = []
    for m in D.markets:
        polls = D.polls.get(m.market_id) or []
        now = snap(polls, at(D.day, "05:16"), at(D.day, "05:40"))
        if now is None:
            continue
        night = snap(polls, at(D.day, "01:20"), at(D.day, "02:00"))
        t, b = now
        act = [(s, q) for s, q in b.runners.items() if q.status == "ACTIVE"]
        r = []
        for s, q in act:
            st = D.settled.get((m.market_id, s))
            nq = night[1].runners.get(s) if night else None
            r.append({"day": str(D.day), "race": m.market_id, "sel": s, "t": t, "mto": (m.start - t).total_seconds() / 60,
                      "name": m.name, "back": q.back[0][0] if q.back else np.nan,
                      "size": q.back[0][1] if q.back else 0.0, "lay": q.lay[0][0] if q.lay else np.nan,
                      "ltp": q.last_traded or np.nan, "matched": q.traded, "model": price.get((m.market_id, s), np.nan),
                      "nback": nq.back[0][0] if nq is not None and nq.back else np.nan,
                      "nlay": nq.lay[0][0] if nq is not None and nq.lay else np.nan,
                      "bsp": st[0] if st else np.nan, "won": float(st[1] == "WINNER") if st else np.nan})
        f = pd.DataFrame(r)
        if len(f) >= 2 and f["back"].notna().all() and f["model"].notna().all():
            f["cut"] = data_b.cut_factor(rem, f["race"], f["sel"].astype("int64"), pd.to_datetime(f["t"], utc=True), 0.0)
            rows.append(f)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def day_job(day: str):
    out = {"day": day, "note": "", "bets": None, "panel": None}
    tic = time.time()
    try:
        from research.arms import core as ac
        from research.strat100 import strategies_b_live as S
        rule_cls, _ = S.session_classes()
        d = date.fromisoformat(day)
        with data_b._memo_s3():
            D = ac.load_day(d, "evening_morning")
            if D is None:
                out["note"] = "no data found: price file or books"
                return out
            has_night = any(at(d, "01:00") <= t <= at(d, "04:50") for ts in D.poll_times.values() for t in ts)
            if not has_night:
                out["note"] = "no data found: overnight books"
                return out
            rem = data_b.removals_of(data_b.read_raw(day, names=("books_overnight", "books_trader", "books")))
        ac.set_plan_cfg(ac.make_cfg(**{**data_b.RULE, "clv_bar": 0.0, "clv_draws": DRAWS}), reset=True)
        bets = []
        for arm, (frm, over) in ARMS.items():
            cfg = ac.make_cfg(**{**data_b.RULE, "clv_draws": DRAWS, "trade_from": frm, **over})
            led, s, _ = ac.run_session(D, rule_cls, cfg, {"_D": D}, at(d, frm) - timedelta(minutes=2),
                                       t_end=at(d, "10:03"), stale=STALE)
            b = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)] \
                if len(led) and "event" in led.columns else pd.DataFrame()
            bets.append(data_b._orders_to_bets(b, D, "back", rem).assign(id=arm))
        out["bets"] = pd.concat([b for b in bets if len(b)], ignore_index=True) if any(len(b) for b in bets) else None
        out["panel"] = panel(D, rem)
        out["secs"] = round(time.time() - tic)
    except Exception:  # noqa: BLE001 -- said, the day left out
        out["note"] = "error: " + traceback.format_exc(limit=5)
    return out


def boot(x):
    return tuple(round(v, 2) for v in sc.day_bootstrap(np.asarray(x, float), None, 10_000, 7, 0.90))


def part_a(bets, days, nt):
    print("\n" + "=" * 100 + "\nA. overnight-entry-1221\n" + "=" * 100)
    bets = bets.copy()
    uk = pd.to_datetime(bets["ts"], utc=True).dt.tz_convert(UK)
    bets["night"] = (uk.dt.hour * 60 + uk.dt.minute) < 5 * 60 + 15
    daily, rows = {}, []
    for hair in (0.0, 0.02):
        for a in ARMS:
            b = bets[bets["id"].eq(a)].copy()
            b["entry_price"] = np.maximum(1.01, b["entry_price"] * np.where(b["night"], 1 - hair, 1.0))
            ds = sc.daily_series(sc.check_bets(b.drop(columns=["id", "night"])), days=days).reindex(days, fill_value=0.0)
            daily[(a, hair)] = ds["pnl"]
            v = b[~b["void"].astype(bool)]
            cl = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
            raw = v["stake"] * (v["entry_price"] / v["exit_price"] - 1)
            n = v["night"].to_numpy(bool)
            rows.append({"arm": a, "haircut": hair, "gbp_a_day": ds["pnl"].mean(), "sd": ds["pnl"].std(ddof=1),
                         "worst": ds["pnl"].min(), "stake_a_day": v["stake"].sum() / len(days),
                         "clv": cl.sum() / v["stake"].sum(), "night_stake_a_day": v.loc[n, "stake"].sum() / len(days),
                         "night_clv": cl[n].sum() / max(v.loc[n, "stake"].sum(), 1e-9),
                         "night_clv_before_cuts": raw[n].sum() / max(v.loc[n, "stake"].sum(), 1e-9),
                         "morning_clv": cl[~n].sum() / max(v.loc[~n, "stake"].sum(), 1e-9),
                         "days_at_limit": int((v.groupby("race_date")["stake"].sum() >= 3990).sum())})
    print(f"{len(days)} days {days[0]}..{days[-1]}\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    sh = [sc.daily_sharpe(daily[(a, 0.0)] - daily[("base", 0.0)]) for a in ARMS if a != "base"]
    for a in ARMS:
        if a == "base":
            continue
        for hair in (0.0, 0.02):
            x = (daily[(a, hair)] - daily[("base", 0.0)]).to_numpy(float)
            print(f"{a} less base, haircut {hair:.0%}: GBP a day {boot(x)}; last 20 days {boot(x[-20:])}; "
                  f"from 22 Nov {boot(x[[d >= '2026-11-22' for d in days]])}; DSR {overfit.dsr_check(x, nt, sh)}")
    print("by day (net, no haircut)\n" + pd.DataFrame({a: daily[(a, 0.0)] for a in ARMS}).round(1).T.to_string())


def soft(Xb, g):
    m = np.full(g.max() + 1, -np.inf)
    np.maximum.at(m, g, Xb)
    e = np.exp(Xb - m[g])
    return e / np.bincount(g, weights=e)[g]


def fit(X, q, g, l2=1e-3):
    n = g.max() + 1

    def f(b):
        p = soft(X @ b, g)
        return (-np.sum(q * np.log(np.clip(p, 1e-12, 1))) / n + l2 * b @ b / 2,
                -((q - p)[:, None] * X).sum(0) / n + l2 * b)
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def part_b(p, nt):
    print("\n" + "=" * 100 + "\nB. second-stage-1221\n" + "=" * 100)
    n0 = len(p)
    p = p[p["bsp"] > 1].copy()
    p = p[p.groupby("race")["sel"].transform("size") >= 2].reset_index(drop=True)
    print(f"runner rows in {n0:,}; with a BSP {len(p):,}; races {p['race'].nunique():,}; days {p['day'].nunique()}; "
          f"night read missing {p['nback'].isna().mean():.1%}; no lay {p['lay'].isna().mean():.1%}; "
          f"matched 0 {(p['matched'] <= 0).mean():.1%}")
    g = pd.factorize(p["race"])[0]

    def lq(price):
        return np.log(rb.normalise_within(1.0 / np.asarray(price, float), g))
    mid = np.sqrt(p["back"] * p["lay"].fillna(p["back"]))
    nmid = np.sqrt(p["nback"] * p["nlay"].fillna(p["nback"])).fillna(mid)
    p["q"] = np.exp(lq(p["bsp"]))
    p["lm"], p["lf"], p["lmid"] = lq(rb.market_now(p["back"], p["lay"])), lq(p["model"]), lq(mid)
    p["spr"] = np.log(p["lay"].fillna(p["back"] * 2) / p["back"]).clip(0, 1.5)
    p["drift"] = (p["lmid"] - lq(nmid)).clip(-1.5, 1.5)
    p["vs"] = np.log(p["matched"].clip(lower=0) + 5) - np.log(pd.Series(p["matched"].clip(lower=0) + 5).groupby(g)
                                                               .transform("sum"))
    p["lltp"] = lq(p["ltp"].where(p["ltp"] > 1).fillna(mid))
    p["lm_s"], p["lf_s"] = p["lmid"] * p["spr"], p["lf"] * p["spr"]
    S = {"A1": ["lm", "lf"], "A2": ["lm", "lf", "lmid", "lm_s", "lf_s"],
         "A3": ["lm", "lf", "lmid", "lm_s", "lf_s", "drift"],
         "A4": ["lm", "lf", "lmid", "lm_s", "lf_s", "drift", "vs", "lltp"]}
    p["A0"] = soft(0.7740312675756482 * p["lm"].to_numpy() + 0.2626841875491709 * p["lf"].to_numpy(), g)
    days = sorted(p["day"].unique())
    for a in S:
        p[a] = np.nan
    for k in range(14, len(days)):
        tr, te = p["day"].isin(days[:k]).to_numpy(), p["day"].eq(days[k]).to_numpy()
        gt, ge = pd.factorize(p.loc[tr, "race"])[0], pd.factorize(p.loc[te, "race"])[0]
        for a, c in S.items():
            b = fit(p.loc[tr, c].to_numpy(float), p.loc[tr, "q"].to_numpy(float), gt)
            p.loc[te, a] = soft(p.loc[te, c].to_numpy(float) @ b, ge)
            if k == len(days) - 1:
                print(f"last fit {a}: " + ", ".join(f"{x} {v:+.3f}" for x, v in zip(c, b)))
    s = p[p["A4"].notna()].copy()
    print(f"scored {s['race'].nunique():,} races, {s['day'].nunique()} days ({s['day'].min()}..{s['day'].max()})")
    allq = {"market alone": np.exp(s["lm"]), "model alone": np.exp(s["lf"]), **{a: s[a] for a in ["A0", *S]}}
    ce = pd.DataFrame({k: -(s["q"] * np.log(v)) for k, v in allq.items()})
    ce["race"], ce["day"] = s["race"], s["day"]
    r = ce.groupby(["day", "race"]).sum()
    H = float((-(s["q"] * np.log(s["q"]))).groupby(s["race"]).sum().mean())
    err = {k: float(np.abs(np.log(v / s["q"])).mean()) for k, v in allq.items()}
    print("race cross-entropy to the BSP book less the book's own entropy (KL), and mean |log error|")
    print(pd.DataFrame({"KL": r.mean() - H, "log_err": pd.Series(err)}).round(5).to_string())
    rng = np.random.default_rng(7)

    def ci(d):
        x = d.groupby("day").agg(["sum", "size"]).to_numpy(float)
        i = rng.integers(0, len(x), (10_000, len(x)))
        v = x[i, 0].sum(1) / x[i, 1].sum(1)
        return f"{d.mean():+.5f} ({np.quantile(v, .05):+.5f} to {np.quantile(v, .95):+.5f})"
    for a, b in (("A1", "A0"), ("A2", "A1"), ("A3", "A2"), ("A4", "A3"), ("A4", "A1"), ("A4", "A0")):
        print(f"   {a} less {b}: {ci(r[a] - r[b])}")
    print("\nmean |log error| by segment")
    s["code"] = np.where(s["name"].str.contains(r"Hrd|Chs|Hurdle|Chase|NHF|Bumper|INHF", case=False), "jumps", "flat/aw")
    s["band"] = pd.cut(s["bsp"], [1, 4, 8, 16, 32, 1001], labels=["<4", "4-8", "8-16", "16-32", "32+"])
    s["wk"] = pd.to_datetime(s["day"]).dt.strftime("%G-W%V")
    for seg in ("code", "band", "wk"):
        t = pd.DataFrame({k: np.abs(np.log(v / s["q"])).groupby(s[seg], observed=True).mean() for k, v in allq.items()})
        t["n"] = s.groupby(seg, observed=True).size()
        print(t.round(4).to_string())
    print("\nin pounds, one read a race under the rule (bar 3%, at or over the model's price, 200 at most, best level "
          "only), CLV x stake after the cuts")
    day, tab = {}, []
    stake = np.minimum(np.minimum(np.maximum(400 / (s["back"] - 1), 15), 200), s["size"])
    real = stake * (np.maximum(1.01, s["back"] * s["cut"]) / s["bsp"] - 1)
    ok = (s["back"] >= s["model"]) & (s["back"] <= 200) & (stake >= 2) & (s["matched"] >= 100)
    for a in ["A0", *S]:
        e = s["back"] * s[a] - 1
        k = ok & (e >= 0.03)
        day[a] = (real * k).groupby(s["day"]).sum()
        tab.append({"arm": a, "bets": int(k.sum()), "stake": stake[k].sum(), "gbp": real[k].sum(),
                    "clv": real[k].sum() / stake[k].sum(), "expected": (stake * e)[k].sum() / stake[k].sum()})
    # the same number of pounds staked as A0, taken by each arm's own ranking (equal turnover)
    T = tab[0]["stake"]
    for a in S:
        e = (s["back"] * s[a] - 1).where(ok)
        o = e.sort_values(ascending=False).index
        k = o[(stake[o].cumsum() <= T).to_numpy() & e[o].notna().to_numpy()]
        tab.append({"arm": f"{a} at A0's turnover (hindsight bar)", "bets": len(k), "stake": stake[k].sum(),
                    "gbp": real[k].sum(), "clv": real[k].sum() / stake[k].sum(), "expected": np.nan})
    print(pd.DataFrame(tab).round(4).to_string(index=False))
    for a in S:
        x = (day[a] - day["A0"]).to_numpy(float)
        print(f"   {a} less A0, GBP a day: {boot(x)}; DSR {overfit.dsr_check(x, nt)}")
    print("\nwho wins (conditional logit on the result, all rows): does our price add to the BSP, and to the 05:16 book?")
    w = p[p.groupby("race")["won"].transform("sum").eq(1)].copy()
    gw = pd.factorize(w["race"])[0]
    lb = np.log(w["q"])
    for nm, c in (("BSP + model", [lb, w["lf"]]), ("05:16 market + model", [w["lm"], w["lf"]])):
        X = np.column_stack(c)
        b = fit(X, w["won"].to_numpy(float), gw, 1e-6)
        P = soft(X @ b, gw)
        Hs = sum(np.outer(v, v) for v in np.array([(X[gw == i] * (w["won"].to_numpy()[gw == i] - P[gw == i])[:, None])
                                                    .sum(0) for i in range(gw.max() + 1)]))
        se = np.sqrt(np.diag(np.linalg.inv(Hs)))
        print(f"   {nm}: weights {b.round(3)}, se {se.round(3)}, {gw.max() + 1:,} races")


def main():
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    res = []
    with ProcessPoolExecutor(max_workers=min(3, max(1, (os.cpu_count() or 2) - 1))) as ex:
        fs = [ex.submit(day_job, d) for d in days]
        for f in as_completed(fs):
            try:
                r = f.result()
            except Exception as exc:  # noqa: BLE001
                r = {"day": "?", "note": f"error: process died {exc!r}", "bets": None, "panel": None}
            print(f"-- {r['day']}: {r.get('secs')} s, bets {0 if r['bets'] is None else len(r['bets'])}, panel "
                  f"{0 if r['panel'] is None else len(r['panel'])} {r['note']}", flush=True)
            res.append(r)
    res = sorted(res, key=lambda r: r["day"])
    lines, _ = trials.parse(trials.LEDGER.read_text())
    nt = trials.count_rules(lines, "horse_racing")
    print(f"days asked {len(days)}, used {sum(r['bets'] is not None for r in res)}; rules counted for the DSR: {nt}")
    os.makedirs("out/overnight_1221", exist_ok=True)
    b = [r for r in res if r["bets"] is not None]
    if b:
        bets = pd.concat([r["bets"] for r in b], ignore_index=True)
        bets.to_csv("out/overnight_1221/bets.csv.gz", index=False)
        try:
            part_a(bets, [r["day"] for r in b], nt)
        except Exception:  # noqa: BLE001
            print(traceback.format_exc())
    q = [r["panel"] for r in res if r["panel"] is not None and len(r["panel"])]
    if q:
        pan = pd.concat(q, ignore_index=True)
        pan.to_csv("out/overnight_1221/panel.csv.gz", index=False)
        part_b(pan, nt)


if __name__ == "__main__":
    main()

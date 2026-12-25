"""The learned second stage on the lab's whole matrix (24 Dec 2026): what the morning price and ours together still miss, learned from every feature.

second-stage-gbm-1224 (research/queries/done/second_stage_gbm_1224.py, whose form, rule and readings these are) gave the market blend 23 plain facts and 50
served features and gained the most money of any test in the review; second-stage-facts-1224 showed that the facts earn and the trees' own re-reading
of the two prices loses at the thin 05:16 book. Here:

    lq = race log-softmax( two-weight logit of the morning price and ours + f(x) ),  f small trees fitted by the race cross-entropy to the BSP book
    A  f reads the prices' shape and the features;  S  the shape alone;  F  the two-weight form + (A - S): the features' part only

Walk-forward by month on out-of-sample prices of ours: weights, trees and their number come from earlier months only (the number from the two before).
The morning volume is never an input. Money: the owner's rule (3% bar, never under our price, at most 200, GBP400 to win at GBP15 to 200, GBP4,000 a day,
2%), entered a tick worse than the morning average price: a comparison of forecasts, not a fill.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from model import race_book as rb
from research.lab import linear as ln

BAR, TO_WIN, FLOOR, CAP, DAY, COMM, MAX_PRICE, MIN_VOL = 0.03, 400.0, 15.0, 200.0, 4000.0, 0.02, 200.0, 100.0
MAX_TREES, STEP, WARM, MIN_MONTHS = 500, 25, 1500, 4
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, min_sum_hessian_in_leaf=1.0, lambda_l2=20.0, bagging_fraction=0.8, bagging_freq=1,
              verbosity=-1, seed=7, max_bin=63, force_col_wise=True, deterministic=True)


def earlier(lab, run, prefix, file, until="2024-12-28") -> np.ndarray:
    """An older out-of-sample price of ours as a log share over the lab's rows (before `until`; NaN elsewhere and in a race not priced whole)."""
    import io
    import os

    from research.lab.core import KEY
    from research.strat100 import data_a as da
    z = [f for _, f in da._artifact_zips(run, prefix, {}) if any(os.path.basename(n) == file for n in f.namelist())][0]
    o = pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if os.path.basename(n) == file][0])), dtype={"race_time": str})
    o["race_date"] = o["race_date"].astype(str).str[:10]
    o = o[o["race_date"] < until].drop_duplicates(KEY, keep="last")
    p = pd.Series(pd.to_numeric(o["predicted_bfsp"], errors="coerce").to_numpy(float), index=pd.MultiIndex.from_frame(o[KEY].astype(str)))
    ix = pd.MultiIndex.from_frame(lab.meta[KEY].astype(str))
    x = p.reindex(ix).to_numpy()
    x = np.where(~ix.duplicated(keep="last") & (x > 1), x, np.nan)
    whole = np.bincount(lab.race, ~np.isfinite(x), lab.R)[lab.race] == 0
    ln.say(f"{file} of run {run}: {len(o):,} rows before {until}, {int(whole.sum()):,} of the lab's runners in races priced whole, "
           f"error {np.abs(lab.race_softmax(np.where(whole, -np.log(np.where(whole, x, 2.0)), 0.0)) - lab.y)[whole].mean():.4f}")
    return np.where(whole, lab.race_softmax(np.where(whole, -np.log(np.where(whole, x, 2.0)), 0.0)), np.nan)


def frame(lab, prices: dict) -> pd.DataFrame:
    """One row a runner of the whole races where every runner has a morning price, a BSP and every one of `prices` (name: log share over the
    lab's rows, NaN where there is none); `at` its row in the lab."""
    from trading.exchange import tick_down
    m = lab.meta
    w = pd.DataFrame({c: m[c].to_numpy() for c in ("race_date", "track", "race_time", "horse_name", "won")})
    w["at"], w["race"], w["morningwap"], w["morning_vol"], w["bsp"] = np.arange(lab.n), lab.race, m["wap"].to_numpy(), m["wap_vol"].to_numpy(), m["wap_bsp"].to_numpy()
    field = w.groupby("race").size()
    w = w[(lab.fold >= -1) & np.isfinite(np.column_stack(list(prices.values()))).all(1)]
    for k, u in prices.items():
        w[k] = np.exp(-u[w["at"]])
    ok = w[["morningwap", "bsp", *prices]].gt(1).all(axis=1)
    n = w[ok].groupby("race").size()
    w = w[ok & w["race"].isin(n.index[(n == field.reindex(n.index)) & (n >= 3)])].copy()
    w["month"], w["tick"] = w["race_date"].str[:7], [tick_down(p * 0.9999) for p in w["morningwap"]]
    if w.duplicated(["race_date", "track", "race_time", "horse_name"]).any() or not (w["race_date"] < "2026-03-28").all():
        raise ValueError("a runner twice, or a day of the holdout or later")
    return w.reset_index(drop=True)


def morning(lab, since, db=None) -> None:
    """Betfair's morning average price, volume and BSP for the lab's rows from `since` to the end of 2023 too (the matrix holds them from 2024), put
    into lab.meta. The experiment's file needs the line "# needs: db"."""
    import os
    import sqlite3

    from research.lab.core import KEY, ROOT
    from scripts.clv_betfair import EXTRACT_SQL
    with sqlite3.connect(f"file:{db or os.environ.get('LAB_DB') or ROOT / 'horse_racing.db'}?mode=ro", uri=True) as c:
        b = pd.read_sql_query(EXTRACT_SQL + " AND r.race_date >= ? AND r.race_date < '2024-01-01'", c, params=(since,))
    b["race_date"] = b["race_date"].astype(str).str[:10]
    b = b.drop_duplicates(KEY).set_index(KEY)
    m, ix = lab.meta, pd.MultiIndex.from_frame(lab.meta[KEY].astype(str))
    want = ((m["race_date"] >= since) & (m["race_date"] < "2024-01-01")).to_numpy()
    for col, src in (("wap", "morningwap"), ("wap_vol", "morning_vol"), ("wap_bsp", "bsp")):
        x = pd.to_numeric(b[src], errors="coerce").reindex(ix).to_numpy(float)
        m[col] = np.where(want, np.where(x > 1, x, np.nan) if col != "wap_vol" else x, m[col].to_numpy(float))
    y = m["race_date"].str[:4][(m["race_date"] >= since).to_numpy()]
    ln.say(f"morning prices: {len(b):,} runners read from {since} to the end of 2023; known by year " + ", ".join(f"{k} {v:.3f}" for k, v in m["wap"].notna()[y.index].groupby(y).mean().items()))


def shape(w, price) -> np.ndarray:
    """The two prices and the race's shape: what a redrawn reading of the prices can use."""
    r, im, io = w["race"], 1 / w["morningwap"], 1 / w[price]
    lm, lf = np.log(im / im.groupby(r).transform("sum")), np.log(io / io.groupby(r).transform("sum"))
    gap, rk = lf - lm, lm.groupby(r).rank(ascending=False)
    return np.column_stack([lm, lf, gap, r.groupby(r).transform("size"), im.groupby(r).transform("sum"), rk, lf.groupby(r).rank(ascending=False),
                            lm.groupby(r).transform("max"), lf.groupby(r).transform("max"), gap.abs().groupby(r).transform("mean"),
                            gap.where(rk == 1).groupby(r).transform("max")]).astype(np.float32)


def grow(X, off, q, g, rounds, params, valid=None, step=STEP):
    """Trees from the offset; with valid = (X, off, q, g) the number (0 among them) with the least cross-entropy there."""
    import lightgbm as lgb

    def obj(score, _):
        p = np.exp(rb.group_log_softmax(off + score, g))
        return p - q, np.maximum(p * (1 - p), 1e-6)
    b = lgb.train({**PARAMS, **params, "objective": obj}, lgb.Dataset(X, label=q, params={"max_bin": PARAMS["max_bin"], "verbosity": -1}), num_boost_round=rounds)
    if valid is None:
        return b
    Xv, ov, qv, gv = valid
    ce, s = {}, np.zeros(len(ov))
    for k in range(0, rounds + 1, step):
        if k:
            s = s + b.predict(Xv, start_iteration=k - step, num_iteration=step, raw_score=True)
        ce[k] = -float((qv * rb.group_log_softmax(ov + s, gv)).sum())
    return min(ce, key=ce.get)


def walk(w, price, X, name, params=None, cap=None, step=STEP, first=None, every=1) -> tuple:
    """(u the two-weight logit, f the trees' part, the book, the gain by column), over w's rows, NaN before the first scored month (`first`, or the
    fifth); X None: no trees; cap, step: the most trees and the grid they are chosen on; every: the scored months one fit serves."""
    q, mo, months = rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"])), w["month"].to_numpy(), sorted(w["month"].unique())
    inp = rb.closing_inputs(w.assign(morning_vol=0.0), model_col=price)
    codes = lambda i: rb.race_codes(w["race"].to_numpy()[i])  # noqa: E731
    fit = lambda i: rb.fit_closing_model(inp.iloc[i], w["bsp"].to_numpy()[i], codes(i))  # noqa: E731
    lin = lambda m, i: m.design(inp.iloc[i]) @ m.beta  # noqa: E731
    u, f, book, used, gain, c, t, done = np.full(len(w), np.nan), np.zeros(len(w)), np.full(len(w), np.nan), {}, 0.0, None, None, 0
    for k, m in enumerate(months):
        tr, te = np.flatnonzero(mo < m), np.flatnonzero(mo == m)
        if k < MIN_MONTHS or (first and m < first) or len(np.unique(w["race"].to_numpy()[tr])) < WARM:
            continue
        if done % every == 0:
            c, t = fit(tr), None
            if X is not None:
                a, b = np.flatnonzero(mo < months[k - 2]), np.flatnonzero((mo >= months[k - 2]) & (mo < m))
                c0 = fit(a)
                n = used[m] = grow(X[a], lin(c0, a), q[a], codes(a), cap or MAX_TREES, params or {}, (X[b], lin(c0, b), q[b], codes(b)), step)
                if n:
                    t = grow(X[tr], lin(c, tr), q[tr], codes(tr), n, params or {})
                    g = t.feature_importance("gain")
                    gain = gain + g / max(g.sum(), 1e-9)
        done += 1
        u[te], book[te] = lin(c, te), c.book
        if t is not None:
            f[te] = t.predict(X[te], raw_score=True)
    if X is not None:
        ln.say(f"{name}: trees by month {used}")
    return u, f, book, gain


def bets(s, a, entry="tick", bar=BAR, cap=True):
    """Arm a's bets at one entry price: s holds lq_<a>, book_<a> and the arm's own price px_<a>."""
    e = s[entry].to_numpy(float)
    ev = e * s["book_" + a].to_numpy() * np.exp(s["lq_" + a].to_numpy()) - 1
    ok = (ev >= bar) & (e >= s["px_" + a].to_numpy()) & (e <= MAX_PRICE) & (s["morning_vol"].fillna(0).to_numpy() >= MIN_VOL)
    b = s.loc[ok, ["race_date", "race", "bsp"]].assign(ev=ev[ok], e=e[ok])
    b["stake"] = np.clip(TO_WIN / (b["e"] - 1), FLOOR, CAP)
    if cap:
        b["stake"] *= (DAY / b.groupby("race_date")["stake"].transform("sum")).clip(upper=1)
    c = b["e"] / b["bsp"] - 1
    b["net"] = b["stake"] * np.where(c > 0, c * (1 - COMM), c)
    return b


def _boot(x, seed=7, n=4000):
    x = np.asarray(x, float)
    i = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[i].mean(1)
    return x.mean(), np.quantile(m, .05), np.quantile(m, .95)


def _ratio(a, b, seed=7, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    m = a[i].sum(1) / b[i].sum(1)
    return a.sum() / b.sum(), np.quantile(m, .05), np.quantile(m, .95)


def money(s, a) -> str:
    x, days = bets(s, a), s["race_date"].nunique()
    t = max(x["stake"].sum(), 1.0)
    return (f"{len(x):,} bets, GBP{t / days:,.0f} a day, net CLV {100 * x['net'].sum() / t:+.2f}% (expected {100 * (x['ev'] * x['stake']).sum() / t:+.2f}%), "
            f"GBP{x['net'].sum() / days:+.2f} a day")


def read(s, a, b) -> dict:
    """Arm a less arm b: race cross-entropy to the BSP book, and GBP a day as staked and at equal money; 90% intervals by day."""
    days, g = np.array(sorted(s["race_date"].unique())), s["race"].to_numpy()
    d = -(s["q"] * (s["lq_" + a] - s["lq_" + b])).groupby(g).sum() * 1000
    rd = s.drop_duplicates("race").set_index("race")["race_date"].reindex(d.index)
    z = d.groupby(rd).agg(["sum", "size"])
    ce, mm = _ratio(z["sum"], z["size"]), d.groupby(rd.str[:7]).mean()
    day = lambda x: x.groupby("race_date")["net"].sum().reindex(days, fill_value=0.0)  # noqa: E731
    diff = day(bets(s, a)) - day(bets(s, b))
    base = bets(s, b, cap=False)
    lo, hi = -0.05, 0.40
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bets(s, a, bar=mid, cap=False)["stake"].sum() > base["stake"].sum() else (lo, mid)
    m, e = _boot(diff), _boot(day(bets(s, a, bar=(lo + hi) / 2, cap=False)) - day(base))
    last = diff[[k[:7] in sorted(s["month"].unique())[-5:] for k in diff.index]]
    f = lambda t: f"{t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f})"  # noqa: E731
    print(f"  {a} less {b}: cross-entropy {f(ce)}, below zero in {(mm < 0).sum()} of {len(mm)} months; GBP a day {f(m)}, last five months {last.mean():+.2f}; "
          f"at equal money (bar {50 * (lo + hi):.1f}%) {f(e)}", flush=True)
    return {"ce": ce, "a_day": m, "equal": e, "last5": float(last.mean()), "series": diff.to_numpy()}

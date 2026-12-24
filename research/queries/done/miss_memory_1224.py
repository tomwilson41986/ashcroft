"""miss-memory-1224 (to be registered in the ledger before its run; read-only): the horse's own earlier misses.

The greyhound price carries each dog's earlier misses forward (greyhound-residual-memory-1111, greyhound-decay-memory-1112;
served 17 Nov 2026). The horse price never has. Miss of a run = log(BSP) - log(our out-of-sample price), less its race's
mean. Memory before a race = sum(w x miss) / (sum(w) + K) over runs on EARLIER days, w = LAM ** (runs ago) x exp(-days / TAU).
Constants fixed on folds 0-1 of the local read (rev/gaps/06_memory.py): LAM 0.8, TAU 120 days, K 3. The slope is fitted on the
folds before the one scored (least squares through zero). New price = price x exp(slope x memory), the race's book set to 1.

Arms: horse (registered); + trainer, + jockey, + sire memories of the same form with K 30 (development, reported beside).
READING (horse arm): the owner's rule of 18 Nov (scripts/compare_oos_runs.py): error at least 0.0007 lower, its race interval below zero,
Brier skill and concordance not resolved worse, on folds 1-4. The local read already passes it, so this run's NEW question is
2: beside the morning price, does the price with memory still bring the closing forecast closer to the BSP, and does the
3% rule's net CLV hold? If the market's morning price already holds what the memory learns, the error gain is not money.
Holdout (from 2026-03-28) dropped unread by data_a._oos_frame.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research.strat100 import data_a  # noqa: E402

FILE, SRC = "oos_gate_fxhm.csv", [(50990998426, "research-iter135")]
LAM, TAU, K_HORSE, K_CONN = 0.8, 120.0, 3.0, 30.0
OUT = os.environ.get("MISS_MEMORY_OUT", "out/miss_memory_1224")
DB = "horse_racing.db"
KEY = ["race_date", "track", "race_time", "horse_name"]
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 90}\n{t}\n{'=' * 90}")


def memory(d: pd.DataFrame, key: str, K: float, lam: float = LAM) -> np.ndarray:
    """Each row's memory of ``key`` from earlier DAYS only: a day's misses enter after the whole day is read."""
    day = (pd.to_datetime(d["race_date"]) - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
    k, m = d[key].astype(object).to_numpy(), d["miss"].to_numpy(float)
    out, st = np.zeros(len(d)), {}
    order = np.argsort(day, kind="stable")
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and day[order[j]] == day[order[i]]:
            j += 1
        rows, t = order[i:j], day[order[i]]
        for r in rows:
            s = st.get(k[r])
            if s is not None and isinstance(k[r], str) and k[r]:
                g = np.exp(-(t - s[2]) / TAU)
                out[r] = s[0] * g / (s[1] * g + K)
        for r in rows:
            if not (isinstance(k[r], str) and k[r]):
                continue
            a, w, t0 = st.get(k[r], (0.0, 0.0, t))
            g = np.exp(-(t - t0) / TAU) * (lam if key == "horse_name" else 1.0)
            st[k[r]] = (a * g + m[r], w * g + 1.0, t)
        i = j
    return out


def apply(d: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, dict]:
    race = d["race"]
    X = d[cols] - d.groupby("race")[cols].transform("mean")
    v, coef = pd.Series(np.nan, index=d.index), {}
    for f in sorted(d["fold_idx"].unique())[1:]:
        tr, te = d["fold_idx"] < f, d["fold_idx"] == f
        b = np.linalg.lstsq(X[tr].to_numpy(), d.loc[tr, "miss"].to_numpy(), rcond=None)[0]
        coef[int(f)] = b.round(3).tolist()
        v[te] = X[te].to_numpy() @ b
    ip = np.exp(-(np.log(d["predicted_bfsp"]) + v))
    return 1.0 / (ip / ip.groupby(race).transform("sum")), coef


head("1. the out-of-sample prices")
try:
    d, src = data_a._oos_frame(FILE, SRC, {})
except data_a.NoData as exc:
    say(str(exc))
    raise SystemExit(0)
for c in ("predicted_bfsp", "bfsp", "fold_idx", "won"):
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["race_date"] = d["race_date"].astype(str).str[:10]
assert (d["race_date"] < "2026-03-28").all()
n0 = len(d)
d = d[(d["predicted_bfsp"] > 1) & (d["bfsp"] > 1) & d["fold_idx"].notna()].reset_index(drop=True)
d["race"] = d["race_date"] + "|" + d["track"].astype(str) + "|" + d["race_time"].astype(str)
d["miss"] = np.log(d["bfsp"] / d["predicted_bfsp"])
d["miss"] -= d.groupby("race")["miss"].transform("mean")
say(f"{src}: {n0:,} rows, {len(d):,} kept, {d['race'].nunique():,} races, duplicates {int(d.duplicated(KEY).sum())}")

conn_cols = []
if os.path.exists(DB):
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    want = [c for c in ("trainer", "jockey_name", "sire", "total_dst_bt", "placing_numerical", "number_of_runners",
                        "race_type", "race_code", "dist_furlongs", "going_description", "surface_type") if c in have]
    extra = [c for c in want if c not in d.columns]
    h = pd.read_sql_query(f"SELECT {', '.join(KEY + extra)} FROM race_results WHERE race_date >= ? AND race_date < ?",
                          con, params=(d["race_date"].min(), "2026-03-28"))
    con.close()
    h["race_date"] = h["race_date"].astype(str).str[:10]
    d = d.merge(h.drop_duplicates(KEY), on=KEY, how="left")
    conn_cols = [c for c in ("trainer", "jockey_name", "sire") if c in d.columns]
    say("joined: " + ", ".join(f"{c} {d[c].notna().mean():.3f}" for c in extra))
else:
    say("no data found: horse_racing.db is not here; the horse arm only")

head("2. the arms against the served blend")
d["m_horse_name"] = memory(d, "horse_name", K_HORSE)
for c in conn_cols:
    d["m_" + c] = memory(d, c, K_CONN)
arms = {"horse": ["m_horse_name"]}
for c in conn_cols:
    arms["horse+" + c] = ["m_horse_name", "m_" + c]
if conn_cols:
    arms["all"] = ["m_horse_name"] + ["m_" + c for c in conn_cols]
scored = d["fold_idx"] > d["fold_idx"].min()
keep = [c for c in KEY + ["bfsp", "fold_idx", "won", "placing_numerical"] if c in d.columns]
d.loc[scored, keep + ["predicted_bfsp"]].to_csv(f"{OUT}/base.csv", index=False)
for name, cols in arms.items():
    d["p_" + name], coef = apply(d, cols)
    x = d[scored]
    e0, e1 = np.abs(np.log(x["predicted_bfsp"] / x["bfsp"])), np.abs(np.log(x["p_" + name] / x["bfsp"]))
    say(f"\n{name}: error {e0.mean():.4f} -> {e1.mean():.4f} ({(e1 - e0).mean():+.4f}); slopes by fold {coef}")
    x[keep].assign(predicted_bfsp=x["p_" + name]).to_csv(f"{OUT}/{name}.csv", index=False)
    if os.environ.get("MISS_MEMORY_FAST") != "1" and name in ("horse", "all"):
        r = subprocess.run([sys.executable, "scripts/compare_oos_runs.py", "--base", f"{OUT}/base.csv", "--variant",
                            f"{OUT}/{name}.csv", "--json-out", f"{OUT}/{name}.json"], capture_output=True, text=True)
        say(r.stdout[-3500:] or r.stderr[-2000:])

if os.path.exists(DB):
    head("3. race-centred pounds beaten (lbsc, the first outcome) on our price and the horse memory")
    try:
        from model.form_windows import run_measures
        y = pd.Series(run_measures(d)["lbsc"], index=d.index)
        lp = np.log(d["predicted_bfsp"])
        ok = y.notna() & scored
        cen = lambda s: (s[ok] - s[ok].groupby(d.loc[ok, "race"]).transform("mean")).to_numpy()  # noqa: E731
        X, Y = np.c_[cen(lp), cen(d["m_horse_name"])], cen(y)
        b = np.linalg.solve(X.T @ X, X.T @ Y)
        g = pd.DataFrame(X * (Y - X @ b)[:, None]).groupby(d.loc[ok, "race"].to_numpy()).sum().to_numpy()
        V = np.linalg.inv(X.T @ X) @ (g.T @ g) @ np.linalg.inv(X.T @ X)
        say(f"   {int(ok.sum()):,} runners: coefficients {b.round(3)}, t {(b / np.sqrt(np.diag(V))).round(1)}")
    except Exception:  # noqa: BLE001
        say(f"!! failed:\n{traceback.format_exc()}")

    head("4. beside the morning price: is the gain already in the market?")
    from model import race_book as rb
    from scripts import clv_betfair as cb
    res = {}
    for name in ["base"] + [a for a in arms if a in ("horse", "all")]:
        x = cb.load(f"{OUT}/{name}.csv", DB, None, until="2026-03-28")
        w = rb.whole_races(x, field=x.groupby("race")["field"].first())
        w = w.sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True)
        say(f"\n{name}: {w['race'].nunique():,} whole races")
        cb.information(w)
        w = w.assign(morning_vol_real=w["morning_vol"], morning_vol=0.0)      # as the delayed feed: no volume
        s = rb.expected_clv_walk_forward(w)
        s["morning_vol"] = s["morning_vol_real"]
        # the expected BSP book by the closing model, from ev: E[1/BSP] = (ev + 1) / morning
        q = (s["ev"] + 1) / s["morningwap"]
        s["close_err"] = np.abs(np.log(q * s["bsp"]))
        b = rb.to_win_selection(s, bar=0.03)
        lo, hi = rb.ratio_interval(b["clv"], b["staked"])
        say(f"   closing forecast error {s['close_err'].mean():.4f} on {len(s):,}; 3% bar: {int(b['bets'].sum()):,} bets, "
            f"staked GBP{b['staked'].sum():,.0f}, net CLV {100 * b['clv'].sum() / b['staked'].sum():+.2f}% "
            f"({100 * lo:+.2f} to {100 * hi:+.2f}), GBP{b['clv'].sum():,.0f}")
        res[name] = (s.set_index(["race", "horse_name"])["close_err"], b.groupby("race_date")["clv"].sum())
    rng = np.random.default_rng(7)
    for name in [r for r in res if r != "base"]:
        ce = (res[name][0] - res["base"][0]).dropna()
        g = ce.groupby(level=0).agg(["sum", "size"]).to_numpy()
        bs = [g[i, 0].sum() / g[i, 1].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(1000))]
        days = sorted(set(res[name][1].index) | set(res["base"][1].index))
        dd = (res[name][1].reindex(days, fill_value=0) - res["base"][1].reindex(days, fill_value=0)).to_numpy()
        db = dd[rng.integers(0, len(dd), (4000, len(dd)))].mean(1)
        say(f"\n{name} less base: closing forecast error {ce.mean():+.5f} (90% {np.quantile(bs, .05):+.5f} to "
            f"{np.quantile(bs, .95):+.5f}); net CLV a day GBP{dd.mean():+.2f} (90% {np.quantile(db, .05):+.2f} to "
            f"{np.quantile(db, .95):+.2f}), {len(dd)} days")
say("\ndone")

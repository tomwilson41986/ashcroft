"""memory-layer-1224 (ledger, registered before its run; read-only): the miss memory with the rivals and the jockey.

research/miss_memory.py: each horse's own earlier misses, the later misses of the rivals it has met, and its jockey's.
miss-memory-1224 passed the horse's own part on the development folds and beside the morning price.

 1. DEVELOPMENT (gate_fxhm, run 50990998426, folds 1-4): the layer on the served blend, coefficients from the folds
    before (fold 1 on fold 0). Increments of the rivals, the jockey, the trainer and the last track are printed. The
    constants were chosen on these folds: not the test.
 2. THE TEST: a year no part of the layer was chosen on. Iteration 124b's stack_b (run 43713746163, the quick recipe, one
    model), folds 1-4, 30 Dec 2023 to 27 Dec 2024, its fold 0 (from 30 Sep 2023) warm-up. Every constant and every
    coefficient frozen from the development folds.
      2a price     the layer less the horse-only memory: error at least 0.0007 lower with the 90% race interval below
                   zero, and Brier skill and concordance not resolved worse; and the layer less no memory, the same rule.
      2b money     beside that year's morning price: net CLV a day of the 3% rule, GBP250 to win, closing weights
                   walk-forward by month, the layer less no memory: 90% day interval above zero. The layer less the
                   horse-only memory is printed beside it.
    PASS needs 2a and 2b. A pass still needs memory-layer-live-1224 (the live rule on the recorded books).
Beside: race-centred pounds beaten on our price and the layer's shift (lbsc, the owner's first outcome). The locked
holdout (race dates from 2026-03-28) is dropped unread by data_a._oos_frame. Morning WAP prices are not fills.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research import miss_memory as mm  # noqa: E402
from research.strat100 import data_a  # noqa: E402

DB, OUT, H = "horse_racing.db", "out/memory_layer_1224", "2026-03-28"
KEY = ["race_date", "track", "race_time", "horse_name"]
DEV = ("dev", "oos_gate_fxhm.csv", [(50990998426, "research-iter135")], H)
UNSEEN = ("unseen", "oos_stack_b.csv", [(43713746163, "research-iter124b")], "2024-12-28")
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


def load(tag, file, src, until):
    d, where = data_a._oos_frame(file, src, {})
    d["race_date"] = d["race_date"].astype(str).str[:10]
    assert (d["race_date"] < H).all()
    d = d[d["race_date"] < until]
    for c in ("predicted_bfsp", "bfsp", "fold_idx", "won"):
        d[c] = pd.to_numeric(d[c].astype(float) if c == "won" else d[c], errors="coerce")
    n0 = len(d)
    d = d[(d["predicted_bfsp"] > 1) & (d["bfsp"] > 1) & d["fold_idx"].notna()].reset_index(drop=True)
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    want = [c for c in ("trainer", "jockey_name", "race_type", "race_code", "dist_furlongs", "going_description", "surface_type",
                        "total_dst_bt", "placing_numerical", "number_of_runners") if c in have and (c not in d.columns or d[c].isna().all())]
    h = pd.read_sql_query(f"SELECT {', '.join(KEY + want)} FROM race_results WHERE race_date >= ? AND race_date < ?", con,
                          params=(d["race_date"].min(), until))
    con.close()
    h["race_date"] = h["race_date"].astype(str).str[:10]
    d = d.merge(h.drop_duplicates(KEY), on=KEY, how="left")
    say(f"{tag}: {where}: {n0:,} rows, {len(d):,} kept, {d['race_date'].min()} to {d['race_date'].max()}, duplicates "
        f"{int(d.duplicated(KEY).sum())}; joined " + ", ".join(f"{c} {d[c].notna().mean():.3f}" for c in want))
    if "race_code" not in d.columns:
        from research import surface
        d["race_code"] = surface.classify(d).map({"aw": "All Weather", "jumps": "National Hunt"}).fillna("Flat")
        say("   race_code read from the surface rules")
    f = pd.DataFrame({"date": d["race_date"], "race": d["track"].astype(str) + "|" + d["race_time"].astype(str), "horse": d["horse_name"],
                      "track": d["track"], "race_type": d["race_type"], "code": d["race_code"], "dist": d["dist_furlongs"],
                      "price": d["predicted_bfsp"], "bsp": d["bfsp"], "jockey": d["jockey_name"], "trainer": d["trainer"]})
    d["race"] = d["race_date"] + "|" + f["race"]
    return d, f


def shifted(d, s):
    q = np.exp(-(np.log(d["predicted_bfsp"]) + s.reindex(d.index).fillna(0.0)))
    return 1.0 / (q / q.groupby(d["race"]).transform("sum"))


def save(d, price, name, keep):
    c = [x for x in KEY + ["bfsp", "fold_idx", "won", "placing_numerical", "race_type", "race_code"] if x in d.columns]
    p = f"{OUT}/{name}.csv"
    d.loc[keep, c].assign(predicted_bfsp=price[keep]).to_csv(p, index=False)
    return p


def boot(x, g, n=1000, seed=7):
    a = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)}).groupby("g")["x"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    b = a[i, 0].sum(1) / a[i, 1].sum(1)
    return a[:, 0].sum() / a[:, 1].sum(), *np.quantile(b, [.05, .95])


def quick(d, p0, p1, keep, tag):
    dl = np.abs(np.log(p1 / d["bfsp"])) - np.abs(np.log(p0 / d["bfsp"]))
    m, lo, hi = boot(dl[keep], d.loc[keep, "race"], 500)
    say(f"   {tag}: {m:+.5f} ({lo:+.5f} to {hi:+.5f}); by fold {dl[keep].groupby(d.loc[keep, 'fold_idx']).mean().round(5).to_dict()}")


def compare(b, v, name):
    r = subprocess.run([sys.executable, "scripts/compare_oos_runs.py", "--base", b, "--variant", v, "--json-out", f"{OUT}/{name}.json"],
                       capture_output=True, text=True)
    say(f"\n--- {name}\n" + (r.stdout[-3300:] or r.stderr[-2000:]))


def money(files, until):
    """The 3% rule beside the morning price, closing weights walk-forward by month (as miss-memory-1224)."""
    from model import race_book as rb
    from scripts import clv_betfair as cb
    res = {}
    for name, p in files.items():
        x = cb.load(p, DB, None, until=until)
        w = rb.whole_races(x, field=x.groupby("race")["field"].first())
        w = w.sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True).assign(morning_vol=0.0)
        s = rb.expected_clv_walk_forward(w)
        s["close_err"] = np.abs(np.log((s["ev"] + 1) / s["morningwap"] * s["bsp"]))
        b = rb.to_win_selection(s, bar=0.03)
        lo, hi = rb.ratio_interval(b["clv"], b["staked"])
        say(f"   {name}: {w['race'].nunique():,} whole races; closing forecast error {s['close_err'].mean():.4f} on {len(s):,}; "
            f"{int(b['bets'].sum()):,} bets, GBP{b['staked'].sum():,.0f}, net CLV {100 * b['clv'].sum() / b['staked'].sum():+.2f}% "
            f"({100 * lo:+.2f} to {100 * hi:+.2f})")
        res[name] = (s.set_index(["race", "horse_name"])["close_err"], b.groupby("race_date")[["clv", "staked"]].sum())
    out = {}
    names = list(res)
    for a, b in [(n, names[0]) for n in names[1:]] + ([(names[2], names[1])] if len(names) > 2 else []):
        ce = (res[a][0] - res[b][0]).dropna()
        c = boot(ce, ce.index.get_level_values(0))
        days = sorted(set(res[a][1].index) | set(res[b][1].index))
        A, B = (res[z][1].reindex(days, fill_value=0.0) for z in (a, b))
        dd = (A["clv"] - B["clv"]).to_numpy()
        bs = dd[np.random.default_rng(7).integers(0, len(dd), (4000, len(dd)))].mean(1)
        # equal money: the variant's days scaled to the base's total stake, so more turnover alone earns nothing
        eq = (A["clv"] * B["staked"].sum() / A["staked"].sum() - B["clv"]).to_numpy()
        be = eq[np.random.default_rng(7).integers(0, len(eq), (4000, len(eq)))].mean(1)
        out[(a, b)] = np.quantile(bs, .05)
        say(f"   {a} less {b}: closing forecast error {c[0]:+.5f} ({c[1]:+.5f} to {c[2]:+.5f}); GBP a day {dd.mean():+.2f} "
            f"({np.quantile(bs, .05):+.2f} to {np.quantile(bs, .95):+.2f}); at equal stakes {eq.mean():+.2f} "
            f"({np.quantile(be, .05):+.2f} to {np.quantile(be, .95):+.2f}); {len(dd)} days")
    return out


def pounds(d, s, keep, tag):
    from model.form_windows import run_measures
    y = pd.Series(run_measures(d)["lbsc"], index=d.index)
    ok = y.notna() & keep
    cen = lambda v: (v[ok] - v[ok].groupby(d.loc[ok, "race"]).transform("mean")).to_numpy()  # noqa: E731
    X, Y = np.c_[cen(np.log(d["predicted_bfsp"])), cen(s.reindex(d.index).fillna(0.0))], cen(y)
    b = np.linalg.solve(X.T @ X, X.T @ Y)
    g = pd.DataFrame(X * (Y - X @ b)[:, None]).groupby(d.loc[ok, "race"].to_numpy()).sum().to_numpy()
    V = np.linalg.inv(X.T @ X) @ (g.T @ g) @ np.linalg.inv(X.T @ X)
    say(f"   {tag}: pounds beaten on (our log price, the layer's shift), {int(ok.sum()):,} runners: {b.round(2)}, t {(b / np.sqrt(np.diag(V))).round(1)}")


head("0. the prices and the names")
d, f = load(*DEV)
u, g = load(*UNSEEN)
starts = d.groupby("fold_idx")["race_date"].min().to_dict()
SETS = {"horse": ("own",), "layer": mm.TERMS, "own+riv": ("own", "riv"), "own+jky": ("own", "jky"),
        "layer+trn": mm.TERMS + ("trn",), "layer+ltrk": mm.TERMS + ("ltrk",)}

head("1. development: coefficients from earlier folds")
WARM = "2025-01-27"                                        # a month of misses before any row is fitted on
keep = d["fold_idx"] >= 1
P = {"served": shifted(d, pd.Series(0.0, index=d.index))}
for name, terms in SETS.items():
    s = pd.Series(0.0, index=d.index)
    cs = {}
    for k in range(1, int(d["fold_idx"].max()) + 1):
        c = cs[k] = mm.refit(f, WARM, terms, to_date=starts[k])
        m = d["fold_idx"] <= k
        s[d["fold_idx"] == k] = mm.backtest(f[m], c)[d["fold_idx"] == k]
    P[name] = shifted(d, s)
    say(f"{name}: coefficients by fold " + str({k: {t: round(v, 2) for t, v in c.items()} for k, c in cs.items()}))
    quick(d, P["served"], P[name], keep, "less served")
    if name not in ("horse", "layer"):
        quick(d, P["layer"], P[name], keep, "less the layer")
    if name == "layer":
        quick(d, P["horse"], P[name], keep, "less the horse-only memory")
        S_DEV = s
compare(save(d, P["served"], "dev_served", keep), save(d, P["layer"], "dev_layer", keep), "dev_layer_less_served")
save(d, P["horse"], "dev_horse", keep)
pounds(d, S_DEV, keep, "development")

head("2. THE TEST: the unseen year, everything frozen")
FROZEN = {n: mm.refit(f, "2025-03-29", t) for n, t in SETS.items() if n in ("horse", "layer", "layer+trn")}
json.dump(FROZEN, open(f"{OUT}/coef.json", "w"), indent=1)
say("coefficients, all development folds: " + json.dumps({n: {t: round(v, 4) for t, v in c.items()} for n, c in FROZEN.items()}))
ku = u["fold_idx"] >= 1
U = {"none": shifted(u, pd.Series(0.0, index=u.index))}
SU = {n: mm.backtest(g, c) for n, c in FROZEN.items()}
for n, s in SU.items():
    U[n] = shifted(u, s)
    quick(u, U["none"], U[n], ku, f"{n} less no memory")
quick(u, U["horse"], U["layer"], ku, "layer less horse-only")
quick(u, U["layer"], U["layer+trn"], ku, "trainer on top of the layer")
F = {n: save(u, U[n], f"unseen_{n}", ku) for n in ("none", "horse", "layer")}
compare(F["horse"], F["layer"], "unseen_layer_less_horse")
compare(F["none"], F["layer"], "unseen_layer_less_none")
pounds(u, SU["layer"], ku, "unseen year")

for t, files, until in (("2b. THE TEST: the unseen year beside its morning price", F, "2024-12-28"),
                        ("3. development beside the morning price", {n: f"{OUT}/dev_{n}.csv" for n in ("served", "horse", "layer")}, H)):
    head(t)
    try:
        money(files, until)
    except Exception:  # noqa: BLE001
        say(f"!! failed:\n{traceback.format_exc()}")
say("\ndone")

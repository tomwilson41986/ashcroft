"""class-move-screen-1224 (read-only): do the class_move columns (cm_) hold anything of our price's miss that the seven blocks do not?

THIS IS A SCREEN, NOT EVIDENCE. The rows are the walk-forward folds of 28 Dec 2024 to 27 Mar 2026, read many times already: the
finding behind the block came from them, and both its designs were drawn on them. A pass says one thing: cm_ is OFFERED to the main
member as one more arm of iteration 139, where it has to earn its place in the member itself. Nothing is served, traded or adopted.

    1  each cm_ column beside the race-centred miss log(BSP / price) of two prices, fold by fold: `gate`, the served recipe
       (oos_gate_fxhm.csv, iteration 135), and `rob`, the main member with the seven blocks (oos_fxhm_rob.csv, iteration 136); beside
       them the four field_l1 columns of the finding, and the column of the 108 nearest to each cm_ one
    2  a small LightGBM by the absolute error on that miss, walk-forward by month (the trees, 0 allowed, chosen on the last two months
       before the scored one, as residual_member_1224.py), on
           step 1   the price's shape in the race alone
           step 2   the shape + cf_t_field_l1, cf_c_field_l1, cf_n_field_l1, ss_field_l1
           step 3   the shape + the 97 columns of the seven blocks
           step 4   the shape + the 97 + cm_
           placebo  step 4 with the cm_ rows dealt at random inside each race (cm_field_co, one value a race, among the day's races): what
                    eleven columns that know the race's spread but not whose each row is add
           again    step 3 fitted at another seed: what a refit alone moves
       each step's error, cross-entropy to the BSP book and Brier skill, with 90% intervals from whole races
    3  the block's time and memory on the whole matrix, and one card of a day blanked, which must move nothing

READING, on `rob`: it is the member cm_ would join, and already holds the 97. OFFERED when the error of step 4 less step 3 is below zero
with its 90% race interval below zero, the placebo's less step 3 is not, and the blanked card moved no cell. On `gate`, the price now
served (without the miss memory of 26 Dec), the same figures are printed and decide nothing. The interval resamples races, not fits: a
difference no larger than `again` less step 3 is a refit's, whatever its interval says. `rob` was fitted on the 97 as they were before
the repairs of 24 Dec; steps 3 and 4 read them repaired.

Rows from 28 March 2026 are dropped before a block is built. out/ is public: a line a feature or a step, never a runner's row; the
matrix, the columns and the fits stay in class_move_tmp.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"          # the matrix the served recipe is fitted on
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
from research.queries.done import rob_blocks_cut_1224 as cut  # noqa: E402  (its stages, on this query's own folder)

OUT, TMP = Path("out/class_move_screen_1224"), Path("class_move_tmp").resolve()
cut.OUT, cut.TMP, cut.SLIM = OUT, TMP, TMP / "slim.parquet"
SEVEN, NEW, KEY, HOLDOUT, say = cut.SEVEN, "class_move", cut.KEY, cut.HOLDOUT, cut.say
FOUR = ["cf_t_field_l1", "cf_c_field_l1", "cf_n_field_l1", "ss_field_l1"]
RUN135, RUN136 = (50990998426, "research-iter135"), (51552786201, "research-iter136")
PRICES = {"rob": ("oos_fxhm_rob.csv", [RUN136]), "gate": ("oos_gate_fxhm.csv", [RUN135])}
STEPS = ["1", "2", "3", "4", "placebo", "again"]
MIN_MONTHS, MAX_TREES, EVERY = 4, int(os.environ.get("CM_TREES", "600")), 25
PARAMS = dict(objective="regression_l1", learning_rate=0.05, num_leaves=15, min_data_in_leaf=300, lambda_l2=20.0, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=7, num_threads=2)
BUDGET, TIC = 88 * 60, time.time()
pd.set_option("display.width", 220)


def stage(*args, threads=1):
    """One step in a process of its own: its memory goes back when it ends. True when it finished."""
    left = BUDGET - (time.time() - TIC)
    env = {**os.environ, **{v: str(threads) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", __file__, *args], capture_output=True, text=True, timeout=max(left, 1), env=env)
    except subprocess.TimeoutExpired:
        say(f"!! {' '.join(args)}: stopped, the time is up")
        return False
    say(r.stdout.rstrip())
    if r.returncode:
        say(f"!! {' '.join(args)} failed ({r.returncode}): {r.stderr[-1500:]}")
    return r.returncode == 0


def info() -> dict:
    return json.loads((TMP / "info.json").read_text())


# ---------------------------------------------------------------------------------------------- the matrix and the blocks
def base():
    """The matrix's columns the blocks read, from the cache or built, then only the rows before the holdout."""
    cut.SEVEN = SEVEN + [NEW]
    cut.base()
    i = info()
    pd.read_parquet(cut.SLIM).iloc[:i["hold"]].to_parquet(cut.SLIM, index=False)
    (TMP / "info.json").write_text(json.dumps({**i, "rows": i["hold"]}))
    say(f"the rows from {HOLDOUT} are dropped: every block is built on {i['hold']:,}")


def move():
    """class_move on the whole matrix, with its cost; then on the matrix up to one day, that day's results blanked."""
    from model import blocks
    mod, i, cost = blocks.load(NEW), info(), {}
    df = pd.read_parquet(cut.SLIM, columns=[c for c in i["columns"] if c in set(mod.READS) | {"race_date"}])
    for c in mod.READS:                                                         # closed_form's columns, as built; a cut moves none of them
        if c not in df.columns:                                                 # (rob-blocks-cut-1224)
            df[c] = np.asarray(cut.full("closed_form")[cut.features("closed_form").index(c)])
    grid = lambda f: np.vstack([f[c].to_numpy(float) for c in mod.FEATURES])  # noqa: E731
    a = grid(cut.timed(NEW, mod.build, cost)(df))
    np.save(TMP / f"full_{NEW}.npy", a)
    (TMP / f"cost_{NEW}.json").write_text(json.dumps(cost))
    day = pd.to_datetime(df["race_date"]).to_numpy().astype("datetime64[D]").astype(np.int64)
    num = lambda s: int(np.datetime64(s, "D").astype(np.int64))  # noqa: E731
    runs = pd.Series(day[(day >= num("2025-08-01")) & (day < num("2025-12-01"))]).value_counts()
    at = int(runs.index[0])
    n, snap = int((day <= at).sum()), max(mod.snapshots(day[day <= at], mod.SNAP_DAYS))
    moved = {}
    for what, on in (("the day", day == at), ("control", (day < snap) & (day >= snap - 30))):
        b = grid(mod.build(cut.blank(df.iloc[:n].copy(), pd.Series(on[:n], index=df.index[:n]))))
        rows = cut.moves(mod.FEATURES, a[:, :n], b, day[:n], what, NEW) if what == "the day" else \
            cut.moves(mod.FEATURES, a[:, :n][:, day[:n] == at], b[:, day[:n] == at], day[:n][day[:n] == at], what, NEW)
        moved[what] = sum(r["moved"] for r in rows)
        for r in rows:
            if what == "the day" and r["moved"]:
                say(f"   MOVED {r['feature']}: {r['moved']:,} of {r['cells']:,}, largest {r['largest']:.3g}, first day {r['first_day_moved']}")
    say(f"class_move: {len(mod.FEATURES)} columns on {len(df):,} rows. Card of {np.datetime64(at, 'D')} ({int(runs.iloc[0])} runners), later rows "
        f"removed and the day's results blanked: {moved['the day']:,} of {n * len(mod.FEATURES):,} cells moved. Control, the results of the 30 days "
        f"before its snapshot blanked: {moved['control']:,} cells of the day moved")
    (TMP / "card.json").write_text(json.dumps(moved))


# ---------------------------------------------------------------------------------------------- the runners and the two prices
def rows():
    """Both out-of-sample files on the runners they share, each found in the matrix: what the later stages read."""
    from research.strat100 import data_a
    M = pd.read_parquet(cut.SLIM, columns=KEY)
    M["race_date"] = pd.to_datetime(M["race_date"]).dt.strftime("%Y-%m-%d")
    M["at"] = np.arange(len(M))
    w = M.drop_duplicates(KEY)
    for tag, (file, src) in PRICES.items():
        o, _ = data_a._oos_frame(file, src, {})
        o["race_date"] = o["race_date"].astype(str).str[:10]
        assert (o["race_date"] < HOLDOUT).all()
        o = o[(o["predicted_bfsp"] > 1) & (o["bfsp"] > 1)].drop_duplicates(KEY).rename(columns={"predicted_bfsp": f"p_{tag}"})
        n = len(o)
        w = w.merge(o[KEY + [f"p_{tag}"] + (["bfsp", "won", "fold_idx"] if tag == "rob" else [])], on=KEY, how="inner", validate="one_to_one")
        say(f"   {tag}: {len(w):,} runners kept of its {n:,}")
    race = w["race_date"] + "|" + w["track"].astype(str) + "|" + w["race_time"].astype(str)
    w = w[race.groupby(race).transform("size") > 1].assign(race=race).sort_values("at", kind="stable")
    w["race"] = pd.factorize(w["race"])[0]
    for c in ("bfsp", "won", "fold_idx"):
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w["lb"], w["month"] = np.log(w["bfsp"]), w["race_date"].str[:7]
    for tag in PRICES:                                                          # each price as shares that sum to 1 in its race
        q = 1.0 / w[f"p_{tag}"]
        w[f"l_{tag}"] = np.log(q / q.groupby(w["race"]).transform("sum"))
        y = w["lb"] + w[f"l_{tag}"]
        w[f"y_{tag}"] = y - y.groupby(w["race"]).transform("mean")
    w[["at", "race", "race_date", "month", "fold_idx", "bfsp", "won", "lb"] + [f"{a}_{t}" for a in "ly" for t in PRICES]].to_parquet(TMP / "rows.parquet", index=False)
    say(f"   {len(w):,} runners in {w['race'].nunique():,} races, {w['race_date'].min()} to {w['race_date'].max()}; sd of the race-centred miss "
        + ", ".join(f"{t} {w[f'y_{t}'].std():.4f}" for t in PRICES))


def columns(at) -> pd.DataFrame:
    """The 97 and cm_ on the scored rows, single precision as training stores them."""
    return pd.concat([pd.DataFrame(np.asarray(cut.full(b)[:, at]).T.astype(np.float32), columns=cut.features(b)) for b in SEVEN + [NEW]], axis=1)


def near():
    """1: each cm_ column beside the two misses, by fold, and the column nearest to it."""
    w = pd.read_parquet(TMP / "rows.parquet")
    X, race, fold, new = columns(w["at"].to_numpy()).astype(float), w["race"].to_numpy(), w["fold_idx"].to_numpy(), cut.features(NEW)

    def centred(v, ok):
        n = np.bincount(race, ok.astype(float))
        return v - (np.bincount(race, np.where(ok, v, 0.0)) / np.maximum(n, 1.0))[race]

    def r(a, b, ok):
        return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 and a[ok].std() > 1e-9 and b[ok].std() > 1e-9 else np.nan
    Z = {c: centred(X[c].to_numpy(), np.isfinite(X[c].to_numpy())) for c in X.columns}
    out = []
    for c in new + FOUR:
        x, ok = X[c].to_numpy(), np.isfinite(X[c].to_numpy())
        row = {"feature": c, "filled": ok.mean()}
        for tag in PRICES:
            y = w[f"y_{tag}"].to_numpy()
            y = centred(y, ok)
            by = [r(Z[c], y, ok & (fold == k)) for k in np.unique(fold)]
            row |= {f"{tag}_within": r(Z[c], y, ok), f"{tag}_folds_same_sign": sum(np.sign(v) == np.sign(np.nansum(by)) for v in by if v == v)}
            row |= {f"{tag}_fold{int(k)}": v for k, v in zip(np.unique(fold), by)}
        both = {o: np.isfinite(X[o].to_numpy()) & ok for o in X.columns if o != c}
        raw = {o: abs(r(x, X[o].to_numpy(), k)) for o, k in both.items()}
        ins = {o: abs(r(Z[c], Z[o], k)) for o, k in both.items()}
        for k, d in (("raw", raw), ("inside", ins)):
            d = {o: v for o, v in d.items() if v == v}
            top = max(d, key=d.get) if d else ""
            row |= {f"nearest_{k}": top, f"nearest_{k}_r": d.get(top, np.nan)}
        out.append(row)
    T = pd.DataFrame(out)
    T.to_csv(OUT / "miss.csv", index=False, float_format="%.5f")
    say(f"\n(1) EACH cm_ COLUMN BESIDE THE RACE-CENTRED MISS, log(BSP / price): below zero, the horses high on it start shorter than we say. By chance "
        f"|r| stays under {2 / np.sqrt(len(w) - w['race'].nunique()):.4f} 19 times in 20. A column with one value a race has none")
    f = lambda v: f"{v:+.4f}" if v == v else f"{'-':>7s}"  # noqa: E731
    k = [c for c in T.columns if "_fold" in c and "same" not in c]
    say("   " + "feature".ljust(15) + "filled " + " ".join(f"| {t:7s} folds: " + "        ".join(str(int(i)) for i in np.unique(fold)) + "     " for t in PRICES) + "| nearest column, raw and inside the race")
    for q in T.to_dict("records"):
        say(f"   {q['feature']:15s}{q['filled']:5.3f}  " + " ".join(f"| {f(q[f'{t}_within'])}  {q[f'{t}_folds_same_sign']}: " + "  ".join(f(q[c]) for c in k if c.startswith(t)) for t in PRICES)
            + f" | {q['nearest_raw']} {q['nearest_raw_r']:.2f}, {q['nearest_inside']} {q['nearest_inside_r']:.2f}")
    copies = T[T["feature"].isin(new) & (T[["nearest_raw_r", "nearest_inside_r"]].max(axis=1) >= 0.95)]["feature"].tolist()
    say(f"   near copies among cm_ (|r| 0.95 or more with another column, raw or inside the race): {copies or 'none'}")


# ---------------------------------------------------------------------------------------------- the small model
def shape(w, l):
    r, x = w["race"], pd.DataFrame(index=w.index)                               # as residual_member_1224.py
    x["lf"], x["n"] = w[l], r.groupby(r).transform("size")
    x["rk"], x["fav"] = w[l].groupby(r).rank(ascending=False), w[l].groupby(r).transform("max")
    x["second"] = w[l].where(x["rk"] == 2).groupby(r).transform("max")
    x["ent"] = -(np.exp(w[l]) * w[l]).groupby(r).transform("sum")
    return x.astype(np.float32)


def dealt(w, X):
    """cm_ dealt: a runner's whole row to another of its race, cm_field_co to another race of the day."""
    rng, Y = np.random.default_rng(11), X.copy()
    race = w["race"].to_numpy()
    Y[:] = X.to_numpy()[np.lexsort((rng.random(len(w)), race))][np.argsort(np.argsort(race, kind="stable"), kind="stable")]
    R = pd.DataFrame({"race": race, "day": w["race_date"].to_numpy(), "v": X["cm_field_co"].to_numpy()}).drop_duplicates("race")
    o = R.sort_values(["day", "race"])
    p = R.assign(u=rng.random(len(R))).sort_values(["day", "u"])
    Y["cm_field_co"] = pd.Series(race).map(dict(zip(o["race"], p["v"]))).to_numpy(np.float32)
    return Y


def fit(tag):
    """2: the walk-forward by month, every step on the same months; the corrections are kept for `read`."""
    import lightgbm as lgb
    w = pd.read_parquet(TMP / "rows.parquet")
    X, new = columns(w["at"].to_numpy()), cut.features(NEW)
    S, seven, y = shape(w, f"l_{tag}"), [c for c in X.columns if c not in new], w[f"y_{tag}"].to_numpy()
    sets = {"1": S, "2": pd.concat([S, X[FOUR]], axis=1), "3": pd.concat([S, X[seven]], axis=1), "4": pd.concat([S, X[seven], X[new]], axis=1),
            "placebo": pd.concat([S, X[seven], dealt(w, X[new])], axis=1)}
    sets["again"] = sets["3"]
    mo, months = w["month"].to_numpy(), sorted(w["month"].unique())
    z = {s: np.full(len(w), np.nan) for s in STEPS}
    trees, gain = {s: [] for s in STEPS}, 0.0
    train = lambda s, i, n: lgb.train({**PARAMS, "seed": 8 if s == "again" else 7}, lgb.Dataset(sets[s].iloc[i], label=y[i], free_raw_data=False),  # noqa: E731
                                      num_boost_round=n)
    for k, m in enumerate(months):
        if k < MIN_MONTHS:
            continue
        tr, te, fitted = np.flatnonzero(mo < m), np.flatnonzero(mo == m), mo < months[k - 2]
        inn, val = np.flatnonzero(fitted), np.flatnonzero((mo < m) & ~fitted)
        for s, F in sets.items():
            b, Fv, p = train(s, inn, MAX_TREES), F.iloc[val], 0.0
            err = {0: float(np.abs(y[val]).mean())}
            for n in range(EVERY, MAX_TREES + 1, EVERY):                        # the prediction built up a step of trees at a time
                p = p + b.predict(Fv, start_iteration=n - EVERY, num_iteration=EVERY)
                err[n] = float(np.abs(y[val] - p).mean())
            n = min(err, key=err.get)
            trees[s].append(n)
            z[s][te] = 0.0
            if n:
                b = train(s, tr, n)
                z[s][te] = b.predict(F.iloc[te])
                if s == "4":
                    g = pd.Series(b.feature_importance("gain"), index=F.columns)
                    gain = gain + g / g.sum()
    np.savez(TMP / f"fit_{tag}.npz", **z)
    say(f"   {tag}: {len(months) - MIN_MONTHS} months scored, {months[MIN_MONTHS]} to {months[-1]}; trees chosen " + "; ".join(f"step {s} {trees[s]}" for s in STEPS))
    if not np.isscalar(gain):
        g = (gain / gain.sum()).sort_values(ascending=False)
        say(f"   {tag} step 4, share of the gain: cm_ {g[new].sum():.3f} (" + ", ".join(f"{c} {v:.3f}" for c, v in g[new].sort_values(ascending=False).items()) + "); the first ten "
            + ", ".join(f"{c} {v:.3f}" for c, v in g.head(10).items()))


def read():
    """The steps against each other, and the reading. The 90% intervals resample whole races, the same draws for every step."""
    w0, out, verdict = pd.read_parquet(TMP / "rows.parquet"), [], None
    for tag in PRICES:
        if not (TMP / f"fit_{tag}.npz").exists():
            say(f"!! {tag}: no fit to read")
            continue
        z = np.load(TMP / f"fit_{tag}.npz")
        ok = np.isfinite(z["1"])
        w, l = w0[ok].reset_index(drop=True), {}
        race = pd.factorize(w["race"])[0]
        tot = lambda v: np.bincount(race, v)  # noqa: E731
        runners = tot(np.ones(len(w)))
        D = np.random.default_rng(7).multinomial(len(runners), np.full(len(runners), 1.0 / len(runners)), size=1000).astype(float)
        mean = lambda v, n: (v.sum() / n.sum(), *np.quantile((D @ v) / (D @ n), [.05, .95]))  # noqa: E731
        for s in ["price"] + STEPS:
            u = w[f"l_{tag}"].to_numpy() - (z[s][ok] if s != "price" else 0.0)
            l[s] = u - np.log(tot(np.exp(u))[race])
        q, lb, won = 1.0 / w["bfsp"].to_numpy(), w["lb"].to_numpy(), w["won"].fillna(0).to_numpy(float)
        q = q / tot(q)[race]
        err = {s: np.abs(-v - lb) for s, v in l.items()}
        sq = {s: tot((np.exp(v) - won) ** 2) for s, v in l.items()} | {"bsp": tot((q - won) ** 2)}
        say(f"\n(2) {tag}: {len(w):,} runners in {len(runners):,} races, {w['race_date'].min()} to {w['race_date'].max()}. Error, mean |log(price / BSP)|: "
            + ", ".join(f"{s if s in ('price', 'placebo', 'again') else 'step ' + s} {v.mean():.4f}" for s, v in err.items()) + ". Brier skill against the BSP: "
            + ", ".join(f"{s} {1 - v.sum() / sq['bsp'].sum():+.4f}" for s, v in sq.items() if s != "bsp"))
        for a, b in (("1", "price"), ("2", "1"), ("3", "1"), ("3", "2"), ("4", "3"), ("placebo", "3"), ("again", "3"), ("4", "placebo"), ("4", "price")):
            d = err[a] - err[b]
            e, c, k = mean(tot(d), runners), mean(1000 * tot(q * (l[b] - l[a])), np.ones(len(runners))), mean(sq[b] - sq[a], sq["bsp"])
            by = lambda g: pd.Series(d).groupby(w[g]).mean()  # noqa: E731
            say(f"   {a:>7s} less {b:7s} error {e[0]:+.4f} ({e[1]:+.4f} to {e[2]:+.4f}), lower in {int((by('month') < 0).sum())} of {w['month'].nunique()} months, "
                f"{int((by('fold_idx') < 0).sum())} of {w['fold_idx'].nunique()} folds; cross-entropy x1000 {c[0]:+.2f} ({c[1]:+.2f} to {c[2]:+.2f}); Brier skill "
                f"{k[0]:+.5f} ({k[1]:+.5f} to {k[2]:+.5f})")
            out.append({"price": tag, "step": a, "less": b} | {f"{n}{t}": v for n, x in (("error", e), ("cross_entropy_x1000", c), ("brier_skill", k))
                                                               for t, v in zip(("", "_lo", "_hi"), x)})
            if tag == "rob" and b == "3":
                verdict = {**(verdict or {}), a: bool(e[0] < 0 and e[2] < 0), a + "_by": e[0]}
    pd.DataFrame(out).to_csv(OUT / "steps.csv", index=False, float_format="%.6f")
    card = json.loads((TMP / "card.json").read_text()) if (TMP / "card.json").exists() else {}
    clean = card.get("the day") == 0 and card.get("control", 0) > 0
    if verdict is None or not card:
        say("\nclass-move-screen-1224: NOT READ, a part is missing; that offers nothing")
        return
    offered = verdict["4"] and not verdict["placebo"] and clean
    say(f"\nclass-move-screen-1224: {'OFFERED to iteration 139 as one more arm' if offered else 'NOT OFFERED'}. On rob, step 4 less step 3 below zero with its interval: "
        f"{'yes' if verdict['4'] else 'no'}; the placebo's too: {'yes' if verdict['placebo'] else 'no'}; the blanked card moved nothing: {'yes' if clean else 'no'}. Step 4 moved the "
        f"error by {verdict['4_by']:+.5f}, the placebo by {verdict['placebo_by']:+.5f}, another seed alone by {verdict['again_by']:+.5f}. A screen on folds "
        "already read many times: no evidence that the member gains")


def main():
    from model import blocks
    say(f"class_move, {len(cut.features(NEW))} columns, beside {sum(len(cut.features(b)) for b in SEVEN)} of the seven blocks; {os.cpu_count()} processors")
    if not stage("base"):
        raise SystemExit(1)
    with ThreadPoolExecutor(cut.WIDE) as ex:
        list(ex.map(lambda b: stage("block", b), SEVEN))
    t = (time.time() - TIC) / 60
    if not all([stage("move"), stage("rows")]):
        raise SystemExit(1)
    say(f"\n(3) TIME AND MEMORY on {info()['rows']:,} rows; the matrix and the seven blocks took {t:.0f} min")
    for b in SEVEN + [NEW]:
        p = TMP / f"cost_{b}.json"
        for k, c in (json.loads(p.read_text()) if p.exists() else {}).items():
            if k == b:
                say(f"   {b:20s} {60 * c['minutes']:6.0f} s ({60 * c['cpu_minutes']:.0f} of processor); peak {c['peak_mb'] / 1024:.2f} GB, {(c['peak_mb'] - c['held_mb']) / 1024:.2f} above what it was handed")
    say(f"   class_move reads {', '.join(blocks.load(NEW).AFTER)}")
    stage("near")
    say("\n(2) THE SMALL MODEL ON THE MISS, walk-forward by month")
    with ThreadPoolExecutor(2) as ex:                                            # two fits at a time, two threads each
        list(ex.map(lambda p: stage("fit", p, threads=2), PRICES))
    stage("read")
    say(f"done in {(time.time() - TIC) / 60:.0f} min")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"base": base, "block": lambda b: cut.build("full", b), "move": move, "rows": rows, "near": near, "fit": fit, "read": read}
    if sys.argv[1:]:
        steps[sys.argv[1]](*sys.argv[2:])
    else:
        for old in TMP.glob("*"):                                               # a rerun starts clean
            old.unlink()
        main()

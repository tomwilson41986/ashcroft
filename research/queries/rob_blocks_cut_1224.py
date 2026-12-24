"""rob-blocks-cut-1224 (ledger, registered before its run; read-only): do the seven unserved blocks read a later day?

Iteration 136 took 0.0046 off the main member's error with schedule_strength, mm_ratings, closed_form, time_projection, public_r2,
sire_season and head_to_head_x (97 columns). Five reviewers found no leak, but no local file holds trainer, jockey, sire, margins or
times, so most columns were read on made-up racing only. Here the blocks are built on the real matrix (ASHCROFT_FEATURE_FIXES=1130).

WHAT THE PASS LINE MEANS
READING 1, the cut. The seven blocks are built on the whole matrix, then again on the matrix with every row after a day removed, for
four days: three between January 2025 and 27 March 2026 (a day the 30-day snapshots fall on, the day before one, and one mid-cycle) and
one mid-cycle in June 2021, the first year the members are fitted on. PASS: on every row up to each cut, not one cell of the 97 columns
moves by more than 1e-6 of its size (or 1e-9 for a value near zero, the tests' own limit); a value on one side and none on the other
counts as a move. So no row up to a cut needed a day after THAT cut. A look ahead that ends before the cut is on both sides and does not
show: only the rows near a cut are held to their own day, and the 2021 cut is there because three late ones pass a block that reads a
year ahead before 2024 alone. No column is excused: sire_season's constant K is chosen on the seasons before 2021, ahead of the cut.
Storage: training keeps these columns as float32, which rounds by 6e-8 of the value. Both builds are kept and compared in double
precision, so storage hides nothing, and the cells that would differ once stored are counted beside. A cut cannot see a block reading
its OWN day, which is there on both sides. That is
READING 2, the card. For two days the day's results, margins, times and prices are blanked and the blocks are built by the live path
(blocks.attach_as_trained, the day as the card, nothing after it), with the field that ran. PASS: the card's rows equal the matrix's own,
the same limits. It is not parity with a real 06:00 card, whose runners and riders change after it.
In both, what the blocks read (names, trips, goings, margins, career runs) is the matrix's own on both sides: the blocks are tested, not
the engine's columns nor what the results table corrected later.
Both need the control to fail: public_r2 with a planted look two days ahead must move in the cut and on the card. A build that is
missing or fell over is no PASS. If a reading fails, iteration 139 is not started until the column named is explained.

BESIDE THEM, descriptive: finishers whose margin parses one way only, stalls above the number of runners, horses twice on a day, the
first priced day, each column by year, each block's time and memory, and each column's correlation with our price's own miss.

The locked holdout (28 March to 30 September 2026) is a later day for the full build and nothing else: no row of it is compared, counted
by feature or printed, nor any row after it. out/ is public: totals and one line a feature, never a runner's row.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"          # the matrix the served recipe is fitted on
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())

DB, START, HOLDOUT = "horse_racing.db", "2018-01-01", "2026-03-28"
FROM, OUT, TMP = "2025-01-01", Path("out/rob_blocks_cut_1224"), Path("rob_cut_tmp").resolve()      # features never under out/
SLIM = TMP / "slim.parquet"
SEVEN = ["mm_ratings", "closed_form", "time_projection", "head_to_head_x", "sire_season", "schedule_strength", "public_r2"]    # slow first
RESULTS = ["placing_numerical", "total_dst_bt", "LB", "comptime_numeric", "bfsp"]          # what the blocks read that a card has not
KEY = ["race_date", "track", "race_time", "horse_name"]
CUTS, CARDS = ["cut_snapshot", "cut_day_before", "cut_mid", "cut_2021"], ["card_snapshot", "card_mid"]
KNOWN = ("cut_2021", [])                                   # columns excused at a cut: none
RTOL, ATOL, SNAP = 1e-6, 1e-9, 30
WIDE = max(1, min(3, (os.cpu_count() or 2) - 1))          # builds at once: head_to_head_x as it was in iteration 136 peaks at 3.4 GB
BUDGET, TIC = 250 * 60, time.time()
OOS = (("gate", "oos_gate_fxhm.csv", [(50990998426, "research-iter135")]),                       # the served recipe
       ("main", "oos_fxhm_stn.csv", [(51552786201, "research-iter136"), (50990998426, "research-iter135")]))  # the member they joined
pd.set_option("display.width", 220)


def say(*a):
    print(*a, flush=True)


def ymd(d) -> str:
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def stage(*args):
    """One step in a process of its own: its memory goes back when it ends. True when it finished."""
    left = BUDGET - (time.time() - TIC)
    if left < 60:
        say(f"!! {' '.join(args)}: not run, the time is up")
        return False
    env = {**os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", __file__, *args], capture_output=True, text=True, timeout=left, env=env)
    except subprocess.TimeoutExpired:
        say(f"!! {' '.join(args)}: stopped, the time is up")
        return False
    say(r.stdout.rstrip())
    if r.returncode:
        say(f"!! {' '.join(args)} failed ({r.returncode}): {r.stderr[-1500:]}")
    return r.returncode == 0


# ---------------------------------------------------------------------------------------------- the matrix and the days
def base():
    """The matrix, from the cache or built, then only the columns the seven blocks read, as the fits hold them (float64)."""
    from model import blocks, feature_cache
    path = feature_cache._paths(".feature_cache", feature_cache.cache_key(DB, START))[0]
    say(f"matrix {path.name}: {'from the cache' if path.exists() else 'not cached, building it'}")
    if not path.exists():
        r = subprocess.run([sys.executable, "evaluate_oos.py", "--db", DB, "--start-date", START, "--feature-cache", ".feature_cache",
                            "--build-cache-only"], capture_output=True, text=True)
        if not path.exists():
            raise RuntimeError(f"no matrix: {r.stderr[-1500:]}")
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(path).schema_arrow.names)
    made = {f for b in blocks.build_order(SEVEN) for f in blocks.load(b).FEATURES}
    want = blocks.reads_of(SEVEN) - made
    m = feature_cache._read_parquet(path, columns=[c for c in dict.fromkeys(KEY + ["bfsp"] + sorted(want)) if c in have])
    day = pd.to_datetime(m["race_date"])
    if day.isna().any() or not day.is_monotonic_increasing:
        raise RuntimeError("the matrix is not in date order: a cut would not be its first rows")
    feature_cache._write_parquet(m, SLIM)
    n = int((day < HOLDOUT).sum())
    lacking = sorted(want - have)
    first, d18 = day.iloc[0], day[day >= START]
    say(f"{len(m):,} priced rows, {day.nunique():,} race days; {n:,} rows before {HOLDOUT} are compared and counted, the rest are only "
        f"later days. Columns the blocks read that the matrix lacks: {lacking or 'none'}")
    say(f"first priced day {ymd(first)} ({int((day == first).sum())} rows): {'the same as' if ymd(first) == START else 'NOT'} {START}, "
        f"where the repaired blocks count their snapshots from; first on or after it {ymd(d18.iloc[0])}")
    (TMP / "info.json").write_text(json.dumps({"rows": len(m), "hold": n, "first": ymd(first), "columns": list(m.columns)}))


def grid(day, first):
    """The snapshot days as the built values show them: mmr_h_w (a decayed weight) changes for a horse only when a snapshot falls between
    two runs, so every day between two runs with one value is no snapshot. The phase left over is the grid, whatever it is counted from."""
    from model.blocks.mm_ratings import _codes
    v = full("mm_ratings")[features("mm_ratings").index("mmr_h_w")][:len(day)]
    h = _codes(pd.read_parquet(SLIM, columns=["horse_name"])["horse_name"].iloc[:len(day)])
    o = np.lexsort((day, h))
    a, b = o[:-1], o[1:]
    same = (h[a] == h[b]) & (h[a] >= 0) & np.isfinite(v[a]) & (v[a] > 0) & (v[a] == v[b])
    hits = np.zeros(SNAP, dtype=int)
    for j in range(1, SNAP):
        ok = same & (day[b] - day[a] >= j)
        hits += np.bincount((day[a[ok]] + j) % SNAP, minlength=SNAP)
    free = np.flatnonzero(hits == 0)
    start = {"the first priced day": first % SNAP, START: int(np.datetime64(START, "D").astype(int)) % SNAP}
    say(f"snapshots: phase {free.tolist()} of {SNAP} never falls inside two runs of one value ({int(same.sum()):,} pairs); counted from "
        + ", from ".join(f"{k} it would be {p}" for k, p in start.items()))
    if len(free) != 1:
        say("!! the grid is not read off the values: the first priced day is used")
    return int(free[0]) if len(free) == 1 else start["the first priced day"]


def days_of(info):
    """The four cuts and the two card days, all with racing, all before the holdout."""
    day = pd.read_parquet(SLIM, columns=["race_date"])["race_date"].iloc[:info["hold"]]
    day = pd.to_datetime(day).values.astype("datetime64[D]").astype(np.int64)
    ph = grid(day, int(day[0]))
    runs = pd.Series(day).value_counts()
    num = lambda s: int(np.datetime64(s, "D").astype(int))  # noqa: E731
    since = lambda d: (d - ph) % SNAP  # noqa: E731

    def pick(start, ok):
        got = [d for d in sorted(runs.index) if num(start) <= d < num(HOLDOUT) and ok(d)]
        return got[0] if got else None
    snap = pick("2026-01-01", lambda d: since(d) == 0) or pick(FROM, lambda d: since(d) == 0)
    busy = [d for d in runs.index if num("2025-08-01") <= d < num("2025-12-01") and 5 <= since(d) <= 24]
    d = {"cut_snapshot": snap, "cut_day_before": pick("2025-09-01", lambda d: since(d) == SNAP - 1),
         "cut_mid": pick("2025-06-01", lambda d: since(d) == SNAP // 2), "cut_2021": pick("2021-06-01", lambda d: since(d) == SNAP // 2),
         "card_snapshot": snap, "card_mid": runs.loc[busy].idxmax() if busy else None}
    d = {k: str(np.datetime64(int(v), "D")) for k, v in d.items() if v is not None}
    for k, v in d.items():
        say(f"   {k:15s} {v}: {since(num(v)):2d} days after a snapshot, {int(runs[num(v)])} runners that day, {int((day <= num(v)).sum()):,} rows up to it")
    return d


# ---------------------------------------------------------------------------------------------- one build
def features(block) -> list[str]:
    from model import blocks
    return list(blocks.load(block).FEATURES)


def full(block):
    """The whole matrix's build of a block: a row a feature, a column a runner, the rows before the holdout only."""
    return np.load(TMP / f"full_{block}.npy", mmap_mode="r")


def status(key):
    with open("/proc/self/status") as f:
        return int(next(x for x in f if x.startswith(key)).split()[1]) / 1024


def timed(name, fn, cost):
    """A block's build with its own time and peak memory (the kernel's high-water mark, set back first)."""
    def run(df):
        try:
            Path("/proc/self/clear_refs").write_text("5")
        except OSError:
            pass
        held, t, c = status("VmRSS"), time.time(), time.process_time()
        out = fn(df)
        cost[name] = {"minutes": (time.time() - t) / 60, "cpu_minutes": (time.process_time() - c) / 60, "held_mb": held,
                      "peak_mb": status("VmHWM") if Path("/proc/self/clear_refs").exists() else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        return out
    return run


def built(df, block, card=None):
    """{block: a row a feature}: the block and what it reads (market_rating), the training way or, with a card, the live way."""
    from model import blocks
    df, _ = blocks.attach(df, [block]) if card is None else blocks.attach_as_trained(df, [block], card=card)
    return {b: np.vstack([pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in features(b)]) for b in blocks.build_order([block])}


def blank(df, on):
    """The day as its card: no result, margin, time or price."""
    for c in RESULTS:
        if c in df.columns:
            df[c] = df[c].where(~on)
    return df


def moves(names, a, b, day, what, block):
    """Column by column, the matrix's own values (a) against the other build's (b)."""
    rows = []
    for j, c in enumerate(names):
        x, y = np.asarray(a[j], float), np.asarray(b[j], float)
        nx, ny = np.isnan(x), np.isnan(y)
        same = (nx & ny) | (x == y)
        with np.errstate(invalid="ignore", over="ignore"):
            d = np.where(same, 0.0, np.where(nx != ny, np.inf, np.abs(x - y)))
            size = np.nan_to_num(np.fmax(np.abs(x), np.abs(y)), posinf=0.0)
            mv = d > np.maximum(RTOL * size, ATOL)
            rel = np.where(np.isfinite(d) & (d > ATOL) & (size > 0), d / np.where(size > 0, size, 1.0), 0.0)
            single = ~((nx & ny) | (x.astype(np.float32) == y.astype(np.float32)))
        fin = d[np.isfinite(d)]
        rows.append({"what": what, "block": block, "feature": c, "cells": len(x), "filled": int((~nx).sum()), "moved": int(mv.sum()),
                     "one_side_only": int((nx != ny).sum()), "not_the_same_bits": int((~same).sum()), "differ_as_float32": int(single.sum()),
                     "largest": float(fin.max()) if len(fin) else 0.0, "largest_relative": float(rel.max()) if len(rel) else 0.0,
                     "first_day_moved": str(np.datetime64(int(day[mv].min()), "D")) if mv.any() else ""})
    return rows


def build(kind, block, cut=""):
    """kind: full (saved to compare with), cut_* (rows after `cut` removed), card_* (and the day itself blanked, by the live path)."""
    from model import blocks
    cost, info = {}, json.loads((TMP / "info.json").read_text())
    for b in blocks.build_order([block]):
        blocks.load(b).build = timed(b, blocks.load(b).build, cost)
    reads = blocks.reads_of([block]) | set(KEY) | {"bfsp"}                       # the live path picks the priced rows by bfsp, read by the block or not
    df = pd.read_parquet(SLIM, columns=[c for c in info["columns"] if c in reads])
    day = pd.to_datetime(df["race_date"]).values.astype("datetime64[D]").astype(np.int64)
    if kind == "full":
        for b, v in built(df, block).items():
            if b == block or not (TMP / f"full_{b}.npy").exists():
                part = TMP / f"full_{b}.{os.getpid()}.npy"          # two blocks read market_rating: whole files only
                np.save(part, v[:, :info["hold"]])
                part.replace(TMP / f"full_{b}.npy")
        (TMP / f"cost_{block}.json").write_text(json.dumps(cost))
        say(f"   full {block}: built in {(time.time() - TIC) / 60:.1f} min")
        return
    at = int(np.datetime64(cut, "D").astype(int))
    n = int((day <= at).sum())
    assert n <= info["hold"] and at < int(np.datetime64(HOLDOUT, "D").astype(int)), "a cut inside the holdout"
    df, day = df.iloc[:n].reset_index(drop=True), day[:n]
    on = day == at
    got = built(blank(df, on), block, card=on) if kind.startswith("card") else built(df, block)
    rows = []
    for b, v in got.items():
        a = full(b)[:, :n]
        if kind.startswith("card"):
            rows += moves(features(b), a[:, on], v[:, on], day[on], kind, b) + moves(features(b), a[:, ~on], v[:, ~on], day[~on], kind + "_history", b)
        else:
            rows += moves(features(b), a, v, day, kind, b)
    pd.DataFrame(rows).to_csv(TMP / f"moves_{kind}_{block}.csv", index=False)
    mine = [r for r in rows if r["block"] == block and not r["what"].endswith("_history")]
    say(f"   {kind:15s} {cut} {block:18s} {sum(r['moved'] for r in mine):>9,} of {sum(r['cells'] for r in mine):>12,} cells moved, in "
        f"{(time.time() - TIC) / 60:.1f} min")


def control(cut_day, card_day):
    """The test must be able to fail: public_r2 made to read two days ahead, in all three builds."""
    from model import blocks
    b, info = "public_r2", json.loads((TMP / "info.json").read_text())
    mod = blocks.load(b)
    real = mod.asof_decayed_mean
    mod.asof_decayed_mean = lambda key, day, value, qkey, qday, **k: real(key, day, value, qkey, np.where(np.asarray(qday) >= 0, np.asarray(qday) + 2, qday), **k)
    df = pd.read_parquet(SLIM, columns=[c for c in info["columns"] if c in set(mod.READS) | set(KEY)])
    day = pd.to_datetime(df["race_date"]).values.astype("datetime64[D]").astype(np.int64)
    a, res = built(df.copy(), b)[b], {}
    for kind, cut in (("cut", cut_day), ("card", card_day)):
        n = int((day <= int(np.datetime64(cut, "D").astype(int))).sum())
        f, on = df.iloc[:n].reset_index(drop=True), day[:n] == day[n - 1]
        v = built(f, b)[b] if kind == "cut" else built(blank(f, on), b, card=on)[b]
        res[kind] = sum(r["moved"] for r in moves(features(b), a[:, :n][:, on], v[:, on], day[:n][on], kind, b))
    (TMP / "control.json").write_text(json.dumps(res))
    say(f"control, public_r2 reading two days ahead: {res['cut']:,} cells of the last day moved by the cut, {res['card']:,} on the card "
        f"({int(on.sum())} runners)")


# ---------------------------------------------------------------------------------------------- the open questions
def counts():
    from model.blocks.mm_ratings import _codes
    from model.perf_figures import parse_beaten_lengths
    from model.race_shape import race_code, race_key
    info = json.loads((TMP / "info.json").read_text())
    cols = [c for c in KEY + ["raceid", "race_type", "surface_type", "placing_numerical", "number_of_runners", "total_dst_bt", "LB", "stall", "bfsp"]
            if c in info["columns"]]
    d = pd.read_parquet(SLIM, columns=cols).iloc[:info["hold"]].reset_index(drop=True)
    day = pd.to_datetime(d["race_date"])
    assert (day < HOLDOUT).all()
    yr = day.dt.year
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d.columns else pd.Series(np.nan, index=d.index)  # noqa: E731
    pos, n, stall, lb = num("placing_numerical"), num("number_of_runners"), num("stall"), num("LB")
    say(f"\n(c) OPEN QUESTIONS, {len(d):,} priced rows {ymd(day.min())} to {ymd(day.max())}")
    raw = d["total_dst_bt"]
    a, b = num("total_dst_bt").notna(), raw.map({v: parse_beaten_lengths(v) for v in pd.unique(raw)}).astype(float)
    va, b_ok = num("total_dst_bt"), b.notna()
    say(f"1. total_dst_bt (stored as {raw.dtype}) read as a number (schedule_strength, closed_form as built in iteration 136) or by "
        "parse_beaten_lengths")
    for lab, z in (("finishers behind the winner", pos > 1), ("winners", pos == 1)):
        say(f"   {lab}: {int(z.sum()):,}; both read it {int((z & a & b_ok).sum()):,} (and differ on {int((z & a & b_ok & ((va - b).abs() > 1e-6)).sum()):,}), "
            f"only the number {int((z & a & ~b_ok).sum()):,}, only the parser {int((z & ~a & b_ok).sum()):,}, neither {int((z & ~a & ~b_ok).sum()):,}; "
            f"the matrix's LB is there on {int((z & lb.notna()).sum()):,} ({int((z & ~a & lb.notna()).sum()):,} of them the number misses) and is not "
            f"the parser's on {int((z & lb.notna() & b_ok & ((lb - b).abs() > 0.005)).sum()):,}")
    z = (pos > 1) & (a != b_ok)
    say(f"   the texts that read one way only, most common first: {raw[z].astype(str).value_counts().head(12).to_dict() or 'none'}")
    say(f"   finishers with no number, read as beaten 45 lengths, by year: {((pos > 1) & ~a).groupby(yr).sum().to_dict()} of {(pos > 1).groupby(yr).sum().to_dict()}")
    race = pd.Series(pd.factorize(race_key(d), sort=True)[0], index=d.index)
    code = race_code(d)
    R = pd.DataFrame({"race": race, "yr": yr, "code": code, "stall": stall.where(stall > 0), "n": n, "one": 1}).groupby("race").agg(
        yr=("yr", "first"), code=("code", "first"), top=("stall", "max"), stalls=("stall", "count"), n=("n", "max"), rows=("one", "size"))
    S = R[R["stalls"] > 0]
    over = S["top"] > S["n"]
    third = lambda m: np.minimum(np.floor(3 * (stall - 1) / m), 2)  # noqa: E731
    top = race.map(R["top"])
    st = (stall > 0) & (n > 2)
    say(f"2. races with a stall: {len(S):,}; a stall above number_of_runners in {int(over.sum()):,} ({over.mean():.1%}); by code "
        f"{over.groupby(S['code']).mean().round(3).to_dict()}, races {S.groupby('code').size().to_dict()}; by year {over.groupby(S['yr']).mean().round(3).to_dict()}")
    say(f"   runners whose third of the draw changes when the highest stall is the divisor: {int((st & (third(n) != third(np.fmax(n, top)))).sum()):,} of "
        f"{int(st.sum()):,}; number_of_runners is not the priced rows held in {int((R['n'] != R['rows']).sum()):,} of {len(R):,} races "
        f"(fewer rows {int((R['rows'] < R['n']).sum()):,}, more {int((R['rows'] > R['n']).sum()):,})")
    h = pd.Series(_codes(d["horse_name"]), index=d.index)
    g = pd.DataFrame({"h": h, "d": day, "race": race, "yr": yr})[h >= 0].groupby(["h", "d"]).agg(k=("race", "size"), races=("race", "nunique"), yr=("yr", "first"))
    two = g[g["k"] > 1]
    say(f"3. horses with two rows on one day: {len(two):,} of {len(g):,} horse-days ({int((two['races'] == 1).sum()):,} inside one race, "
        f"{int((two['races'] > 1).sum()):,} in two races); by year {two.groupby('yr').size().to_dict() or 'none'}")
    say(f"4. first priced day {info['first']}, against {START}: {'the same, so counting from it changes no value' if info['first'] == START else 'NOT the same'}")
    out = []
    lab = {int(y): f"{int(y)}" if y < 2026 else "2026 to 27 Mar" for y in sorted(yr.unique())}
    for b_ in SEVEN:
        if not (TMP / f"full_{b_}.npy").exists():
            say(f"!! no data found: {b_}")
            continue
        X = full(b_)
        for j, c in enumerate(features(b_)):
            for y, x in pd.Series(np.asarray(X[j])).groupby(yr.to_numpy()):
                v = x.to_numpy()[np.isfinite(x.to_numpy())]
                out.append({"block": b_, "feature": c, "year": lab[int(y)], "rows": len(x), "share": len(v) / len(x), "mean": v.mean() if len(v) else np.nan,
                            "sd": v.std() if len(v) else np.nan, "largest_abs": np.abs(v).max() if len(v) else np.nan, "infinite": int(np.isinf(x).sum())})
    T = pd.DataFrame(out)
    T.to_csv(OUT / "columns_by_year.csv", index=False, float_format="%.6g")
    say(f"5. the {T['feature'].nunique()} columns by year (all of it in columns_by_year.csv): share filled a year, then 2025's mean and sd and the largest "
        "absolute value of any year")
    P = T.pivot(index="feature", columns="year", values="share").reindex(T["feature"].unique())
    last = T[T["year"] == "2025"].set_index("feature")
    big = T.groupby("feature")["largest_abs"].max()
    say("   " + "feature".ljust(18) + " ".join(str(c)[:4] for c in P.columns) + "      mean        sd   largest")
    for c, r in P.iterrows():
        say(f"   {c:18s}" + " ".join(f"{v:4.2f}" for v in r) + f" {last['mean'].get(c, np.nan):9.3f} {last['sd'].get(c, np.nan):9.3f} {big[c]:9.3g}")
    U = T[T["year"].str[:4].astype(int) >= 2021]
    mid = U.groupby("feature").agg(lo=("mean", "min"), hi=("mean", "max"), sd=("sd", "median"), share=("share", "min"), inf=("infinite", "sum"))
    drift = mid[(mid["hi"] - mid["lo"]) > 0.5 * mid["sd"]]
    say(f"   since 2021: yearly mean moves by over half an sd in {drift.index.tolist() or 'none'}; under 5% filled in a year "
        f"{mid.index[mid['share'] < .05].tolist() or 'none'}; one value only {mid.index[~(mid['sd'] > 0)].tolist() or 'none'}; "
        f"infinite {mid.index[mid['inf'] > 0].tolist() or 'none'}")


def miss():
    """Each column beside the race-centred miss log(BSP / price) of an out-of-sample price, as residual_live_1224.fit reads the file."""
    from research.strat100 import data_a
    info, cache, out = json.loads((TMP / "info.json").read_text()), {}, None
    M = pd.read_parquet(SLIM, columns=KEY).iloc[:info["hold"]].reset_index(drop=True)
    M["race_date"] = pd.to_datetime(M["race_date"]).dt.strftime("%Y-%m-%d")
    M["at"] = np.arange(len(M))
    M = M.drop_duplicates(KEY)
    say("\n(e) EACH COLUMN BESIDE OUR PRICE'S MISS, log(BSP / price): above zero, the horses high on it start longer than we said. Descriptive")
    for tag, file, src in OOS:
        o, _ = data_a._oos_frame(file, src, cache)
        o["race_date"] = o["race_date"].astype(str).str[:10]
        assert (o["race_date"] < HOLDOUT).all()
        o = o[(o["predicted_bfsp"] > 1) & (o["bfsp"] > 1)].drop_duplicates(KEY)
        n_o = len(o)
        o = o.merge(M, on=KEY, how="inner", validate="one_to_one").sort_values("at", kind="stable").reset_index(drop=True)
        race = pd.factorize(o["race_date"] + "|" + o["track"].astype(str) + "|" + o["race_time"].astype(str))[0]
        y = np.log(o["bfsp"] / o["predicted_bfsp"]).to_numpy()
        size = np.bincount(race)
        mean = lambda v, w: (np.bincount(race, np.where(w, v, 0.0)) / np.maximum(np.bincount(race, w.astype(float)), 1.0))  # noqa: E731
        yr_ = mean(y, np.ones(len(y), bool))
        yc = y - yr_[race]
        fold = o["fold_idx"].to_numpy() if "fold_idx" in o.columns else np.zeros(len(o))
        say(f"   {tag}: {len(o):,} of {n_o:,} runners found in the matrix, {len(size):,} races, {o['race_date'].min()} to {o['race_date'].max()}; "
            f"sd of the race-centred miss {yc.std():.4f}; by chance one column's |r| stays under {2 / np.sqrt(len(o) - len(size)):.4f} 19 times in 20, "
            f"the largest of 97 is near {2.8 / np.sqrt(len(o) - len(size)):.4f}")
        rows = []
        for b in SEVEN:
            if not (TMP / f"full_{b}.npy").exists():
                continue
            X = np.asarray(full(b)[:, o["at"].to_numpy()])
            for j, c in enumerate(features(b)):
                x, ok = X[j], np.isfinite(X[j])
                xr = mean(np.nan_to_num(x), ok)
                xc = np.where(ok, x - xr[race], np.nan)
                r = lambda m: float(np.corrcoef(xc[m], yc[m])[0, 1]) if m.sum() > 100 and np.nanstd(xc[m]) > 1e-9 else np.nan  # noqa: E731
                known = np.bincount(race, ok.astype(float)) > 0
                lev = float(np.corrcoef(xr[known], yr_[known])[0, 1]) if known.sum() > 100 and xr[known].std() > 0 else np.nan
                w, by = r(ok), [r(ok & (fold == k)) for k in np.unique(fold)]
                rows.append({"feature": c, "block": b, f"{tag}_within": w, f"{tag}_race_level": lev, f"{tag}_n": int(ok.sum()),
                             f"{tag}_folds_same_sign": sum(np.sign(v) == np.sign(w) for v in by if v == v)})
        t = pd.DataFrame(rows)
        out = t if out is None else out.merge(t.drop(columns="block"), on="feature", how="outer", validate="one_to_one")
    s = out["gate_within"].abs().fillna(-1)
    out = out.loc[s.sort_values(ascending=False).index].reset_index(drop=True)
    out.to_csv(OUT / "miss.csv", index=False, float_format="%.5f")
    say("   sorted by the size of the first figure. within: both taken from their race's mean (none for a column with one value a race); race level: race means")
    say("   " + "feature".ljust(18) + "block".ljust(19) + "gate within  folds  race level | main within  folds  race level")
    f = lambda v: f"{v:+11.4f}" if v == v else f"{'-':>11s}"  # noqa: E731
    for r in out.itertuples(index=False):
        say(f"   {r.feature:18s}{r.block:19s}{f(r.gate_within)} {r.gate_folds_same_sign:6d} {f(r.gate_race_level)} | {f(r.main_within)} "
            f"{r.main_folds_same_sign:6d} {f(r.main_race_level)}")
    both = out[["gate_within", "main_within"]].dropna()
    say(f"   the two prices' columns of figures correlate {both.corr().iloc[0, 1]:.3f}; largest by block "
        f"{out.assign(a=out['gate_within'].abs()).groupby('block')['a'].max().round(4).sort_values(ascending=False).to_dict()}")


# ---------------------------------------------------------------------------------------------- the readings
def table(kinds):
    got = [pd.read_csv(p) for k in kinds for p in sorted(TMP.glob(f"moves_{k}_*.csv")) if p.stem[len(f"moves_{k}_"):] in SEVEN]
    if not got:
        return pd.DataFrame(columns=["what", "block", "feature", "cells", "moved"])
    return pd.concat(got, ignore_index=True).drop_duplicates(["what", "block", "feature"], ignore_index=True)      # market_rating is built twice


def reading(name, kinds, alive, T, want):
    """PASS only when every block was built for every day, no cell of the 97 columns moved (KNOWN apart), and the planted leak did."""
    t = T[T["what"].isin(kinds) & T["block"].isin(SEVEN)]
    known = (t["what"] == KNOWN[0]) & t["feature"].isin(KNOWN[1])
    built_ = t.groupby("what")["feature"].nunique().reindex(kinds).fillna(0)
    whole, moved = (built_ == want).all() and len(kinds) > 0, int(t.loc[~known, "moved"].sum())
    ok = whole and moved == 0 and alive > 0
    say(f"\n{name}: {'PASS' if ok else 'FAIL' if moved else 'NOT READ, which is no PASS'}. {moved:,} of {int(t.loc[~known, 'cells'].sum()):,} cells moved; columns built "
        f"{built_.astype(int).to_dict()} of {want}; control {'moved' if alive > 0 else 'DID NOT MOVE'} ({alive:,})")
    for r in t[known].itertuples(index=False):
        say(f"   by design, not counted: {r.what} {r.feature} {r.moved:,} of {r.cells:,} cells, largest {r.largest:.3g} (K is chosen on the seasons "
            "before 2022)")
    t = t[~known]
    if len(t):
        say(f"   not the same to the last bit {int(t['not_the_same_bits'].sum()):,}, different once stored as float32 {int(t['differ_as_float32'].sum()):,}; "
            f"largest difference {t['largest'].max():.3g}, relative {t['largest_relative'].max():.3g}")
    for r in t[t["moved"] > 0].sort_values("moved", ascending=False).itertuples(index=False):
        say(f"   MOVED {r.what} {r.block} {r.feature}: {r.moved:,} of {r.cells:,} cells ({r.one_side_only:,} on one side only), largest {r.largest:.3g}, "
            f"relative {r.largest_relative:.3g}, first day {r.first_day_moved}")
    return ok


def main():
    from model import blocks
    want = sum(len(features(b)) for b in SEVEN)
    say(f"seven blocks, {want} columns; {WIDE} builds at a time on {os.cpu_count()} processors")
    if not stage("base"):
        raise SystemExit(1)
    info = json.loads((TMP / "info.json").read_text())
    with ThreadPoolExecutor(WIDE) as ex:
        list(ex.map(lambda b: stage("build", "full", b), SEVEN))
    say(f"\n(d) TIME AND MEMORY, the whole matrix, {info['rows']:,} rows, {WIDE} builds at a time, after {(time.time() - TIC) / 60:.0f} min")
    for b in SEVEN:
        p = TMP / f"cost_{b}.json"
        for k, c in (json.loads(p.read_text()) if p.exists() else {}).items():
            say(f"   {b if k == b else '  reads ' + k:26s} {c['minutes']:6.1f} min ({c['cpu_minutes']:.1f} of processor); peak {c['peak_mb'] / 1024:.2f} GB, "
                f"{(c['peak_mb'] - c['held_mb']) / 1024:.2f} above what it was handed")
    if not (TMP / "full_mm_ratings.npy").exists():
        raise SystemExit("no full build of mm_ratings: nothing to compare with")
    say("\nTHE DAYS")
    days = days_of(info)
    with ThreadPoolExecutor(WIDE) as ex:                                       # the cuts first: they are the question
        jobs = [("build", k, b, days[k]) for k in days for b in SEVEN]
        ctl = ex.submit(stage, "control", days["cut_mid"], days["card_mid"])
        list(ex.map(lambda j: stage(*j), jobs))
    alive = json.loads((TMP / "control.json").read_text()) if ctl.result() else {"cut": 0, "card": 0}
    T = table(CUTS + CARDS)
    T.to_csv(OUT / "moves.csv", index=False)
    ok1 = reading("READING 1, the cut (every row up to it)", CUTS, alive["cut"], T, want)
    ok2 = reading("READING 2, the card (the day's own rows)", CARDS, alive["card"], T, want)
    rest = T[T["what"].str.endswith("_history") & T["block"].isin(SEVEN)]
    say(f"   beside it, the live path's rows of earlier days: {int(rest['moved'].sum()):,} of {int(rest['cells'].sum()):,} cells moved")
    mr = T[~T["block"].isin(SEVEN)]                                             # market_rating, served, which two of the seven read
    say(f"   beside it, {', '.join(sorted(mr['block'].unique())) or 'no other block'} (served, read by two of them): {int(mr['moved'].sum()):,} of "
        f"{int(mr['cells'].sum()):,} cells moved{'' if not mr['moved'].sum() else ' in ' + str(sorted(mr.loc[mr['moved'] > 0, 'feature'].unique()))}")
    say(f"\nrob-blocks-cut-1224: {'PASS' if ok1 and ok2 else 'NO PASS'} (reading 1 {'PASS' if ok1 else 'no'}, reading 2 {'PASS' if ok2 else 'no'}), "
        f"{blocks.build_order(SEVEN)} at {(time.time() - TIC) / 60:.0f} min")
    stage("counts")
    stage("miss")
    say(f"done in {(time.time() - TIC) / 60:.0f} min")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    step = {"base": base, "build": build, "control": control, "counts": counts, "miss": miss}
    if sys.argv[1:]:
        step[sys.argv[1]](*sys.argv[2:])
    else:
        for old in TMP.glob("*"):                                               # a rerun starts clean
            old.unlink()
        main()

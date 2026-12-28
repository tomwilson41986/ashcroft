"""The lab's matrix: every feature of the served recipe and the nine newer blocks, repaired, once, column by column on disk.

    ASHCROFT_FEATURE_FIXES=1224 python -m research.lab.build --key          the lab's cache key (needs horse_racing.db)
    ASHCROFT_FEATURE_FIXES=1224 python -m research.lab.build --engine-key   the engine matrix's (model/feature_cache.cache_key)
    ASHCROFT_FEATURE_FIXES=1224 python -m research.lab.build                build it into LAB_DIR (default .lab_cache)

The engine's matrix from 2018 is read from the feature cache, never whole: the drop-in blocks read 124 of its columns, so those are held, each
block is built on what it declares it reads (as model/blocks.attach builds it for evaluate_oos.py --float32) and its features go to disk as they are
made, kept in memory only while a later block reads them; the engine's own features are copied across fifty at a time.

Rows: race dates from 2021-01-01, the locked holdout (2026-03-28 to 2026-09-30) and every day from 2026-12-22 taken out AFTER the features are made
(they are later days for all but the live rows' own histories). Folds: evaluate_oos.evaluated_folds with research_loop's arguments, on the whole
matrix's dates. Category codes by the 1130 rule: the vocabulary of the development rows (Lab.X(fold=k) gives a fold's own).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.lab import core
from research.lab.core import HOLDOUT, KEY, LAST, LIVE_FROM, ROOT, SCORED, TRAIN_FROM, say

FIXES, START = "1224", "2018-01-01"
SERVED = ("race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,"
          "handicap_angles,travel,sectionals,market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,"
          "improvement,debut,collateral,future_form,nbl_rating,hrb_machine").split(",")
NEWER = "schedule_strength,mm_ratings,closed_form,class_move,time_projection,public_r2,sire_season,head_to_head_x,composite".split(",")
BLOCKS = SERVED + NEWER
DROPS = ("sire_runners", "damsire_runners", "track_draw_bias")      # prefixes, the served recipe's
FACTS = ["raceid", "race_date", "race_time", "track", "horse_name", "bfsp", "placing_numerical", "race_type", "surface_type", "number_of_runners",
         "LB", "total_dst_bt", "dist_furlongs", "official_rating", "RSR"]
BATCH = 50


def lab_key(db: str) -> str:
    """The feature code, the blocks' code, this file and the data up to the last day the lab opens, so a night's results change nothing."""
    from model import feature_cache
    from scripts.research_loop import block_code_hash
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        data = c.execute("SELECT COUNT(*), MIN(race_date), MAX(race_date) FROM race_results WHERE race_date <= ?", (LAST,)).fetchone()
    parts = [feature_cache.feature_code_hash(), block_code_hash(",".join(BLOCKS)), FIXES, START, str(data), Path(__file__).read_text()]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def engine_path(db: str, folder: str) -> Path:
    from model import feature_cache
    return feature_cache._paths(folder, feature_cache.cache_key(db, START))[0]


def wanted() -> tuple[list, dict]:
    """(feature names in the served recipe's order, {name: its block or 'engine'}), the drops left out."""
    from evaluate_oos import ALL_FEATURE_COLS
    from model import blocks
    group = {c: "engine" for c in ALL_FEATURE_COLS}
    for b in BLOCKS:
        for c in blocks.features(b):
            group.setdefault(c, b)
    group = {c: g for c, g in group.items() if not c.startswith(DROPS)}
    return list(group), group


def lacking(names, have, made) -> list:
    """The features neither the engine's matrix nor a block holds. A category's code is made here from its text, so the text is enough."""
    return [c for c in names if c not in have and c not in made and not (c.endswith("_cat") and c[:-4] in have)]


def lab_rows(f: pd.DataFrame) -> np.ndarray:
    """The matrix's rows the lab keeps, in its order: race date, then race (time and course), then as they came."""
    d = f["race_date"].to_numpy()
    keep = (d >= TRAIN_FROM) & ((d < HOLDOUT) | ((d >= LIVE_FROM) & (d <= LAST)))
    code = lambda c: pd.factorize(f[c], sort=True)[0]  # noqa: E731
    o = np.lexsort((code("track"), code("race_time"), code("race_date")))
    return o[keep[o]]


def prices(db: str) -> pd.DataFrame:
    """Betfair's morning weighted average price and volume and its BSP (scripts/clv_betfair.py's join), the days the lab opens only."""
    from scripts.clv_betfair import EXTRACT_SQL
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            b = pd.read_sql_query(EXTRACT_SQL + " AND ((r.race_date >= ? AND r.race_date < ?) OR (r.race_date >= ? AND r.race_date <= ?))",
                                  c, params=("2024-01-01", HOLDOUT, LIVE_FROM, LAST))
    except Exception as e:  # noqa: BLE001
        say(f"no data found: Betfair's morning prices ({type(e).__name__}: {e})")
        b = pd.DataFrame(columns=KEY + ["morningwap", "morning_vol", "bsp"])
    b = b.rename(columns={"morningwap": "wap", "morning_vol": "wap_vol", "bsp": "wap_bsp"})
    for c in ("wap", "wap_vol", "wap_bsp"):
        b[c] = pd.to_numeric(b[c], errors="coerce").astype(float)
    b["race_date"] = b["race_date"].astype(str).str[:10]
    say(f"morning prices: {len(b):,} runner rows from 2024, {b.duplicated(KEY).sum():,} twice (first kept)")
    return b.drop_duplicates(KEY)


def make_meta(f: pd.DataFrame, take: np.ndarray, db: str) -> tuple[pd.DataFrame, list]:
    """(one row a runner in the lab's order, the fold plan)."""
    from evaluate_oos import evaluated_folds
    from model.form_windows import run_measures
    from model.race_shape import race_code
    m = run_measures(f)
    fold, plan = np.full(len(f), -1), []
    for k, a, b, tr, te in evaluated_folds(f["race_date"], **core.schedule()):
        fold[te] = k
        plan.append({"fold": k, "val_start": str(a.date()), "val_end": str(b.date()), "n_train": int(tr.sum()), "n_val": int(te.sum())})
    fold[(f["race_date"] >= LIVE_FROM).to_numpy()] = -2
    pos = pd.to_numeric(f["placing_numerical"], errors="coerce").to_numpy(float)
    x = f.iloc[take]
    meta = pd.DataFrame({c: x[c].astype(str).to_numpy() for c in KEY})
    meta["race"] = pd.factorize(meta["race_date"] + "|" + meta["race_time"] + "|" + meta["track"])[0].astype(np.int64)
    meta["code"] = race_code(f).to_numpy()[take].astype(str)
    meta["n"] = np.bincount(meta["race"])[meta["race"]]
    meta["bfsp"] = pd.to_numeric(x["bfsp"]).to_numpy(float)
    meta["won"] = (pos[take] == 1).astype(float)
    meta["placing"] = np.where(pos > 0, pos, np.nan)[take]
    meta["lbsc"], meta["nfp"] = m["lbsc"][take], m["nfp"][take]
    meta["dist"] = pd.to_numeric(x["dist_furlongs"], errors="coerce").to_numpy(float) if "dist_furlongs" in x else np.nan
    meta["fold"] = fold[take]
    twice = meta.duplicated(KEY, keep="last") & (meta["fold"] >= 0)
    meta.loc[twice, "fold"] = -1                                    # evaluate_oos keeps a runner once
    meta = meta.merge(prices(db)[KEY + ["wap", "wap_vol", "wap_bsp"]], on=KEY, how="left", validate="many_to_one")
    meta.loc[~(meta["wap"] > 1), "wap"] = np.nan
    ids = x["raceid"].astype(str).groupby(meta["race"].to_numpy()).nunique().ne(1).sum() if "raceid" in x else "no raceid"
    say(f"rows: {len(f):,} in the matrix ({f['race_date'].min()} to {f['race_date'].max()}), {len(meta):,} kept; left out "
        f"{int((f['race_date'] < TRAIN_FROM).sum()):,} before {TRAIN_FROM}, {int(f['race_date'].between(HOLDOUT, '2026-09-30').sum()):,} of the locked holdout, "
        f"{int((f['race_date'] > LAST).sum()):,} after {LAST}; {int(twice.sum())} scored runners there twice; races whose raceid is not one: {ids}")
    n = {int(k): int(v) for k, v in meta["fold"].value_counts().sort_index().items()}
    say(f"folds: {n}; the served recipe scored {SCORED}: {'THE SAME' if {k: v for k, v in n.items() if k >= 0} == SCORED else 'NOT THE SAME'}")
    for p in plan:
        say(f"   fold {p['fold']}: {p['val_start']} to {p['val_end']} (exclusive), {p['n_train']:,} training rows, {p['n_val']:,} scored")
    say("nulls:", ", ".join(f"{c} {v:,}" for c, v in meta.isna().sum().items() if v) or "none", f"; wap known on "
        f"{meta.loc[meta['fold'] >= 0, 'wap'].notna().mean():.3f} of the scored rows and {meta.loc[meta['fold'] == -2, 'wap'].notna().mean():.3f} of the live")
    assert not meta["race_date"].between(HOLDOUT, "2026-09-30").any() and meta["race_date"].max() <= LAST and meta["race"].is_monotonic_increasing
    return meta, plan


def build(db: str, engine: str, folder: Path, allow_missing: bool = False) -> None:
    import pyarrow.parquet as pq
    from model import blocks, feature_cache, feature_fixes
    from model.bfsp_features import CATEGORICAL_COLS, categorical_vocab, encode_categoricals
    if feature_fixes.setting() != FIXES:
        raise SystemExit(f"set ASHCROFT_FEATURE_FIXES={FIXES} before Python starts: a block reads it as it is imported")
    t0 = time.time()
    took = lambda: f"[{(time.time() - t0) / 60:.1f}m]"  # noqa: E731
    path = engine_path(db, engine)
    if not path.exists():
        say(f"{path} is not here: building the engine's matrix")
        subprocess.run([sys.executable, "evaluate_oos.py", "--db", db, "--start-date", START, "--feature-cache", engine, "--build-cache-only"], check=True, cwd=ROOT)
    pf = pq.ParquetFile(path)
    have = set(pf.schema_arrow.names)
    names, group = wanted()
    order = blocks.build_order(BLOCKS)
    made = {c for b in order for c in blocks.features(b)}
    absent = lacking(names, have, made)
    if absent:
        say(f"{len(absent)} features the matrix lacks: {absent[:8]}")
        if not allow_missing:
            raise SystemExit("the engine's matrix lacks features of the served recipe")
        names = [c for c in names if c not in set(absent)]
    group = {c: group[c] for c in names}
    at = {c: i for i, c in enumerate(names)}
    reads = {b: list(dict.fromkeys(blocks.load(b).READS)) for b in order}
    need = [c for c in dict.fromkeys(FACTS + CATEGORICAL_COLS + [c for b in order for c in reads[b]]) if c in have]
    say(f"{took()} {len(names):,} features ({sum(g == 'engine' for g in group.values())} the engine's, {len(BLOCKS)} blocks); reading {len(need)} of {len(have):,} columns "
        f"of {path.name}, {pf.metadata.num_rows:,} rows")
    df = feature_cache._read_parquet(path, columns=need)
    f = df[[c for c in FACTS if c in df]].copy()
    f["race_date"] = pd.to_datetime(f["race_date"]).dt.strftime("%Y-%m-%d")
    take = lab_rows(f)
    meta, plan = make_meta(f, take, db)
    del f
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "names.json").unlink(missing_ok=True)                 # written last: a folder without it is not a lab
    meta.to_parquet(folder / "meta.parquet", index=False)
    X = np.lib.format.open_memmap(folder / "X.npy", mode="w+", dtype=np.float32, shape=(len(names), len(take)))
    null, infs, done = {}, 0, set()

    def put(c, arr):
        nonlocal infs
        if c not in at or c in done:
            return
        x = np.asarray(arr).astype(np.float32)[take]
        bad = np.isinf(x)
        infs += int(bad.sum())
        x[bad] = np.nan
        X[at[c]], null[c] = x, float(np.isnan(x).mean())
        done.add(c)

    dev = meta["race_date"].to_numpy() < HOLDOUT
    src = df[[c for c in CATEGORICAL_COLS if c in df]].iloc[take]
    cats = {f"{c}_cat": v for c, v in categorical_vocab(src[dev]).items()}
    for c, codes in encode_categoricals(src, {k[:-4]: v for k, v in cats.items()}).items():
        if c in at:
            X[at[c]] = codes.to_numpy(np.float32)
            null[c] = 0.0
            done.add(c)
    del src
    for i, b in enumerate(order):
        t, mod = time.time(), blocks.load(b)
        lacks = [c for c in reads[b] if c not in df]
        out = mod.build(df[[c for c in reads[b] if c in df]].copy())
        if len(out) != len(df) or any(c not in out for c in mod.FEATURES):
            raise ValueError(f"block {b}: build() broke the contract")
        later = {c for x in order[i + 1:] for c in reads[x]}
        for c in mod.FEATURES:
            put(c, out[c].to_numpy())
            if c in later:
                df[c] = out[c].to_numpy()                           # as built, in double, as evaluate_oos keeps it
        del out
        gone = [c for c in df if c not in later]
        df = df.drop(columns=gone)
        feature_cache.release_memory()
        say(f"{took()} block {b}: {len(mod.FEATURES)} features in {time.time() - t:.0f}s, mean null {np.mean([null.get(c, 0) for c in mod.FEATURES]):.3f}"
            + (f"; the matrix lacks {lacks}" if lacks else ""))
    del df
    feature_cache.release_memory()
    left = [c for c in names if c not in done]
    for i in range(0, len(left), BATCH):
        some = left[i:i + BATCH]
        t = feature_cache._read_parquet(path, columns=some, float32=some)
        for c in some:
            put(c, pd.to_numeric(t[c], errors="coerce").to_numpy())
        del t
    X.flush()
    if len(done) != len(names):
        raise SystemExit(f"{len(names) - len(done)} features were never written: {[c for c in names if c not in done][:8]}")
    empty = [c for c in names if null[c] == 1]
    say(f"{took()} {len(names):,} features x {len(take):,} rows written, {infs:,} infinities made missing, mean null {np.mean(list(null.values())):.3f}, "
        f"{len(empty)} empty: {empty[:10]}")
    by = pd.Series(null).groupby(pd.Series(group)).agg(["size", "mean", "max"])
    say(by.round(3).to_string())
    key = lab_key(db)
    (folder / "names.json").write_text(json.dumps({"key": key, "engine": path.stem, "fixes": FIXES, "names": names, "groups": group, "cats": cats, "folds": plan,
                                                   "null": {c: round(v, 5) for c, v in null.items()}}, indent=0))
    lab = core.Lab(folder, live=False)
    say(f"the earlier runs ({'GITHUB_TOKEN' if os.environ.get('GITHUB_TOKEN') else 'no token'})")
    (folder / "base").mkdir(exist_ok=True)
    bsp = np.log(lab.meta["bfsp"].to_numpy(float))
    for b in core.BASES:
        try:
            u = lab.base(b)
            np.save(folder / "base" / f"{b}.npy", u)
            say(f"   {b}: error {np.nanmean(np.abs(-u - bsp)):.4f} on {np.isfinite(u).sum():,}")
        except Exception as e:  # noqa: BLE001 - an experiment fetches it itself, or reads without it
            say(f"   {b}: {type(e).__name__}: {e}")
    say(f"{took()} done: {folder}, {sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()) / 1e9:.2f} GB, lab-{key}")


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--engine-cache", default=".feature_cache")
    ap.add_argument("--key", action="store_true")
    ap.add_argument("--engine-key", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="a made-up matrix (tests): go on without the engine's features it lacks")
    a = ap.parse_args(argv)
    if os.environ.get("ASHCROFT_FEATURE_FIXES") != FIXES:
        raise SystemExit(f"set ASHCROFT_FEATURE_FIXES={FIXES} before Python starts: a block reads it as it is imported")
    if a.key:
        print(lab_key(a.db))
    elif a.engine_key:
        from model import feature_cache
        print(feature_cache.cache_key(a.db, START))
    else:
        folder = core.lab_dir().resolve()
        if "out" in folder.relative_to(ROOT).parts if folder.is_relative_to(ROOT) else False:
            raise SystemExit("LAB_DIR is under out/, which is uploaded to a public artifact")
        build(a.db, a.engine_cache, folder, a.allow_missing)


if __name__ == "__main__":
    main()

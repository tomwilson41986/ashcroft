"""The US feature matrix: M0's features (au/features.py) plus any registered blocks, merged on (market_id,
selection_id) and cached by the hash of the code that builds each part and the data it reads.

US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3 block table, section 4 validation); batch 1,
the data spine. The UK fast loop's idea (docs/FAST_LOOP.md, model/feature_cache.py): a part is built once and
reloaded while its code and its data are unchanged. Here each part has its own key:

    sources/us/feature_cache/<key>/part.parquet  and  meta.json

    key = sha256(CACHE_VERSION, part name, the code hash of every repo file the part's module reaches by import
          (model.feature_cache.feature_source_files, by import), the fingerprint of the starter table, the
          fingerprint of every source the part reads, the lockbox start)[:20]

Edit a block and only that block's part is rebuilt; a new day in the starter table rebuilds every part.

A BLOCK is a module registered in BLOCKS (name -> dotted module path) with:

    PREFIX   = "xx_"                      every column starts with it; no starter column may
    COLUMNS  = ["xx_a", ...]              1 to MAX_COLUMNS (10) names
    SOURCES  = ("usdata",)                names in SOURCES below it reads through ctx["sources"] (may be empty)
    def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
        one row a starter row, columns exactly KEYS + COLUMNS, numeric

``starters`` is the PRE-OFF VIEW of the starter table (us.starters.pre_off_view: every pre_off column, every date).
``ctx`` holds:

    ctx["history"]       the whole starter table, post_off columns included: a block may read a row of it only
                         when that row is dated STRICTLY BEFORE the meeting_date of the row it builds for
    ctx["sources"]       {name: DataFrame} for the names in the block's SOURCES, each read only strictly before
                         the row's day by its date column
    ctx["source_dates"]  {name: its date column}
    ctx["column_spec"]   us.starters.COLUMN_SPEC
    ctx["keys"]          KEYS

``leak_check`` proves the "strictly before": for each day X it scrambles every post_off value of the day's starter
rows, every column of every later starter row (and removes a fifth of them), and every source row dated on or after
X (values redrawn, a fifth removed); the block's features for day X must not move at all. Moves on later days are
counted to show the check is not vacuous.

    python -m us.feature_cache --starters s3 --blocks usdata --source usdata=s3 --store --out out/fc
    python -m us.feature_cache --starters out/starters/starters.parquet --blocks usdata \\
        --source usdata=out/usdata/clean.parquet --root out/store --leak-days 2025-03-14 --out out/fc

Nothing reaches Betfair; nothing is fitted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from us import starters as S

log = logging.getLogger(__name__)

KEYS = ["market_id", "selection_id"]
CACHE_PREFIX = "us/feature_cache"
#: bumped when what a part means changes for a reason the code hash cannot see
CACHE_VERSION = 1
MAX_COLUMNS = 10
#: the starter columns M0's part keeps beside its features: what us/block_batch.py reads (p_norm, won, horse, keys)
M0_META = ["meeting_date", "off_uk", "track", "race_no", "horse", "horse_norm", "bsp", "won", "p_norm"]
#: the files M0's part is hashed from (walked by import): us.leakcheck.build is au/features.py with the US options
M0_ENTRY = ("us/leakcheck.py",)

#: the registered blocks: name -> module. Add a block by adding one line here.
BLOCKS: dict[str, str] = {
    "usdata": "us.blocks.usdata",
    "form": "us.blocks.form",
    "connections": "us.blocks.connections",
    "intent": "us.blocks.intent",
    "class": "us.blocks.class",
    "speed": "us.blocks.speed",
    "pedigree": "us.blocks.pedigree",
    "fresh_post": "us.blocks.fresh_post",
    "rating": "us.blocks.rating",
    "card": "us.blocks.card",
    "people": "us.blocks.people",
}


def _load_usdata(arg: str) -> pd.DataFrame:
    from us.us_data import CLEAN_KEY
    return _parquet(arg, CLEAN_KEY)


def _load_hrn_history(arg: str) -> pd.DataFrame:
    from us import form_history as FH
    h = S._hrn_from(arg)
    if h is None:
        raise SystemExit("hrn_history needs an HRN database: s3 or a path")
    out, _ = FH.history(h["results"], h["entries"], h["headers"])
    return out


def _load_hrn_lastfig(arg: str) -> pd.DataFrame:
    from us.blocks import speed
    return speed.load_hrn_lastfig(arg)


def _load_cramer(arg: str) -> pd.DataFrame:
    from us.blocks import speed
    return speed.load_cramer(arg)


def _load_drf(arg: str) -> pd.DataFrame:
    if not Path(arg).exists():
        raise SystemExit(f"no data found: {arg}")
    return S.read_drf(arg)


def _load_hrn_post_bias(arg: str) -> pd.DataFrame:
    from us import hrn_post_bias as PB
    return PB.load(arg)


#: the sources a block may read: name -> its date column, its loader (from 's3' or a path) and where it is from
SOURCES: dict[str, dict] = {
    "usdata": {"date_col": "date", "load": _load_usdata,
               "from": "sources/us/us_data/clean.parquet (us/us_data.py), one row a US_Data runner"},
    "hrn_history": {"date_col": "race_date", "load": _load_hrn_history,
                    "from": "us/form_history.py history over the HRN database, one row a starter"},
    "drf": {"date_col": "race_date", "load": _load_drf,
            "from": "us/starters.py read_drf over drf_results.sqlite, one row a DRF starter"},
    "hrn_lastfig": {"date_col": "known_date", "load": _load_hrn_lastfig,
                    "from": "us/hrn_lastfig.py s3 sources/us/hrn/derived/hrn_lastfig.parquet via "
                            "us.blocks.speed.lastfig_events: one row a run with its next-card figure, dated by the "
                            "UTC date of available_from"},
    "cramer": {"date_col": "known_date", "load": _load_cramer,
               "from": "us/cramer_parse.py parsed tables and us/panel_inputs/cramer_history.csv.gz via "
                       "us.panel.load_inputs and us.blocks.speed.cramer_events: one row a runner, dated by the UTC "
                       "date we first held its file"},
    "hrn_post_bias": {"date_col": "date", "load": _load_hrn_post_bias,
                      "from": "us/hrn_post_bias.py over us/block_inputs/hrn_post_bias.csv.gz (HRN Post Position Bias "
                              "reports, one row a report day, track, distance, surface and post)"},
}


class BlockError(ValueError):
    """A block that breaks the interface."""


# ------------------------------------------------------------------------------------------------------ the interface

def load_block(name: str) -> ModuleType:
    if name not in BLOCKS:
        raise BlockError(f"block {name!r} is not registered in us.feature_cache.BLOCKS")
    return importlib.import_module(BLOCKS[name])


def validate_block(mod: ModuleType, registry: dict[str, str] | None = None) -> None:
    """The static contract: PREFIX, COLUMNS, SOURCES and build present; 1-10 columns, every one with the prefix;
    no column or prefix that a starter column has; a prefix no other registered block uses; known sources."""
    for attr in ("PREFIX", "COLUMNS", "SOURCES", "build"):
        if not hasattr(mod, attr):
            raise BlockError(f"{mod.__name__}: no {attr}")
    p, cols = mod.PREFIX, list(mod.COLUMNS)
    if not isinstance(p, str) or not p:
        raise BlockError(f"{mod.__name__}: PREFIX must be a non-empty string")
    if not 1 <= len(cols) <= MAX_COLUMNS:
        raise BlockError(f"{mod.__name__}: {len(cols)} columns; a block has 1 to {MAX_COLUMNS}")
    if len(set(cols)) != len(cols):
        raise BlockError(f"{mod.__name__}: a column named twice")
    bad = [c for c in cols if not c.startswith(p)]
    if bad:
        raise BlockError(f"{mod.__name__}: columns without the prefix {p!r}: {bad}")
    clash = [c for c in S.COLUMN_SPEC if c.startswith(p)] + [c for c in cols if c in S.COLUMN_SPEC]
    if clash:
        raise BlockError(f"{mod.__name__}: prefix {p!r} or columns shared with starter columns: {sorted(set(clash))}")
    unknown = [s for s in mod.SOURCES if s not in SOURCES]
    if unknown:
        raise BlockError(f"{mod.__name__}: sources not in us.feature_cache.SOURCES: {unknown}")
    reg = BLOCKS if registry is None else registry
    for other, path in reg.items():
        if path == mod.__name__:
            continue
        try:
            o = importlib.import_module(path)
        except ImportError:
            continue
        if getattr(o, "PREFIX", None) == p:
            raise BlockError(f"{mod.__name__}: prefix {p!r} already used by block {other!r}")


def make_ctx(starters: pd.DataFrame, sources: dict[str, pd.DataFrame] | None = None) -> dict:
    """The ctx a block's build receives: the whole starter table as history and the named sources."""
    sources = sources or {}
    return {"history": starters, "sources": dict(sources),
            "source_dates": {n: SOURCES[n]["date_col"] for n in sources if n in SOURCES},
            "column_spec": S.COLUMN_SPEC, "keys": KEYS}


def check_output(mod: ModuleType, starters: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """The dynamic contract: exactly KEYS + COLUMNS, one row a starter row, no key twice, every column numeric."""
    want = KEYS + list(mod.COLUMNS)
    if list(out.columns) != want:
        raise BlockError(f"{mod.__name__}: build returned columns {list(out.columns)}, not {want}")
    if out.duplicated(KEYS).any():
        raise BlockError(f"{mod.__name__}: a (market_id, selection_id) twice in the output")
    a = set(zip(starters["market_id"], starters["selection_id"]))
    b = set(zip(out["market_id"], out["selection_id"]))
    if a != b:
        raise BlockError(f"{mod.__name__}: output keys differ from the starter rows ({len(a - b)} missing, "
                         f"{len(b - a)} extra)")
    nonnum = [c for c in mod.COLUMNS if not pd.api.types.is_numeric_dtype(out[c])]
    if nonnum:
        raise BlockError(f"{mod.__name__}: columns not numeric: {nonnum}")
    return out


def run_block(mod: ModuleType, starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """build() on the pre-off view, checked. ``starters`` is the whole starter table."""
    validate_block(mod)
    out = mod.build(S.pre_off_view(starters), ctx)
    return check_output(mod, starters, out.reset_index(drop=True))


# ------------------------------------------------------------------------------------------------------- leak check

def _redraw(df: pd.DataFrame, mask: np.ndarray, cols, rng, full: pd.DataFrame | None = None) -> None:
    """In place: the ``mask`` rows' values of ``cols`` replaced with noise of the column's kind. 'won' becomes one
    random winner a market; numbers are drawn uniformly over the column's range; text is shuffled and marked."""
    idx = df.index[mask]
    if not len(idx):
        return
    n = len(idx)
    for c in cols:
        if c not in df:
            continue
        s = df[c]
        if c == "won" and "market_id" in df:
            r = pd.Series(rng.random(n), index=idx)
            df.loc[idx, c] = (r == r.groupby(df.loc[idx, "market_id"]).transform("max")).astype(float).to_numpy()
        elif pd.api.types.is_bool_dtype(s):
            df.loc[idx, c] = rng.random(n) < 0.5
        elif pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric((full if full is not None else df)[c], errors="coerce").astype(float)
            v = v[np.isfinite(v)]
            lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 1.0)
            if lo == hi:
                lo, hi = lo - 1.0, hi + 1.0
            if pd.api.types.is_integer_dtype(s):
                df.loc[idx, c] = rng.integers(int(np.floor(lo)), int(np.ceil(hi)) + 1, n)
            else:
                df.loc[idx, c] = rng.uniform(lo, hi, n)
        else:
            vals = s.loc[idx].astype("object").to_numpy()
            new = vals[rng.permutation(n)]
            df.loc[idx, c] = pd.Series([x if pd.isna(x) else f"{x}~scr" for x in new], index=idx, dtype="object")


def _days(s: pd.Series) -> pd.Series:
    return s.astype(str).str[:10]


def scramble_day(starters: pd.DataFrame, sources: dict[str, pd.DataFrame], day: str, seed: int,
                 drop_share: float = 0.2) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Everything not known before the first off on ``day`` replaced: the day's post_off starter values; every
    non-key column of later starter rows, a ``drop_share`` of which are removed; every non-date column of source rows
    dated on or after the day, a ``drop_share`` of which are removed."""
    rng = np.random.default_rng(seed)
    st = starters.copy()
    d = _days(st["meeting_date"]).to_numpy()
    on, after = d == day, d > day
    _redraw(st, on, [c for c in st.columns if S.COLUMN_SPEC.get(c, {}).get("available_from") == S.POST], rng, starters)
    fixed = set(KEYS) | {"meeting_date"}
    _redraw(st, after, [c for c in st.columns if c not in fixed], rng, starters)
    keep = ~after | (rng.random(len(st)) >= drop_share)
    st = st[keep]
    rep = {"starter_rows_on_day": int(on.sum()), "starter_rows_after": int(after.sum()),
           "starter_rows_after_removed": int((~keep).sum()), "source_rows_scrambled": {}}
    out_src = {}
    for name, src in sources.items():
        dc = SOURCES[name]["date_col"] if name in SOURCES else "date"
        sc = src.copy()
        late = (_days(sc[dc]) >= day).to_numpy()
        _redraw(sc, late, [c for c in sc.columns if c != dc], rng, src)
        k = ~late | (rng.random(len(sc)) >= drop_share)
        out_src[name] = sc[k]
        rep["source_rows_scrambled"][name] = int(late.sum())
    return st, out_src, rep


def leak_check(block: ModuleType | str, starters: pd.DataFrame, days: list[str], ctx: dict | None = None,
               seed: int = 11, drop_share: float = 0.2) -> dict:
    """For each day X: the block rebuilt on scrambled data (``scramble_day``); its features for X must not move.
    ``ctx`` is make_ctx(starters, sources) (its sources are the ones scrambled); None gives make_ctx(starters).
    Returns {day: counts, ..., "pass": bool}. A day with no starter rows is not a test and fails."""
    mod = load_block(block) if isinstance(block, str) else block
    ctx = ctx or make_ctx(starters)
    sources = ctx.get("sources", {})
    starters = starters.reset_index(drop=True)
    base = run_block(mod, starters, make_ctx(starters, sources)).set_index(KEYS)[list(mod.COLUMNS)]
    out: dict = {}
    for i, x in enumerate(days):
        st, src, rep = scramble_day(starters, sources, x, seed + i, drop_share)
        new = run_block(mod, st, make_ctx(st, src)).set_index(KEYS)[list(mod.COLUMNS)]
        d = _days(st["meeting_date"]).to_numpy()
        keys_on = pd.MultiIndex.from_frame(st.loc[d == x, KEYS])
        keys_after = pd.MultiIndex.from_frame(st.loc[d > x, KEYS])

        def moved(keys) -> int:
            if not len(keys):
                return 0
            a = base.loc[keys].to_numpy(float)
            b = new.loc[keys].to_numpy(float)
            return int((~np.isclose(a, b, rtol=0, atol=1e-12, equal_nan=True)).any(axis=1).sum())

        out[x] = {**rep, "moved_on_day": moved(keys_on), "rows_compared_after": len(keys_after),
                  "moved_after": moved(keys_after)}
    out["pass"] = bool(days) and all(v["moved_on_day"] == 0 and v["starter_rows_on_day"] > 0
                                     for k, v in out.items() if k != "pass")
    return out


# ------------------------------------------------------------------------------------------------------ the cache key

def source_files(entry_points) -> list[Path]:
    """Every repo file the entry points reach by import. model.feature_cache.feature_source_files walks
    ``from a.b import c`` to a/b.py only; the US code imports modules as ``from us import blocks_usdata``, so this
    walk also tries a/b/c.py for each imported name (model.feature_cache._module_to_path, by import)."""
    import ast

    from model.feature_cache import REPO_ROOT, _module_to_path
    seen: set[Path] = set()
    queue = [REPO_ROOT / e for e in entry_points]
    while queue:
        path = queue.pop()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                target = _module_to_path(name)
                if target is not None:
                    queue.append(target)
    return sorted(seen)


def code_hash(entry_points) -> tuple[str, list[str]]:
    """The hash of every repo file the entry points reach by import (``source_files``)."""
    from model.feature_cache import REPO_ROOT
    files = source_files(tuple(entry_points))
    h = hashlib.sha256()
    names = []
    for p in files:
        rel = str(p.relative_to(REPO_ROOT))
        names.append(rel)
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16], names


def module_entry(mod: ModuleType) -> str:
    from model.feature_cache import REPO_ROOT
    return str(Path(mod.__file__).resolve().relative_to(REPO_ROOT))


def fingerprint(df: pd.DataFrame) -> str:
    """The data, not the file: column names and types and a hash of every value, row order included."""
    h = hashlib.sha256()
    h.update(json.dumps([[str(c), str(t)] for c, t in df.dtypes.items()]).encode())
    if len(df):
        h.update(pd.util.hash_pandas_object(df.astype({c: "object" for c in df.columns
                                                       if isinstance(df[c].dtype, pd.CategoricalDtype)}),
                                            index=False).to_numpy().tobytes())
    return f"{len(df)}_{h.hexdigest()[:16]}"


def part_key(name: str, code: str, data: dict[str, str], lockbox_start: str | None) -> str:
    parts = [f"v{CACHE_VERSION}", name, code, json.dumps(data, sort_keys=True), str(lockbox_start)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def _paths(key: str) -> tuple[str, str]:
    return f"{CACHE_PREFIX}/{key}/part.parquet", f"{CACHE_PREFIX}/{key}/meta.json"


def build_or_load(store, key: str, builder, meta: dict) -> tuple[pd.DataFrame, dict, bool]:
    """The cached part under ``key`` when the store holds it, else ``builder()`` (-> (frame, extra meta)), stored.
    Returns the frame, its meta and whether it was a hit."""
    pk, mk = _paths(key)
    if store is not None:
        got, m = store.get_parquet(pk), store.get(mk)
        if got is not None and m is not None:
            return got, json.loads(m), True
    df, extra = builder()
    meta = {**meta, **extra, "key": key, "rows": int(len(df)), "columns": list(df.columns),
            "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if store is not None:
        store.put_parquet(pk, df)
        store.put(mk, json.dumps(meta, indent=1, default=str).encode())
    return df, meta, False


# ------------------------------------------------------------------------------------------------------- the matrix

def m0_part(starters: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """M0's features on the starter rows with a BSP: us.leakcheck.build (au/features.py, its options off)."""
    from us import leakcheck
    t = starters[starters["bsp"] > 1].copy()
    d, f0, info = leakcheck.build(t)
    S.assert_pre_off(f0)
    keep = KEYS + [c for c in M0_META if c in d and c not in KEYS and c not in f0] + f0
    return d[keep].reset_index(drop=True), {"features": f0, "categories": info.get("categories")}


def build_matrix(starters: pd.DataFrame, blocks: list[str], sources: dict[str, pd.DataFrame] | None = None,
                 store=None, lockbox_start: str | None = None) -> tuple[pd.DataFrame, dict]:
    """M0 + the named blocks, merged on KEYS (one row an M0 row: a starter with a BSP). Each part through the cache.
    Returns the matrix and the report: each part's key, hit, columns; the M0 feature list; each block's columns."""
    from us import folds as F
    sources = sources or {}
    rep: dict = {"lockbox_start": lockbox_start, "parts": {}}
    s = starters
    if lockbox_start:
        s, rep["lockbox"] = F.cut_lockbox(s, lockbox_start)
    s = s.reset_index(drop=True)
    for name in blocks:                                   # every block and its sources checked before any build
        mod = load_block(name)
        validate_block(mod)
        missing = [x for x in mod.SOURCES if x not in sources]
        if missing:
            raise BlockError(f"block {name!r} reads sources not given: {missing}")
    fp = fingerprint(s)
    code, files = code_hash(M0_ENTRY)
    key = part_key("m0", code, {"starters": fp}, lockbox_start)
    m0, meta, hit = build_or_load(store, key, lambda: m0_part(s), {"part": "m0", "code_files": files,
                                                                    "data": {"starters": fp}})
    rep["parts"]["m0"] = {"key": key, "hit": hit, "rows": len(m0)}
    f0 = list(meta["features"])
    rep["m0_features"] = f0
    out = m0
    rep["block_columns"] = {}
    for name in blocks:
        mod = load_block(name)
        use = {x: sources[x] for x in mod.SOURCES}
        data = {"starters": fp, **{x: fingerprint(v) for x, v in use.items()}}
        code, files = code_hash([module_entry(mod)])
        key = part_key(name, code, data, lockbox_start)
        b, _, hit = build_or_load(store, key, lambda m=mod, u=use: (run_block(m, s, make_ctx(s, u)), {}),
                                  {"part": name, "module": mod.__name__, "code_files": files, "data": data})
        cols = list(mod.COLUMNS)
        if set(cols) & set(out.columns):
            raise BlockError(f"block {name!r} repeats columns already in the matrix: {sorted(set(cols) & set(out.columns))}")
        n = len(out)
        out = out.merge(b[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
        assert len(out) == n
        rep["parts"][name] = {"key": key, "hit": hit, "rows": len(b),
                              "non_null_in_matrix": {c: int(out[c].notna().sum()) for c in cols}}
        rep["block_columns"][name] = cols
    S.assert_pre_off(f0 + [c for v in rep["block_columns"].values() for c in v])
    rep["matrix"] = {"rows": int(len(out)), "columns": int(out.shape[1]),
                     "dates": [str(out["meeting_date"].min()), str(out["meeting_date"].max())] if len(out) else None,
                     "duplicate_keys": int(out.duplicated(KEYS).sum())}
    return out, rep


def export_blocks(store, prefix: str, matrix: pd.DataFrame, rep: dict, ok: bool) -> dict:
    """Each block's columns of the matrix (one row an M0 row, KEYS + COLUMNS) at a fixed key, ``<prefix>/<block>.parquet``,
    and ``<prefix>/manifest.json`` (each block's cache key, columns, rows, non-null counts, the leak checks). The cache
    keys move with the code and the data; a registered read names fixed paths, so a batch is exported once to its own
    prefix. Nothing is written when a leak check or the duplicate check failed."""
    prefix = prefix.strip("/")
    if not ok:
        raise SystemExit(f"export to {prefix}: refused, a leak check or the duplicate check failed")
    out = {"prefix": prefix, "blocks": {}}
    for name, cols in rep["block_columns"].items():
        key = f"{prefix}/{name}.parquet"
        store.put_parquet(key, matrix[KEYS + cols].reset_index(drop=True))
        out["blocks"][name] = {"path": f"s3:{key}", "columns": cols, "rows": int(len(matrix)),
                               "cache_key": rep["parts"][name]["key"],
                               "non_null": rep["parts"][name]["non_null_in_matrix"]}
    manifest = {**out, "matrix": rep["matrix"], "lockbox_start": rep.get("lockbox_start"),
                "leak_check": rep.get("leak_check"),
                "built_utc": rep.get("built_utc")}
    store.put(f"{prefix}/manifest.json", json.dumps(manifest, indent=1, default=str).encode())
    return out


# ---------------------------------------------------------------------------------------------------------------- CLI

def _parquet(arg: str, key: str) -> pd.DataFrame:
    if arg == "s3":
        from sources.common import Store
        d = Store().get_parquet(key)
        if d is None:
            raise SystemExit(f"no data found: sources/{key} is not in the store")
        return d
    return pd.read_parquet(arg)


def main(argv=None) -> int:
    from us import folds as F
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--starters", default="s3", help=f"'s3' (sources/{S.STARTERS_KEY}) or a local parquet")
    ap.add_argument("--blocks", default=",".join(BLOCKS), help="comma-separated registered block names")
    ap.add_argument("--source", action="append", default=[], help="name=s3|path, for each source the blocks read")
    ap.add_argument("--store", action="store_true", help=f"cache parts in S3 under sources/{CACHE_PREFIX}/")
    ap.add_argument("--root", default="", help="a local folder as the cache store in place of S3")
    ap.add_argument("--lockbox-start", default=F.LOCKBOX_START,
                    help="rows on or after this day are cut before anything is built ('' keeps every row)")
    ap.add_argument("--leak-days", default="", help="comma-separated days: each block's scramble leak check")
    ap.add_argument("--out", default="", help="a local folder for the matrix parquet and the report")
    ap.add_argument("--export", default="",
                    help="a store prefix (e.g. us/blocks/batch12_1208): each block's matrix columns written to "
                         "<prefix>/<block>.parquet with <prefix>/manifest.json, the fixed paths a registered "
                         "us/block_batch.py --batch read names (needs --store or --root)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    store = Store(root=a.root) if a.root else (Store() if a.store else None)
    blocks = [b.strip() for b in a.blocks.split(",") if b.strip()]
    srcs = {}
    for item in a.source:
        name, _, arg = item.partition("=")
        if name not in SOURCES or not arg:
            raise SystemExit(f"--source {item!r}: name=s3|path with a name in {sorted(SOURCES)}")
        srcs[name] = SOURCES[name]["load"](arg)
    st = _parquet(a.starters, S.STARTERS_KEY)
    m, rep = build_matrix(st, blocks, srcs, store, a.lockbox_start or None)
    ok = rep["matrix"]["duplicate_keys"] == 0
    if a.leak_days:
        days = [x.strip() for x in a.leak_days.split(",") if x.strip()]
        s = st if not a.lockbox_start else F.cut_lockbox(st, a.lockbox_start)[0]
        rep["leak_check"] = {}
        for b in blocks:
            mod = load_block(b)
            rep["leak_check"][b] = leak_check(mod, s, days, make_ctx(s, {x: srcs[x] for x in mod.SOURCES}))
            ok = ok and rep["leak_check"][b]["pass"]
    rep["built_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if a.export:
        if store is None:
            raise SystemExit("--export needs --store or --root")
        rep["export"] = export_blocks(store, a.export, m, rep, ok)
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        m.to_parquet(Path(a.out) / "us_feature_matrix.parquet", index=False)
        (Path(a.out) / "us_feature_matrix_report.json").write_text(text)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

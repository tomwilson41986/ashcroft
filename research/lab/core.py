"""The lab's contract: one memory-mapped matrix, the served recipe's folds, one report (24 Dec 2026).

    from research.lab import core
    def run():
        lab = core.open_lab()
        u = np.full(lab.n, np.nan)
        for k, tr, te in lab.folds():
            ...fit on lab.X(tr), lab.y[tr]; u[te] = the score of lab.X(te)
        lab.report("my_tag", u)
    core.main(run)                       # research/lab/exp/<tag>.py; run may also take the opened lab: def run(lab)

The matrix is research/lab/build.py's, in LAB_DIR (default .lab_cache; never under out/, which is uploaded and public).
Rows run by race date, then race, a race's runners together. The locked holdout (2026-03-28 to 2026-09-30) is not in it.
Live days (2026-10-01 to 2026-12-21, fold -2) are its last rows and are cut off when it is opened unless LAB_LIVE=1.
"""
from __future__ import annotations

import inspect
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KEY = ["race_date", "track", "race_time", "horse_name"]
HOLDOUT, LIVE_FROM, LAST = "2026-03-28", "2026-10-01", "2026-12-21"
TRAIN_FROM = "2021-01-01"
#: the runners the served recipe's five folds scored (oos_gate_fxhm.csv, run 50990998426)
SCORED = {0: 23309, 1: 33385, 2: 32471, 3: 30064, 4: 22638}
#: earlier out-of-sample runs: (run, artifact prefix, file)
BASES = {**{n: (50990998426, "research-iter135", f"oos_{n}.csv") for n in ("gate_fxhm", "fxhm_stn", "fxhm_dml_stn", "fxhm_rx16_stn")},
         "fxhm_rob": (51552786201, "research-iter136", "oos_fxhm_rob.csv"), "fxrv_stn": (51585097199, "research-iter138", "oos_fxrv_stn.csv"),
         "stn2": (51574094428, "research-iter137", "oos_stn2.csv"), "cx2": (51574094428, "research-iter137", "oos_cx2.csv")}
#: the same two from the run's own fold files (kept 7 days), averaged as research_loop.average_arms does, while it has no comparison yet
PARTS = {"stn2": ("fit-182", ("fxhm_stn", "fxhm_stn_s7")), "cx2": ("fit-182", ("fxhm_cx", "fxhm_cx_s7"))}
#: the run whose artifact lab-wf_history holds exp/wf_history.py's prices (begun 24 Dec 22:06 UTC; until its job ends "no data found")
HISTORY_RUN = 51674840790
GRID = np.linspace(0, 1, 21)                                # the blend's weight on the experiment
BANDS = ((1, 4), (4, 8), (8, 16), (16, 40), (40, 1e9))      # by the BSP
DRAWS, SEED, BAR = 1000, 7, 0.03


def say(*a) -> None:
    print(*a, flush=True)


def lab_dir() -> Path:
    return Path(os.environ.get("LAB_DIR") or ROOT / ".lab_cache")


def out_dir() -> Path:
    d = Path(os.environ.get("LAB_OUT") or "out/lab")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------------------
# the folds and the race arithmetic
# ---------------------------------------------------------------------------------------------------------------

def schedule() -> dict:
    """evaluate_oos.evaluated_folds' arguments, read off what research_loop passes for the served recipe."""
    from scripts import research_loop as rl
    a = rl.common_args({"start_date": "2018-01-01", "fold_anchor": "2021-01-01", "bfsp_from": "2024-10-01"})
    get = dict(zip(a[::2], a[1::2]))
    assert get["--eval-until"] == HOLDOUT
    return dict(val_window_days=int(get["--val-window"]), step_days=int(get["--step-days"]), eval_from=get["--eval-from"],
                eval_until=get["--eval-until"], fold_anchor=get["--fold-anchor"], train_from=TRAIN_FROM)


def log_sums(u, g, size) -> np.ndarray:
    """log of the sum of exp(u) in each race, over its finite values (NaN where it has none)."""
    ok = np.isfinite(u)
    mx = np.full(size, -np.inf)
    np.maximum.at(mx, g[ok], u[ok])
    s = np.bincount(g[ok], np.exp(u[ok] - mx[g[ok]]), size)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, mx + np.log(s), np.nan)


class Lab:
    def __init__(self, folder=None, live: bool | None = None):
        self.dir = Path(folder or lab_dir())
        if not (self.dir / "names.json").exists():
            raise FileNotFoundError(f"no data found: no matrix in {self.dir} (python -m research.lab.build makes it)")
        self.info = json.loads((self.dir / "names.json").read_text())
        self.names, self._group = list(self.info["names"]), dict(self.info["groups"])
        self._at = {c: i for i, c in enumerate(self.names)}
        meta = pd.read_parquet(self.dir / "meta.parquet")
        self.live = os.environ.get("LAB_LIVE") == "1" if live is None else live
        is_live = (meta["race_date"] >= LIVE_FROM).to_numpy()
        if ((meta["race_date"] >= HOLDOUT) & ~is_live).any() or (meta["race_date"] > LAST).any():
            raise ValueError("the matrix holds days that are never opened: rebuild it")
        self.n = len(meta) if self.live else int((~is_live).sum())
        if is_live[:self.n].any() != self.live and is_live.any():
            raise ValueError("the live rows are not the last ones: rebuild the matrix")
        self.meta = meta.iloc[:self.n].copy()
        self._x = np.load(self.dir / "X.npy", mmap_mode="r")
        if self._x.shape != (len(self.names), len(meta)):
            raise ValueError(f"X.npy is {self._x.shape}, the names and rows say {(len(self.names), len(meta))}")
        self.race = self.meta["race"].to_numpy(np.int64)
        self.R = int(self.race.max()) + 1
        self.fold = self.meta["fold"].to_numpy()
        self.y = self.race_softmax(-np.log(self.meta["bfsp"].to_numpy(float)))
        self._bases: dict = {}

    # -- reading -------------------------------------------------------------------------------------------------
    def group(self, name) -> str:
        return self._group[name]

    def groups(self) -> list:
        return list(dict.fromkeys(self._group.values()))

    def names_of(self, groups=None, groups_out=()) -> list:
        """The features of the named groups (default all), less those of groups_out: lab.X(rows, lab.names_of(groups_out=("composite",)))."""
        one = lambda x: (x,) if isinstance(x, str) else tuple(x or ())  # noqa: E731
        groups, groups_out = one(groups) or self.groups(), one(groups_out)
        if not set(groups) | set(groups_out) <= set(self.groups()):
            raise KeyError(f"no group {sorted((set(groups) | set(groups_out)) - set(self.groups()))} ({', '.join(self.groups())})")
        return [c for c in self.names if self._group[c] in groups and self._group[c] not in groups_out]

    def col(self, name) -> np.ndarray:
        return np.array(self._x[self._at[name], :self.n])

    def X(self, rows, names=None, fold: int | None = None) -> np.ndarray:
        """rows x names, float32, copied, column-major (a column is contiguous). `fold` gives the category codes that
        fold's own fit had (its training rows' vocabulary, a level it never saw -1: the 1130 rule); without it the codes
        are those of all development rows."""
        rows = np.asarray(rows)
        rows = np.flatnonzero(rows) if rows.dtype == bool else rows.astype(np.int64)
        if len(rows) and (rows.min() < 0 or rows.max() >= self.n):
            raise IndexError("rows outside the opened matrix")
        names = self.names if names is None else list(names)
        out = np.empty((len(rows), len(names)), np.float32, order="F")
        span = slice(int(rows[0]), int(rows[-1]) + 1) if len(rows) and (np.diff(rows) == 1).all() else None
        train = dict((k, tr) for k, tr, _ in self.folds())[fold] if fold is not None else None
        for i, c in enumerate(names):
            x = self._x[self._at[c]]
            out[:, i] = x[span] if span else x[:self.n][rows]
            if train is not None and c in self.info["cats"]:
                has = np.unique(np.asarray(x[train]))
                has = has[has >= 0]
                at = np.searchsorted(has, out[:, i])
                out[:, i] = np.where((out[:, i] >= 0) & (has[np.minimum(at, len(has) - 1)] == out[:, i]), at, -1)
        return out

    def folds(self) -> list:
        """[(k, train rows, test rows)]: the served recipe's folds (30 days purged before each)."""
        if not hasattr(self, "_folds"):
            from model.bfsp_model import TrainConfig, fold_masks
            self._folds = []
            for p in self.info["folds"]:
                tr, _ = fold_masks(self.meta["race_date"], p["val_start"], p["val_end"], TrainConfig())
                self._folds.append((p["fold"], np.flatnonzero(tr & (self.meta["race_date"] >= TRAIN_FROM).to_numpy()),
                                    np.flatnonzero(self.fold == p["fold"])))
        return self._folds

    def live_rows(self) -> tuple:
        """(every development row, the live rows): fit on the first, score the second. Only with LAB_LIVE=1."""
        if not self.live:
            raise PermissionError("the live days are read only with LAB_LIVE=1")
        return np.flatnonzero(self.fold > -2), np.flatnonzero(self.fold == -2)

    # -- race arithmetic (rows: the rows the array stands for, whole races; default all) ---------------------------
    def race_softmax(self, u, rows=None) -> np.ndarray:
        g = self.race if rows is None else self.race[rows]
        u = np.asarray(u, float)
        return u - log_sums(u, g, self.R)[g]

    def centre(self, x, rows=None) -> np.ndarray:
        g = self.race if rows is None else self.race[rows]
        x = np.asarray(x, float)
        if x.ndim == 2:
            return np.column_stack([self.centre(c, rows) for c in x.T])
        ok = np.isfinite(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            return x - (np.bincount(g, np.where(ok, x, 0.0), self.R) / np.bincount(g, ok, self.R))[g]

    # -- earlier runs --------------------------------------------------------------------------------------------
    def base(self, name) -> np.ndarray:
        """An earlier run's log share on every scored runner (NaN elsewhere): BASES' names."""
        name = {"fxhm_cx2": "cx2", "fxhm_stn2": "stn2"}.get(name, name)
        if name not in self._bases:
            held = self.dir / "base" / f"{name}.npy"
            if held.exists() and not os.environ.get("LAB_BASE_DIR"):
                b = np.load(held)
                self._bases[name] = np.r_[b, np.full(max(0, self.n - len(b)), np.nan)][:self.n]
            else:
                self._bases[name] = self._from_frame(_base_frame(name), name)
        return self._bases[name].copy()

    def earlier(self, run, tag) -> np.ndarray:
        """The log share of an earlier lab experiment's saved prices on every scored runner (NaN elsewhere): lab/<tag>.csv of run `run`'s artifact
        lab-<tag>, or <tag>.csv in LAB_EARLIER_DIR when set. Its matrix and rounds are printed: a pair fitted on another matrix is no pair."""
        return self._from_frame(_lab_csv(run, tag, os.environ.get("LAB_EARLIER_DIR"), self.live, self.info.get("key")), tag)

    def history(self) -> np.ndarray:
        """exp/wf_history.py's walk-forward price of every runner from July 2021, a log share (NaN where none): HISTORY_RUN's, or LAB_HISTORY_FILE."""
        if "wf_history" not in self._bases:
            o = _lab_csv(HISTORY_RUN, "wf_history", os.environ.get("LAB_HISTORY_FILE"), self.live)
            self._bases["wf_history"] = self._from_frame(o, "wf_history", every=True)
        return self._bases["wf_history"].copy()

    # -- the results table ---------------------------------------------------------------------------------------
    def results(self, cols, db=None) -> pd.DataFrame:
        """Columns of race_results as text, a row a runner of lab.meta in its order ('' where there is none), the opened days only. The experiment's
        file needs a line "# needs: db": research-lab.yml then fetches the database."""
        r = _db_rows(list(cols), TRAIN_FROM, self.live, db)
        twice = int(r.duplicated(KEY).sum())
        idx = pd.MultiIndex.from_frame(self.meta[KEY].astype(str))
        r = r.drop_duplicates(KEY, keep="last").set_index(KEY)
        found = idx.isin(r.index)
        say(f"   race_results: {len(r):,} runners read ({twice} there twice), {found.sum():,} of the lab's {self.n:,} found")
        if found.mean() < 0.98:                              # a key that does not join would leave every name blank and say nothing
            raise ValueError("the results table's keys are not the matrix's")
        return r.reindex(idx).fillna("").reset_index(drop=True)

    def people(self, db=None) -> pd.DataFrame:
        """jockey, trainer, stallion of every runner of lab.meta, as model/miss_memory.py keys a name (no claim marks, points or spaces); '' unknown."""
        from model import miss_memory as mm
        r = self.results(["jockey_name", "trainer", "stallion"], db)
        out = pd.DataFrame({"jockey": r["jockey_name"].map(mm.name_key), "trainer": r["trainer"].map(mm.name_key), "stallion": r["stallion"].map(mm.horse_key)})
        out["stallion"] = out["stallion"].where(~out["stallion"].isin(["nan", "none"]), "")
        say("   people: " + ", ".join(f"{c} {out[c].nunique():,} names, {out[c].eq('').mean():.3f} blank" for c in out))
        return out

    def _from_frame(self, o, name, every=False) -> np.ndarray:
        """`every`: all rows, not the scored ones alone."""
        o = o.drop_duplicates(KEY, keep="last")
        idx = pd.MultiIndex.from_frame(self.meta[KEY].astype(str))
        first = np.ones(self.n, bool) if every else (self.fold >= 0) & ~idx.duplicated(keep="last")
        price = pd.Series(pd.to_numeric(o["predicted_bfsp"], errors="coerce").to_numpy(float),
                          index=pd.MultiIndex.from_frame(o[KEY].astype(str))).reindex(idx).to_numpy()
        u = np.where(first & (price > 1), -np.log(np.where(price > 1, price, 2.0)), np.nan)
        say(f"   base {name}: {len(o):,} rows in the file, {np.isfinite(u).sum():,} of the {self.n if every else int((self.fold >= 0).sum()):,} "
            f"{'' if every else 'scored '}runners priced")
        return self.race_softmax(u)

    def report(self, tag, u, rows=None, against=("gate_fxhm", "cx2")) -> dict:
        from research.lab import score
        return score.report(self, tag, u, rows, against)


def _base_frame(name) -> pd.DataFrame:
    """An earlier run's file (rows before the holdout), as research/strat100/data_a._oos_frame reads one."""
    from research.strat100 import data_a as da
    if name not in BASES:
        raise KeyError(f"no base {name!r} ({', '.join(BASES)})")
    run, prefix, file = BASES[name]
    local = os.environ.get("LAB_BASE_DIR")
    if local:
        return da._read_oos(Path(local) / file)
    try:
        return da._oos_frame(file, [(run, prefix)], _ZIPS)[0]
    except da.NoData:
        if name not in PARTS:
            raise
    first, arms = PARTS[name]
    got = []
    for arm in arms:
        f = [da._read_oos(io.BytesIO(z.read(n))) for _, z in da._artifact_zips(run, f"{first}-{arm}-", _ZIPS)
             for n in z.namelist() if os.path.basename(n).startswith("oos_") and n.endswith(".csv")]
        if len(f) != len(SCORED):
            raise da.NoData(f"no data found: {len(f)} of {len(SCORED)} folds of {arm} in run {run}")
        got.append(pd.concat(f, ignore_index=True).drop_duplicates(KEY, keep="last").set_index(KEY)["predicted_bfsp"].astype(float))
    say(f"   {name}: averaged from run {run}'s fold files ({', '.join(arms)})")
    logs = pd.concat([np.log(g) for g in got], axis=1, join="inner")
    return np.exp(logs.mean(axis=1)).rename("predicted_bfsp").reset_index()


def _lab_csv(run, tag, local, live=False, key=None) -> pd.DataFrame:
    """An earlier lab run's price file, the opened days only. `local`: that file, or a folder holding <tag>.csv, read instead."""
    if local:
        f = Path(local) / f"{tag}.csv" if Path(local).is_dir() else Path(local)
        src = str(f)
    else:
        from research.strat100 import data_a as da
        if not run:
            raise ValueError(f"no run named for {tag}'s prices: the lead sets it (core.HISTORY_RUN, or the experiment's own constant)")
        got = [(z, n) for a, z in da._artifact_zips(run, f"lab-{tag}", _ZIPS) if a == f"lab-{tag}" for n in z.namelist() if os.path.basename(n) == f"{tag}.csv"]
        if not got:
            raise da.NoData(f"no data found: run {run} has no artifact lab-{tag} holding {tag}.csv")
        z, n = got[0]
        f, src = io.BytesIO(z.read(n)), f"run {run}, artifact lab-{tag}"
        log = "".join(z.read(x).decode(errors="replace") for x in z.namelist() if os.path.basename(x) == f"{tag}.txt")
        was = re.search(r"; matrix (\w+)\)", log)
        if key and was and was[1] != key:
            say(f"   WARNING: {tag} was fitted on matrix {was[1]}, this is {key}: the same rows and features?")
        for line in re.findall(r"^.*rounds at rate.*$", log, re.M):
            say(f"     {tag} then: {line.strip()}")
    o = pd.read_csv(f, dtype={"race_time": str})             # "2.30" must not become 2.3
    o["race_date"] = o["race_date"].astype(str).str[:10]
    keep = (o["race_date"] < HOLDOUT) | (live & o["race_date"].between(LIVE_FROM, LAST))
    say(f"   {tag}: {src}, {len(o):,} rows, {int((~keep).sum()):,} of days not opened dropped, {o.loc[keep, 'race_date'].min()} to {o.loc[keep, 'race_date'].max()}")
    return o[keep]


def _db_rows(cols, first, live=False, db=None) -> pd.DataFrame:
    """KEY and `cols` of race_results as text from the day `first`: before the holdout, and the live days only when they are open."""
    import sqlite3
    db = Path(db or os.environ.get("LAB_DB") or "horse_racing.db")
    if not db.exists():
        raise FileNotFoundError(f"no data found: no database at {db} (the line '# needs: db' in the experiment's file has it fetched)")
    sql, days = f"SELECT {', '.join(KEY + [c for c in cols if c not in KEY])} FROM race_results WHERE ((race_date >= ? AND race_date < ?)", [first, HOLDOUT]
    if live:
        sql, days = sql + " OR (race_date >= ? AND race_date <= ?)", days + [LIVE_FROM, LAST]
    with sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True) as c:
        r = pd.read_sql_query(sql + ")", c, params=days)
    r["race_date"] = r["race_date"].astype(str).str[:10]
    return r.astype(object).where(r.notna(), "").astype(str)


_ZIPS: dict = {}


def open_lab(folder=None) -> Lab:
    t = time.time()
    lab = Lab(folder)
    d = lab.meta["race_date"]
    say(f"lab: {lab.n:,} runners in {lab.R:,} races, {d.iloc[0]} to {d.iloc[-1]}, {len(lab.names):,} features, "
        f"{int((lab.fold >= 0).sum()):,} scored{', live days open' if lab.live else ''} ({time.time() - t:.1f}s; matrix {lab.info.get('key', '?')})")
    return lab


def main(fn) -> None:
    """Run an experiment: its output as it comes, the time and peak memory whatever happens, exit 1 on a failure."""
    import multiprocessing
    if multiprocessing.parent_process() is not None:          # a process the experiment itself spawned imports its file again
        return
    t, code = time.time(), 0
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        need = [p for p in inspect.signature(fn).parameters.values() if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        fn(open_lab()) if need else fn()
    except BaseException as e:  # noqa: BLE001 - what was printed stays, and the cause is printed after it
        code = e.code if isinstance(e, SystemExit) and isinstance(e.code, int) else 1
        if not (isinstance(e, SystemExit) and code == 0):
            say(f"FAILED:\n{traceback.format_exc()}")
    import resource
    peak = max(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) / 1e6
    say(f"\n{Path(sys.argv[0]).stem}: {(time.time() - t) / 60:.1f} minutes, peak memory {peak:.1f} GB")
    sys.stdout.flush()
    raise SystemExit(code)

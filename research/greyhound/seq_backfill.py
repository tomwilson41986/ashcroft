"""The sequence network's forecasts filled back to June 2020, for the residual model's study.

The stored sequence table (greyhound/pit/seq.py) scores races from January 2024 only, so a residual fitted on 2020 to
2024 has never seen its columns filled on most of its fit days. Here the same network, code unchanged, is refitted
walk-forward from 2020 and its six forecasts are saved under new names (``sf_*``: no stored column is overwritten).

**Read-only.** The runs come from the store's GBGB year tables through a store whose writes raise. The stored seq table
and the networks cached in the store are neither read nor written: the refits are kept in a local folder instead.

**What is changed, and how.** ``greyhound`` is hashed by the live caches, so nothing there is edited: the calendar and
the seed of ``greyhound.pit.seq`` are module globals and are set for the length of the build only (``SETTINGS``).

- Refits every 3 months, not every month: the window grows from two years to eight, and quarterly refits on it cost
  about what the stored table's monthly refits do. A row then reads a network up to three months older.
- The calendar starts in April 2020, not June. A refit stops early on the month before it, and British racing was
  stopped from late March to the end of May 2020, so a first fit dated 1 June would have had no month to stop on and
  run all its epochs. The April fit stops on March 2020 and scores April to June; rows before ``KEEP_FROM`` are left
  out. ``validation_races`` refuses any calendar whose early-stopping month is all but empty.

**Point in time.** A row is scored by a network fitted on races before the first of its refit month (seq.build asserts
it), from its dog's runs on strictly earlier days. ``--check-cut`` proves it on the data itself: the build repeated on
the runs up to a day, fitted afresh, must give the rows up to that day again.

**Stopping and starting again.** Each network is saved as it is fitted (``networks_seed<k>/`` beside the output). Past
``--max-minutes`` no new refit starts and the exit code is 3; the same command, with that folder back in place, loads
the networks held and goes on, and gives the same rows as a run never stopped. A folder made from other runs, other
code or other settings is refused.

    python -m research.greyhound.seq_backfill --seed 0 --last 2026-05-31 --out out/columns
    python -m research.greyhound.seq_backfill --seed 1 --last 2026-05-31 --out out/columns
    python -m research.greyhound.seq_backfill --merge out/columns --out out/columns          # the seeds' mean

**Time and memory.** On made-up runs of the real size (3.8 million), 0.17 ms a race an epoch on one thread and 6 GB; the
25 refits are 40 million race-epochs if none stops early, so 2 hours a seed at most there, about 3 on a machine half
as slow again. The build uses one thread: a job a seed.

Needs torch (``pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu``), which is not in
requirements.txt; the merge does not.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sources.common import Store

log = logging.getLogger(__name__)

KEY = ["race_id", "dog_id"]
COLUMNS = {"se_lshare": "sf_lshare", "se_vs_last": "sf_vs_last", "se_win_vs_sp": "sf_win_vs_sp", "se_pos": "sf_pos",
           "se_time": "sf_time", "se_sec": "sf_sec"}     # se_nhist is left out: a count the study already holds
SF = list(COLUMNS.values())
MAY_BE_NULL = ("sf_vs_last",)                            # no last run, or no SP in it: null however good the build
SETTINGS = {"START": "2020-04-01", "STEP_MONTHS": 3}     # greyhound.pit.seq's globals, for the build only
KEEP_FROM = "2020-06-01"                                 # the study's first day (greyhound/fastloop.py KEEP_FROM)
FIRST_YEAR = 2014                                        # the first GBGB year held: history and time standards
MIN_FILLED = 0.95                                        # a year with a smaller share forecast is refused
MIN_VAL = 500                                            # races in a refit's early-stopping month
CUT_TOL = 1e-5                                           # a race scored in a batch of another size: float32 noise
MAX_MINUTES = 285.0                                      # of a 330-minute job: one more refit and the save fit after
STOPPED = 3                                              # the exit code of a build with refits left to do
# what clean() and seq.build() do not read, left out while loading: 4 million rows of text
UNREAD = ("race_title", "prizes", "forecast", "tricast", "dog_name", "sire", "dam", "origin", "born", "colour", "sex",
          "season", "trainer", "owner", "sp", "market_count", "weight_kg")
READ = [*KEY, "race_date", "t", "track", "distance_m", "grade", "grade_scale", "field", "trap", "position", "dnf",
        "won", "beaten_lengths", "sectional", "run_time", "adjusted_time", "sp_p_norm", "market_pos", "comment",
        "is_card", "is_trial"]                           # the columns seq.build reads


class OutOfTime(RuntimeError):
    """The time allowed is spent; the networks fitted so far are saved."""


class ReadOnlyStore(Store):
    """The sources store with every write refused."""

    def put(self, key: str, data: bytes) -> None:
        raise PermissionError(f"read-only study: no write to {key}")


class Networks:
    """The refits in a local folder, in the shape seq.build asks of ``ctx['model_store']`` (get, put). It bears a stamp
    of the runs, code and settings: a network of another build would silently score this one's rows."""

    def __init__(self, folder: Path, stamp: dict, deadline: float | None = None):
        self.folder, self.deadline, self.t0 = Path(folder), deadline, time.time()
        self.loaded = self.fitted = 0
        self.folder.mkdir(parents=True, exist_ok=True)
        f = self.folder / "stamp.json"
        if f.exists():
            if json.loads(f.read_text()) != stamp:
                raise SystemExit(f"{self.folder} holds networks fitted on other runs, code or settings: move it away")
        elif any(self.folder.glob("*.pt")):
            raise SystemExit(f"{self.folder} holds networks with no stamp: move it away")
        else:
            f.write_text(json.dumps(stamp, indent=1))

    def path(self, key: str) -> Path:
        return self.folder / key.rsplit("/", 1)[-1]

    def get(self, key: str) -> bytes | None:
        p = self.path(key)
        if p.exists():
            self.loaded += 1
            return p.read_bytes()
        if self.deadline is not None and time.time() > self.deadline:
            raise OutOfTime(f"no time left for {p.stem}: {self.fitted} networks fitted, {self.loaded} loaded")
        return None

    def put(self, key: str, data: bytes) -> None:
        p = self.path(key)
        part = p.with_suffix(".part")                    # a job killed while writing leaves no half network
        part.write_bytes(data)
        part.replace(p)
        self.fitted += 1
        log.info("network %s fitted, %.1f min", p.stem, (time.time() - self.t0) / 60)


@contextlib.contextmanager
def patched(seed: int, **more):
    """greyhound.pit.seq with this study's calendar and one seed, put back afterwards."""
    from greyhound.pit import seq
    want = {**SETTINGS, "SEEDS": (int(seed),), **more}
    was = {k: getattr(seq, k) for k in want}             # a global renamed in seq fails here, not after the build
    try:
        for k, v in want.items():
            setattr(seq, k, v)
        yield seq
    finally:
        for k, v in was.items():
            setattr(seq, k, v)


# --------------------------------------------------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------------------------------------------------

def load(store, last: str) -> tuple[pd.DataFrame, dict]:
    """Every GBGB run of ``FIRST_YEAR`` to ``last``, cut before anything is built, cleaned as the study's runs are
    (residual_swaps.load_study_runs, which starts in 2018: the first fit's dogs would have no history)."""
    from greyhound.data import clean
    frames, rows_in = [], 0
    for y in range(FIRST_YEAR, int(last[:4]) + 1):
        f = store.get_parquet(f"gbgb/runs_{y}.parquet")
        if f is None or not len(f):
            raise SystemExit(f"no data found: gbgb/runs_{y}.parquet")
        f = f[f.race_date.astype(str) <= last]
        rows_in += len(f)
        frames.append(f.drop(columns=[c for c in UNREAD if c in f]))
    raw = pd.concat(frames, ignore_index=True)
    del frames
    raw = raw.drop_duplicates(["race_id", "trap", "dog_id"], keep="last")
    one = len(raw)
    runs = clean(raw)
    runs = runs[[c for c in READ if c in runs]]
    del raw
    gc.collect()
    day = str(runs.race_date.max())
    if (pd.Timestamp(last) - pd.Timestamp(day)).days > 7:
        raise SystemExit(f"the runs held end on {day}, more than a week before {last}")
    return runs, {"rows_in": int(rows_in), "duplicates_dropped": int(rows_in - one),
                  "dropped_by_clean": int(one - len(runs)),
                  "dropped_by_clean_why": "no dog, race, date or off time (the trials), or a race with no winner",
                  "rows_out": int(len(runs)), "first_day": str(runs.race_date.min()), "last_day": day}


def fingerprint(runs: pd.DataFrame) -> str:
    """A hash of every value the network reads."""
    cols = [c for c in READ if c in runs]
    return hashlib.sha256(pd.util.hash_pandas_object(runs[cols], index=False).to_numpy().tobytes()).hexdigest()[:16]


def stamp_of(runs: pd.DataFrame, seq) -> dict:
    import torch

    from greyhound import pit
    names = ("START", "FIRST_MONTHS", "WINDOW_MONTHS", "STEP_MONTHS", "EPOCHS0", "PATIENCE0", "LR0", "EPOCHS",
             "PATIENCE", "LR", "BATCH", "HIDDEN", "EMB", "L", "SLOTS", "MIN_FIT", "STD_MIN", "SEEDS")
    return {"runs": fingerprint(runs), "code": pit.code_hash("seq"), "engine": pit.engine_hash(),
            "torch": str(torch.__version__), **{k: list(v) if isinstance(v := getattr(seq, k), tuple) else v
                                                for k in names}}


def validation_races(runs: pd.DataFrame, seq) -> dict[str, int]:
    """Races in each refit's early-stopping month (the month before it), known before a build of hours starts."""
    one = runs.loc[~runs.is_trial.astype(bool)].drop_duplicates("race_id")
    n = one.groupby(one.race_date.astype(str).str[:7]).size()
    months = pd.period_range(seq.START[:7], str(runs.race_date.max())[:7], freq="M")[::seq.STEP_MONTHS]
    return {str(m): int(n.get(str(m - 1), 0)) for m in months}


# --------------------------------------------------------------------------------------------------------------------
# The build
# --------------------------------------------------------------------------------------------------------------------

def forecasts(runs: pd.DataFrame, seed: int, folder: Path, deadline: float | None = None, **more):
    """seq.build under this study's settings: the kept rows (race, dog, race_date, sf_*) and the notes."""
    with patched(seed, **more) as seq:
        val = validation_races(runs, seq)
        if thin := {m: n for m, n in val.items() if n < MIN_VAL}:
            raise SystemExit(f"refits with under {MIN_VAL} races to stop on in the month before: {thin}")
        nets = Networks(folder, stamp_of(runs, seq), deadline)
        tab, notes = seq.build(runs, ctx={"model_store": nets})
        notes["settings"] = json.loads((nets.folder / "stamp.json").read_text())
    notes["networks"] = {"fitted": nets.fitted, "loaded": nets.loaded}
    tab = tab[[*KEY, *COLUMNS]].rename(columns=COLUMNS)
    tab.insert(2, "race_date", runs.race_date.astype(str).to_numpy())
    tab = tab[(tab.race_date >= KEEP_FROM) & ~runs.is_trial.astype(bool).to_numpy()]
    dup = tab.duplicated(KEY, keep="last")
    notes["duplicate_keys_dropped"] = int(dup.sum())
    return tab[~dup].sort_values(KEY).reset_index(drop=True), notes


def null_share(tab: pd.DataFrame) -> dict:
    by = tab[SF].isna().groupby(tab.race_date.str[:4]).mean()
    return {y: {c: round(float(v), 5) for c, v in r.items()} for y, r in by.to_dict("index").items()}


def refuse_gaps(shares: dict) -> None:
    bad = {y: {c: v for c, v in r.items() if c not in MAY_BE_NULL and v > 1 - MIN_FILLED} for y, r in shares.items()}
    if bad := {y: r for y, r in bad.items() if r}:
        raise SystemExit(f"under {MIN_FILLED:.0%} of rows forecast: null shares {bad}")


def compare(full: pd.DataFrame, cut: pd.DataFrame, day: str) -> dict:
    """The rows up to ``day`` of the whole build against the build that never saw a later run."""
    a, b = full[full.race_date <= day].reset_index(drop=True), cut[cut.race_date <= day].reset_index(drop=True)
    if len(a) != len(b) or not (a[KEY].to_numpy() == b[KEY].to_numpy()).all():
        return {"day": day, "rows": [len(a), len(b)], "pass": False, "why": "other rows"}
    x, y = a[SF].to_numpy(float), b[SF].to_numpy(float)
    nulls = bool((np.isnan(x) == np.isnan(y)).all())
    gap = np.abs(x - y)
    worst = float(np.nanmax(gap)) if np.isfinite(gap).any() else float("nan")
    return {"day": day, "rows": len(a), "same_nulls": nulls, "largest_gap": worst, "tolerance": CUT_TOL,
            "identical": round(float(((x == y) | (np.isnan(x) & np.isnan(y))).mean()), 6),
            "pass": bool(nulls and worst <= CUT_TOL)}


def run(runs: pd.DataFrame, seed: int, out: Path, loaded: dict | None = None, check_cut: str | None = None,
        started: float | None = None, max_minutes: float = MAX_MINUTES, **more) -> dict:
    """One seed's file and its notes; the cut check, when asked, after the file is safe."""
    started = started or time.time()
    deadline = started + 60 * max_minutes
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tab, built = forecasts(runs, seed, out / f"networks_seed{seed}", deadline, **more)
    shares = null_share(tab)
    refuse_gaps(shares)
    tab[[*KEY, *SF]].to_parquet(out / f"columns_seq_seed{seed}.parquet", index=False)
    notes = {"seed": int(seed), "rows": int(len(tab)), "first_day": str(tab.race_date.min()),
             "last_day": str(tab.race_date.max()), "null_share_by_year": shares,
             "duplicate_keys_dropped": built["duplicate_keys_dropped"], "runs": loaded or {},
             "refits": {m: v[f"seed{seed}"] for m, v in built["folds"].items()}, "refit_rule": built.get("refit"),
             "networks": built["networks"], "settings": built["settings"], "cut_check": None,
             "minutes": round((time.time() - started) / 60, 1)}
    path = out / f"notes_seq_seed{seed}.json"
    path.write_text(json.dumps(notes, indent=1))
    log.info("seed %d: %d rows, %s to %s, %.1f min", seed, len(tab), notes["first_day"], notes["last_day"],
             notes["minutes"])
    if check_cut:
        early = runs[runs.race_date.astype(str) <= check_cut].reset_index(drop=True)
        cut, _ = forecasts(early, seed, out / f"networks_cut_seed{seed}", deadline, **more)
        notes["cut_check"] = compare(tab, cut, check_cut)
        notes["minutes"] = round((time.time() - started) / 60, 1)
        path.write_text(json.dumps(notes, indent=1))
        if not notes["cut_check"]["pass"]:
            raise SystemExit(f"later runs change earlier rows: {notes['cut_check']}")
    return notes


# --------------------------------------------------------------------------------------------------------------------
# The seeds' mean
# --------------------------------------------------------------------------------------------------------------------

def merge(folder: Path, out: Path) -> dict:
    """The seeds' files (anywhere under ``folder``: artifacts unpack into their own folders) averaged column by column.
    Refused: a file without notes, one seed twice, a failed cut check, other runs or settings, other rows."""
    files = sorted(Path(folder).rglob("columns_seq_seed*.parquet"))
    if len(files) < 2:
        raise SystemExit(f"{len(files)} seed file(s) under {folder}: a mean needs two or more")
    first, total, settings, seeds, checks = None, None, None, [], {}
    for f in files:
        seed = int(re.fullmatch(r"columns_seq_seed(\d+)", f.stem).group(1))
        n = f.with_name(f"notes_seq_seed{seed}.json")
        if not n.exists():
            raise SystemExit(f"no notes beside {f}")
        notes = json.loads(n.read_text())
        if seed in seeds or notes["seed"] != seed:
            raise SystemExit(f"{f}: seed {seed} is there twice, or its notes are another seed's")
        if (notes.get("cut_check") or {}).get("pass") is False:
            raise SystemExit(f"{f}: its cut check failed")
        own = {k: v for k, v in notes["settings"].items() if k != "SEEDS"}
        tab = pd.read_parquet(f)
        if list(tab.columns) != [*KEY, *SF] or tab.duplicated(KEY).any():
            raise SystemExit(f"{f}: other columns, or a race and dog twice")
        tab = tab.sort_values(KEY).reset_index(drop=True)
        v = tab[SF].to_numpy(np.float64)
        if first is None:
            first, total, settings = tab, v.copy(), own
        else:
            if len(tab) != len(first) or not (tab[KEY].to_numpy() == first[KEY].to_numpy()).all():
                raise SystemExit(f"{f}: its rows are not those of {files[0]}")
            if not (np.isnan(v) == np.isnan(first[SF].to_numpy(np.float64))).all():
                raise SystemExit(f"{f}: its missing values are not those of {files[0]}")
            if own != settings:
                raise SystemExit(f"{f}: built on other runs, code or settings than {files[0]}")
            total += v
        seeds.append(seed)
        checks[str(seed)] = notes.get("cut_check")
    res = first[KEY].copy()
    res[SF] = (total / len(seeds)).astype(np.float32)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out / "columns_sf.parquet", index=False)
    notes = {"seeds": sorted(seeds), "rows": int(len(res)), "settings": settings, "cut_checks": checks,
             "null_share": {c: round(float(res[c].isna().mean()), 5) for c in SF}}
    (out / "notes_sf.json").write_text(json.dumps(notes, indent=1))
    return notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--last", default="2026-05-31", help="the last day read (YYYY-MM-DD)")
    ap.add_argument("--out", default="out/columns")
    ap.add_argument("--check-cut", metavar="DAY", help="build again on the runs up to DAY and require the same rows")
    ap.add_argument("--max-minutes", type=float, default=MAX_MINUTES, help="no refit starts after this")
    ap.add_argument("--merge", metavar="FOLDER", help="average the seeds' files under FOLDER instead")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.merge:
        print(json.dumps(merge(Path(a.merge), Path(a.out)), indent=1))
        return 0
    for d in (a.last, a.check_cut):
        if d and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            ap.error(f"not a day (YYYY-MM-DD): {d}")
    if a.check_cut and not KEEP_FROM <= a.check_cut < a.last:
        ap.error(f"--check-cut must lie between {KEEP_FROM} and {a.last}")
    started = time.time()
    runs, loaded = load(ReadOnlyStore(), a.last)
    log.info("runs: %s", json.dumps(loaded))
    try:
        notes = run(runs, a.seed, Path(a.out), loaded, a.check_cut, started, a.max_minutes)
    except OutOfTime as exc:
        log.error("stopped: %s. Run the same command with %s in place to go on", exc, a.out)
        return STOPPED
    print(json.dumps({k: notes[k] for k in ("seed", "rows", "null_share_by_year", "networks", "cut_check", "minutes")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

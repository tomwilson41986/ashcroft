"""Are the point-in-time tables the same before the race as after? (test 1 of reports/greyhound_approach_review_1224/
critique.md section 4; ledger greyhound-pit-card-check-1224.) Read-only: every write to the store raises here.

The residual fitted with the point-in-time tables (greyhound/pit) gained 0.0025 a race over the one without them
(greyhound-residual-batch-1217), more than expected, and a leak in the tables was not ruled out. Two arms:

- **card**: the hourly price run saves the card's table rows before racing (greyhound/live.py ``card_table_columns``:
  ``greyhound/live/card_tables/<day>/<base>/<key>.parquet``, the 24 served tables). For each race the last file
  written before its off is set against the nightly tables' rows for the same race and dog, column by column. The
  saved race has the card's own id (from the Betfair market), so it is linked to GBGB's by track, off and dog names;
  a race whose runners changed after the save, or with a dog GBGB knows by another id, is left out of the reading.
  A file whose table code (from git, at the time it was built) is not the nightly's is left out for that table.
- **asof**: the tables built again from what was dated to a cut day only (runs, trials, prices, GreyhoundAPI rows),
  kept in memory (``pit.build_tables(store=None, keep=True)``), against the stored rows for the cut's year. It shows a
  later DATE reaching an earlier row, for all the tables but ``seq``. It cannot show a GBGB field rewritten after the
  race, since both sides read today's raw files: only the card arm can.

A column passes with at least 99% of runners within 1e-3 (relative above 1), read where either side has a value; a
column of small scale (standard deviation under 0.02, where 1e-3 is not small) also needs a rank correlation of 0.99.
For a column that fails, the difference (nightly less saved) is taken against winning and lengths beaten, both
centred on the race and with the saved value partialled out, as is the difference in presence. A difference that
predicts the result is look-ahead, fresher history than the card had, or the same history weighed by other fitted
constants (another mix of past form also predicts): the class says where to look, it is no proof of a leak. One that
does not is drift. Either way the column leaves the later arms.

    python -m research.greyhound.pit_card_check --card --out out/arms                       # arm card, and its report
    python -m research.greyhound.pit_card_check --plan 4                                    # the as-of groups (JSON)
    python -m research.greyhound.pit_card_check --asof 2024-12-31 --tables ability,trials --out out/arms
    python -m research.greyhound.pit_card_check --read arms --out out/study                 # the one reading
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import logging
import re
import subprocess
import tarfile
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound.residual_batch import PIT_TABLES, day_bootstrap, interval
from sources.common import Store

log = logging.getLogger(__name__)

TAG = "greyhound-pit-card-check-1224"
TOL, AGREE, RANK, SMALL_SD = 1e-3, 0.99, 0.99, 0.02
MIN_RUNNERS, MIN_DAYS, MIN_RACES = 500, 5, 300         # a column (and the card arm) with less is not read
MIN_DIFFER = 20                                        # fewer differing runners say nothing about the result
ALPHA, N_BOOT, SEED = 0.05, 2000, 0
OFF_TOL_MIN = 45                                       # a card race and its GBGB race: minutes between the two offs
JOB_HOURS = 4                                          # a price job's code is what the branch held within this before
BRANCH = "origin/claude/scrape-horse-racing-results-vaHKc"
ASOF_TABLES = tuple(t for t in PIT_TABLES if t != "seq")   # seq's monthly networks are cached: a rebuild would read them
KEY = ["race_id", "dog_id"]


class ReadOnlyStore(Store):
    """The sources store with every write refused: this study never changes a stored key."""

    def put(self, key: str, data: bytes) -> None:
        raise PermissionError(f"read-only study: no write to {key}")


# --------------------------------------------------------------------------------------------------------------------
# What is stored
# --------------------------------------------------------------------------------------------------------------------

def written_times(store, prefix: str) -> dict[str, tuple[datetime, int]]:
    """Every key under ``prefix`` with when it was written (UTC: S3 LastModified, or a local file's mtime), its size."""
    if store.root:
        return {k: (datetime.fromtimestamp((store.root / k).stat().st_mtime, tz=timezone.utc), n)
                for k, n in store.listing(prefix).items()}
    from sources.common import PREFIX
    out = {}
    for page in store.s3.get_paginator("list_objects_v2").paginate(Bucket=store.bucket, Prefix=f"{PREFIX}/{prefix}"):
        for o in page.get("Contents", []):
            out[o["Key"][len(PREFIX) + 1:]] = (o["LastModified"].astimezone(timezone.utc), o["Size"])
    return out


def saved_files(store) -> pd.DataFrame:
    """The card-table files held: day, base (the key of everything but the card), key, when written."""
    from greyhound.live import CARD_TABLES_PREFIX
    rows = []
    for k, (at, size) in sorted(written_times(store, f"{CARD_TABLES_PREFIX}/").items()):
        m = re.search(r"/(\d{4}-\d{2}-\d{2})/([0-9a-f]+)/([0-9a-f]+)\.parquet$", k)
        if m:
            rows.append({"day": m.group(1), "base": m.group(2), "key": m.group(3), "path": k, "built": at, "bytes": size})
    return pd.DataFrame(rows, columns=["day", "base", "key", "path", "built", "bytes"])


def read_runs(store, first_year: int, last: str, trials_out: list | None = None) -> pd.DataFrame:
    """The GBGB runs to ``last`` (YYYY-MM-DD) as greyhound/track.py ``runs_through`` gives them, from what the store
    holds: the year tables and the raw days after them. ``runs_through`` itself fetches the last days again from GBGB
    and writes them (which would move the fetch record the trainer columns read), so it is not called here."""
    from greyhound.data import clean
    from sources import gbgb
    keys = sorted(k for k in store.listing("gbgb/") if re.search(r"/runs_\d{4}\.parquet$", k)
                  and first_year <= int(k[-12:-8]) <= int(last[:4]))
    frames = [f for f in (store.get_parquet(k) for k in keys) if f is not None and len(f)]
    if not frames:
        raise SystemExit(f"no data found: no GBGB runs from {first_year} to {last}")
    df = pd.concat(frames, ignore_index=True)
    d, extra = date.fromisoformat(str(df.race_date.max())) + timedelta(days=1), []
    while d <= date.fromisoformat(last):
        raw = store.get(gbgb.raw_key(d))
        if raw is not None:
            extra += gbgb.rows(json.loads(gbgb.gunzip(raw)))
        d += timedelta(days=1)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    df = df[df.race_date.astype(str) <= last].drop_duplicates(["race_id", "trap", "dog_id"], keep="last")
    if trials_out is not None:
        from greyhound.pit import trials
        trials_out.append(trials.select(df))
    return clean(df)


def own_columns(name: str, columns) -> list[str]:
    from greyhound import pit
    return [c for c in columns if c.startswith(pit.module(name).PREFIX)]


def card_unsafe(tables) -> set[str]:
    from greyhound import fastloop as fl
    return fl._table_card_unsafe([f"pit_{t}" for t in tables])


def is_safe(col: str, unsafe: set[str]) -> bool:
    """A column a residual arm may read: residual_batch.attach_pit's rule."""
    from greyhound.live import is_card_unsafe
    from research.greyhound.residual_batch import PIT_DROP
    return col not in unsafe and not is_card_unsafe(col) and not col.startswith(PIT_DROP)


def nightly(store, name: str, race_ids) -> tuple[pd.DataFrame, dict]:
    """The stored table's rows for ``race_ids`` (its own columns only) and its meta."""
    import pyarrow.parquet as pq
    from greyhound import pit
    raw = store.get(f"{pit.STORE_PREFIX}/{name}.parquet")
    if raw is None:
        return pd.DataFrame(columns=KEY), {}
    cols = own_columns(name, pq.ParquetFile(io.BytesIO(raw)).schema_arrow.names)
    ids = sorted(int(r) for r in set(race_ids))
    tab = pd.read_parquet(io.BytesIO(raw), columns=KEY + cols, filters=[("race_id", "in", ids)]) if ids else \
        pd.DataFrame(columns=KEY + cols)
    meta = store.get(f"{pit.STORE_PREFIX}/{name}.meta.json")
    return tab, json.loads(meta) if meta else {}


# --------------------------------------------------------------------------------------------------------------------
# The code a saved file was built with
# --------------------------------------------------------------------------------------------------------------------

def table_hash(root: Path, name: str) -> str:
    """greyhound/pit ``code_hash`` of ``name`` in another checkout (``root``: the repository's top)."""
    d = Path(root) / "greyhound" / "pit"
    src = (d / f"{name}.py").read_text() if (d / f"{name}.py").exists() else ""
    deps = []
    for line in src.splitlines():
        if line.startswith("DEPENDS"):
            deps = [x.strip(" '\"") for x in line.split("=", 1)[1].strip(" ()[]").split(",") if x.strip(" '\"")]
    h = hashlib.sha256()
    for f in ("core.py", f"{name}.py", *(f"{x}.py" for x in deps)):
        h.update((d / f).read_bytes() if (d / f).exists() else b"")
    return h.hexdigest()[:12]


def _git(*args) -> bytes | None:
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    return r.stdout if r.returncode == 0 else None


class CodeHistory:
    """The table and engine hashes the default branch's code gave at a time (git, read only)."""

    def __init__(self, tables, ref: str = BRANCH):
        self.tables, self.ref, self.by_commit = tuple(tables), ref, {}

    def commit(self, when: datetime) -> str | None:
        got = _git("rev-list", "-1", "--first-parent", f"--before={when:%Y-%m-%dT%H:%M:%S}+00:00", self.ref, "--")
        return got.decode().strip() or None if got else None

    def hashes(self, commit: str) -> dict | None:
        if commit not in self.by_commit:
            from greyhound import fastloop as fl
            tar = _git("archive", "--format=tar", commit, "greyhound", "sources", "model")
            out = None
            if tar:
                with tempfile.TemporaryDirectory() as tmp:
                    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
                        t.extractall(tmp, filter="data")
                    out = {**{n: table_hash(Path(tmp), n) for n in self.tables}, "engine": fl.code_hash(Path(tmp))}
            self.by_commit[commit] = out
        return self.by_commit[commit]

    def at(self, built: datetime) -> dict[str, str | None]:
        """Each table's (and the engine's) hash for a file written at ``built``: the one the branch held from
        ``JOB_HOURS`` before to then; 'changed' if it moved in that time; None where git cannot say."""
        ends = []
        for w in (built - timedelta(hours=JOB_HOURS), built):
            c = self.commit(w)
            ends.append(self.hashes(c) if c else None)
        names = (*self.tables, "engine")
        if ends[0] is None or ends[1] is None:
            return {n: None for n in names}
        return {n: ends[1][n] if ends[0][n] == ends[1][n] else "changed" for n in names}


def code_state(at_save: dict, name: str, meta: dict) -> str:
    """'same', 'differs' or 'unknown': the code of the saved rows of table ``name`` against the nightly table's."""
    have = (at_save.get(name), at_save.get("engine"))
    want = (meta.get("hash"), meta.get("engine"))
    if any(h and w and h != w for h, w in zip(have, want)):
        return "differs"
    return "same" if all(have) and all(want) else "unknown"


# --------------------------------------------------------------------------------------------------------------------
# The saved race and GBGB's
# --------------------------------------------------------------------------------------------------------------------

def card_runners(markets: pd.DataFrame) -> pd.DataFrame:
    """The recorder's catalogue as one row a card runner with the card's own race id (greyhound/card.py ``cards``),
    without the dogs' ids: the earliest off the catalogue gave (so 'before the off' errs early)."""
    from greyhound.card import _race_id, parse_market_name
    from greyhound.data import canonical_track
    w = markets[(markets.market_type.fillna("WIN") == "WIN") & (markets.country.fillna("GB") == "GB")].copy()
    off = pd.to_datetime(w.market_start_utc, utc=True, errors="coerce")
    w["off"] = off.groupby(w.market_id.astype(str)).transform("min")
    w = w.drop_duplicates(["market_id", "selection_id"], keep="last")
    parsed = w.market_name.map(parse_market_name)
    out = pd.DataFrame({
        "race_id": w.market_id.astype(str).map(_race_id), "off": w.off, "track": canonical_track(w.venue.astype(str).str.strip()),
        "selection_id": pd.to_numeric(w.selection_id, errors="coerce"), "race_class": parsed.map(lambda x: x[0]),
        "distance_m": parsed.map(lambda x: x[1]),
        "trap": pd.to_numeric(w.runner_name.astype(str).str.extract(r"^(\d+)\.")[0], errors="coerce"),
        "name": w.runner_name.astype(str).str.replace(r"^\d+\.\s*", "", regex=True).map(_name)})
    return out.dropna(subset=["trap", "off"]).reset_index(drop=True)


def _name(s) -> str:
    from greyhound.card import norm_name
    return norm_name(s)


def latest_before_off(files: pd.DataFrame, races: dict[str, list], offs: dict) -> dict[int, str]:
    """Card race id -> the path of the last file holding it that was written before its off. ``races``: path -> the
    race ids it holds; ``offs``: race id -> its off (UTC)."""
    best: dict[int, tuple] = {}
    for f in files.sort_values("built").itertuples():
        for r in races[f.path]:
            if r in offs and f.built < offs[r]:
                best[r] = (f.path, f.built)
    return {r: v[0] for r, v in best.items()}


def link_races(saved: pd.DataFrame, card: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """One day's saved runners (``race_id``, ``dog_id``) beside GBGB's: the race of the same track, the off within
    ``OFF_TOL_MIN``, sharing the most dog names (at least two). Returns the saved keys with ``g_race``, ``g_dog``,
    ``status`` (a race's) and ``card_same`` (trap, class and distance as the result has them).

    status: 'whole' the same runners by id; 'runners changed' a dog withdrawn or added after the save; 'id differs' the
    same names, a dog the card did not know or knew by another id; 'no result held'; 'no catalogue row'."""
    s = saved[KEY].drop_duplicates()
    # the catalogue lists every runner of the market, those removed before the save too: the saved rows say who ran
    # on the card. A dog GBGB did not know has the id -selection; any other id is GBGB's, whose name the runs give
    g = runs.assign(name=runs.dog_name.map(_name), t=pd.to_datetime(runs.t))
    names = card[card.race_id.isin(set(s.race_id))]
    offs = names.drop_duplicates("race_id").set_index("race_id")
    out = []
    for rid, x in s.groupby("race_id", sort=True):
        x = x.assign(g_race=np.nan, g_dog=np.nan, card_same=False, status="no result held")
        if rid not in offs.index:
            out.append(x.assign(status="no catalogue row"))
            continue
        o = offs.loc[rid]
        uk = o.off.tz_convert("Europe/London").tz_localize(None)
        near = g[(g.track == o.track) & ((g.t - uk).abs() <= pd.Timedelta(minutes=OFF_TOL_MIN))]
        c = names[names.race_id == rid]
        hits = near[near["name"].isin(set(c["name"])) | near.dog_id.isin(set(x.dog_id))].groupby("race_id").size()
        hits = hits[hits >= 2]
        if not len(hits) or (hits == hits.max()).sum() != 1:
            out.append(x)
            continue
        r = near[near.race_id == hits.idxmax()]
        new = dict(zip(-c.selection_id, c["name"]))                        # the card's id of a dog GBGB did not know
        by_id, by_name = set(r.dog_id), dict(zip(r["name"], r.dog_id))
        ids = [d if d in by_id else by_name.get(new.get(d)) for d in x.dog_id]
        # a dog known by another dog's id: its catalogue name is in the result, its own id is not
        lost = [d for d, i in zip(x.dog_id, ids) if i is None]
        left = [n for n in r["name"] if by_name[n] not in set(ids)]
        if not lost and len(r) == len(x):
            status = "whole" if list(x.dog_id) == ids else "id differs"
        elif len(r) == len(x) and set(r["name"]) <= set(c["name"]) and len(left) == len(lost) and all(d > 0 for d in lost):
            status = "id differs"                                      # or a listed reserve in for it: left out either way
        else:
            status = "runners changed"
        rt, ct = r.set_index("dog_id"), c.drop_duplicates("name").set_index("name")
        same = (all(rt.trap[i] == ct.trap.get(rt["name"][i]) for i in ids if i is not None)
                and str(r.race_class.iloc[0]) == str(o.race_class) and r.distance_m.iloc[0] == o.distance_m)
        out.append(x.assign(g_race=r.race_id.iloc[0], g_dog=[np.nan if i is None else i for i in ids], status=status,
                            card_same=bool(same)))
    return pd.concat(out, ignore_index=True) if out else s.assign(g_race=np.nan, g_dog=np.nan, status="", card_same=False)


def outcomes(runs: pd.DataFrame, prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each run's result centred on its race: ``won``, ``lengths`` (higher is nearer the winner: greyhound/metrics.py's
    cumulated lengths beaten), ``nfp`` (the normalised finishing position) and ``surprise`` (won less the BSP's
    chance, on wholly priced races)."""
    from greyhound.parity import attach_bsp
    from greyhound.pit import core
    f = core.per_run_figures(runs)[KEY + ["lbw"]].drop_duplicates(KEY)
    d = attach_bsp(runs, prices)[KEY + ["race_date", "won", "position", "field", "bsp_p_norm"]].drop_duplicates(KEY)
    d = d.merge(f, on=KEY, how="left")
    cen = lambda v: v - v.groupby(d.race_id).transform("mean")  # noqa: E731
    return pd.DataFrame({"race_id": d.race_id, "dog_id": d.dog_id, "day": d.race_date.astype(str), "won": cen(d.won),
                         "lengths": cen(-d.lbw), "nfp": cen((d.field - d.position) / (d.field - 1).where(d.field > 1)),
                         "surprise": d.won - d.bsp_p_norm})


# --------------------------------------------------------------------------------------------------------------------
# One column against itself
# --------------------------------------------------------------------------------------------------------------------

def _centre(x: np.ndarray, race: np.ndarray) -> np.ndarray:
    """``x`` less its race's mean over the runners with a value; NaN kept."""
    return x - pd.Series(x).groupby(race).transform("mean").to_numpy()


def predicts(x: np.ndarray, y: np.ndarray, race: np.ndarray, day: np.ndarray, control: np.ndarray | None = None) -> dict:
    """The race-centred correlation of ``x`` with ``y`` with the day as the cluster: its value, t, two-sided p and 90%
    interval by day bootstrap. ``control`` is partialled out of ``x`` within the race."""
    from scipy.stats import t as student
    ok = np.isfinite(x) & np.isfinite(y) & (np.isfinite(control) if control is not None else True)
    if not ok.any():
        return {}
    r, d = race[ok], day[ok]
    a, b = _centre(x[ok], r), _centre(y[ok], r)
    if control is not None:
        c = _centre(control[ok], r)
        cc = float(c @ c)
        a = a - c * (float(c @ a) / cc) if cc > 0 else a
    scale = float(np.abs(x[ok]).max())
    sxx, syy = float(a @ a), float(b @ b)
    if sxx <= (1e-9 * max(scale, 1e-12)) ** 2 * len(a) or syy <= 0:      # the same for the whole race: says nothing
        return {"corr": None, "note": "no within-race difference"}
    by = pd.DataFrame({"d": d, "xy": a * b, "xx": a * a}).groupby("d").sum()
    n = len(by)
    v = float(((by.xy - by.xy.mean()) ** 2).sum()) * n / max(n - 1, 1)
    if n < 2 or v <= 0:
        return {"corr": round(float(a @ b) / np.sqrt(sxx * syy), 5)}
    t = float(by.xy.sum()) / np.sqrt(v)
    boot = day_bootstrap(by[["xy"]].to_numpy(), by[["xx"]].to_numpy(), N_BOOT, SEED)[:, 0] * np.sqrt(sxx / syy)
    return {"corr": round(float(a @ b) / np.sqrt(sxx * syy), 5), "90%": interval(boot), "t": round(t, 2),
            "p": float(2 * student.sf(abs(t), n - 1)), "days": int(n)}


def compare_column(a, b, race, day, y: dict[str, np.ndarray]) -> dict:
    """``a`` the earlier-knowledge value (saved, or as-of), ``b`` the stored nightly one, runner by runner."""
    from scipy.stats import rankdata
    a, b = (pd.to_numeric(pd.Series(np.asarray(v)), errors="coerce").to_numpy(float) for v in (a, b))
    a, b = np.where(np.isfinite(a), a, np.nan), np.where(np.isfinite(b), b, np.nan)
    ha, hb = np.isfinite(a), np.isfinite(b)
    either, both = ha | hb, ha & hb
    n = int(either.sum())
    res = {"runners": n, "days": int(len(np.unique(day[either]))), "both": int(both.sum()),
           "only_first": int((ha & ~hb).sum()), "only_nightly": int((hb & ~ha).sum())}
    if not n:
        return {**res, "verdict": "not read", "why": "no value on either side"}
    with np.errstate(invalid="ignore"):
        gap = np.abs(a - b)
        same = both & (gap <= TOL * np.maximum(1.0, np.abs(a)))
        exact = both & (gap <= 1e-6 * np.maximum(1.0, np.abs(a)))
    x, z = a[both], b[both]
    res["agree"] = round(float(same.sum() / n), 5)
    res["agree_1e-6"] = round(float(exact.sum() / n), 5)
    res["agree_all_rows"] = round(float((same | ~either).mean()), 5)
    sd = float(np.std(x)) if len(x) else 0.0
    if len(x) > 2:
        z1 = np.where(np.abs(x - z) <= 1e-6 * np.maximum(np.abs(x), sd), x, z)   # rounding is not a change of rank
        rx, rz = rankdata(x), rankdata(z1)
        if rx.std() > 0 and rz.std() > 0:
            res["rank_corr"] = round(float(np.corrcoef(rx, rz)[0, 1]), 5)
    res["sd"] = sd
    small = 0 < sd < SMALL_SD
    ok = same.sum() / n >= AGREE and not (small and res.get("rank_corr", 0.0) < RANK)
    if n < MIN_RUNNERS or res["days"] < MIN_DAYS:
        return {**res, "verdict": "not read", "why": f"under {MIN_RUNNERS} runners or {MIN_DAYS} days with a value"}
    if ok:
        return {**res, "verdict": "pass"}
    res["verdict"] = "fail"
    res["median_gap_where_differ"] = float(np.median(gap[both & ~same])) if (both & ~same).any() else None
    diff = np.where(both, b - a, np.nan)
    tests = {}
    if int((both & ~same).sum()) >= MIN_DIFFER:
        for k in ("won", "lengths", "nfp", "surprise"):
            if k in y:
                tests[f"value:{k}"] = predicts(diff, y[k], race, day, control=a)
        res["raw_corr_won"] = predicts(diff, y["won"], race, day).get("corr") if "won" in y else None
        res["raw_corr_lengths"] = predicts(diff, y["lengths"], race, day).get("corr") if "lengths" in y else None
    if int((ha ^ hb).sum()) >= MIN_DIFFER:
        for k in ("won", "lengths"):
            if k in y:
                tests[f"presence:{k}"] = predicts(hb.astype(float) - ha, y[k], race, day)
    res["tests"] = tests
    return res


#: the four tests that class a failed column (the other two are shown beside them)
CLASSING = ("value:won", "value:lengths", "presence:won", "presence:lengths")


def holm(p: dict) -> dict:
    """Holm's adjusted p of each key."""
    order, out, worst = sorted(p, key=p.get), {}, 0.0
    for i, k in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - i) * p[k]))
        out[k] = worst
    return out


def class_failures(cols: dict) -> None:
    """In place: each failed column 'predicts the result' (Holm over every failed column's tests of the arm, 5%), 'no
    sign of the result', or 'too few differences to say'."""
    ps = {(c, k): v["tests"][k]["p"] for c, v in cols.items() if v["verdict"] == "fail"
          for k in CLASSING if "p" in v.get("tests", {}).get(k, {})}
    adj = holm(ps)
    for c, v in cols.items():
        if v["verdict"] != "fail":
            continue
        mine = {k: adj[(c, k)] for k in CLASSING if (c, k) in adj}
        flat = [k for k in CLASSING if v.get("tests", {}).get(k, {}).get("note")]
        v["holm_p"] = min(mine.values()) if mine else None
        v["class"] = ("predicts the result" if mine and min(mine.values()) < ALPHA else
                      "no sign of the result" if mine or flat else "too few differences to say")


def compare_frames(first: pd.DataFrame, second: pd.DataFrame, y: pd.DataFrame, table: str, unsafe: set[str]) -> dict:
    """Every column of ``table`` the two frames share, joined by race and dog (the rows of ``first`` that ``second``
    and ``y`` hold)."""
    cols = own_columns(table, [c for c in first.columns if c in second.columns])
    j = first[KEY + cols].drop_duplicates(KEY).merge(second[KEY + cols].drop_duplicates(KEY), on=KEY,
                                                     suffixes=("__a", "__b")).merge(y, on=KEY)
    race, day = j.race_id.to_numpy(), j.day.astype(str).to_numpy()
    ys = {k: j[k].to_numpy(float) for k in ("won", "lengths", "nfp", "surprise") if k in j}
    return {c: {"table": table, "card_safe": is_safe(c, unsafe),
                **compare_column(j[f"{c}__a"], j[f"{c}__b"], race, day, ys)} for c in cols}


# --------------------------------------------------------------------------------------------------------------------
# Arm card
# --------------------------------------------------------------------------------------------------------------------

def data_report(d: pd.DataFrame, rows_in: int, dropped: dict, date_col: str = "day") -> dict:
    return {"rows_in": int(rows_in), "rows_out": int(len(d)), "dropped": {k: int(v) for k, v in dropped.items()},
            "duplicates": int(d.duplicated(KEY).sum()) if len(d) else 0,
            "nulls_in_key": int(d[KEY].isna().sum().sum()) if len(d) else 0,
            "races": int(d.race_id.nunique()) if len(d) else 0,
            "from": str(d[date_col].min()) if len(d) else None, "to": str(d[date_col].max()) if len(d) else None}


def card_arm(store, catalogue, code=None, tables=None, prices=True) -> dict:
    """The saved card rows against the nightly tables. ``catalogue(day)``: the recorder's greyhound catalogue of a day;
    ``code``: a ``CodeHistory`` (or anything with ``at``)."""
    from greyhound.model import load_prices
    from greyhound.stack_model import PIT_TABLES as SERVED
    tables = tuple(tables or SERVED)
    res = {"arm": "card", "tag": TAG, "tables": list(tables), "columns": {}}
    files = saved_files(store)
    res["files_found"] = len(files)
    if not len(files):
        return {**res, "note": "no data found: no saved card tables", "days": [], "data": data_report(pd.DataFrame(), 0, {})}
    lo, hi = files.day.min(), files.day.max()
    runs = read_runs(store, int(lo[:4]), hi)
    runs = runs[(runs.race_date.astype(str) >= lo) & ~runs.is_trial].reset_index(drop=True)
    by_day, saved, links, unread, rows_all, dup_all = [], [], [], [], 0, 0
    at_save: dict[str, dict] = {}
    for day, fs in files.groupby("day", sort=True):
        frames = {}
        for p in fs.path:
            try:
                f = store.get_parquet(p)
                dup_all += int(f.duplicated(KEY).sum())
                frames[p] = f.drop_duplicates(KEY)
            except Exception as e:                              # noted: a file that cannot be read is no evidence
                unread.append({"path": p, "error": str(e)[:200]})
        fs = fs[fs.path.isin(frames)]
        rows_all += sum(len(f) for f in frames.values())
        m = catalogue(date.fromisoformat(day))
        info = {"day": day, "files": int(len(fs)), "keys": sorted(fs.base.unique()),
                "first_built_utc": str(fs.built.min())[:16], "last_built_utc": str(fs.built.max())[:16],
                "races_saved": int(len({r for f in frames.values() for r in f.race_id})), "races_before_off": 0}
        by_day.append(info)
        if m is None or not len(m) or not len(fs):
            info["note"] = "no data found: no catalogue recorded" if m is None or not len(m) else "no readable file"
            continue
        card = card_runners(m)
        offs = card.drop_duplicates("race_id").set_index("race_id").off.to_dict()
        pick = latest_before_off(fs, {p: list(f.race_id.unique()) for p, f in frames.items()}, offs)
        info["races_before_off"] = len(pick)
        info["races_no_catalogue_row"] = len({r for f in frames.values() for r in f.race_id} - set(offs))
        got = [frames[p][frames[p].race_id.map(pick) == p].assign(path=p, card_day=day) for p in sorted(set(pick.values()))]
        if not got:
            continue
        got = pd.concat(got, ignore_index=True)
        lk = link_races(got, card, runs[runs.race_date.astype(str) == day])
        lk = lk.merge(got[KEY + ["path"]], on=KEY).assign(day=day)
        info["races_whole"] = int(lk[lk.status == "whole"].race_id.nunique())
        saved.append(got)
        links.append(lk)
        for p in sorted(set(pick.values())):
            at_save[p] = code.at(fs.set_index("path").built[p].to_pydatetime()) if code else {}
    res["days"], res["files_unreadable"] = by_day, unread
    if not links:
        return {**res, "note": "no data found: no saved race before its off",
                "data": data_report(pd.DataFrame(), rows_all, {"no file written before the off": rows_all})}
    lk, saved = pd.concat(links, ignore_index=True), pd.concat(saved, ignore_index=True)
    linked = lk[lk.g_dog.notna()].copy()
    linked[["g_race", "g_dog"]] = linked[["g_race", "g_dog"]].astype("int64")
    pr = load_prices(store, f"{lo[:4]}-{hi[:4]}") if prices else None
    y = outcomes(runs[runs.race_id.isin(set(linked.g_race))].reset_index(drop=True), pr)
    # the saved rows under GBGB's keys
    s = saved.drop(columns=["card_day", "_card_row"], errors="ignore").merge(
        linked[KEY + ["g_race", "g_dog", "status", "card_same"]], on=KEY)
    s = s.drop(columns=KEY).rename(columns={"g_race": "race_id", "g_dog": "dog_id"})
    unsafe = card_unsafe(tables)
    codes, seen, side = {}, set(), {}
    for t in tables:
        tab, meta = nightly(store, t, set(s.race_id))
        state = {p: code_state(at_save.get(p, {}), t, meta) for p in s.path.unique()}
        codes[t] = {"nightly_hash": meta.get("hash"), "nightly_engine": meta.get("engine"),
                    "nightly_built_utc": meta.get("built_utc"),
                    "files": {k: sum(1 for v in state.values() if v == k) for k in ("same", "differs", "unknown")}}
        ok = s[s.path.map(state) != "differs"]
        whole = ok[ok.status == "whole"]
        got = compare_frames(whole, tab, y, t, unsafe)
        res["columns"].update(got)
        seen |= set(map(tuple, whole[KEY].merge(tab[KEY].drop_duplicates(), on=KEY).to_numpy().tolist()))
        # beside the reading: every linked runner, and the whole races whose card facts were the result's
        for label, part in (("every linked runner", ok), ("whole, card facts unchanged", whole[whole.card_same])):
            c = {k: v for k, v in compare_frames(part, tab, y, t, unsafe).items() if v["card_safe"] and v.get("runners")}
            side.setdefault(label, {})[t] = {"runners": int(len(part)), "columns": len(c),
                                             "columns_99": sum(v.get("agree", 0) >= AGREE for v in c.values())}
        saved_cols, night = set(own_columns(t, s.columns)), set(own_columns(t, tab.columns))
        codes[t].update({"rows": int(len(tab)), "only_saved": sorted(saved_cols - night), "only_nightly": sorted(night - saved_cols)})
        log.info("%s: %d columns, %d rows", t, len(got), len(whole))
        del tab
        gc.collect()
    class_failures(res["columns"])
    seen = pd.DataFrame(sorted(seen), columns=KEY)
    seen = seen.merge(y[KEY + ["day"]], on=KEY, how="left")
    st = lk.groupby("status").agg(races=("race_id", "nunique"), runners=("dog_id", "size"))
    n_whole = int((lk.status == "whole").sum())
    dropped = {"another file of the same race, or none before the off": rows_all - len(lk),
               **{k: int(v) for k, v in st.runners.items() if k != "whole"},
               "whole, but no nightly row of the same code": n_whole - len(seen)}
    res.update({"data": data_report(seen, rows_all, dropped), "race_status": st.to_dict("index"), "codes": codes,
                "duplicate_rows_in_files": dup_all, "card_facts_changed_races":
                    int(lk[(lk.status == "whole") & ~lk.card_same.astype(bool)].race_id.nunique()), "beside": side})
    res["read"] = bool(res["data"]["races"] >= MIN_RACES and seen.day.nunique() >= MIN_DAYS)
    return res


# --------------------------------------------------------------------------------------------------------------------
# Arm asof
# --------------------------------------------------------------------------------------------------------------------

def asof_context(store, names, cut: str, first_year: int, trials) -> dict:
    """greyhound/pit/__main__.py's inputs for ``names``, each with nothing dated after ``cut``."""
    from greyhound.pit import core
    lag = core.raw_fetch_lag(store)
    ctx = {"fetch_lag": lag[lag.index.astype(str) <= cut], "trial_runs": trials}
    if {"market", "figs", "form"} & set(names):
        from greyhound.model import load_prices
        p = load_prices(store, f"{first_year}-{cut[:4]}")
        ctx["prices"] = None if p is None else p[p.race_date.astype(str) <= cut].reset_index(drop=True)
    if "irish" in names:
        from greyhound.pit.irish import load_context
        for k, v in load_context(store).items():
            ctx[k] = None if v is None else v[v.start_local.astype(str).str[:10] <= cut].reset_index(drop=True)
    return ctx


def asof_arm(store, cut: str, names, first_year: int = 2014, build=None) -> dict:
    """``names`` built from what was dated to ``cut`` only, against the stored tables on the cut's year."""
    from greyhound import pit
    bad = [n for n in names if n not in ASOF_TABLES]
    if bad:
        raise SystemExit(f"not tables of the as-of arm: {bad}")
    lo, trial_rows = f"{cut[:4]}-01-01", []
    runs = read_runs(store, first_year, cut, trials_out=trial_rows)
    if str(runs.race_date.max()) > cut:
        raise AssertionError("a run after the cut")
    keys = runs.loc[(runs.race_date.astype(str) >= lo) & ~runs.is_trial, KEY].drop_duplicates()
    ctx = asof_context(store, names, cut, first_year, trial_rows[0])
    built = (build or pit.build_tables)(list(names), runs, None, ctx, keep=True, cut=keys)       # no store: no write
    del ctx
    gc.collect()
    y = outcomes(runs[runs.race_date.astype(str) >= lo].reset_index(drop=True)).drop(columns="surprise")
    n_runs = len(runs)
    del runs
    gc.collect()
    res = {"arm": "asof", "tag": TAG, "cut": cut, "from": lo, "tables": list(names), "columns": {}, "codes": {},
           "runs_read": n_runs}
    unsafe = card_unsafe(names)
    for t in names:
        tab, meta = nightly(store, t, set(keys.race_id))
        same = meta.get("hash") == pit.code_hash(t) and meta.get("engine") == pit.engine_hash()
        b = built[t].drop_duplicates(KEY)
        j = b[KEY].merge(tab[KEY].drop_duplicates(), on=KEY, how="outer", indicator=True)
        d = b[KEY].merge(y[KEY + ["day"]], on=KEY, how="left")
        res["codes"][t] = {"nightly_hash": meta.get("hash"), "nightly_built_utc": meta.get("built_utc"), "same_code": same,
                           "only_asof": int((j._merge == "left_only").sum()),
                           "only_nightly": int((j._merge == "right_only").sum()),
                           "data": data_report(d, len(built[t]), {"duplicate race and dog": len(built[t]) - len(b)})}
        if not same or not len(tab):
            res["codes"][t]["note"] = "not read: the stored table is missing or was built by other code"
            continue
        res["columns"].update(compare_frames(b, tab, y, t, unsafe))
        del tab
        gc.collect()
    class_failures(res["columns"])
    return res


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def merge_asof(parts: list[dict]) -> dict | None:
    """The as-of jobs as one arm (each job's failed columns classed again over the arm)."""
    if not parts:
        return None
    if len({p["cut"] for p in parts}) != 1:
        raise SystemExit("no reading: the as-of jobs read different cuts")
    out = {**parts[0], "tables": [], "columns": {}, "codes": {}}
    for p in parts:
        if set(p["tables"]) & set(out["tables"]):
            raise SystemExit("no reading: a table in two as-of jobs")
        out["tables"] += p["tables"]
        out["columns"].update(p["columns"])
        out["codes"].update(p["codes"])
    class_failures(out["columns"])
    return out


def tally(arm: dict) -> dict:
    """The arm's card-safe columns by verdict."""
    safe = {c: v for c, v in arm["columns"].items() if v["card_safe"]}
    pick = lambda k: sorted(c for c, v in safe.items() if v["verdict"] == k)  # noqa: E731
    fail = pick("fail")
    return {"columns": len(safe), "pass": len(pick("pass")), "fail": fail, "not_read": pick("not read"),
            "predict_the_result": [c for c in fail if safe[c].get("class") == "predicts the result"],
            "too_few_to_say": [c for c in fail if safe[c].get("class") == "too few differences to say"]}


def verdict(card: dict | None, asof: dict | None) -> dict:
    """The registered rule. The card arm decides 'passed'; a column failing either arm leaves the later arms."""
    from greyhound.stack_model import PIT_TABLES as SERVED
    v: dict = {"card": tally(card) if card else None, "asof": tally(asof) if asof else None}
    read = bool(card and card.get("read"))
    got = lambda arm: {x["table"] for x in arm["columns"].values() if x["card_safe"] and x["verdict"] != "not read"}  # noqa: E731
    short = [t for t in SERVED if read and t not in got(card)]
    gone = [t for t in ASOF_TABLES if asof and t not in got(asof)]
    fails = set(v["card"]["fail"] if read else []) | set(v["asof"]["fail"] if asof else [])
    v.update({"card_arm_read": read, "served_tables_not_read": short, "asof_tables_not_read": gone,
              "leave_later_arms": sorted(fails),
              # too few runners with a value on either arm that could read them: neither cleared nor failed
              "columns_not_read": sorted((set(v["card"]["not_read"] if read else []) | set(v["asof"]["not_read"] if asof else []))
                                         - fails),
              "outcome": ("no reading" if not read or asof is None or short or gone else "failed" if fails else "passed"),
              "look_ahead_signs": sorted(set(v["card"]["predict_the_result"] if read else [])
                                         | set(v["asof"]["predict_the_result"] if asof else []))})
    if fails and v["outcome"] == "no reading":
        v["outcome"] = "failed"                          # a failed column fails the test whatever is still unread
    return v


def _failed_rows(arm: dict) -> list[str]:
    md = ["| Column | Table | Agree | Rank corr | Runners | Only first / only nightly | With winning | With lengths | "
          "With won less BSP | Holm p | Class |", "|---|---|---|---|---|---|---|---|---|---|---|"]

    def cell(v, k):
        x = v.get("tests", {}).get(k) or {}
        return "" if x.get("corr") is None else f"{x['corr']:+.4f} ({x.get('t', 'no t')})"
    rows = sorted((c for c, v in arm["columns"].items() if v["verdict"] == "fail" and v["card_safe"]),
                  key=lambda c: (arm["columns"][c].get("holm_p") is None, arm["columns"][c].get("holm_p") or 0,
                                 arm["columns"][c]["agree"]))
    for c in rows:
        v = arm["columns"][c]
        p = v.get("holm_p")
        md.append(f"| {c} | {v['table']} | {v['agree']:.4f} | {v.get('rank_corr', '')} | {v['runners']:,} | "
                  f"{v['only_first']} / {v['only_nightly']} | {cell(v, 'value:won')} | {cell(v, 'value:lengths')} | "
                  f"{cell(v, 'value:surprise')} | {'' if p is None else f'{p:.4f}'} | {v['class']} |")
    return md if rows else ["No card-safe column failed."]


def _by_table(arm: dict) -> list[str]:
    md = ["| Table | Card-safe columns | Pass | Fail | Not read | Lowest agreement |", "|---|---|---|---|---|---|"]
    for t in arm["tables"]:
        c = {k: v for k, v in arm["columns"].items() if v["table"] == t and v["card_safe"]}
        n = lambda k: sum(v["verdict"] == k for v in c.values())  # noqa: E731
        a = [(v["agree"], k) for k, v in c.items() if "agree" in v and v["verdict"] != "not read"]
        low = f"{min(a)[0]:.4f} ({min(a)[1]})" if a else "no data found"
        md.append(f"| {t} | {len(c)} | {n('pass')} | {n('fail')} | {n('not read')} | {low} |")
    return md


def _data_line(d: dict) -> str:
    drop = "; ".join(f"{k} {v:,}" for k, v in d["dropped"].items() if v) or "none"
    return (f"Rows in {d['rows_in']:,}, out {d['rows_out']:,} ({d['races']:,} races, {d['from']} to {d['to']}). Dropped: "
            f"{drop}. Duplicates {d['duplicates']}, nulls in the key {d['nulls_in_key']}.")


def markdown(res: dict) -> str:
    v, card, asof = res["verdict"], res.get("card"), res.get("asof")
    md = [f"## The point-in-time tables before and after the race ({TAG})", "",
          f"**{v['outcome'].capitalize()}** under the registered rule. {len(v['leave_later_arms'])} card-safe columns leave "
          f"the later arms; the difference of {len(v['look_ahead_signs'])} of them predicts the result "
          "(look-ahead, fresher history than the card had, or the same history weighed by other fitted constants).", ""]
    if v["leave_later_arms"]:
        md += ["Leave: " + ", ".join(v["leave_later_arms"]) + ".", ""]
    if v["columns_not_read"]:
        md += [f"Not read in an arm (too few runners with a value; neither cleared nor failed): "
               f"{', '.join(v['columns_not_read'])}.", ""]
    if v["served_tables_not_read"] or v["asof_tables_not_read"]:
        md += [f"Tables not read: card arm {v['served_tables_not_read']}, as-of arm {v['asof_tables_not_read']}.", ""]
    md += ["### Card arm: the rows saved before the race against tonight's", ""]
    if not card:
        md += ["No data found: the card arm did not run.", ""]
    else:
        if card.get("note"):
            md += [card["note"], ""]
        md += [_data_line(card["data"]), ""]
        if not v["card_arm_read"]:
            md += [f"Not read: under {MIN_RACES} races or {MIN_DAYS} days.", ""]
        if card.get("race_status"):
            md += ["Races by link: " + "; ".join(f"{k} {x['races']} ({x['runners']} runners)" for k, x in
                                                 card["race_status"].items())
                   + f". Whole races whose trap, class or distance changed: {card['card_facts_changed_races']}.", ""]
        if card.get("codes"):
            n = {k: sum(c["files"][k] for c in card["codes"].values()) for k in ("same", "differs", "unknown")}
            md += [f"Table code at the save against the nightly's (file and table pairs): same {n['same']}, differs "
                   f"{n['differs']} (left out), not known {n['unknown']} (kept).", ""]
        md += _by_table(card) + ["", "#### Failed columns (correlation of the difference with the result, t by day)", ""]
        md += _failed_rows(card) + ["", "#### The days held", "",
                                    "| Day | Files | First built (UTC) | Last built (UTC) | Races saved | Before the off | Whole |",
                                    "|---|---|---|---|---|---|---|"]
        md += [f"| {d['day']} | {d['files']} | {d['first_built_utc']} | {d['last_built_utc']} | {d['races_saved']} | "
               f"{d['races_before_off']} | {d.get('races_whole', d.get('note', 0))} |" for d in card["days"]]
        for label, x in (card.get("beside") or {}).items():
            a, b = sum(t["columns_99"] for t in x.values()), sum(t["columns"] for t in x.values())
            md += ["", f"Beside the reading, {label}: {a} of {b} card-safe columns agree on at least 99% of "
                       f"{max((t['runners'] for t in x.values()), default=0):,} runners."]
        md += [""]
    md += ["### As-of arm: built to the cut day against tonight's", ""]
    if not asof:
        md += ["No data found: the as-of arm did not run.", ""]
    else:
        n = sum(1 for x in asof["columns"].values() if x["card_safe"] and x.get("agree_1e-6") == 1.0)
        md += [f"Cut {asof['cut']}, rows from {asof['from']}, {asof['runs_read']:,} runs read. {n} of "
               f"{v['asof']['columns']} card-safe columns are the same on every runner within 1e-6.", ""]
        for t, c in asof["codes"].items():
            if c.get("note") or c["only_asof"] or c["only_nightly"]:
                md.append(f"- {t}: {c.get('note', '')} rows only as-of {c['only_asof']}, only nightly {c['only_nightly']}")
        first = next(iter(asof["codes"].values()), None)
        md += ["", (f"The first table's rows. {_data_line(first['data'])}" if first else ""), ""]
        md += _by_table(asof) + ["", "#### Failed columns", ""] + _failed_rows(asof) + [""]
    md += ["The as-of arm cannot see a GBGB field rewritten after the race (both sides read today's files). The tables not "
           "served (no card save) rest on the as-of arm alone; seq rests on the card arm alone.",
           f"Source: s3 sources/greyhound/live/card_tables, sources/greyhound/pit2, sources/gbgb; made {res['made_utc']}."]
    return "\n".join(md) + "\n"


def write_report(card: dict | None, asof: dict | None, out: Path) -> dict:
    res = {"tag": TAG, "made_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "rule": {"agree": AGREE, "tolerance": TOL, "rank": RANK, "small_sd": SMALL_SD, "min_runners": MIN_RUNNERS,
                    "min_days": MIN_DAYS, "min_races": MIN_RACES}, "verdict": verdict(card, asof), "card": card, "asof": asof}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return res


def read(folder: Path, out: Path) -> dict:
    cards = [json.loads(p.read_text()) for p in sorted(Path(folder).rglob("card.json"))]
    parts = [json.loads(p.read_text()) for p in sorted(Path(folder).rglob("asof_*.json"))]
    if len(cards) > 1:
        raise SystemExit("no reading: more than one card arm")
    if not cards and not parts:
        raise SystemExit(f"no data found: no arm under {folder}")
    return write_report(cards[0] if cards else None, merge_asof(parts), out)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--card", action="store_true", help="the saved card rows against the nightly tables")
    ap.add_argument("--asof", default=None, help="a cut day (YYYY-MM-DD): --tables built to it against the nightly tables")
    ap.add_argument("--tables", default="", help="the as-of arm's tables, comma-separated (default all)")
    ap.add_argument("--plan", type=int, default=None, help="print the as-of tables as at most N groups (JSON), one a job")
    ap.add_argument("--read", default=None, help="the folder holding every arm's file: the one reading")
    ap.add_argument("--branch", default=BRANCH, help="the branch the price jobs ran on (git, for the code at a save)")
    ap.add_argument("--root", default=None, help="a local store (default S3), read only")
    ap.add_argument("--out", default="out/pit_card_check")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.read:
        read(Path(a.read), out)
        return 0
    store = ReadOnlyStore(root=a.root)
    if a.plan:
        from greyhound import pit
        groups = pit.build_groups(ASOF_TABLES, a.plan, pit.stored_seconds(store, ASOF_TABLES))
        print(json.dumps([",".join(g) for g in groups]))
        return 0
    if a.card == bool(a.asof):
        ap.error("one of --card, --asof, --plan or --read")
    out.mkdir(parents=True, exist_ok=True)
    if a.card:
        from betfair_recorder import _read_day_csv
        from greyhound.stack_model import PIT_TABLES as SERVED
        arm = card_arm(store, lambda d: _read_day_csv(d, "markets_greyhound.csv"), CodeHistory(SERVED, a.branch))
        (out / "card.json").write_text(json.dumps(arm, indent=1, default=str))
        write_report(arm, None, out / "card_alone")
        return 0
    cut = date.fromisoformat(a.asof).isoformat()
    names = [t for t in a.tables.split(",") if t] or list(ASOF_TABLES)
    arm = asof_arm(store, cut, names)
    (out / f"asof_{names[0]}.json").write_text(json.dumps(arm, indent=1, default=str))
    print("\n".join(_by_table(arm) + [""] + _failed_rows(arm)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

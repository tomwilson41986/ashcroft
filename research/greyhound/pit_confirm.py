"""The point-in-time residual confirmed on days it has not been read on, 1 Oct to 23 Dec 2026 (ledger
greyhound-pit-confirm-1224; reports/greyhound_approach_review_1224/critique.md, test 3).

The residual batch (research/greyhound/residual_batch.py, greyhound-residual-batch-1217) gave the point-in-time tables
(greyhound/pit) +0.002545 a race over the live residual's recipe on 2024 to September 2026. This reads the same recipe
(sp_offset.PARAMS, winner-only race softmax on the BSP's log chance, early-stopped on the last tenth of the fit days, the
mean of seeds 1-20) fitted once on every race before 1 Oct 2026 and scored on 1 Oct to 23 Dec 2026. The arms:

- ``current``: the recipe as it stands (the engine's card-safe features less residual_strategies.DROP_FEATURES);
- ``pit24`` (primary): the 24 tables the live price model serves (greyhound/stack_model.py ``PIT_TABLES``) added: the
  only arm a card can be built for today;
- ``pit37``: the batch's 37 nightly tables added;
- ``placebo``: ``pit24``'s columns dealt at random among the runners of each race (sp_offset ``_deal_within``, one deal of
  the whole row, fit and test alike): the same columns with nothing a dog's own row says. It must not gain.

**The rows.** The fast-loop cache stops at 6 Dec 2026 (cache 296fa691e4b2, built by greyhound-fastloop.yml run
47792845343) and the monthly refit reads it, so it is never rebuilt here. ``--build`` runs the same builder
(``fastloop.build_cache``) through sp_offset_challenger's ``Overlay`` (every write held in memory) to 23 Dec with the
same feature code (the hash is recorded and checked), and writes one snapshot under ``PREFIX``/<run>/ and nowhere else
(``OnlyUnder`` refuses any other key): the rows with their outcomes, the engine's columns, and each table's columns as
the nightly build left them at that hour. Every arm then reads the same rows and the same tables, whatever the nightly
builds do meanwhile. The snapshot goes to S3 and not to a run's artifact because the repository is public.

**The build refuses** (no reading, not a fail): a table built by other engine or table code than this, or not reaching
23 Dec; a price table that does not reach 23 Dec, or under half of that day's races wholly priced; a GBGB day left out.

**The reading** (``--read``, once), each arm against ``current`` race by race, 90% intervals from 10,000 draws of the
days (seed 0, the same draws for every statistic):

1. the winner's log-loss gain a race over the BSP (the rule reads this alone);
2. beside it, the outcome beyond the winner: the squared error a race of the race-centred beaten lengths (the engine's
   ``lbw``, race mean less the dog's: parity's ``lbsc``) and of the normalised finishing position (parity's ``nfpz``,
   race-centred), each predicted as a slope times the race-centred logit; the slope is fitted on the BSP's logit alone
   over 1 Jan 2024 to 30 Sep 2026 and shared by every arm;
3. the place log-loss on races whose whole place market paid exactly 2 places, the second place drawn with the chance
   to the power ``lam`` (Harville is 1), ``lam`` fitted on the BSP alone over the same earlier days, shared by every arm;
4. 12 Nov 2026 on by itself (the tables were chosen on data to 11 Nov 2026), and 1 Oct to 11 Nov, both descriptive;
5. the gain importance of every feature, summed by table; the lay_bottom10 picks at the SP, descriptive.

**The rule** ``pit24_confirmed``: the 90% lower bound of (1), pit24 less current, over 1 Oct to 23 Dec, is above 0 AND the
placebo shows no gain: the 90% lower bound of the placebo less current is not above 0. A pass changes nothing live.

    python -m research.greyhound.pit_confirm --build --run 123 --out out/study
    python -m research.greyhound.pit_confirm --fit --arm pit24 --seeds 1-10 --run 123 --out out/arms
    python -m research.greyhound.pit_confirm --read arms --run 123 --out out/study
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_batch as rb
from research.greyhound import residual_strategies as rs
from research.greyhound import sp_offset as so
from research.greyhound import sp_offset_challenger as ch

log = logging.getLogger(__name__)

TAG = "greyhound-pit-confirm-1224"
PREFIX = "greyhound/research/pit_confirm"               # the only keys this module may write
ARMS = ("current", "pit24", "pit37", "placebo")
PRIMARY = "pit24"
TEST_FROM, TEST_TO = "2026-10-01", "2026-12-23"
LATE_FROM = "2026-11-12"                                # the tables were chosen on data to 11 Nov 2026
EARLIER_FROM = "2024-01-01"                             # the earlier folds: the discount and the slopes, to TEST_FROM
SEEDS = rb.SEEDS
DEAL_SEED = 11                                          # sp_offset's second placebo
LAM_RANGE = (0.3, 1.5)
THIN = 0.5                                              # a day with a smaller share of its races wholly priced is thin
#: columns the point-in-time check (critique.md, test 1) failed: left out of every arm. Filled in before the one run, with
#: a ledger amendment naming them, or left empty; never after a reading
# the card check's failures (greyhound-pit-card-check-1224, run 51626754269), named before this test's run
DROP_COLUMNS: tuple[str, ...] = (
    "br_dam_ae", "br_dam_band_vs_all", "br_dam_esr", "br_dam_fsr", "br_dam_gsr", "br_dam_runs", "br_sire_ae",
    "br_sire_band_vs_all", "br_sire_esr", "br_sire_fsr", "br_sire_gsr", "br_sire_runs", "fm_age_drift",
    "ie_fig_vs", "ie_sec_mean3", "ka_esr_mean", "ka_fsr_mean", "ka_gsr_gap", "ka_gsr_mean", "ka_gsr_vs_par",
    "lf_age_days", "lf_bitch", "op_real", "op_surplus", "tq_fig_best3", "tq_fig_last", "tq_fig_mean3", "tq_gap",
    "tq_gap_last", "tq_lvl", "tq_lvl_vs_field", "tq_sess_last", "xt_pace_shape", "xt_run", "xt_run_adj",
    "xt_run_gap", "xt_run_time", "xt_run_vs_field", "xt_sec", "xt_sec_adj", "xt_sec_clear", "xt_sec_gap",
    "xt_sec_lead", "xt_sec_time", "xt_sec_vs_field", "xt_sec_vs_in", "xt_sec_vs_out", "xt_tot", "xt_tot_adj",
    "xt_tot_gap", "xt_tot_lshare", "xt_tot_share", "xt_tot_time", "xt_tot_vs_field",
)
KEY = ["race_id", "dog_id"]
WINDOWS = {"whole": (TEST_FROM, TEST_TO), "to_11_nov": (TEST_FROM, "2026-11-11"), "from_12_nov": (LATE_FROM, TEST_TO)}
ENGINE = "engine"                                       # the importance table's name for the current recipe's features


def pit24() -> tuple[str, ...]:
    """The served tables (greyhound/stack_model.py)."""
    from greyhound.stack_model import PIT_TABLES
    return tuple(PIT_TABLES)


def arm_tables(arm: str) -> tuple[str, ...]:
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}: {ARMS}")
    served = set(pit24())
    if arm == "current":
        return ()
    # the batch's order for every arm, so the same column stands in the same place
    return rb.PIT_TABLES if arm == "pit37" else tuple(t for t in rb.PIT_TABLES if t in served)


# --------------------------------------------------------------------------------------------------------------------
# The store: read anything, write under the run's own prefix only
# --------------------------------------------------------------------------------------------------------------------

def run_prefix(run: str) -> str:
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,40}", str(run or "")):
        raise SystemExit("--run: letters, digits, - and _ only (at most 40)")
    return f"{PREFIX}/{run}"


class OnlyUnder(ch._Parquet):
    """Reads through to ``base``; refuses a write to any key not under ``prefix``."""

    def __init__(self, base, prefix: str):
        self.base, self.prefix = base, prefix.rstrip("/") + "/"

    def get(self, k: str):
        return self.base.get(k)

    def put(self, k: str, data: bytes) -> None:
        if not k.startswith(self.prefix) or ".." in k:
            raise PermissionError(f"refused: {k} is not under {self.prefix}")
        self.base.put(k, data)

    def listing(self, prefix: str) -> dict[str, int]:
        return self.base.listing(prefix)


# --------------------------------------------------------------------------------------------------------------------
# The build
# --------------------------------------------------------------------------------------------------------------------

def table_faults(store, tables=rb.PIT_TABLES, last: str = TEST_TO) -> tuple[list[str], dict]:
    """Why a stored table may not be read (none: an empty list) and each table's own record: built by this engine code
    and this table code, and reaching ``last``. Unlike fastloop ``_stale_tables`` an unreadable meta is a fault."""
    from greyhound import fastloop as fl
    from greyhound import pit
    faults, notes, engine = [], {}, fl.code_hash()
    for t in tables:
        raw = store.get(f"{pit.STORE_PREFIX}/{t}.meta.json")
        if not raw:
            faults.append(f"{t}: no stored table")
            continue
        m = json.loads(raw)
        notes[t] = {k: m.get(k) for k in ("built_utc", "hash", "engine", "from", "to", "rows")}
        if m.get("engine") != engine:
            faults.append(f"{t}: built by engine {m.get('engine')}, this is {engine}")
        if m.get("hash") != pit.code_hash(t):
            faults.append(f"{t}: built by other table code")
        if str(m.get("to")) < last:
            faults.append(f"{t}: ends {m.get('to')}, before {last}")
    return faults, notes


def outcomes(runs: pd.DataFrame) -> pd.DataFrame:
    """Each run's outcome beyond the winner, a label and never a feature: the race-centred beaten lengths ``lbsc`` and
    the normalised finishing position ``nfpz`` (greyhound/parity.py ``per_run``'s own two formulas on the engine's
    per-run figures)."""
    from greyhound.pit import core
    f = core.per_run_figures(runs)
    n = f.field.astype(float)
    m = n.where(n > 1)
    nfpz = (n + 1 - 2 * f.position) / (3 * np.sqrt((n + 1) / (3 * (m - 1))) * (m - 1))
    lbsc = f.lbw.groupby(f.race_id).transform("mean") - f.lbw
    out = f[KEY].assign(lbsc=lbsc.astype(float), nfpz=nfpz.astype(float))
    return out.drop_duplicates(KEY, keep="last").reset_index(drop=True)


def study_frame(df: pd.DataFrame, last: str = TEST_TO) -> tuple[pd.DataFrame, dict]:
    """The study's rows (sp_offset ``study_rows``: wholly priced, no twin-touched race) to ``last``, and the data
    report: rows in, out and dropped with the reason, duplicates, nulls, dates, each test day's priced share."""
    if "day" not in df:
        df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    priced = df.bsp_p_norm.notna().to_numpy()
    upto = (df.day <= last).to_numpy()
    keep, _ = so.study_rows(df, True)
    dup = df.duplicated(KEY, keep=False).groupby(df.race_id).transform("any").to_numpy()    # a dog twice in one race
    d = df[keep & upto & ~dup]
    if (np.diff(pd.factorize(d.race_id)[0]) < 0).any() or (d.day.to_numpy()[1:] < d.day.to_numpy()[:-1]).any():
        raise SystemExit("no reading: rows not grouped by race in day order")
    test = df[(df.day >= TEST_FROM).to_numpy() & upto]
    by = pd.DataFrame({"day": test.day, "race_id": test.race_id, "p": test.bsp_p_norm.notna()}).groupby(
        ["day", "race_id"]).p.all().groupby(level=0).agg(["size", "sum"])
    days = {k: {"races": int(v["size"]), "wholly_priced": int(v["sum"])} for k, v in by.iterrows()}
    every = [f"{x:%Y-%m-%d}" for x in pd.date_range(TEST_FROM, last)]
    won = d.won.groupby(d.race_id).sum()
    rep = {"rows_in": int(len(df)), "rows_out": int(len(d)), "races_out": int(d.race_id.nunique()),
           "dropped": {"after_the_last_day": int((~upto).sum()), "race_not_wholly_priced": int((upto & ~priced).sum()),
                       "race_touched_by_a_twin_or_short_gap": int((upto & priced & ~keep).sum()),
                       "race_with_a_dog_twice": int((upto & keep & dup).sum())},
           "duplicates_race_dog": int(d.duplicated(KEY).sum()), "from": str(d.day.min()), "to": str(d.day.max()),
           "nulls": {c: int(d[c].isna().sum()) for c in ("race_id", "dog_id", "trap", "won", "position", "bsp",
                                                          "bsp_p_norm") if c in d},
           "races_without_a_winner": int((won == 0).sum()), "races_with_a_dead_heat": int((won > 1).sum()),
           "test_days": days, "test_days_without_a_race": [x for x in every if x not in days],
           "test_days_thin": [k for k, v in days.items() if v["wholly_priced"] < THIN * v["races"]]}
    return d, rep


def shared_check(store, mine: pd.DataFrame, feats: list[str], cmeta: dict) -> dict:
    """This build against the shared cache (built to an earlier day) on the test days both hold: a feature that agrees
    read nothing from the later days (cut_check ``compare``). Descriptive; every arm reads the same columns."""
    import pyarrow.parquet as pq
    from greyhound import fastloop as fl
    from research.greyhound.cut_check import compare
    raw = store.get(f"{fl.CACHE_PREFIX}/{cmeta['hash']}/features.parquet")
    meta = fl.cache_meta(store)
    if raw is None or meta is None:
        return {"note": "no data found: no shared cache for this code"}
    parts, want = [], KEY + [f for f in feats if f in mine.columns]
    for b in pq.ParquetFile(io.BytesIO(raw)).iter_batches(batch_size=65536, columns=want + ["t"]):
        x = b.to_pandas()
        x = x[(pd.to_datetime(x.t) >= TEST_FROM).to_numpy()]
        if len(x):
            parts.append(x[want])
    if not parts:
        return {"note": "no data found: the shared cache holds no test day"}
    r = compare(pd.concat(parts, ignore_index=True), mine, want[2:])
    r["differ"] = dict(list(r["differ"].items())[:60])
    return {"shared_last_day": meta.get("last_day"), **r}


def write_tables(st, d_key: pd.DataFrame, base_cols, cmeta: dict, store, tables=rb.PIT_TABLES, load=None) -> dict:
    """Each table's card-safe columns on the study's rows (residual_batch ``attach_pit``), one stored file a table in
    the rows' order; a column the engine's frame or an earlier table already holds is left out, as in the batch."""
    seen, cols, notes = set(base_cols), {}, {"tables": {}, "collisions": [], "card_unsafe_left_out": [],
                                                 "failed_the_point_in_time_check": []}
    for t in tables:
        light = d_key[KEY].reset_index(drop=True)
        got, n = rb.attach_pit(light, (t,), cmeta, store, load)
        clash = [c for c in got if c in seen]
        failed = [c for c in got if c in DROP_COLUMNS]
        cols[t] = [c for c in got if c not in seen and c not in failed]
        seen |= set(cols[t])
        # the share of runners with any value, before the test and in it: a table missing test days says so here
        some = light[cols[t]].notna().any(axis=1).to_numpy() if cols[t] else np.zeros(len(light), bool)
        test = (d_key.day >= TEST_FROM).to_numpy()
        share = lambda k: round(float(some[k].mean()), 4) if k.any() else None
        notes["tables"][t] = {**n["tables"][t], "columns": len(cols[t]), "runners_with_a_value": {
            "before": share((d_key.day >= EARLIER_FROM).to_numpy() & ~test), "test": share(test)}}
        notes["collisions"] += clash
        notes["failed_the_point_in_time_check"] += failed
        notes["card_unsafe_left_out"] += n["card_unsafe_left_out"]
        st.put_parquet(f"{st.prefix}pit_{t}.parquet", light[cols[t]])
        del light
        gc.collect()
    return {"columns": cols, "notes": notes}


def build(store, run: str) -> dict:
    """The snapshot every arm reads (module docstring). A run's snapshot is built once: a second call reads it."""
    from greyhound import fastloop as fl
    from greyhound.model import load_prices
    from greyhound.track import runs_through
    st = OnlyUnder(store, run_prefix(run))
    held = st.get(f"{st.prefix}meta.json")
    if held:
        log.info("run %s already built: not built again", run)
        return json.loads(held)
    faults, tabs = table_faults(store)
    if faults:
        raise SystemExit("no reading: " + "; ".join(faults))
    year = TEST_TO[:4]
    p = load_prices(store, f"{year}-{year}")
    ends = None if p is None else str(p.race_date.astype(str).max())
    if ends is None or ends < TEST_TO:
        raise SystemExit(f"no reading yet: the GB win price files end {ends}, before {TEST_TO}: run again once "
                         "source-data.yml has built that day's file (nightly, 03:20 UTC)")
    del p
    last = date.fromisoformat(TEST_TO)
    with ch.gbgb_outage_tolerant(store) as (tolerant, missed):
        ov = ch.Overlay(tolerant)                       # nothing of the build reaches the store
        y = outcomes(runs_through(ov, last, first_year=int(EARLIER_FROM[:4])))
        gc.collect()
        fl.build_cache(ov, last)
        df, cmeta = fl.load_cache(ov)
        ov.mem.clear()
    if any(m.get("used") == "left out" for m in missed):
        raise SystemExit(f"no reading: GBGB days left out of the build: {missed}")
    gc.collect()
    feats = rb.base_features(df, cmeta)
    d, rep = study_frame(df)
    del df
    gc.collect()
    if rep["to"] != TEST_TO or TEST_TO in rep["test_days_thin"]:
        raise SystemExit(f"no reading yet: the wholly priced races end {rep['to']} (thin days {rep['test_days_thin']})")
    rows = d[[c for c in rb.KEEP_COLS if c in d.columns]].reset_index(drop=True)
    rows = rows.merge(y, on=KEY, how="left")            # one row a race and dog on each side
    if len(rows) != len(d):
        raise SystemExit("no reading: the outcomes' join changed the rows")
    late = (rows.day >= EARLIER_FROM).to_numpy()
    rep["outcomes_null_from_2024"] = {c: int(rows[c][late].isna().sum()) for c in ("lbsc", "nfpz")}
    st.put_parquet(f"{st.prefix}rows.parquet", rows)
    st.put_parquet(f"{st.prefix}base.parquet", d[feats].astype(np.float32).reset_index(drop=True))
    mine = d.loc[(d.day >= TEST_FROM).to_numpy(), KEY + feats].copy()
    base_cols = list(d.columns)
    del d
    gc.collect()
    agree = shared_check(store, mine, feats, cmeta)
    del mine
    gc.collect()
    t = write_tables(st, rows, base_cols, cmeta, store)
    faults, after = table_faults(store)
    if faults:
        raise SystemExit("no reading: a table changed during the build: " + "; ".join(faults))
    meta = {"tag": TAG, "run": str(run), "hash": cmeta["hash"], "last_day": cmeta["last_day"],
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data": rep,
            "base_columns": feats, "pit_columns": t["columns"], "pit_notes": t["notes"], "pit_tables": tabs,
            "pit_tables_rebuilt_during_the_build": sorted(k for k in tabs if tabs[k] != after[k]),
            "gbgb_from_the_stored_copy": missed, "against_the_shared_cache": agree}
    st.put(f"{st.prefix}meta.json", json.dumps(meta, indent=1, default=str).encode())      # last: the snapshot is whole
    return meta


def data_markdown(meta: dict) -> str:
    r = meta["data"]
    n = sum(v["wholly_priced"] for v in r["test_days"].values())
    a = meta["against_the_shared_cache"]
    md = [f"### The data (run {meta['run']}, engine {meta['hash']}, to {meta['last_day']})", "",
          f"- Runners in the build: {r['rows_in']:,}; read: {r['rows_out']:,} in {r['races_out']:,} races, {r['from']} to "
          f"{r['to']}. Dropped: " + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in r["dropped"].items()) + ".",
          f"- Duplicates by race and dog: {r['duplicates_race_dog']}. Nulls: {json.dumps(r['nulls'])}. Races without a "
          f"winner {r['races_without_a_winner']}, with a dead heat {r['races_with_a_dead_heat']}. Null outcomes from "
          f"2024: {json.dumps(r['outcomes_null_from_2024'])}.",
          f"- Test days: {len(r['test_days'])} with a race, {n:,} wholly priced races (before the twin filter); days "
          f"without a race: {r['test_days_without_a_race'] or 'none'}; thin days (under half wholly priced): "
          f"{r['test_days_thin'] or 'none'}.",
          f"- Point-in-time columns: {sum(len(v) for v in meta['pit_columns'].values())} from {len(meta['pit_columns'])} "
          f"tables; collisions {meta['pit_notes']['collisions'] or 'none'}; card-unsafe left out "
          f"{len(meta['pit_notes']['card_unsafe_left_out'])}; failed the point-in-time check and left out "
          f"{meta['pit_notes']['failed_the_point_in_time_check'] or 'none'}; tables rebuilt during the build: "
          f"{meta['pit_tables_rebuilt_during_the_build'] or 'none'}.",
          "- Runners with a value, 2024 to September against the test days, by table: " + ", ".join(
              f"{k} {v['runners_with_a_value']['before']}/{v['runners_with_a_value']['test']}"
              for k, v in meta["pit_notes"]["tables"].items()) + ".",
          "- GBGB days read from the stored copy (races held, the weekday's usual): " + (", ".join(
              f"{m['day']} ({m.get('races')}, {m.get('usual_races')})" for m in meta["gbgb_from_the_stored_copy"])
              or "none") + "."]
    if "features" in a:
        least = ", ".join(f"{k} {v['agree']}" for k, v in list(a["differ"].items())[:8]) or "none"
        md.append(f"- Against the shared cache (to {a['shared_last_day']}): {a['runners_compared']:,} test runners, "
                  f"{a['agree_all']} of {a['features']} engine features agree on every runner, {a['agree_99']} on 99%. "
                  f"Least agreed: {least}.")
    else:
        md.append(f"- Against the shared cache: {a.get('note')}.")
    return "\n".join(md)


# --------------------------------------------------------------------------------------------------------------------
# The fits
# --------------------------------------------------------------------------------------------------------------------

def _fill(A: np.ndarray, at: int, raw: bytes, cols: list[str], n: int, order: np.ndarray | None = None) -> int:
    """A stored file's columns into ``A`` from column ``at`` (its first ``n`` rows, dealt by ``order`` when given)."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(io.BytesIO(raw))
    for k in range(0, len(cols), 32):
        t = f.read(columns=cols[k:k + 32])
        for c in cols[k:k + 32]:
            v = t.column(c).to_numpy()[:n]
            A[:, at] = v if order is None else v[order]
            at += 1
        del t
    return at


def matrix(st, meta: dict, arm: str, m: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """The arm's inputs on the rows ``m`` (float32), the columns' names and the table each comes from."""
    tables = arm_tables(arm)
    names, source = list(meta["base_columns"]), [ENGINE] * len(meta["base_columns"])
    for t in tables:
        names += meta["pit_columns"][t]
        source += [t] * len(meta["pit_columns"][t])
    A = np.empty((len(m), len(names)), dtype=np.float32)
    at = _fill(A, 0, st.get(f"{st.prefix}base.parquet"), list(meta["base_columns"]), len(m))
    # the placebo: one deal of each race's rows, for every table's columns together
    order = so._deal_within(pd.factorize(m.race_id)[0], np.random.default_rng(DEAL_SEED)) if arm == "placebo" else None
    for t in tables:
        at = _fill(A, at, st.get(f"{st.prefix}pit_{t}.parquet"), list(meta["pit_columns"][t]), len(m), order)
    if at != len(names):
        raise RuntimeError(f"{at} columns filled of {len(names)}")
    return A, names, source


def fit_seeds(A: np.ndarray, m: pd.DataFrame, seeds, test_from: str = TEST_FROM, test_to: str = TEST_TO,
              params: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    """residual_batch ``run_fold``'s fit, seed by seed, keeping each seed's raw score so that jobs can share an arm:
    fitted before ``test_from`` (its last tenth of days for early stopping). Returns the test runners' scores and the
    early-stopping runners' (``f_<seed>``), each feature's gain a seed, and the notes."""
    day = m.day.to_numpy().astype(str)
    race = pd.factorize(m.race_id)[0]
    if (day[1:] < day[:-1]).any() or (np.diff(race) < 0).any():
        raise ValueError("rows are not grouped by race in day order")
    n_fit = int(np.searchsorted(day, test_from))
    n_end = int(np.searchsorted(day, test_to, side="right"))
    if not n_fit or n_end == n_fit:
        raise SystemExit("no data found: no fit or test rows")
    days = np.unique(day[:n_fit])
    cut = days[int(len(days) * 0.9)]
    n_tr = int(np.searchsorted(day, cut))
    tr, es, te = slice(0, n_tr), slice(n_tr, n_fit), slice(n_fit, n_end)       # days in order: views, no copy
    won = m.won.to_numpy(float)
    base = np.log(np.clip(m.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    test, stop = m.iloc[te][KEY].reset_index(drop=True), m.iloc[es][KEY].reset_index(drop=True)
    gains, rounds = [], []
    for sd in seeds:
        b = rb.fit_one("win", A[tr], won[tr], race[tr], base[tr], None, A[es], won[es], race[es], base[es], None,
                       dict(params or so.PARAMS, seed=int(sd)))
        test[f"f_{sd}"] = b.predict(A[te], num_iteration=b.best_iteration, raw_score=True)
        stop[f"f_{sd}"] = b.predict(A[es], num_iteration=b.best_iteration, raw_score=True)
        gains.append(b.feature_importance("gain", iteration=b.best_iteration))
        rounds.append(int(b.best_iteration or 0))
        log.info("seed %s: %s rounds", sd, rounds[-1])
        del b
        gc.collect()
    notes = {"test": [test_from, test_to], "fit_rows": n_fit, "fit_from": str(day[0]), "fit_to": str(day[n_fit - 1]),
             "es_from": str(cut), "test_rows": int(n_end - n_fit), "test_races": int(test.race_id.nunique()),
             "seeds": [int(s) for s in seeds], "rounds_by_seed": rounds}
    return test, stop, np.asarray(gains, float), notes


def parse_seeds(text: str) -> tuple[int, ...]:
    got = re.fullmatch(r"(\d{1,2})-(\d{1,2})", text or "")
    if not got or not 1 <= int(got[1]) <= int(got[2]) <= max(SEEDS):
        raise SystemExit(f"--seeds: a-b within 1-{max(SEEDS)}")
    return tuple(range(int(got[1]), int(got[2]) + 1))


def fit_arm(store, run: str, arm: str, seeds, out: Path) -> int:
    from greyhound import fastloop as fl
    st = OnlyUnder(store, run_prefix(run))
    raw = st.get(f"{st.prefix}meta.json")
    if not raw:
        raise SystemExit(f"no data found: no snapshot of run {run} (--build)")
    meta = json.loads(raw)
    if meta["hash"] != fl.code_hash():
        raise SystemExit(f"no reading: the snapshot is engine {meta['hash']}, this code {fl.code_hash()}")
    m = st.get_parquet(f"{st.prefix}rows.parquet")
    A, names, source = matrix(st, meta, arm, m)
    log.info("%s: %d rows, %d features", arm, len(m), len(names))
    test, stop, gains, notes = fit_seeds(A, m, seeds)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{arm}_{seeds[0]}-{seeds[-1]}"
    test.to_parquet(out / f"test_{stem}.parquet", index=False)
    stop.to_parquet(out / f"stop_{stem}.parquet", index=False)
    pd.DataFrame(gains.T, columns=[f"g_{s}" for s in seeds]).assign(feature=names, table=source).to_parquet(
        out / f"importance_{stem}.parquet", index=False)
    notes.update({"arm": arm, "run": str(run), "hash": meta["hash"], "features": len(names),
                  "tables": list(arm_tables(arm)), "params": so.PARAMS})
    (out / f"notes_{stem}.json").write_text(json.dumps(notes, indent=1, default=str))
    return 0


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def centre(v, race) -> np.ndarray:
    v = pd.Series(np.asarray(v, float))
    return (v - v.groupby(np.asarray(race)).transform("mean")).to_numpy()


def discounted_top2(p, race, lam: float) -> np.ndarray:
    """Each runner's chance of the first two when the second is drawn among the rest with the chance to the power
    ``lam``: p_i + sum over j != i of p_j w_i / (W - w_j), w = p^lam. ``lam`` 1 is Harville."""
    p = np.clip(np.asarray(p, float), 1e-12, 1.0 - 1e-12)
    g = np.asarray(race)
    w = p ** float(lam)
    left = np.maximum(pd.Series(w).groupby(g).transform("sum").to_numpy() - w, 1e-300)     # what a winner leaves
    t = p / left
    return np.clip(p + w * (pd.Series(t).groupby(g).transform("sum").to_numpy() - t), 0.0, 1.0)


def place_loss(p, placed, race, lam: float) -> np.ndarray:
    q = np.clip(discounted_top2(p, race, lam), 1e-12, 1 - 1e-12)
    y = np.asarray(placed, float)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def fit_discount(r: pd.DataFrame) -> dict:
    """``lam`` on the BSP alone: the least place log-loss over the 2-place races of ``r`` (earlier days only)."""
    from scipy.optimize import minimize_scalar
    t = r[r.two_place.to_numpy(bool)]
    if not len(t):
        raise SystemExit("no data found: no 2-place race before the test to fit the discount on")
    race, p, y = t.race_id.to_numpy(), t.bsp_p_norm.to_numpy(float), t.placed.to_numpy(float)
    n = t.race_id.nunique()
    f = lambda lam: float(place_loss(p, y, race, lam).sum() / n)
    lam = float(minimize_scalar(f, bounds=LAM_RANGE, method="bounded", options={"xatol": 1e-5}).x)
    return {"lam": round(lam, 5), "races": int(n), "from": str(t.day.min()), "to": str(t.day.max()),
            "loss": round(f(lam), 6), "loss_harville": round(f(1.0), 6),
            "at_the_edge": bool(min(lam - LAM_RANGE[0], LAM_RANGE[1] - lam) < 0.01)}


def known(y, race) -> np.ndarray:
    """The rows an outcome is read on: known, in a race with at least two known."""
    ok = pd.Series(np.isfinite(np.asarray(y, float)))
    return (ok & (ok.groupby(np.asarray(race)).transform("sum") >= 2)).to_numpy()


def fit_slope(r: pd.DataFrame, col: str) -> dict:
    """The race-centred outcome on the BSP's race-centred logit, through the origin (earlier days only)."""
    ok = known(r[col], r.race_id)
    race = r.race_id.to_numpy()[ok]
    x = centre(np.log(np.clip(r.bsp_p_norm.to_numpy(float)[ok], 1e-9, 1.0)), race)
    y = centre(r[col].to_numpy(float)[ok], race)
    if not len(x) or not (x @ x) > 0:
        raise SystemExit(f"no data found: no {col} before the test")
    return {"slope": float(x @ y / (x @ x)), "rows": int(ok.sum()), "from": str(r.day[ok].min()),
            "to": str(r.day[ok].max())}


STATS = ("win", "lbsc", "nfpz", "place")
UNITS = {"win": "winner's log-loss", "lbsc": "race-centred beaten lengths, squared error (lengths^2)",
         "nfpz": "normalised finishing position, squared error", "place": "place log-loss, 2-place races, discounted"}


def race_table(r: pd.DataFrame, z, lam: float, slopes: dict) -> pd.DataFrame:
    """One arm's losses a race under the logit ``z`` (the BSP's own log chance gives the BSP's): index race_id, ``day``
    and a loss a statistic (NaN where the race does not carry it)."""
    race = r.race_id.to_numpy()
    z = np.asarray(z, float)
    p = rb._softmax(z, race)
    t = pd.DataFrame({"race_id": race, "day": r.day.to_numpy(),
                      "win": np.where(r.won.to_numpy(float) > 0, -np.log(np.clip(p, 1e-12, 1.0)), 0.0),
                      "place": np.where(r.two_place.to_numpy(bool), place_loss(p, r.placed, race, lam), np.nan)})
    for c in ("lbsc", "nfpz"):
        ok = known(r[c], race)
        e = np.full(len(r), np.nan)
        e[ok] = (centre(r[c].to_numpy(float)[ok], race[ok]) - slopes[c]["slope"] * centre(z[ok], race[ok])) ** 2
        t[c] = e
    g = t.groupby("race_id", sort=False)
    out = g[list(STATS)].sum(min_count=1)
    out.insert(0, "day", g.day.first())
    return out


def reading(tables: dict, lo: str, hi: str, n_boot: int = rb.N_BOOT) -> dict:
    """``tables``: arm (and ``bsp``) -> race_table on the same races. Every statistic's gain a race over the BSP and
    less current, on lo..hi, every interval on one set of day draws."""
    bsp = tables["bsp"]
    for a, t in tables.items():
        if not t.index.equals(bsp.index):
            raise ValueError(f"arm {a}: not the races of the BSP")
    keep = ((bsp.day >= lo) & (bsp.day <= hi)).to_numpy()
    if not keep.any():
        return {"note": "no data found", "from": lo, "to": hi}
    code, days = pd.factorize(bsp.day[keep], sort=True)
    arms = [a for a in tables if a != "bsp"]
    names, N, D = [], [], []
    for s in STATS:
        for a in arms:
            pairs = [("over_bsp", "bsp")] + ([("less_current", "current")] if a != "current" else [])
            for what, ref in pairs:
                g = (tables[ref][s] - tables[a][s]).to_numpy(float)[keep]       # above 0: the arm's loss is lower
                ok = np.isfinite(g)
                names.append((s, a, what))
                N.append(np.bincount(code[ok], g[ok], len(days)))
                D.append(np.bincount(code[ok], minlength=len(days)).astype(float))
    N, D = np.column_stack(N), np.column_stack(D)
    draws = rb.day_bootstrap(N, D, n_boot)
    out = {"from": str(days[0]), "to": str(days[-1]), "races": int(keep.sum()), "days": int(len(days)),
           "bsp_loss": {s: None if not np.isfinite(bsp[s][keep]).any() else round(float(bsp[s][keep].mean()), 6)
                        for s in STATS}, "arms": {a: {s: {} for s in STATS} for a in arms}}
    for j, (s, a, what) in enumerate(names):
        n = D[:, j].sum()
        out["arms"][a][s][what] = {"gain": round(float(N[:, j].sum() / n), 6) if n else None, "races": int(n),
                                   "90%": rb.interval(draws[:, j])}
    return out


def verdict(whole: dict) -> dict:
    """The registered rule on the whole window's winner's log-loss."""
    lo = lambda a: whole["arms"][a]["win"]["less_current"]["90%"][0]
    p, q = lo(PRIMARY), lo("placebo")
    gain, clean = p is not None and p > 0, q is not None and q <= 0
    return {"rule": "pit24_confirmed", "pit24_lower_90": p, "pit24_above_zero": bool(gain), "placebo_lower_90": q,
            "placebo_shows_no_gain": bool(clean), "passed": bool(gain and clean)}


def by_table(imp: pd.DataFrame) -> pd.DataFrame:
    """The features' mean gain over the seeds, summed by table, with its share of the arm's whole gain."""
    g = imp[[c for c in imp.columns if c.startswith("g_")]].mean(axis=1)
    x = pd.DataFrame({"table": imp.table.to_numpy(), "gain": g.to_numpy()})
    t = x.groupby("table").agg(features=("gain", "size"), used=("gain", lambda v: int((v > 0).sum())),
                               gain=("gain", "sum")).reset_index()
    return t.assign(share=t.gain / max(float(t.gain.sum()), 1e-12)).sort_values(["gain", "table"], ascending=[False, True])


def read_dir(folder: Path, run: str, seeds=SEEDS) -> dict:
    """Every arm's parts under ``folder``: exactly the registered seeds once each, one run, one engine code. Returns arm
    -> {test, stop, importance, notes}, the seeds' columns side by side."""
    out = {}
    for arm in ARMS:
        parts = {}
        for p in sorted(folder.rglob(f"notes_{arm}_*.json")):
            n = json.loads(p.read_text())
            if n["run"] != str(run) or n["arm"] != arm:
                raise SystemExit(f"no reading: {p.name} is of run {n['run']}, not {run}")
            stem = p.stem.removeprefix("notes_")
            parts[n["seeds"][0]] = {"notes": n, **{k: pd.read_parquet(p.with_name(f"{k}_{stem}.parquet"))
                                                   for k in ("test", "stop", "importance")}}
        parts = [parts[k] for k in sorted(parts)]
        got = [s for x in parts for s in x["notes"]["seeds"]]
        if got != list(seeds):
            raise SystemExit(f"no reading: arm {arm} holds seeds {got}, not {list(seeds)}")
        one = parts[0]
        for x in parts[1:]:
            for k, key in (("test", KEY), ("stop", KEY), ("importance", ["feature", "table"])):
                if not one[k][key].equals(x[k][key]):
                    raise SystemExit(f"no reading: arm {arm}: its parts hold different rows")
                one[k] = one[k].join(x[k][[c for c in x[k].columns if c not in key]])
        out[arm] = {k: one[k] for k in ("test", "stop", "importance")} | {"notes": [x["notes"] for x in parts]}
    hashes = {n["hash"] for v in out.values() for n in v["notes"]}
    if len(hashes) != 1:
        raise SystemExit(f"no reading: the arms read different engines {sorted(hashes)}")
    return out


def assemble(parts: dict, rows: pd.DataFrame, prices: pd.DataFrame, comm: float, n_trials: int,
             n_boot: int = rb.N_BOOT, seeds=SEEDS) -> dict:
    """``rows``: the snapshot's rows (outcomes joined). The discount and the slopes on the days before the test, then
    every arm on the test's races."""
    rows = rows[(rows.day >= EARLIER_FROM) & (rows.day <= TEST_TO)].reset_index(drop=True)
    flagged = rb.place_flags(rs.join_prices(rows, prices)).reset_index(drop=True)
    if not flagged[KEY].equals(rows[KEY]):
        raise SystemExit("no reading: the price join changed the rows")
    before = flagged[flagged.day < TEST_FROM].reset_index(drop=True)
    r = flagged[flagged.day >= TEST_FROM].reset_index(drop=True)
    disc = fit_discount(before)
    slopes = {c: fit_slope(before, c) for c in ("lbsc", "nfpz")}
    base = np.log(np.clip(r.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    cols = [f"f_{s}" for s in seeds]
    tables, lays, halves = {"bsp": race_table(r, base, disc["lam"], slopes)}, {}, {}
    for a in ARMS:
        x = parts[a]
        if not x["test"][KEY].equals(r[KEY]):
            raise SystemExit(f"no reading: arm {a}: not the snapshot's test runners")
        f = x["test"][cols].to_numpy(float)
        tables[a] = race_table(r, base + f.mean(axis=1), disc["lam"], slopes)
        for h, c in (("first", slice(0, len(cols) // 2)), ("second", slice(len(cols) // 2, None))):
            if f[:, c].shape[1]:
                halves[(a, h)] = race_table(r, base + f[:, c].mean(axis=1), disc["lam"], slopes).win.mean()
        s_es = centre(x["stop"][cols].to_numpy(float).mean(axis=1), x["stop"].race_id)
        cut = float(np.quantile(s_es, 0.10))            # lay_bottom10, off the arm's own early-stopping days
        lays[a] = {"cut": cut, **rb.lay_readings(r[centre(f.mean(axis=1), r.race_id) <= cut], comm, n_trials)}
    win = {k: reading(tables, lo, hi, n_boot) for k, (lo, hi) in WINDOWS.items()}
    months = {}
    for mth in sorted({d[:7] for d in r.day}):
        q = reading(tables, f"{mth}-01", f"{mth}-31", n_boot)
        months[mth] = {"races": q["races"], **{a: q["arms"][a]["win"]["less_current"] for a in ARMS if a != "current"}}
    return {"tag": TAG, "windows": win, "by_month": months, "verdict": verdict(win["whole"]), "discount": disc,
            "slopes": slopes, "lays": lays, "n_trials": int(n_trials), "commission": comm, "n_boot": n_boot,
            "boot_seed": rb.BOOT_SEED,
            "two_place_test_races": int(r[r.two_place.to_numpy(bool)].race_id.nunique()),
            "test_nulls": {c: int(r[c].isna().sum()) for c in ("lbsc", "nfpz", "position", "placed")},
            "win_less_current_by_seed_half": {a: {h: round(float(halves[("current", h)] - halves[(a, h)]), 6)
                                                  for h in ("first", "second") if (a, h) in halves}
                                              for a in ARMS if a != "current"},
            "importance_by_table": {a: by_table(parts[a]["importance"]).round(6).to_dict("records") for a in ARMS},
            "fits": {a: parts[a]["notes"] for a in ARMS}}


def markdown(res: dict, meta: dict | None = None) -> str:
    v, w = res["verdict"], res["windows"]["whole"]
    md = [f"## The point-in-time residual, confirmed or not ({res['tag']})", "",
          f"**{'PASSED' if v['passed'] else 'FAILED'}** (`{v['rule']}`): pit24 less current has a 90% lower bound of "
          f"{v['pit24_lower_90']} a race (needs above 0: {v['pit24_above_zero']}); the placebo less current has "
          f"{v['placebo_lower_90']} (needs 0 or under: {v['placebo_shows_no_gain']}).", "",
          f"{w['races']:,} races on {w['days']} days, {w['from']} to {w['to']}; one fit before {TEST_FROM}, "
          f"{len(SEEDS)} seeds; 90% from {res['n_boot']:,} draws of the days (seed {res['boot_seed']}). A gain is the "
          "loss saved a race: above 0 is better. Only the winner's log-loss over the whole window is the rule."]
    for k, name in (("whole", f"{TEST_FROM} to {TEST_TO}"), ("from_12_nov", "12 November on (after the tables were chosen)"),
                    ("to_11_nov", "1 October to 11 November")):
        x = res["windows"][k]
        md += ["", f"### {name}", ""]
        if "arms" not in x:
            md.append(x["note"])
            continue
        md += ["| Outcome | Arm | Races | Over the BSP | 90% | Less current | 90% |", "|---|---|---|---|---|---|---|"]
        for s in STATS:
            for a, y in x["arms"].items():
                o, c = y[s]["over_bsp"], y[s].get("less_current", {})
                md.append(f"| {UNITS[s]} | {a} | {o['races']:,} | {o['gain']} | {o['90%']} | {c.get('gain', '')} | "
                          f"{c.get('90%', '')} |")
    d = res["discount"]
    md += ["", f"Place: second-place exponent {d['lam']} fitted on the BSP alone over {d['races']:,} 2-place races, "
           f"{d['from']} to {d['to']} (loss {d['loss']} against Harville's {d['loss_harville']}; at the search's edge: "
           f"{d['at_the_edge']}). Slopes on the BSP's logit, same days: " +
           ", ".join(f"{k} {round(x['slope'], 5)}" for k, x in res["slopes"].items()) + ".", "",
           "### By month, the winner's log-loss less current", "", "| Month | Races | Arm | Gain | 90% |", "|---|---|---|---|---|"]
    for mth, x in res["by_month"].items():
        md += [f"| {mth} | {x['races']:,} | {a} | {x[a]['gain']} | {x[a]['90%']} |" for a in ARMS if a != "current"]
    md += ["", f"By half of the seeds (1-10, 11-20): {json.dumps(res['win_less_current_by_seed_half'])}", "",
           "### Gain importance by table", "", "| Arm | Table | Features | Used | Share of the gain |", "|---|---|---|---|---|"]
    for a in ARMS:
        md += [f"| {a} | {x['table']} | {x['features']} | {x['used']} | {x['share']:.4f} |"
               for x in res["importance_by_table"][a]]
    md += ["", f"### The lay_bottom10 picks at the SP (descriptive; deflated at {res['n_trials']:,} greyhound trials, "
           f"commission {res['commission']})", "", "| Arm | Market | Lays | Return on liability % | 90% | DSR |",
           "|---|---|---|---|---|---|"]
    for a in ARMS:
        md += [f"| {a} | {k} | {res['lays'][a][k].get('bets')} | {res['lays'][a][k].get('roi_%')} | "
               f"{res['lays'][a][k].get('roi_90%')} | {res['lays'][a][k].get('dsr')} |" for k in ("win", "place")]
    if meta:
        md += ["", data_markdown(meta)]
    return "\n".join(md)


def read(store, folder: Path, run: str, out: Path) -> int:
    from greyhound.costs import commission
    from research.greyhound.sp_lay_review import load_prices
    from research.greyhound.trial_count import greyhound_trials
    st = OnlyUnder(store, run_prefix(run))
    raw = st.get(f"{st.prefix}meta.json")
    if not raw:
        raise SystemExit(f"no data found: no snapshot of run {run}")
    meta = json.loads(raw)
    parts = read_dir(folder, run)
    if parts["current"]["notes"][0]["hash"] != meta["hash"]:
        raise SystemExit("no reading: the fits are of another engine than the snapshot")
    rows = st.get_parquet(f"{st.prefix}rows.parquet")
    res = assemble(parts, rows, load_prices(store, f"{EARLIER_FROM[:4]}-{TEST_TO[:4]}"), commission(), greyhound_trials())
    res["data"] = {k: v for k, v in meta.items() if k not in ("base_columns", "pit_columns")}
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([by_table(parts[a]["importance"]).assign(arm=a) for a in ARMS]).to_csv(out / "importance_by_table.csv", index=False)
    feat = [parts[a]["importance"][["feature", "table"]].assign(
        arm=a, gain=parts[a]["importance"].filter(regex="^g_").mean(axis=1)) for a in ARMS]
    pd.concat(feat).sort_values(["arm", "gain"], ascending=[True, False]).to_csv(out / "importance_by_feature.csv", index=False)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res, meta))
    print(markdown(res, meta))
    return 0


def main(argv=None) -> int:
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--build", action="store_true", help="the snapshot every arm reads, under the run's own prefix")
    what.add_argument("--fit", action="store_true", help="fit --arm on --seeds and write its scores to --out")
    what.add_argument("--read", metavar="DIR", help="the folder holding every arm's fit files: the one reading")
    ap.add_argument("--run", required=True, help="the snapshot's name (the workflow's run id)")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seeds", default=f"1-{max(SEEDS)}")
    ap.add_argument("--store", default=None, help="a local store (default S3)")
    ap.add_argument("--out", default="out/pit_confirm")
    a = ap.parse_args(argv)
    out, store = Path(a.out), Store(root=a.store)
    run_prefix(a.run)
    if a.build:
        meta = build(store, a.run)
        out.mkdir(parents=True, exist_ok=True)
        (out / "data.json").write_text(json.dumps(meta, indent=1, default=str))
        (out / "report.md").write_text(data_markdown(meta))
        print(data_markdown(meta))
        return 0
    if a.fit:
        if not a.arm:
            raise SystemExit("--fit needs --arm")
        return fit_arm(store, a.run, a.arm, parse_seeds(a.seeds), out)
    return read(store, Path(a.read), a.run, out)


if __name__ == "__main__":
    raise SystemExit(main())

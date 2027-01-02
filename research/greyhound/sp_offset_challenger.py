"""The residual on the BSP refitted each month, on paper: a challenger that shows when the frozen model decays.

The forward test (research/greyhound/sp_offset_forward.py, ledger greyhound-sp-offset-forward-1120) froze one fit on
20 Nov 2026 and never fits it again. Beside it, and changing nothing of it, the same recipe is fitted again at the
start of each month on everything through the end of the month before, served from the same card the same way, and
settled at the same SP on the same races. Where the refitted model's lay_bottom10 return runs ahead of the frozen
model's, the frozen model has decayed.

- ``--refit [--month YYYY-MM]``: the freeze's own fit (``sp_offset_forward.freeze_fit``: the mean of one fit a seed,
  each early-stopped on the last tenth of the days, the six rules' cuts read off those days) on the fast-loop cache's
  wholly priced races through the last day of the month before ``--month`` (default the UK month now), less the races
  a twin row touches, without the features the cut check barred. The shared fast-loop cache is read when it reaches
  that day; otherwise the cache is built again in memory to that day (``fastloop.build_cache``: nothing of the build
  is written to S3). Stored once a month under ``challenger/<YYYY-MM>/``; never fitted again.
- **The full recipe from the January 2027 model** (the owner, 18 Dec 2026: "switch", after greyhound-refit-recipe-1217
  passed: +0.000216 a race, 90% +0.000141 to +0.000291, Jan 2024 to Nov 2026; ``RECIPE_FROM``): the early-stopped
  fits above give only their rounds; each seed is then fitted again on ALL the fit days at round(best_iteration x
  1.1) rounds with no early stop (``research/greyhound/refit_recipe.py`` ``full_rounds``, ``fit_fixed``), and those
  are the fits stored and served. Served with the month's OWN cuts, read by its early-stopped fits on the last tenth of
  the days (``own_cuts``, 2 Jan 2027). The refit also stores a second set (``cuts``), not served since then: off the
  month just ended, scored out of sample by the
  previous month's full-recipe fits (stored, or, where the previous month was not fitted that way, a warm-up fit of the
  full recipe to the end of the month before it, as the study's warm-up month); the early-stop cuts only where the
  month just ended has no rows (``cut_source`` in the meta says which). ``--refit --dry-run`` fits the same and writes
  it under ``challenger/refit_dry/<YYYY-MM>/``, which nothing serves.
- ``--serve``: the frozen serve itself (``sp_offset_forward.serve``) run through a store that reads the challenger's
  fits and writes ``challenger/served/<day>.csv``: the same card, the same centring, the same first-serve-wins rule.
  A day's model is fixed at its first serve (``challenger/served/<day>.json``, with the cuts). A GBGB outage does
  not stop it (the owner, 14 Dec 2026: "Make the serve survive a GBGB outage"; GBGB's 503s cost the live lay its
  morning that day): a day's results GBGB will not serve are read from the store's copy when it holds one, else left
  out of the history (``gbgb_outage_tolerant``); the serve says which days in ``gbgb_unavailable`` and the pin keeps
  it. Nothing of GBGB's is written for such a day, so a later run fetches it afresh. The frozen serve is unchanged.
  Each serve also writes ``challenger/served/<day>.health.json`` (the greyhound review, 17 Dec 2026): ``complete``
  is false, for the whole day once any serve that day was not, when a day's runs were left out of the history or
  the stored copy stood in holds fewer than ``RACE_SHARE`` of the races that weekday usually holds (the median of
  the same weekday's stored copies 1 to 4 weeks before), since first serve wins and a race served on a thin history
  keeps that score; ``stale_model`` is true when the model month served is not the day's month (a refit that failed
  on the 1st). The live SP lay (greyhound/sp_lay.py) lays nothing on a day that is not complete and flags a stale one.
- ``--settle``: a completed day's challenger picks with the forward test's settlement (``settle_day``), alone, and
  paired with the frozen model's picks on the races both served and both had wholly priced, written to
  ``challenger/paired/<day>.csv``. ``--read``: each rule for both models on the paired races, and the daily
  difference in return (challenger less frozen) with its running mean and 90% interval by day.

Paper only: S3, no Betfair key, no order. Nothing here writes a key of the frozen test (``Redirect`` refuses one).

    python -m research.greyhound.sp_offset_challenger --refit --month 2026-11
    python -m research.greyhound.sp_offset_challenger --serve [--date 2026-12-01]
    python -m research.greyhound.sp_offset_challenger --settle --days 4 --read
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import sp_offset_forward as fw

log = logging.getLogger(__name__)

TAG = "greyhound-sp-offset-challenger-1130"
CPREFIX = f"{fw.PREFIX}/challenger"
MONTHS_BACK = 12                  # a serve looks this many months back for the latest refit
RECIPE_FROM = "2027-01"           # the full recipe's first model month (the owner, 18 Dec 2026; greyhound-refit-recipe-1217)
RACE_SHARE = 0.8                  # a stored GBGB copy with fewer than this share of the weekday's usual races is thin
Z90 = 1.6448536                   # the 90% interval by day, as research/greyhound/sp_harness.py ratio_t


# --------------------------------------------------------------------------------------------------------------------
# Months and paths
# --------------------------------------------------------------------------------------------------------------------

def month_of(day: date) -> str:
    return f"{day:%Y-%m}"


def fit_cutoff(month: str) -> date:
    """The last day a month's refit reads: the last day of the month before ``month`` (YYYY-MM)."""
    first = date.fromisoformat(f"{month}-01")
    return first - timedelta(days=1)


def months_back(day: date, n: int = MONTHS_BACK) -> list[str]:
    """``day``'s month and the ``n`` months before it, newest first."""
    out, y, m = [], day.year, day.month
    for _ in range(n + 1):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return out


def model_key(month: str, dry: bool = False) -> str:
    return f"{CPREFIX}/{'refit_dry/' if dry else ''}{month}/models.json"


def meta_key(month: str, dry: bool = False) -> str:
    return f"{CPREFIX}/{'refit_dry/' if dry else ''}{month}/meta.json"


def recipe_of(month: str) -> str:
    """The recipe a month's refit uses: ``full`` from ``RECIPE_FROM``, ``current`` (the freeze's own) before it."""
    return "full" if month >= RECIPE_FROM else "current"


def served_key(ds: str, dry: bool = False) -> str:
    return f"{CPREFIX}/{'served_dry' if dry else 'served'}/{ds}.csv"


def pin_key(ds: str, dry: bool = False) -> str:
    return f"{CPREFIX}/{'served_dry' if dry else 'served'}/{ds}.json"


def health_key(ds: str, dry: bool = False) -> str:
    return f"{CPREFIX}/{'served_dry' if dry else 'served'}/{ds}.health.json"


def settled_key(ds: str) -> str:
    return f"{CPREFIX}/settled/{ds}.csv"


def paired_key(ds: str) -> str:
    return f"{CPREFIX}/paired/{ds}.csv"


def is_frozen_key(key: str) -> bool:
    """A key of the frozen forward test (its fits, meta, study days, served, settled): never written here."""
    return key.startswith(f"{fw.PREFIX}/") and not key.startswith(f"{CPREFIX}/")


def choose_month(metas: dict[str, dict | None], day: date) -> str | None:
    """The refit that serves ``day``: the newest month whose fit ends before ``day`` (``metas``: month -> meta or
    None, any order)."""
    ds = f"{day:%Y-%m-%d}"
    ok = [m for m, meta in metas.items() if meta and str(meta.get("fit_to", "9999")) < ds and m <= month_of(day)]
    return max(ok) if ok else None


# --------------------------------------------------------------------------------------------------------------------
# Stores
# --------------------------------------------------------------------------------------------------------------------

class _Parquet:
    def get_parquet(self, key: str):
        raw = self.get(key)
        return None if raw is None else pd.read_parquet(io.BytesIO(raw))

    def put_parquet(self, key: str, df) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.put(key, buf.getvalue())


class Redirect(_Parquet):
    """The store the frozen serve is run through for a challenger month: the frozen fits' keys read the month's
    fits, the frozen served folders are the challenger's, every other key passes through. A write that would land on
    a key of the frozen test is refused."""

    def __init__(self, base, month: str):
        self.base = base
        self.exact = {fw.MODEL_KEY: model_key(month), fw.META_KEY: meta_key(month)}
        self.prefixes = ((f"{fw.PREFIX}/served/", f"{CPREFIX}/served/"),
                         (f"{fw.PREFIX}/served_dry/", f"{CPREFIX}/served_dry/"))

    def key(self, k: str) -> str:
        if k in self.exact:
            return self.exact[k]
        for a, b in self.prefixes:
            if k.startswith(a):
                return b + k[len(a):]
        return k

    def get(self, k: str):
        raw = self.base.get(self.key(k))
        if k == fw.META_KEY and raw:                # the month's meta with the cuts it is served with (own_cuts)
            meta = json.loads(raw)
            raw = json.dumps({**meta, "cuts": own_cuts(meta)}).encode()
        return raw

    def put(self, k: str, data: bytes) -> None:
        to = self.key(k)
        if is_frozen_key(to):
            raise PermissionError(f"the challenger never writes the frozen test's key {to}")
        self.base.put(to, data)

    def listing(self, prefix: str) -> dict[str, int]:
        return self.base.listing(prefix)


class Overlay(_Parquet):
    """Reads through to ``base``; every write is kept in memory (the cache built for a refit, and the GBGB day files
    the build fetches, never reach S3)."""

    def __init__(self, base):
        self.base, self.mem = base, {}

    def get(self, k: str):
        return self.mem[k] if k in self.mem else self.base.get(k)

    def put(self, k: str, data: bytes) -> None:
        self.mem[k] = bytes(data)

    def listing(self, prefix: str) -> dict[str, int]:
        out = dict(self.base.listing(prefix))
        out.update({k: len(v) for k, v in self.mem.items() if k.startswith(prefix)})
        return out


class _KeepGbgbRaw(_Parquet):
    """Passes everything through to ``base`` except a write of a GBGB day file for a day in ``held``: the day files
    ``gbgb_outage_tolerant`` stood in for (a stored copy, or no runs at all) never overwrite the store."""

    def __init__(self, base, held: set):
        self.base, self.held = base, held

    def get(self, k: str):
        return self.base.get(k)

    def put(self, k: str, data: bytes) -> None:
        from sources import gbgb
        if any(k == gbgb.raw_key(d) for d in self.held):
            log.warning("GBGB day file %s not written: GBGB did not serve that day", k)
            return
        self.base.put(k, data)

    def listing(self, prefix: str) -> dict[str, int]:
        return self.base.listing(prefix)


def day_races(raw_day: dict) -> int:
    """The races in one GBGB day file (``sources.gbgb``'s raw shape)."""
    from sources import gbgb
    return int(sum(len(m.get("races") or []) for m in gbgb._meetings(raw_day)))


def usual_races(store, d: date, weeks: int = 4) -> float | None:
    """The median races of the same weekday's stored GBGB copies 1 to ``weeks`` weeks before ``d`` (None if none)."""
    from sources import gbgb
    got = []
    for k in range(1, weeks + 1):
        try:
            raw = store.get(gbgb.raw_key(d - timedelta(days=7 * k)))
            if raw is not None:
                got.append(day_races(json.loads(gbgb.gunzip(raw))))
        except Exception as exc:                    # a copy not read is left out of the median
            log.warning("GBGB copy %s not read (%s)", d - timedelta(days=7 * k), exc)
    return float(np.median(got)) if got else None


def serve_health(missed: list[dict], month: str, day: date, share: float = RACE_SHARE) -> dict:
    """Whether a serve's history was whole (``complete``), why not, and whether its model month is the day's."""
    why = []
    for m in missed or []:
        if m.get("used") == "left out":
            why.append(f"GBGB {m['day']}: runs left out of the history")
        elif m.get("used") == "stored copy":
            n, usual = m.get("races"), m.get("usual_races")
            if n is None or usual is None:
                why.append(f"GBGB {m['day']}: stored copy, its weekday's usual races not known")
            elif n < share * usual:
                why.append(f"GBGB {m['day']}: stored copy holds {n} races against {usual:g} usual (under {share:.0%})")
    return {"complete": not why, "why": why, "month": month, "current_month": month_of(day),
            "stale_model": month != month_of(day), "gbgb_unavailable": list(missed or [])}


def write_health(store, ds: str, health: dict, now: datetime, dry: bool = False) -> dict:
    """The day's health beside its pin: ``complete`` stays false for the day once any serve was not (first serve
    wins, so a race served on a thin history keeps that score); the latest serve's own fields beside it."""
    raw = store.get(health_key(ds, dry))
    old = json.loads(raw) if raw else {}
    doc = {**health, "day": ds, "serve_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "complete": bool(old.get("complete", True)) and bool(health["complete"]),
           "why": list(dict.fromkeys(list(old.get("why") or []) + list(health["why"])))}
    store.put(health_key(ds, dry), json.dumps(doc, indent=1).encode())
    return doc


@contextmanager
def gbgb_outage_tolerant(store):
    """Inside it, a GBGB day GBGB will not serve (a 5xx after ``sources.common.get``'s retries, a time-out, a dropped
    connection) is read from ``store``'s copy of that day when it holds one, else taken as no runs. Yields
    ``(store to use, missed)``: write through the store yielded so neither stands-in reaches the store; ``missed``
    lists each day stood in for and how. ``greyhound/track.py`` and ``sources/gbgb.py`` are not changed (they are in
    the frozen code hash, ``greyhound/fastloop.py CODE_FILES``): ``sources.gbgb.fetch_day`` is wrapped for the
    duration and restored after."""
    import requests
    from sources import gbgb
    real = gbgb.fetch_day
    missed: list[dict] = []
    held: set = set()

    def fetch_day(s, d: date, *args, **kwargs):
        try:
            return real(s, d, *args, **kwargs)
        except requests.RequestException as exc:
            raw = store.get(gbgb.raw_key(d))
            how = "the stored copy" if raw is not None else "no copy held: the day's runs left out"
            log.warning("GBGB did not serve %s (%s): %s", d, str(exc)[:200], how)
            entry = {"day": f"{d:%Y-%m-%d}", "used": "stored copy" if raw is not None else "left out",
                     "error": str(exc)[:200]}
            held.add(d)
            if raw is not None:
                got = json.loads(gbgb.gunzip(raw))
                entry.update(races=day_races(got), usual_races=usual_races(store, d))
                missed.append(entry)
                return got
            missed.append(entry)
            return {"date": f"{d:%Y-%m-%d}", "count": 0, "capped": False, "meetings": []}

    gbgb.fetch_day = fetch_day
    try:
        yield _KeepGbgbRaw(store, held), missed
    finally:
        gbgb.fetch_day = real


# --------------------------------------------------------------------------------------------------------------------
# Refit
# --------------------------------------------------------------------------------------------------------------------

def load_month(store, month: str):
    """A month's fits (a list of boosters) and meta; (None, None) when that month was not refitted."""
    return fw.load_frozen(Redirect(store, month))


def fit_rows(df: pd.DataFrame, cmeta: dict, cutoff: date) -> tuple[pd.DataFrame, list[str], int]:
    """The freeze's rows and features (sp_offset_forward.freeze) through ``cutoff``: the card-safe features less the
    barred ones; the wholly priced races to ``cutoff`` less those a twin row or a short gap touches (read on every
    row). Returns the rows, the features and the number of priced races left out as touched."""
    from greyhound import fastloop as fl
    from research.greyhound.twin_check import flags
    feats = [f for f in fl.feature_set(cmeta, "card_safe") if f in df.columns and f not in fl.LABELS
             and f not in fw.DROP_FEATURES]
    if "day" not in df:
        df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    upto = (df.day <= f"{cutoff:%Y-%m-%d}").to_numpy()
    keep = df.bsp_p_norm.notna().to_numpy() & upto
    touched = flags(df).touched.to_numpy()
    left_out = int(df.race_id[keep & touched].nunique())
    return df[keep & ~touched], feats, left_out


def load_data(store, cutoff: date, cache: str = "auto"):
    """The feature rows a refit reads: the shared fast-loop cache when it reaches ``cutoff`` (``auto``, ``shared``),
    else (``auto``, ``build``) the cache built again to ``cutoff`` in memory. Returns (frame, cache meta, source)."""
    from greyhound import fastloop as fl
    shared = fl.cache_meta(store)
    covers = bool(shared and str(shared.get("last_day", "")) >= f"{cutoff:%Y-%m-%d}")
    if cache == "shared" and not covers:
        raise SystemExit(f"the shared feature cache ends {shared and shared.get('last_day')}: before {cutoff}")
    if cache in ("auto", "shared") and covers:
        df, cmeta = fl.load_cache(store)
        return df, cmeta, "shared"
    ov = Overlay(store)
    fl.build_cache(ov, cutoff)
    df, cmeta = fl.load_cache(ov)
    ov.mem.clear()
    return df, cmeta, "built"


FIT_COLS = ("day", "race_id", "won", "bsp_p_norm")


def score_rows(models, rows: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """The fits' mean raw score on ``rows``, centred on each race (the residual a serve reads)."""
    f = fw.score(models, rows[feats].to_numpy(np.float32, na_value=np.nan))
    return f - pd.Series(f).groupby(rows.race_id.to_numpy()).transform("mean").to_numpy()


def stage2_cuts(s: np.ndarray) -> dict:
    """The six rules' cuts: each rule's quantile of the centred residuals ``s``."""
    from research.greyhound import sp_offset as so
    return {name: float(np.quantile(np.asarray(s, float), q)) for name, _, q in so.STAGE2}


def full_fit(d: pd.DataFrame, feats: list[str], seeds: tuple[int, ...]):
    """The full recipe on ``d``: the freeze's early-stopped fits for their rounds, then each seed fitted again on every
    row at round(best_iteration x 1.1) rounds, no early stop. Returns (full fits, early-stop meta, full rounds)."""
    from research.greyhound import refit_recipe as rr
    from research.greyhound import sp_offset as so
    es, meta = fw.freeze_fit(d, feats, seeds=seeds)
    rounds = [rr.full_rounds(m.best_iteration) for m in es]
    del es
    race = pd.factorize(d.race_id)[0]
    won = d.won.to_numpy(float)
    base = np.log(np.clip(d.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    X = d[feats].to_numpy(np.float32, na_value=np.nan)
    fits = [rr.fit_fixed(X, won, race, base, r, dict(so.PARAMS, seed=int(sd))) for r, sd in zip(rounds, seeds)]
    return fits, meta, rounds


def previous_scores(store, month: str, d: pd.DataFrame, feats: list[str], seeds: tuple[int, ...]):
    """The month just ended (the month before ``month``) scored out of sample by the full recipe fitted to the end of
    the month before it: the stored fits when that month was refitted on the full recipe with features ``d`` holds,
    else a warm-up fit. Returns (centred residuals or None, source, races)."""
    prev = str(pd.Period(month, freq="M") - 1)
    rows = d[d.day.str[:7] == prev]
    if not len(rows):
        return None, "no data found: no rows in the month just ended", 0
    races = int(rows.race_id.nunique())
    models, pmeta = load_month(store, prev)
    pf = list((pmeta or {}).get("features") or [])
    if models and (pmeta or {}).get("recipe") == "full" and pf and all(f in d.columns for f in pf):
        return score_rows(models, rows, pf), f"previous_month_stored ({prev})", races
    upto = f"{fit_cutoff(prev):%Y-%m-%d}"
    w = d.loc[(d.day <= upto).to_numpy(), list(FIT_COLS) + list(feats)]
    if not len(w):
        return None, "no data found: no rows before the month just ended", races
    fits, _, _ = full_fit(w, feats, seeds)
    del w
    return score_rows(fits, rows, feats), f"previous_month_warm_up ({prev}, fitted to {upto})", races


def refit(store, month: str, cache: str = "auto", seeds: tuple[int, ...] = fw.SEEDS, today: date | None = None,
          dry: bool = False, recipe: str | None = None) -> dict:
    from greyhound import fastloop as fl
    if store.get(meta_key(month, dry)):
        return {"note": f"{month} already refitted: not fitted again",
                **{k: v for k, v in json.loads(store.get(meta_key(month, dry))).items() if k != "features"}}
    recipe = recipe or recipe_of(month)
    if recipe not in ("current", "full"):
        raise SystemExit(f"unknown recipe {recipe}")
    cutoff = fit_cutoff(month)
    if cutoff >= (today or fw.uk_today()):
        raise SystemExit(f"{month} has not started: its refit reads to {cutoff}")
    t0 = time.monotonic()
    df, cmeta, source = load_data(store, cutoff, cache)
    d, feats, left_out = fit_rows(df, cmeta, cutoff)
    del df
    log.info("refit %s (%s recipe%s): %d rows of %d races to %s (%s cache %s to %s); %d features; %d seeds", month,
             recipe, ", dry run" if dry else "", len(d), d.race_id.nunique(), d.day.max(), source, cmeta.get("hash"),
             cmeta.get("last_day"), len(feats), len(seeds))
    extra: dict = {}
    if recipe == "full":
        prev_s, cut_source, cut_races = previous_scores(store, month, d, feats, seeds)
        log.info("refit %s: cuts from %s", month, cut_source)
        models, meta, rounds = full_fit(d, feats, seeds)
        extra = {"full_rounds": rounds, "cuts_early_stop": meta["cuts"], "cut_source": cut_source,
                 "cut_races": cut_races}
        if prev_s is not None:
            meta["cuts"] = stage2_cuts(prev_s)
            extra["cut_runners"] = int(len(prev_s))
        else:
            extra["cut_source"] = f"early_stop_fallback ({cut_source})"
        texts = [m.model_to_string(num_iteration=-1) for m in models]
    else:
        models, meta = fw.freeze_fit(d, feats, seeds=seeds)
        texts = [m.model_to_string(num_iteration=m.best_iteration) for m in models]
    raw = store.get(fw.META_KEY)                       # read only: the frozen features, to say whether they match
    frozen = json.loads(raw) if raw else None
    meta.update({"tag": TAG, "month": month, "recipe": recipe, "dry_run": bool(dry), "cutoff": str(cutoff),
                 "cache_source": source, "cache_hash": cmeta.get("hash"), "cache_last_day": cmeta.get("last_day"),
                 "code_hash": fl.code_hash(), "touched_races_left_out": left_out,
                 "features_barred": list(fw.DROP_FEATURES),
                 "features_as_frozen": None if frozen is None else list(feats) == list(frozen.get("features") or []),
                 **extra, "seconds": round(time.monotonic() - t0),
                 "refit_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    store.put(model_key(month, dry), json.dumps(texts).encode())
    store.put(meta_key(month, dry), json.dumps(meta, indent=1).encode())
    return {k: v for k, v in meta.items() if k != "features"}


# --------------------------------------------------------------------------------------------------------------------
# Serve
# --------------------------------------------------------------------------------------------------------------------

def own_cuts(meta: dict) -> dict:
    """The cuts a month's model is served with: its own. A full-recipe month holds two sets, and the one read off the
    previous month's fits (``cuts``) is on that model's scale, not this one's: January 2027's fits stopped at 9 to 92
    rounds against 29 to 266 in December, its residuals spread half as wide, and the borrowed cut (-0.0449) let 3
    runners of 501 and of 857 through on 1 and 2 January for a rule that lays a tenth. ``cuts_early_stop`` is read
    out of sample off this month's own fits, as every month before the full recipe was."""
    return meta.get("cuts_early_stop") or meta["cuts"]


#: a serve that lays under this share of the card's runners is said on the run's page (the rule lays about a tenth)
LOW_PICK_SHARE = 0.03


def low_picks(s, cut: float) -> str | None:
    """The warning for a serve whose lay_bottom10 picks are far under a tenth of the runners, else None."""
    v = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    n = int((v <= cut).sum())
    if len(v) < 100 or n >= LOW_PICK_SHARE * len(v):
        return None
    return f"lay_bottom10 picks {n} of {len(v)} runners: the cut {cut:.5f} does not fit this model's residuals"


def serve(store, day: date, now: datetime | None = None, dry: bool = False) -> dict:
    """The frozen serve on the challenger's fits. The day's model is the one its first serve used."""
    ds = f"{day:%Y-%m-%d}"
    raw = store.get(pin_key(ds, dry))
    pin = json.loads(raw) if raw else None
    if pin:
        month = pin["month"]
    else:
        metas = {}
        for m in months_back(day):
            r = store.get(meta_key(m))
            metas[m] = json.loads(r) if r else None
        month = choose_month(metas, day)
    if month is None:
        return {"day": ds, "note": "no challenger refit ends before this day: not served (run --refit)"}
    with gbgb_outage_tolerant(store) as (guarded, missed):
        res = fw.serve(Redirect(guarded, month), day, now=now, dry=dry)
    if missed:
        res = {**res, "gbgb_unavailable": missed}
    if "note" not in res:
        try:
            h = write_health(store, ds, serve_health(missed, month, day), now or datetime.now(timezone.utc), dry)
            res = {**res, "health": {k: h[k] for k in ("complete", "why", "stale_model")}}
        except Exception as exc:                    # the serve stands; the trader reads no health as before
            log.warning("serve health not written: %s", exc)
    if "note" not in res:
        cut = (pin or {"cuts": own_cuts(json.loads(store.get(meta_key(month))))})["cuts"].get("lay_bottom10")
        raw_s = store.get(served_key(ds, dry))
        served = pd.read_csv(io.BytesIO(raw_s)) if raw_s else pd.DataFrame()
        why = low_picks(served.s, cut) if cut is not None and "s" in served else None
        if why:
            res = {**res, "low_picks": why}
            print(f"::warning title=The monthly model lays almost nothing::{why}", flush=True)
    if not pin and "note" not in res:
        meta = json.loads(store.get(meta_key(month)))
        doc = {"day": ds, "month": month, "fit_to": meta.get("fit_to"), "cuts": own_cuts(meta),
               "first_serve_utc": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")}
        if missed:
            doc["gbgb_unavailable"] = missed
        store.put(pin_key(ds, dry), json.dumps(doc, indent=1).encode())
    return {**res, "model_month": month, "served_key": served_key(ds, dry)}


# --------------------------------------------------------------------------------------------------------------------
# Settle and read
# --------------------------------------------------------------------------------------------------------------------

def wholly_priced(served: pd.DataFrame, close: pd.DataFrame) -> set:
    """The races of ``served`` where every served runner has an SP above 1 (as ``sp_offset_forward.settle_day``)."""
    s = served.assign(market_id=served.market_id.astype(str), selection_id=pd.to_numeric(served.selection_id,
                                                                                         errors="coerce"))
    cl = close.assign(market_id=close.market_id.astype(str), selection_id=pd.to_numeric(close.selection_id, errors="coerce"))
    j = s.merge(cl[["market_id", "selection_id", "bsp"]], on=["market_id", "selection_id"], how="left")
    ok = (pd.to_numeric(j.bsp, errors="coerce") > 1).groupby(j.race_id.astype(str)).all()
    return set(ok[ok].index)


def paired_races(frozen: pd.DataFrame, challenger: pd.DataFrame, close: pd.DataFrame) -> set:
    """The races both models served and both had wholly priced: the races the two are compared on."""
    return wholly_priced(frozen, close) & wholly_priced(challenger, close)


def settle_paired(frozen: pd.DataFrame, challenger: pd.DataFrame, close: pd.DataFrame, cuts_f: dict, cuts_c: dict,
                  comm: float) -> tuple[pd.DataFrame, dict]:
    """Each model's picks on the paired races, settled by the forward test's settlement: (model, rule, day, race_id,
    risk, gross, net), and the counts."""
    common = paired_races(frozen, challenger, close)
    parts = []
    for name, served, cuts in (("frozen", frozen, cuts_f), ("challenger", challenger, cuts_c)):
        s = served[served.race_id.astype(str).isin(common)]
        per_race, _ = fw.settle_day(s, close, cuts, comm)
        parts.append(per_race.assign(model=name))
    cols = ["model", "rule", "day", "race_id", "risk", "gross", "net"]
    out = pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)
    both = set(frozen.race_id.astype(str)) & set(challenger.race_id.astype(str))
    return out, {"races_frozen": int(frozen.race_id.nunique()), "races_challenger": int(challenger.race_id.nunique()),
                 "races_both_served": len(both), "races_paired": len(common)}


def settle(store, day: date, today: date | None = None) -> dict:
    """A COMPLETED day only, as the forward test's settle."""
    from greyhound import fav_back
    from greyhound.costs import commission
    ds = f"{day:%Y-%m-%d}"
    if day >= (today or fw.uk_today()):
        return {"day": ds, "note": "not settled: the day is not over"}
    raw_c, raw_pin = store.get(served_key(ds)), store.get(pin_key(ds))
    if not raw_c or not raw_pin:
        return {"day": ds, "note": "not served by the challenger"}
    pin = json.loads(raw_pin)
    read_csv = lambda raw: pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "race_id": str})
    served_c = read_csv(raw_c)
    close = fav_back.closing(day)
    if not len(close):
        return {"day": ds, "note": "no data found: no settled books yet"}
    comm = commission()
    own, counts = fw.settle_day(served_c, close, pin["cuts"], comm)
    buf = io.StringIO()
    own.to_csv(buf, index=False)
    store.put(settled_key(ds), buf.getvalue().encode())
    out = {"day": ds, "model_month": pin["month"], **counts}
    raw_f, raw_meta = store.get(f"{fw.PREFIX}/served/{ds}.csv"), store.get(fw.META_KEY)    # read only
    if not raw_f or not raw_meta:
        return {**out, "paired": "not paired: the frozen test served nothing this day"}
    paired, pc = settle_paired(read_csv(raw_f), served_c, close, json.loads(raw_meta)["cuts"], pin["cuts"], comm)
    buf = io.StringIO()
    paired.to_csv(buf, index=False)
    store.put(paired_key(ds), buf.getvalue().encode())
    by = paired.groupby(["model", "rule"])[["risk", "net"]].sum() if len(paired) else pd.DataFrame()
    return {**out, "paired": pc, "rules": {f"{m}:{r}": {"bets": int(v.risk), "net": round(float(v.net), 2)}
                                           for (m, r), v in by.iterrows()}}


def paired_difference(paired: pd.DataFrame, rule: str = fw.PRIMARY) -> pd.DataFrame:
    """The rule's return a day for each model on the paired races (net / money at risk), the difference challenger
    less frozen, and the difference's running mean with its 90% interval by day (mean +/- 1.645 standard errors of
    the daily differences). A day on which either model made no bet of the rule is left out."""
    cols = ["day", "frozen", "challenger", "diff", "days", "mean", "lo", "hi"]
    x = paired[paired.rule == rule] if len(paired) else paired
    if not len(x):
        return pd.DataFrame(columns=cols)
    g = x.groupby(["day", "model"])[["net", "risk"]].sum()
    g = g[g.risk > 0]
    r = (g.net / g.risk).unstack("model").reindex(columns=["frozen", "challenger"])
    r = r.dropna().sort_index()
    if not len(r):
        return pd.DataFrame(columns=cols)
    out = r.reset_index().rename(columns={"index": "day"})
    out["diff"] = out.challenger - out.frozen
    n = np.arange(1, len(out) + 1)
    out["days"] = n
    out["mean"] = out["diff"].expanding().mean()
    se = out["diff"].expanding().std(ddof=1) / np.sqrt(n)
    out["lo"], out["hi"] = out["mean"] - Z90 * se, out["mean"] + Z90 * se
    return out[cols]


def read(paired: pd.DataFrame, n_trials: int) -> dict:
    """Each rule for both models on the paired races (the forward test's reading of a rule), and each rule's paired
    daily difference; the primary rule's running series."""
    from research.greyhound.sp_harness import read as read_rule
    from research.greyhound.sp_offset import STAGE2
    out = {"tag": TAG, "n_trials": int(n_trials), "days": int(paired.day.nunique()) if len(paired) else 0, "rules": []}
    for name, _, _ in STAGE2:
        row = {"rule": name}
        for model in ("frozen", "challenger"):
            x = paired[(paired.rule == name) & (paired.model == model)] if len(paired) else paired
            row[model] = read_rule(x[["day", "race_id", "risk", "net"]], n_trials) if len(x) else \
                {"bets": 0, "note": "no data found"}
        pdiff = paired_difference(paired, name)
        last = pdiff.iloc[-1] if len(pdiff) else None
        f = lambda v: None if v is None or not np.isfinite(v) else round(100 * float(v), 3)
        row["diff"] = {"days": 0} if last is None else {"days": int(last["days"]), "mean_%": f(last["mean"]),
                                                         "mean_90%": [f(last["lo"]), f(last["hi"])]}
        out["rules"].append(row)
    out["primary"] = fw.PRIMARY
    out["primary_by_day"] = paired_difference(paired, fw.PRIMARY).round(6).to_dict("records")
    return out


def markdown(res: dict) -> str:
    md = [f"## The residual refitted monthly against the frozen one, on paper ({TAG})", "",
          (f"{res['days']} paired days: the races both models served and both had wholly priced. A back of 1 or a "
           "lay risking 1 at the SP, commission off a race's gain. Difference: the challenger's return a day less the "
           "frozen model's, its mean over the days and 90% by day."), "",
          ("| Rule | Frozen bets | Frozen return % | 90% | Challenger bets | Challenger return % | 90% | Days | "
           "Mean difference % | 90% |"), "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rules"]:
        a, b, d = r["frozen"], r["challenger"], r["diff"]
        md.append(f"| {r['rule']} | {a.get('bets')} | {a.get('roi_%')} | {a.get('roi_90%')} | {b.get('bets')} | "
                  f"{b.get('roi_%')} | {b.get('roi_90%')} | {d.get('days')} | {d.get('mean_%')} | {d.get('mean_90%')} |")
    rows = res.get("primary_by_day") or []
    if rows:
        pc = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{100 * v:.3f}"
        md += ["", f"### {res['primary']} by day (return %)", "",
               "| Day | Frozen | Challenger | Difference | Days | Running mean | 90% low | 90% high |",
               "|---|---|---|---|---|---|---|---|"]
        for x in rows:
            md.append(f"| {x['day']} | {pc(x['frozen'])} | {pc(x['challenger'])} | {pc(x['diff'])} | {x['days']} | "
                      f"{pc(x['mean'])} | {pc(x['lo'])} | {pc(x['hi'])} |")
    return "\n".join(md)


def load_paired(store, last: str | None = None) -> pd.DataFrame:
    """Every paired day to ``last`` (default yesterday, UK)."""
    last = last or f"{fw.uk_today() - timedelta(days=1):%Y-%m-%d}"
    keys = sorted(k for k in store.listing(f"{CPREFIX}/paired/") if k.endswith(".csv") and k[-14:-4] <= last)
    out = [pd.read_csv(io.BytesIO(store.get(k)), dtype={"race_id": str, "day": str}) for k in keys]
    out = [x for x in out if len(x)]
    return pd.concat(out, ignore_index=True) if out else \
        pd.DataFrame(columns=["model", "rule", "day", "race_id", "risk", "gross", "net"])


def main(argv=None) -> int:
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--month", help="--refit: the month the refit serves, YYYY-MM (default the UK month now); it reads "
                                    "to the last day of the month before")
    ap.add_argument("--cache", choices=("auto", "shared", "build"), default="auto",
                    help="--refit: the shared fast-loop cache if it reaches the cutoff (auto), it or fail (shared), or "
                         "a build to the cutoff in memory (build)")
    ap.add_argument("--seeds", type=int, default=len(fw.SEEDS), help="--refit: seeds 1..N (the frozen model: 20)")
    ap.add_argument("--dry-run", action="store_true", help="--serve: a rehearsal, written to served_dry/, never settled; "
                                                         "--refit: written to refit_dry/<month>/, never served")
    ap.add_argument("--recipe", choices=("current", "full"), help="--refit: the recipe (default: full from "
                                                                  f"{RECIPE_FROM}, current before)")
    ap.add_argument("--date", help="UK racing day, YYYY-MM-DD (default today)")
    ap.add_argument("--days", type=int, default=4, help="--settle: this many completed days back from --date")
    ap.add_argument("--out", default="out/sp_offset_challenger")
    a = ap.parse_args(argv)
    store = Store()
    day = date.fromisoformat(a.date) if a.date else fw.uk_today()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    if a.refit:
        month = a.month or month_of(fw.uk_today())
        if len(month) != 7 or month[4] != "-":
            raise SystemExit("--month must be YYYY-MM")
        res["refit"] = refit(store, month, cache=a.cache, seeds=tuple(range(1, a.seeds + 1)), dry=a.dry_run,
                             recipe=a.recipe)
    if a.serve:
        res["serve"] = serve(store, day, dry=a.dry_run)
    if a.settle:
        res["settle"] = [settle(store, day - timedelta(days=i)) for i in range(1, a.days + 1)]
    md = ["```", json.dumps(res, indent=1, default=str), "```"]
    if a.read:
        from research.greyhound.trial_count import greyhound_trials
        res["read"] = read(load_paired(store), greyhound_trials())
        md = [markdown(res["read"]), ""] + md
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

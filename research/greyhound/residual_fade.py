"""Why was the live residual's edge absent in August to October 2026? (ledger greyhound-residual-fade-1224;
reports/greyhound_approach_review_1224.md, critique.md section 4, test 2.)

The residual on the BSP (research/greyhound/sp_offset.py; the monthly full recipe, research/greyhound/refit_recipe.py,
live from January 2027) gained about +0.0013 a race over the BSP to June 2026 and nothing from July. One explanation:
GBGB serves a dog's CURRENT attributes on its past runs (its trainer above all: the per-run trainer is today's before
about October 2025), so features keyed on them know something from after the race in the older months, and that part of
the gain ends as the archive becomes the record at the time. Two parts, neither of which writes to the store:

**1. The diagnostic, no fit** (``--diagnose``). By month, January 2024 to November 2026: each live feature's missing rate
and its shift against the same month a year earlier (population stability index, mean shift in the earlier month's
standard deviations); the fade months against the same months a year earlier and against February to July 2026, each
beside the same comparison one year before (the placebo: how far a feature moves in an ordinary year); the BSP coverage,
the races, field and grade by track, the SP book and the money matched. Then (in the reading, and in this step where the
held scores match) where the lost gain sits: by track, field, grade, price band, runs before and trap.

**2. The arms** (``--arm``), each the monthly full recipe unchanged (every month refitted on every race before its first
day, seeds 1 to 5, sp_offset.PARAMS, the early stop's rounds x 1.1 on every fit day):

- ``full``: the recipe's 406 card-safe features. Its scores are held (greyhound-refit-cadence.yml run 50046514508); they
  are used where the cache is the same build and every row matches, else the arm is fitted again;
- ``no_trainer``: less the 30 trainer-dependent columns (``TRAINER``: the 17 greyhound-trainer-drop-1207 withheld and the
  13 of greyhound/intent.py it left in);
- ``no_attributes``: less those and the 7 sire, sex and age columns (``ATTRIBUTES``).

**The reading** (``--read``), paired race by race, 90% intervals from one bootstrap over race days (10,000 draws, seed 0):

- ``win``: the winner's log-loss gain a race over the BSP (the measure of both rules);
- ``place``: beside it, the log-loss of finishing in the first two, on races of five or more with one first and one
  second, the second stage discounted: one exponent a fold, fitted on the BSP alone on every race before the fold, the
  same for every arm (plain Harville punishes any added spread: prediction_shape.md section 2);
- ``finish``: beside it, the race-centred normalised finishing position forecast from the race-centred score, one slope a
  fold fitted on the BSP alone on every race before it: the squared error saved a runner, a race;
- ``slope``: the residual's strength, sum s (won - p) over sum p s^2 with s centred on the race by p: 1 is the strength
  the residual claims, 0 is none (one step from the BSP, not a fitted coefficient).

**The rules** (two; fixed in the ledger before the run):

1. ``attributes_inflated``: ``no_attributes`` keeps under half of ``full``'s win gain from January 2024 to June 2026
   (point). Passed: the older gain leant on attributes, and the expected return is set from July 2026 on.
2. ``trainer_leaves_refit``: ``no_trainer`` is not worse than ``full`` on July 2025 to November 2026: the 90% lower
   bound of its win gain less ``full``'s is above -0.00005. Passed: a candidate for the owner, nothing changes by itself.

A column can carry real signal as well as look-ahead, so a loss from dropping it is not by itself proof of a leak: the
cost by half year and the fade of each arm stand beside the rules.

    python -m research.greyhound.residual_fade --diagnose --held held --out out/diagnose
    python -m research.greyhound.residual_fade --arm no_trainer --year 2024 --half 1 --out out/arms
    python -m research.greyhound.residual_fade --read arms --held held --diagnosis diagnose --out out/study

Read-only: S3 in, files out; nothing reaches Betfair, nothing live changes.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import refit_cadence as rc
from research.greyhound import refit_recipe as rr
from research.greyhound import residual_batch as rb

log = logging.getLogger(__name__)

TAG = "greyhound-residual-fade-1224"
ARMS = ("full", "no_trainer", "no_attributes")
PARTS = tuple((y, h) for y in (2024, 2025, 2026) for h in (1, 2))
SEEDS = rc.SEEDS                                       # 1..5, the recipe study's
HELD_RUN = 50046514508
#: the held run's start: a cache built after it is another build, whatever its code hash
HELD_RUN_UTC = "2026-12-17T11:52:52+00:00"

#: every column that reads the trainer: the 17 named for it, then the 12 of greyhound/intent.py grouped by it and
#: ``ti_any``, which counts a trainer change (reports/greyhound_approach_review_1224/engine_parity.md, finding 1)
TRAINER_NAMED = ("trainer_win", "trainer_ae", "trainer_win_rank", "trainer_win_gap", "trainer_win_z",
                 "gp_trainer30_runs", "gp_trainer30_win", "gp_trainer30_ae", "hb_trainer7_runs", "hb_trainer7_win",
                 "hb_trainer14_runs", "hb_trainer14_win", "hb_trainer_track_win", "hb_trainer_track_share",
                 "hb_win_trainer", "hb_plc_trainer", "hb_runs_trainer")
TRAINER_MISSED = tuple(f"ti_{s}_{k}" for s in ("class_down", "class_up", "dist_up", "dist_down")
                       for k in ("ae", "n", "lift")) + ("ti_any",)
TRAINER = TRAINER_NAMED + TRAINER_MISSED
ATTRIBUTES = ("sire_win", "bitch", "lb_brk_days_bitch", "age_months", "hb_age_vs_youngest", "hb_age_vs_oldest",
              "hb_birth_month")
DROPS = {"full": (), "no_trainer": TRAINER, "no_attributes": TRAINER + ATTRIBUTES}
#: a feature that reads one of these attributes by its name: none may be left in the third arm
ATTRIBUTE_NAME = re.compile(r"trainer|sire|dam_|owner|bitch|birth|(^|_)age(_|$)|^ti_\w+_(ae|n|lift)$|^ti_any$")

FIRST, LAST = "2024-01-01", "2026-11-30"
PERIODS = {"to_june_2026": ("2024-01-01", "2026-06-30"), "jul_2025_on": ("2025-07-01", "2026-11-30"),
           "aug_oct_2026": ("2026-08-01", "2026-10-31"), "jul_nov_2026": ("2026-07-01", "2026-11-30"),
           "all": (FIRST, LAST)}
BEFORE, RULE2, HOLE, SINCE = "to_june_2026", "jul_2025_on", "aug_oct_2026", "jul_nov_2026"
KEPT_SHARE = 0.5                                       # rule 1
TOL = -0.00005                                         # rule 2
N_BOOT, BOOT_SEED = 10_000, 0
MEASURES = ("win", "place", "finish", "slope")

#: the feature shift's windows: (now, then); the placebo is the same pair a year before
SHIFTS = {"year_on_year": (("2026-08-01", "2026-10-31"), ("2025-08-01", "2025-10-31")),
          "year_on_year_placebo": (("2025-08-01", "2025-10-31"), ("2024-08-01", "2024-10-31")),
          "half_on_half": (("2026-08-01", "2026-10-31"), ("2026-02-01", "2026-07-31")),
          "half_on_half_placebo": (("2025-08-01", "2025-10-31"), ("2025-02-01", "2025-07-31"))}
PSI_BINS, PSI_MOVED, MISSING_MOVED = 10, 0.10, 0.02
BSP_BANDS = (1.0, 2.0, 3.0, 5.0, 8.0, 15.0, np.inf)
RUNS_BANDS = (-0.5, 2.5, 9.5, 29.5, np.inf)
RUNS_LABELS = ("0-2", "3-9", "10-29", "30+")
#: where the lost gain is read: the race's own (its gain is one number) and the runner's (the binary gain)
RACE_DIMS, RUNNER_DIMS = ("track", "field", "grade"), ("price_band", "runs_before", "trap")
LOCALISED_P = 0.05 / (len(RACE_DIMS) + len(RUNNER_DIMS))
MIN_HOLE_RUNNERS = 300                                 # a group smaller than this in the fade months is not tested
KEY = ["race_id", "dog_id"]
FRAME_COLS = ("day", "race_id", "dog_id", "track", "trap", "field", "grade", "runs_before", "position", "won", "bsp",
              "bsp_p_norm")


# --------------------------------------------------------------------------------------------------------------------
# The arms
# --------------------------------------------------------------------------------------------------------------------

def arm_features(feats: list[str], arm: str) -> list[str]:
    """``arm``'s features of the recipe's ``feats``: every named column must be there to be dropped, and the third arm
    may keep none that reads a trainer, a sire, a sex or an age by its name."""
    if arm not in DROPS:
        raise SystemExit(f"unknown arm {arm!r}: {ARMS}")
    out = set(DROPS[arm])
    missing = sorted(out - set(feats))
    if missing:
        raise SystemExit(f"no reading: {arm} names columns the recipe does not hold: {missing}")
    keep = [f for f in feats if f not in out]
    left = [f for f in keep if ATTRIBUTE_NAME.search(f)] if arm == "no_attributes" else []
    if left:
        raise SystemExit(f"no reading: columns that read an attribute are left in {arm}: {left}")
    return keep


def identity(meta: dict) -> dict:
    return {k: meta.get(k) for k in ("hash", "last_day", "built_utc")}


def part_name(year: int, half: int) -> str:
    return f"{year}-{half}"


def fit_arm(arm: str, year: int, half: int, out: Path) -> int:
    """One arm on one half year: refit_recipe.run_part on the arm's columns (one warm-up month before it for the lay
    cut), its runners, cuts and notes to ``out``."""
    from greyhound import fastloop as fl
    from research.greyhound import sp_offset as so
    from sources.common import Store
    span = rr.part_months(year, half)
    if not span:
        raise SystemExit(f"no month of {year} half {half} is read")
    df, meta = fl.load_cache(Store())
    if str(meta.get("last_day")) < span[-1][1]:
        raise SystemExit(f"the cache ends {meta.get('last_day')}: before the last month read")
    feats = arm_features(rb.base_features(df, meta), arm)
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    d = df[keep & (df.day <= span[-1][1]).to_numpy()].reset_index(drop=True)
    del df
    gc.collect()
    log.info("%s %s: %d rows, %d touched races out, %d features", arm, part_name(year, half), len(d), dropped, len(feats))
    P = rr.prepare(d, feats)
    del d
    gc.collect()
    _, runners, cuts = rr.run_part(P, year, half)
    out.mkdir(parents=True, exist_ok=True)
    part = f"{arm}_{part_name(year, half)}"
    runners.to_parquet(out / f"runners_{part}.parquet", index=False)
    (out / f"cuts_{part}.json").write_text(json.dumps(cuts, indent=1, default=str))
    (out / f"meta_{part}.json").write_text(json.dumps(
        {"tag": TAG, "arm": arm, "year": year, "half": half, "cache": identity(meta), "features": len(feats),
         "dropped": sorted(DROPS[arm]), "seeds": list(SEEDS), "runners": int(len(runners)),
         "races": int(runners.race_id.nunique()) if len(runners) else 0}, indent=1))
    return 0


# --------------------------------------------------------------------------------------------------------------------
# The rows and the held scores
# --------------------------------------------------------------------------------------------------------------------

def rows_match(frame: pd.DataFrame, scored: pd.DataFrame) -> tuple[bool, str]:
    """Whether a part's scored runners are ``frame``'s rows, in order: the same race, result, SP and SP share (the
    recipe's runners carry no dog id, so the order and the prices tie them)."""
    if len(frame) != len(scored):
        return False, f"{len(scored)} scored rows against {len(frame)}"
    if not np.array_equal(frame.race_id.astype(str).to_numpy(), scored.race_id.astype(str).to_numpy()):
        return False, "the races or their order differ"
    if not np.array_equal(frame.day.astype(str).to_numpy(), scored.day.astype(str).to_numpy()):
        return False, "the days differ"
    for a, b in (("won", "won"), ("bsp", "bsp"), ("bsp_p_norm", "p")):
        x, y = frame[a].to_numpy(float), scored[b].to_numpy(float)
        if not np.allclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True):
            return False, f"{a} differs on {int((~np.isclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True)).sum())} rows"
    return True, "every row matches"


def same_build(held_meta: dict, now: dict) -> tuple[bool, str]:
    """Whether the held run read this very cache build: the same code hash and last day, built before that run."""
    if held_meta.get("cache") != now.get("hash") or str(held_meta.get("last_day")) != str(now.get("last_day")):
        return False, f"held cache {held_meta.get('cache')} to {held_meta.get('last_day')}, now {now.get('hash')} to " \
                      f"{now.get('last_day')}"
    built = pd.to_datetime(now.get("built_utc"), utc=True, errors="coerce")
    if pd.isna(built) or built >= pd.Timestamp(HELD_RUN_UTC):
        return False, f"the cache was built {now.get('built_utc')}, not before the held run ({HELD_RUN_UTC})"
    return True, "the same cache build"


def part_rows(frame: pd.DataFrame, year: int, half: int) -> pd.DataFrame:
    span = rr.part_months(year, half)
    return frame[(frame.day >= span[0][0]) & (frame.day <= span[-1][1])]


def find(folder: Path, name: str) -> Path | None:
    hit = sorted(folder.rglob(name)) if folder.exists() else []
    if len(hit) > 1:
        raise SystemExit(f"no reading: {len(hit)} files named {name} under {folder}")
    return hit[0] if hit else None


def check_held(frame: pd.DataFrame, held: Path | None, now: dict) -> dict:
    """Part by part, whether the held full arm can be used, and the parts to fit again."""
    out = {"held_run": HELD_RUN, "cache": now, "parts": {}, "refit_parts": []}
    for y, h in PARTS:
        name = part_name(y, h)
        m = find(held, f"meta_{name}.json") if held else None
        r = find(held, f"runners_{name}.parquet") if held else None
        c = find(held, f"cuts_{name}.json") if held else None
        if not (m and r and c):
            ok, why = False, "no data found: no held file"
        else:
            hm = json.loads(m.read_text())
            ok, why = same_build(hm, now)
            if ok and (list(hm.get("seeds", [])) != list(SEEDS) or hm.get("features") != now.get("features")):
                ok, why = False, "other seeds or another number of features"
            if ok:
                ok, why = rows_match(part_rows(frame, y, h), pd.read_parquet(r))
        out["parts"][name] = {"held": bool(ok), "why": why}
        if not ok:
            out["refit_parts"].append({"year": y, "half": h})
    return out


# --------------------------------------------------------------------------------------------------------------------
# The feature shift
# --------------------------------------------------------------------------------------------------------------------

def psi(then, now, bins: int = PSI_BINS) -> float:
    """The population stability index of ``now`` against ``then``: the bins are ``then``'s deciles (its own values where
    it has ``bins`` or fewer) and one for a missing value; half a count is added to every bin."""
    a, b = np.asarray(then, float), np.asarray(now, float)
    if not len(a) or not len(b):
        return float("nan")
    fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
    u = np.unique(fa)
    edges = (u[1:] + u[:-1]) / 2 if len(u) <= bins else np.unique(np.quantile(fa, np.arange(1, bins) / bins))
    k = len(edges) + 2
    count = lambda v, f: np.r_[np.bincount(np.searchsorted(edges, f, side="right"), minlength=k - 1), len(v) - len(f)]
    pa = (count(a, fa) + 0.5) / (len(a) + 0.5 * k)
    pb = (count(b, fb) + 0.5) / (len(b) + 0.5 * k)
    return float(((pb - pa) * np.log(pb / pa)).sum())


def shift(then, now) -> dict:
    """One feature's move from ``then`` to ``now``: rows, missing rates, the mean shift in ``then``'s SDs, the PSI."""
    a, b = np.asarray(then, float), np.asarray(now, float)
    fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
    r = lambda v, n=4: None if v is None or not np.isfinite(v) else round(float(v), n)
    sd = float(fa.std()) if len(fa) else 0.0
    return {"rows_then": int(len(a)), "rows_now": int(len(b)),
            "missing_then": r(1 - len(fa) / len(a)) if len(a) else None,
            "missing_now": r(1 - len(fb) / len(b)) if len(b) else None,
            "mean_shift_sd": r((fb.mean() - fa.mean()) / sd) if len(fb) and sd > 0 else None,
            "psi": r(psi(a, b), 5) if len(a) and len(b) else None}


def rows_between(day: np.ndarray, lo: str, hi: str) -> np.ndarray:
    return np.flatnonzero((day >= lo) & (day <= hi))


def feature_months(d: pd.DataFrame, feats: list[str], months: list[str]) -> pd.DataFrame:
    """Every feature in every month against the same month a year earlier."""
    month = d.day.astype(str).str[:7].to_numpy()
    at = {m: np.flatnonzero(month == m) for m in set(months) | {str(pd.Period(m, "M") - 12) for m in months}}
    rows = []
    for f in feats:
        v = d[f].to_numpy(np.float32, na_value=np.nan)
        for m in months:
            rows.append({"feature": f, "month": m, **shift(v[at[str(pd.Period(m, "M") - 12)]], v[at[m]])})
    return pd.DataFrame(rows)


def feature_shifts(d: pd.DataFrame, feats: list[str], shifts: dict | None = None) -> pd.DataFrame:
    """Every feature's move into the fade months on both comparisons, each beside its placebo a year before, and whether
    it moved unusually: its missing rate by ``MISSING_MOVED`` or more on a comparison (and at least twice the placebo's
    move), or a PSI of ``PSI_MOVED`` or more and at least twice the placebo's."""
    shifts = shifts or SHIFTS
    day = d.day.astype(str).to_numpy()
    at = {k: (rows_between(day, *then), rows_between(day, *now)) for k, (now, then) in shifts.items()}
    rows = []
    for f in feats:
        v = d[f].to_numpy(np.float32, na_value=np.nan)
        x = {k: shift(v[a], v[b]) for k, (a, b) in at.items()}
        row = {"feature": f, "set": "trainer" if f in TRAINER else "attribute" if f in ATTRIBUTES else ""}
        why = []
        for k in ("year_on_year", "half_on_half"):
            s, p = x[k], x[f"{k}_placebo"]
            gap = lambda q: abs((q["missing_now"] or 0) - (q["missing_then"] or 0))
            row.update({f"{k}_{c}": s[c] for c in ("missing_then", "missing_now", "mean_shift_sd", "psi")})
            row[f"{k}_psi_placebo"], row[f"{k}_missing_move_placebo"] = p["psi"], round(gap(p), 4)
            if gap(s) >= MISSING_MOVED and gap(s) >= 2 * gap(p):
                why.append(f"{k}: missing")
            if (s["psi"] or 0) >= PSI_MOVED and (s["psi"] or 0) >= 2 * (p["psi"] or 0):
                why.append(f"{k}: psi")
        row["moved"] = "; ".join(why)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------------
# The coverage and the mix
# --------------------------------------------------------------------------------------------------------------------

def coverage(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Races, runners, the BSP's coverage, the field, the grade, the SP book and the money matched, by ``by``. ``d``:
    every modelling row (priced or not) with ``touched``, and ``pp_vol``, ``ppwap`` where the price files gave them."""
    x = d.assign(has=(d.bsp > 1).astype(float), inv=(1.0 / d.bsp.where(d.bsp > 1)))
    keep = [c for c in dict.fromkeys(by) if c != "race_id"]
    for c in ("pp_vol", "ppwap"):
        if c not in x:
            x[c] = np.nan
    x["gap"] = np.abs(np.log(x.bsp.where(x.bsp > 1) / x.ppwap.where(x.ppwap > 1)))
    x["priced"] = x.bsp_p_norm.notna().astype(float)
    g = x.groupby("race_id", sort=False)
    race = g[keep].first()
    race["runners"], race["has"], race["priced"] = g.size(), g.has.mean(), g.priced.min()
    race["touched"], race["field"], race["grade"] = g.touched.max(), g.field.first(), g.grade.first()
    race["book"] = g.inv.sum().where(race.priced == 1)
    race["volume"] = g.pp_vol.sum(min_count=1)
    race["gap"] = g.gap.mean()
    a = race.groupby(keep, sort=True)
    out = pd.DataFrame({"races": a.size(), "runners": a.runners.sum(), "runners_with_bsp": a.has.mean(),
                        "races_wholly_priced": a.priced.mean(), "races_touched": a.touched.sum(),
                        "mean_field": a.runners.mean(), "mean_grade": a.grade.mean(),
                        "open_or_ungraded": a.grade.apply(lambda v: v.isna().mean()), "sp_book": a.book.mean(),
                        "matched_median": a.volume.median(), "races_with_volume": a.volume.apply(lambda v: v.notna().mean()),
                        "sp_against_ppwap": a.gap.mean()})
    return out.round(5).reset_index()


def mix_shift(races: pd.DataFrame) -> dict:
    """The PSI of the race's track, grade and field size in the fade months against the same months a year earlier and
    the placebo a year before (categories by name, a missing one its own, one row a race)."""
    out = {}
    day = races.day.astype(str).to_numpy()
    for c in ("track", "grade", "field"):
        # an open race has no grade: its own category (astype(str) leaves a missing value missing, coded -1)
        named = races[c].astype(object).where(races[c].notna(), "none").astype(str)
        code = pd.factorize(named, sort=True)[0].astype(float)
        n = int(code.max()) + 1 if len(code) else 0
        res = {}
        for k in ("year_on_year", "year_on_year_placebo"):
            now, then = SHIFTS[k]
            a, b = code[rows_between(day, *then)], code[rows_between(day, *now)]
            if len(a) and len(b):
                pa = (np.bincount(a.astype(int), minlength=n) + 0.5) / (len(a) + 0.5 * n)
                pb = (np.bincount(b.astype(int), minlength=n) + 0.5) / (len(b) + 0.5 * n)
                res[k] = round(float(((pb - pa) * np.log(pb / pa)).sum()), 5)
        out[c] = res or {"note": "no data found"}
    return out


# --------------------------------------------------------------------------------------------------------------------
# The scores beyond the winner: one constant a fold, off the BSP alone, before the fold
# --------------------------------------------------------------------------------------------------------------------

def codes(race_id) -> np.ndarray:
    r = pd.factorize(np.asarray(race_id))[0]
    if (np.diff(r) < 0).any():
        raise ValueError("rows are not grouped by race")
    return r


def first_two(p, race, power: float) -> np.ndarray:
    """Each runner's chance of the first two: p, and second behind each rival j with chance p^power over the race's sum
    less j's (power 1 is Harville, residual_batch.harville_top2)."""
    p = np.clip(np.asarray(p, float), 1e-12, 1.0 - 1e-12)
    n = int(race.max()) + 1
    w = p ** power
    r = p / np.maximum(np.bincount(race, w, n)[race] - w, 1e-300)
    return np.clip(p + w * (np.bincount(race, r, n)[race] - r), 0.0, 1.0)


def beyond_rows(position, race) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(races read for the first two, races read for the finish, each runner's race-centred normalised finishing
    position (N + 1 - 2P) / (3 sqrt((N + 1) / (3 (N - 1))) (N - 1))). The first two: five or more runners, one first and
    one second. The finish: every position known."""
    pos = np.asarray(position, float)
    k = int(race.max()) + 1
    n = np.bincount(race, minlength=k).astype(float)
    two = (n >= 5) & (np.bincount(race, pos == 1, k) == 1) & (np.bincount(race, pos == 2, k) == 1)
    whole = (np.bincount(race, ~np.isfinite(pos), k) == 0) & (n >= 2)
    N = np.maximum(n[race], 2)
    y = (N + 1 - 2 * pos) / (3 * np.sqrt((N + 1) / (3 * (N - 1))) * (N - 1))
    y = np.where(whole[race], y, 0.0)
    return two, whole, y - (np.bincount(race, y, k) / n)[race]


def place_loss(p, race, top, power: float) -> np.ndarray:
    q = np.clip(first_two(p, race, power), 1e-12, 1 - 1e-12)
    return np.bincount(race, -(top * np.log(q) + (1 - top) * np.log(1 - q)), int(race.max()) + 1)


def constants(hist: pd.DataFrame) -> dict:
    """The second stage's exponent and the finish's slope, fitted on the BSP alone on ``hist`` (every race before the
    fold: race_id, position, bsp_p_norm)."""
    from scipy.optimize import minimize_scalar
    race = codes(hist.race_id)
    p = np.clip(hist.bsp_p_norm.to_numpy(float), 1e-9, 1.0)
    two, whole, y = beyond_rows(hist.position, race)
    m = two[race]
    if not m.any() or not whole.any():
        raise SystemExit("no reading: no race before the fold to fit the place exponent on")
    r2, top = codes(race[m]), (hist.position.to_numpy(float)[m] <= 2).astype(float)
    power = minimize_scalar(lambda a: place_loss(p[m], r2, top, a).mean(), bounds=(0.2, 1.3), method="bounded").x
    x = rr.centre(np.log(p), race)
    f = whole[race]
    return {"power": round(float(power), 6), "slope": round(float((x[f] * y[f]).sum() / (x[f] ** 2).sum()), 6),
            "place_races": int(two.sum()), "finish_races": int(whole.sum()), "to": str(hist.day.max())}


# --------------------------------------------------------------------------------------------------------------------
# One arm's gains
# --------------------------------------------------------------------------------------------------------------------

def gains(w: pd.DataFrame, s, consts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One arm's races and runners from its centred residual ``s`` on the frame ``w`` (grouped by race): the race's win,
    place and finish gains over the BSP and the slope's two sums; the runner's binary gain and its slope terms.
    ``consts``: part -> ``constants``."""
    race = codes(w.race_id)
    k = int(race.max()) + 1
    base = np.log(np.clip(w.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    s, won = np.asarray(s, float), w.won.to_numpy(float)
    if not np.isfinite(s).all():
        raise SystemExit(f"no reading: {int((~np.isfinite(s)).sum())} runners without a score")
    pb, pm = rb._softmax(base, race), rb._softmax(base + s, race)
    first = np.r_[0, np.flatnonzero(np.diff(race)) + 1]
    out = pd.DataFrame({"race_id": w.race_id.to_numpy()[first], "day": w.day.astype(str).to_numpy()[first]})
    out["win"] = np.bincount(race, np.where(won > 0, np.log(pm / pb), 0.0), k)
    two, whole, y = beyond_rows(w.position, race)
    part = part_of(w.day)
    power = part.map(lambda q: consts[q]["power"]).to_numpy(float)
    slope = part.map(lambda q: consts[q]["slope"]).to_numpy(float)
    top = (w.position.to_numpy(float) <= 2).astype(float)
    out["place"] = np.where(two, place_loss(pb, race, top, power) - place_loss(pm, race, top, power), np.nan)
    err = lambda z: np.bincount(race, (y - slope * rr.centre(z, race)) ** 2, k) / np.bincount(race, minlength=k)
    out["finish"] = np.where(whole, err(base) - err(base + s), np.nan)
    sc = s - (np.bincount(race, pb * s, k))[race]
    y1 = won / np.maximum(np.bincount(race, won, k), 1)[race]         # a dead heat shares the race
    y1 = np.where((np.bincount(race, won, k) > 0)[race], y1, pb)     # a race with no winner says nothing
    num, den = sc * (y1 - pb), pb * sc ** 2
    out["slope_num"], out["slope_den"] = np.bincount(race, num, k), np.bincount(race, den, k)
    pbc, pmc = np.clip(pb, 1e-12, 1 - 1e-12), np.clip(pm, 1e-12, 1 - 1e-12)
    run = pd.DataFrame({"day": w.day.astype(str).to_numpy(), "race": race, "slope_num": num, "slope_den": den,
                        "binary": won * np.log(pmc / pbc) + (1 - won) * np.log((1 - pmc) / (1 - pbc)),
                        "win_share": (out.win.to_numpy() / np.bincount(race, minlength=k))[race]})
    return out, run


def part_of(day: pd.Series) -> pd.Series:
    d = day.astype(str)
    return d.str[:4] + "-" + np.where(d.str[5:7].astype(int) <= 6, "1", "2")


# --------------------------------------------------------------------------------------------------------------------
# The paired reading
# --------------------------------------------------------------------------------------------------------------------

def spans() -> dict:
    half = {f"{y} H{h}": (rr.part_months(y, h)[0][0], rr.part_months(y, h)[-1][1]) for y, h in PARTS}
    return {**PERIODS, **half}


def _r(v, n: int = 6):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def _ci(draws) -> list:
    return rb.interval(draws)


def paired(races: dict[str, pd.DataFrame], periods: dict | None = None, n_boot: int = N_BOOT, measures=MEASURES) -> dict:
    """Every arm's measures in every period, each arm less ``full``, the fade (to June 2026 less August to October), all
    on one set of day draws. ``races``: arm -> ``gains``' race table, the same races in every arm."""
    periods = periods or spans()
    base = races["full"]
    for a, t in races.items():
        if not np.array_equal(t.race_id.to_numpy(), base.race_id.to_numpy()):
            raise ValueError(f"arm {a}: not the races of full")
    day = base.day.to_numpy()
    days, di = np.unique(day, return_inverse=True)
    names, N, D = [], [], []
    for p, (lo, hi) in periods.items():
        inside = (day >= lo) & (day <= hi)
        for a, t in races.items():
            for m in measures:
                num = t.slope_num.to_numpy() if m == "slope" else t[m].to_numpy(float)
                den = t.slope_den.to_numpy() if m == "slope" else np.isfinite(num).astype(float)
                names.append((p, a, m))
                N.append(np.bincount(di, np.where(inside, np.nan_to_num(num), 0.0), len(days)))
                D.append(np.bincount(di, np.where(inside, den, 0.0), len(days)))
    N, D = np.column_stack(N), np.column_stack(D)
    draws = np.concatenate([rb.day_bootstrap(N[:, i:i + 60], D[:, i:i + 60], n_boot, BOOT_SEED)    # the same day draws
                            for i in range(0, N.shape[1], 60)], axis=1)                            # every block
    with np.errstate(invalid="ignore", divide="ignore"):
        point = N.sum(0) / D.sum(0)
    at = {k: i for i, k in enumerate(names)}
    out = {"days": int(len(days)), "races": int(len(base)), "n_boot": int(n_boot), "seed": BOOT_SEED, "periods": {}}
    for p, (lo, hi) in periods.items():
        inside = (day >= lo) & (day <= hi)
        res = {"from": lo, "to": hi, "races": int(inside.sum()), "days": int(len(np.unique(day[inside]))), "arms": {}}
        for a in races:
            res["arms"][a] = {}
            for m in measures:
                i, j = at[(p, a, m)], at[(p, "full", m)]
                x = {"value": _r(point[i]), "90%": _ci(draws[:, i])}
                if a != "full":
                    x["less_full"] = {"value": _r(point[i] - point[j]), "90%": _ci(draws[:, i] - draws[:, j])}
                    if m == "win" and point[j] > 0:
                        x["kept_of_full"] = {"value": _r(point[i] / point[j], 4),
                                             "90%": _ci(np.where(draws[:, j] > 0, draws[:, i] / draws[:, j], np.nan))}
                res["arms"][a][m] = x
        out["periods"][p] = res
    if BEFORE in periods and HOLE in periods:
        out["fade"] = {}
        for a in races:
            out["fade"][a] = {}
            for m in measures:
                i, j = at[(BEFORE, a, m)], at[(HOLE, a, m)]
                f, fd = point[i] - point[j], draws[:, i] - draws[:, j]
                x = {"value": _r(f), "90%": _ci(fd)}
                if a != "full":
                    i, j = at[(BEFORE, "full", m)], at[(HOLE, "full", m)]
                    x["less_full"] = {"value": _r(f - (point[i] - point[j])),
                                      "90%": _ci(fd - (draws[:, i] - draws[:, j]))}
                out["fade"][a][m] = x
    return out


def rules(res: dict) -> dict:
    """The two registered rules on the paired reading."""
    kept = res["periods"][BEFORE]["arms"]["no_attributes"]["win"].get("kept_of_full") or {}
    less = res["periods"][RULE2]["arms"]["no_trainer"]["win"]["less_full"]
    v, lo = kept.get("value"), less["90%"][0]
    return {"attributes_inflated": {"passed": bool(v is not None and v < KEPT_SHARE), "kept_of_full": v,
                                    "90%": kept.get("90%"), "bar": KEPT_SHARE,
                                    "whole_interval_under_the_bar": bool(kept.get("90%") and kept["90%"][1] is not None
                                                                         and kept["90%"][1] < KEPT_SHARE),
                                    "reading": "no_attributes keeps under half of full's win gain, Jan 2024 to Jun 2026"},
            "trainer_leaves_refit": {"passed": bool(lo is not None and lo > TOL), "less_full": less["value"],
                                     "90%": less["90%"], "tolerance": TOL,
                                     "reading": "no_trainer less full, Jul 2025 to Nov 2026, 90% lower bound above the "
                                                "tolerance"}}


# --------------------------------------------------------------------------------------------------------------------
# Where the lost gain sits
# --------------------------------------------------------------------------------------------------------------------

def groups(w: pd.DataFrame) -> pd.DataFrame:
    """Each runner's group on every dimension (a missing value is its own group)."""
    named = lambda v, f: pd.Series(v).map(lambda x: "none" if pd.isna(x) else f(x)).to_numpy()
    lab = [f"{a:g}-{b:g}" if np.isfinite(b) else f"{a:g}+" for a, b in zip(BSP_BANDS[:-1], BSP_BANDS[1:])]
    return pd.DataFrame({
        "track": w.track.astype(str).to_numpy(),
        "field": w.groupby("race_id", sort=False).race_id.transform("size").astype(str).to_numpy(),
        "grade": named(w.grade.to_numpy(float), lambda x: f"{x:g}"),
        "price_band": pd.cut(w.bsp.astype(float), BSP_BANDS, right=False, labels=lab).astype(object).fillna("none").to_numpy(),
        "runs_before": pd.cut(w.runs_before.astype(float), RUNS_BANDS, labels=RUNS_LABELS).astype(object).fillna("none").to_numpy(),
        "trap": named(w.trap.to_numpy(float), lambda x: f"{x:g}")})


def where_lost(w: pd.DataFrame, run: pd.DataFrame, before=PERIODS[BEFORE], hole=PERIODS[HOLE]) -> dict:
    """The gain lost from ``before`` to ``hole`` by group. A race's own groups split its win gain, a runner's split the
    binary gain (its own win-or-not log-loss: a race's multinomial gain sits wholly on its winner, so it cannot be split
    among runners). Each group: its part of the loss a race (``lost``: rates and mix together; ``lost_at_todays_mix``:
    the rate alone at the fade months' mix), its share of the runners, and the residual's slope before and in the fade
    with the drop. The drops are tested for one size (Q against chi-squared, day-clustered errors): ``localised`` where
    p is under 0.05 over the dimensions read."""
    from scipy.stats import chi2
    from research.greyhound.sp_harness import ratio_t
    g = groups(w)
    day = run.day.to_numpy()
    mask = {"before": (day >= before[0]) & (day <= before[1]), "hole": (day >= hole[0]) & (day <= hole[1])}
    races = {k: int(run.race[m].nunique()) for k, m in mask.items()}
    if not all(races.values()):
        return {"note": "no data found: no race before or in the fade months"}
    out = {"races": races, "bar_p": round(LOCALISED_P, 5), "dims": {}}
    for dim in RACE_DIMS + RUNNER_DIMS:
        v = run["win_share" if dim in RACE_DIMS else "binary"].to_numpy(float)
        total = {k: v[m].sum() / races[k] for k, m in mask.items()}
        lost = total["before"] - total["hole"]
        rows, d, se = [], [], []
        for name in sorted(set(g[dim])):
            on = (g[dim] == name).to_numpy()
            s = {k: v[on & m].sum() / races[k] for k, m in mask.items()}
            n = {k: int((on & m).sum()) for k, m in mask.items()}
            rate = {k: v[on & m].mean() if n[k] else np.nan for k, m in mask.items()}
            sl = {k: ratio_t(day[on & m], run.slope_num.to_numpy()[on & m], run.slope_den.to_numpy()[on & m])
                  for k, m in mask.items()}
            row = {"group": str(name), "runners_before": n["before"], "runners_hole": n["hole"],
                   "share_of_runners_before": round(n["before"] / mask["before"].sum(), 4),
                   "share_of_runners_hole": round(n["hole"] / mask["hole"].sum(), 4),
                   "lost": _r(s["before"] - s["hole"]), "share_of_loss": _r((s["before"] - s["hole"]) / lost, 4) if lost else None,
                   "lost_at_todays_mix": _r((rate["before"] - rate["hole"]) * n["hole"] / races["hole"]),
                   "slope_before": _r(sl["before"]["ratio"] if sl["before"]["ratio"] is not None else np.nan, 3),
                   "slope_hole": _r(sl["hole"]["ratio"] if sl["hole"]["ratio"] is not None else np.nan, 3)}
            if n["hole"] >= MIN_HOLE_RUNNERS and all(sl[k]["se"] for k in sl):
                drop = sl["before"]["ratio"] - sl["hole"]["ratio"]
                e = float(np.hypot(sl["before"]["se"], sl["hole"]["se"]))
                row.update({"slope_drop": _r(drop, 3), "slope_drop_se": _r(e, 3)})
                d.append(drop)
                se.append(e)
            rows.append(row)
        rows.sort(key=lambda r: -(r["lost"] or 0))
        x = {"measure": "win" if dim in RACE_DIMS else "binary", "gain_before": _r(total["before"]),
             "gain_hole": _r(total["hole"]), "lost": _r(lost), "groups": rows}
        if len(d) >= 2:
            d, wt = np.array(d), 1 / np.array(se) ** 2
            mean = float((wt * d).sum() / wt.sum())
            q = float((wt * (d - mean) ** 2).sum())
            pv = float(chi2.sf(q, len(d) - 1))
            x.update({"tested": len(d), "common_drop": _r(mean, 3), "Q": round(q, 2), "df": len(d) - 1, "p": round(pv, 5),
                      "localised": bool(pv < LOCALISED_P), "groups_with_a_drop": int((d > 0).sum())})
        out["dims"][dim] = x
    hit = [k for k, x in out["dims"].items() if x.get("localised")]
    out["reading"] = (f"the drop differs between groups of: {', '.join(hit)}" if hit else
                      "no dimension's groups differ in their drop by more than chance: not localised (a small "
                      "group's error is wide, so a hole at one small track could be missed)")
    return out


# --------------------------------------------------------------------------------------------------------------------
# The diagnostic step
# --------------------------------------------------------------------------------------------------------------------

def data_report(d: pd.DataFrame, study: np.ndarray, frame: pd.DataFrame) -> dict:
    """Rows in and out of the test months, what was dropped and why, duplicates, nulls and the dates."""
    test = ((d.day >= FIRST) & (d.day <= LAST)).to_numpy()
    priced = d.bsp_p_norm.notna().to_numpy()
    wins = frame.groupby("race_id").won.sum()
    return {"cache_rows": int(len(d)), "cache_from": str(d.day.min()), "cache_to": str(d.day.max()),
            "rows_in_test_months": int(test.sum()), "rows_out": int(len(frame)), "races_out": int(frame.race_id.nunique()),
            "dropped": {"race not wholly priced at the BSP": int((test & ~priced).sum()),
                        "race touched by a twin row or a short gap": int((test & priced & ~study).sum())},
            "adds_up": bool(test.sum() == len(frame) + (test & ~study).sum()),
            "duplicate_race_dog": int(frame.duplicated(KEY).sum()),
            "nulls": {c: int(frame[c].isna().sum()) for c in FRAME_COLS},
            "races_with_no_winner": int((wins == 0).sum()), "races_with_a_dead_heat": int((wins > 1).sum()),
            "from": str(frame.day.min()), "to": str(frame.day.max())}


def diagnose(held: Path | None, out: Path) -> int:
    from greyhound import fastloop as fl
    from research.greyhound.twin_check import flags
    from sources.common import Store
    store = Store()
    df, meta = fl.load_cache(store)
    if str(meta.get("last_day")) < LAST:
        raise SystemExit(f"the cache ends {meta.get('last_day')}: before the last month read")
    feats = rb.base_features(df, meta)
    for arm in ARMS:
        arm_features(feats, arm)                       # the arms can be built before any is fitted
    df["day"] = pd.to_datetime(df.t).dt.strftime("%Y-%m-%d")
    df["touched"] = flags(df).touched.to_numpy()       # on every row, as sp_offset.study_rows
    study = df.bsp_p_norm.notna().to_numpy() & ~df.touched.to_numpy()
    out.mkdir(parents=True, exist_ok=True)

    hist = df.loc[study & (df.day <= LAST).to_numpy(), ["day", "race_id", "position", "bsp_p_norm"]].reset_index(drop=True)
    consts = {}
    for y, h in PARTS:                                 # each fold's constants from the races before its first day
        before = hist[hist.day < rr.part_months(y, h)[0][0]]
        consts[part_name(y, h)] = constants(before)
    del hist
    recent = (df.day >= "2023-01-01").to_numpy() & (df.day <= LAST).to_numpy()
    frame = df.loc[study & (df.day >= FIRST).to_numpy() & (df.day <= LAST).to_numpy(), list(FRAME_COLS)].reset_index(drop=True)
    codes(frame.race_id)
    report = data_report(df, study, frame)

    cov = df.loc[recent, list(FRAME_COLS) + ["race_date", "race_time", "touched"]].reset_index(drop=True)
    d = df[study & recent].reset_index(drop=True)
    del df
    gc.collect()
    months = [m[0][:7] for y, h in PARTS for m in rr.part_months(y, h)]
    monthly = feature_months(d, feats, months)
    shifts = feature_shifts(d, feats)
    del d
    gc.collect()
    price_note = "no data found"
    try:
        from research.greyhound.residual_strategies import join_prices, load_all_prices
        prices = load_all_prices(store, "2023-2026")
        if len(prices):
            j = join_prices(cov.assign(trap=pd.to_numeric(cov.trap, errors="coerce").fillna(-1)), prices)   # the join's
            # trap is a whole number: a runner with none (unpriced rows are read here too) matches nothing
            if len(j) != len(cov):
                raise ValueError(f"the price join gave {len(j)} rows for {len(cov)}")
            cov, price_note = j, f"{len(prices):,} rows"
        del prices
    except (ValueError, KeyError) as e:                # descriptive only: the months are read without it, and say so
        log.warning("price files: %s", e)
        price_note = f"not joined: {e}"
    cov["month"] = cov.day.str[:7]
    by_month, by_track = coverage(cov, ["month"]), coverage(cov, ["month", "track"])
    races = cov[cov.bsp_p_norm.notna() & ~cov.touched].drop_duplicates("race_id")
    now = {**identity(meta), "features": len(feats)}
    reuse = check_held(frame, held, now)
    res = {"tag": TAG, "cache": now, "data": report, "constants": consts, "mix_psi": mix_shift(races),
           "price_files": price_note,
           "features": {"read": len(feats), "trainer": len(TRAINER), "attributes": len(ATTRIBUTES),
                        "moved": int((shifts.moved != "").sum())},
           "reuse": reuse}
    if not reuse["refit_parts"]:                       # the hole's place needs only the held scores: read it now
        scored, _ = load_arm("full", None, held, reuse, now, frame)
        res["where"] = where_lost(frame, gains(frame, scored.s_full, consts)[1])
    frame.to_parquet(out / "frame.parquet", index=False)
    monthly.to_csv(out / "feature_months.csv", index=False)
    shifts.to_csv(out / "feature_shifts.csv", index=False)
    by_month.to_csv(out / "coverage_months.csv", index=False)
    by_track.to_csv(out / "coverage_track_months.csv", index=False)
    (out / "reuse.json").write_text(json.dumps(reuse, indent=1))
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    md = diagnosis_markdown(res, shifts, by_month, by_track)
    (out / "report.md").write_text(md)
    print(md)
    return 0


# --------------------------------------------------------------------------------------------------------------------
# The reading step
# --------------------------------------------------------------------------------------------------------------------

def load_arm(arm: str, arms: Path | None, held: Path | None, reuse: dict, now: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """``arm``'s runners over every part, in the frame's order, and its lay cuts. The full arm from the held run where
    the diagnostic step cleared the part. Every row is checked against the frame, every fitted part against its cache."""
    parts, cuts = [], {}
    for y, h in PARTS:
        name = part_name(y, h)
        use_held = arm == "full" and reuse["parts"][name]["held"]
        folder, stem = (held, name) if use_held else (arms, f"{arm}_{name}")
        f, c, m = (find(folder, x) if folder else None for x in (f"runners_{stem}.parquet", f"cuts_{stem}.json",
                                                                f"meta_{stem}.json"))
        if not (f and c and m):
            raise SystemExit(f"no reading: {arm} {name} is missing")
        note = json.loads(m.read_text())
        if not use_held and (note["cache"] != {k: now.get(k) for k in ("hash", "last_day", "built_utc")}
                             or note.get("arm") != arm or list(note.get("seeds", [])) != list(SEEDS)):
            raise SystemExit(f"no reading: {arm} {name} was fitted on another cache build, arm or seeds")
        r = pd.read_parquet(f)
        ok, why = rows_match(part_rows(frame, y, h), r)
        if not ok:
            raise SystemExit(f"no reading: {arm} {name}: {why}")
        parts.append(r)
        cuts.update({k: v for k, v in json.loads(c.read_text()).items() if not v.get("warm_up")})
    return pd.concat(parts, ignore_index=True), cuts


def read(arms: Path, held: Path | None, diagnosis: Path, out: Path, n_boot: int = N_BOOT) -> int:
    diag = json.loads((diagnosis / "report.json").read_text())
    frame = pd.read_parquet(diagnosis / "frame.parquet")
    now, consts, reuse = diag["cache"], diag["constants"], diag["reuse"]
    races, lays, where = {}, {}, None
    for arm in ARMS:
        r, cuts = load_arm(arm, arms, held, reuse, now, frame)
        races[arm], run = gains(frame, r.s_full, consts)
        if arm == "full":
            where = where_lost(frame, run)
        lays[arm] = {p: rr.lay_reading(r[(r.day >= PERIODS[p][0]) & (r.day <= PERIODS[p][1])], cuts, "full")
                     for p in (BEFORE, SINCE, HOLE)}
        del r, run
    res = assemble(races, n_boot)
    res.update({"lays": lays, "where": where, "data": diag["data"], "cache": now, "constants": consts, "reuse": reuse,
                "features": {a: now["features"] - len(DROPS[a]) for a in ARMS},
                "dropped": {a: list(DROPS[a]) for a in ARMS if DROPS[a]}, "diagnosis": diag})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"race_id": races["full"].race_id, "day": races["full"].day,
                  **{f"{m}_{a}": t[m] for a, t in races.items() for m in ("win", "place", "finish")}}) \
        .to_parquet(out / "race_gains.parquet", index=False)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


def assemble(races: dict[str, pd.DataFrame], n_boot: int = N_BOOT) -> dict:
    res = paired(races, n_boot=n_boot)
    months = {m[0][:7]: m for y, h in PARTS for m in rr.part_months(y, h)}
    by_month = paired(races, periods=months, n_boot=n_boot, measures=("win",))["periods"]
    return {"tag": TAG, "rules": rules(res), "paired": res, "by_month": by_month}


# --------------------------------------------------------------------------------------------------------------------
# The reports
# --------------------------------------------------------------------------------------------------------------------

def _cell(x: dict | None) -> str:
    if not x or x.get("value") is None:
        return "no data found"
    lo, hi = x["90%"]
    return f"{x['value']} ({lo} to {hi})"


def where_markdown(x: dict | None) -> list[str]:
    if not x or "dims" not in x:
        return ["", "### Where the lost gain sits", "",
                (x or {}).get("note") or "No reading in this step: the held scores do not match, the arm is fitted again."]
    md = ["", "### Where the lost gain sits (the full arm, January 2024 to June 2026 less August to October 2026)", "",
          f"{x['races']['before']:,} races before, {x['races']['hole']:,} in the fade. Slope: 1 is the strength the "
          f"residual claims, 0 is none. The drops of a dimension's groups are tested for one size; localised under p "
          f"{x['bar_p']}. **{x['reading'][0].upper()}{x['reading'][1:]}.**", "",
          "| By | Gain before | In the fade | Common drop in slope | Groups with a drop | Q (df) | p | Localised |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in x["dims"].items():
        md.append(f"| {k} | {v['gain_before']} | {v['gain_hole']} | {v.get('common_drop')} | "
                  f"{v.get('groups_with_a_drop')} of {v.get('tested')} | {v.get('Q')} ({v.get('df')}) | {v.get('p')} | "
                  f"{v.get('localised')} |")
    md += ["", "| By | Group | Runners in the fade | Share of them | Lost a race | Share of the loss | At the fade's mix | "
           "Slope before | In the fade | Drop (se) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in x["dims"].items():
        for r in v["groups"][:25]:
            md.append(f"| {k} | {r['group']} | {r['runners_hole']:,} | {r['share_of_runners_hole']} | {r['lost']} | "
                      f"{r['share_of_loss']} | {r['lost_at_todays_mix']} | {r['slope_before']} | {r['slope_hole']} | "
                      f"{r.get('slope_drop', '')} ({r.get('slope_drop_se', '')}) |")
    return md


def data_markdown(r: dict) -> list[str]:
    return ["", "### The data", "",
            f"Cache {r['cache_from']} to {r['cache_to']}, {r['cache_rows']:,} rows. Test months: {r['rows_in_test_months']:,} "
            f"rows in, {r['rows_out']:,} out ({r['races_out']:,} races, {r['from']} to {r['to']}); dropped: "
            + ", ".join(f"{k} {v:,}" for k, v in r["dropped"].items())
            + f"; the counts add up: {r['adds_up']}. Duplicate race and dog: {r['duplicate_race_dog']:,}. Races with no "
            f"winner {r['races_with_no_winner']:,}, with a dead heat {r['races_with_a_dead_heat']:,}. Nulls: "
            + ", ".join(f"{k} {v:,}" for k, v in r["nulls"].items() if v) + "."]


def diagnosis_markdown(res: dict, shifts: pd.DataFrame, by_month: pd.DataFrame, by_track: pd.DataFrame) -> str:
    f = res["features"]
    md = [f"## The fade: the diagnostic, no fit ({TAG})", "",
          f"{f['moved']} of {f['read']} live features moved unusually into August to October 2026 (a missing rate moved "
          f"{MISSING_MOVED:.0%} or more, or a PSI of {PSI_MOVED} or more, and at least twice the same comparison a year "
          "before). The cache is today's build of the history: what the live serve lacked on the day does not show here.",
          "", f"Held full arm (run {HELD_RUN}): " + "; ".join(f"{k} {'used' if v['held'] else 'fitted again'} ({v['why']})"
                                                              for k, v in res["reuse"]["parts"].items()) + "."]
    md += where_markdown(res.get("where"))
    top = shifts[shifts.moved != ""].copy()
    top["most"] = top[["year_on_year_psi", "half_on_half_psi"]].astype(float).max(axis=1)
    md += ["", "### Features that moved", ""]
    if len(top):
        md += ["| Feature | Set | Why | Missing, a year before | Now | Mean shift (SD) | PSI | Placebo PSI | "
               "PSI on Feb-Jul | Placebo |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in top.sort_values("most", ascending=False).head(40).itertuples():
            md.append(f"| {r.feature} | {r.set} | {r.moved} | {r.year_on_year_missing_then} | {r.year_on_year_missing_now} | "
                      f"{r.year_on_year_mean_shift_sd} | {r.year_on_year_psi} | {r.year_on_year_psi_placebo} | "
                      f"{r.half_on_half_psi} | {r.half_on_half_psi_placebo} |")
        md += ["", "Every feature: feature_shifts.csv; every feature and month: feature_months.csv."]
    else:
        md.append("None.")
    md += ["", "### Coverage by month (every modelling row, priced or not)", "",
           "| Month | Races | Wholly priced | Runners with a BSP | Field | Ungraded | SP book | Matched a race (median, win) | "
           "Log gap SP to pre-off price |", "|---|---|---|---|---|---|---|---|---|"]
    for r in by_month.itertuples():
        md.append(f"| {r.month} | {r.races:,} | {r.races_wholly_priced:.4f} | {r.runners_with_bsp:.4f} | {r.mean_field:.3f} | "
                  f"{r.open_or_ungraded:.3f} | {r.sp_book:.4f} | {r.matched_median} | {r.sp_against_ppwap} |")
    md += ["", f"Price files: {res['price_files']}. PSI of the race mix, August to October 2026 against a year before "
           f"(and the placebo): {json.dumps(res['mix_psi'])}", "", "### Races by track, August to October", "",
           "| Track | 2025 | 2026 | Priced 2025 | 2026 | Field 2025 | 2026 | Grade 2025 | 2026 |",
           "|---|---|---|---|---|---|---|---|---|"]
    t = by_track[by_track.month.str[5:].isin(["08", "09", "10"])]
    pool = {}
    for y in ("2025", "2026"):
        g = t[t.month.str[:4] == y]
        for name, q in g.groupby("track"):
            mean = lambda c: float((q[c] * q.races).sum() / q.races.sum())
            pool[(name, y)] = (int(q.races.sum()), mean("races_wholly_priced"), mean("mean_field"), mean("mean_grade"))
    for name in sorted({k for k, _ in pool}):
        a, b = pool.get((name, "2025")), pool.get((name, "2026"))
        c = lambda v, i, n=3: "0" if v is None and i == 0 else "" if v is None or not np.isfinite(v[i]) else \
            f"{v[i]:,}" if i == 0 else f"{v[i]:.{n}f}"
        md.append(f"| {name} | " + " | ".join(f"{c(a, i)} | {c(b, i)}" for i in range(4)) + " |")
    md += data_markdown(res["data"])
    return "\n".join(md) + "\n"


def markdown(res: dict) -> str:
    r1, r2 = res["rules"]["attributes_inflated"], res["rules"]["trainer_leaves_refit"]
    P = res["paired"]["periods"]
    word = lambda b: "passed" if b else "failed"
    exp = res.get("lays", {}).get("full", {}).get(SINCE, {})
    md = [f"## Why the residual's gain went in August to October 2026 ({TAG})", "",
          f"1. attributes_inflated: **{word(r1['passed'])}**. Without the trainer, sire, sex and age columns the residual "
          f"keeps {r1['kept_of_full']} (90% {r1['90%']}) of its gain to June 2026; the bar is under {r1['bar']}.",
          f"2. trainer_leaves_refit: **{word(r2['passed'])}**. Without the trainer columns the gain changes by "
          f"{r2['less_full']} a race (90% {r2['90%']}) on July 2025 to November 2026; the lower bound must be above "
          f"{r2['tolerance']}.", "",
          ("Rule 1 passed: the expected return is set from July 2026 on" if r1["passed"] else
           "Rule 1 failed: the attributes do not account for half of the older gain. From July 2026 on, beside")
          + f": the bottom tenth laid at the win SP, {exp.get('roi_%')}% of liability (90% {exp.get('roi_90%')}, "
          f"{exp.get('lays')} lays).", "",
          f"{res['paired']['races']:,} races on {res['paired']['days']:,} days, every arm on the same races and seeds; 90% "
          f"from {res['paired']['n_boot']:,} draws of the days (seed {res['paired']['seed']}). Gains over the BSP, above 0 "
          "is better. A cost of dropping a column can be real signal as well as look-ahead.", "",
          "| Period | Races | Arm | Win gain a race | Less full | First two | Less full | Finish | Slope |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p, x in P.items():
        for a, m in x["arms"].items():
            md.append(f"| {p} | {x['races']:,} | {a} | {_cell(m['win'])} | {_cell(m['win'].get('less_full')) if a != 'full' else ''} | "
                      f"{_cell(m['place'])} | {_cell(m['place'].get('less_full')) if a != 'full' else ''} | "
                      f"{_cell(m['finish'])} | {_cell(m['slope'])} |")
    md += ["", "### The fade: January 2024 to June 2026 less August to October 2026", "",
           "| Arm | Win gain lost a race | Less full's loss | Slope lost |", "|---|---|---|---|"]
    for a, m in res["paired"]["fade"].items():
        md.append(f"| {a} | {_cell(m['win'])} | {_cell(m['win'].get('less_full')) if a != 'full' else ''} | {_cell(m['slope'])} |")
    if res.get("lays"):
        md += ["", "### Beside the rules: the bottom tenth laid at the win SP (a lay risking 1, 2% off a race's gain)", "",
               "| Arm | Period | Lays | Return on liability % (90%) | A/E |", "|---|---|---|---|---|"]
        for a, q in res["lays"].items():
            for p, b in q.items():
                md.append(f"| {a} | {p} | {b.get('lays')} | {b.get('roi_%')} ({b.get('roi_90%')}) | "
                          f"{(b.get('ae') or {}).get('ae')} |")
    md += ["", "### By month (win gain a race)", "", "| Month | Races | Full | No trainer less full | No attributes less full |",
           "|---|---|---|---|---|"]
    for m, x in res["by_month"].items():
        a = x["arms"]
        md.append(f"| {m} | {x['races']:,} | {_cell(a['full']['win'])} | {_cell(a['no_trainer']['win']['less_full'])} | "
                  f"{_cell(a['no_attributes']['win']['less_full'])} |")
    if "where" in res:
        md += where_markdown(res["where"])
    if "data" in res:
        md += data_markdown(res["data"])
        md += ["", f"Features: {json.dumps(res['features'])}. Cache {json.dumps(res['cache'])}. Full arm: "
               + "; ".join(f"{k} {'held' if v['held'] else 'fitted again'}" for k, v in res["reuse"]["parts"].items()) + ". "
               f"Constants off the BSP before each fold: {json.dumps(res['constants'])}"]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--diagnose", action="store_true", help="the diagnostic: no fit; writes the frame the reading needs")
    ap.add_argument("--arm", choices=ARMS, help="fit one arm on --year --half")
    ap.add_argument("--year", type=int, choices=(2024, 2025, 2026))
    ap.add_argument("--half", type=int, choices=(1, 2))
    ap.add_argument("--read", help="the folder holding every fitted part: the paired reading")
    ap.add_argument("--held", help=f"the folder holding run {HELD_RUN}'s parts (the full arm)")
    ap.add_argument("--diagnosis", help="the diagnostic step's folder (with --read)")
    ap.add_argument("--out", default="out/residual_fade")
    a = ap.parse_args(argv)
    held, out = Path(a.held) if a.held else None, Path(a.out)
    if a.diagnose:
        return diagnose(held, out)
    if a.arm:
        if a.year is None or a.half is None:
            ap.error("--arm needs --year and --half")
        return fit_arm(a.arm, a.year, a.half, out)
    if a.read:
        if not a.diagnosis:
            ap.error("--read needs --diagnosis")
        return read(Path(a.read), held, Path(a.diagnosis), out)
    ap.error("--diagnose, --arm or --read")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

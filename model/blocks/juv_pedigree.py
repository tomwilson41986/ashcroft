"""Pedigree with two-year-olds: the sire's, the dam's and the damsire's juveniles, first time out and over their runs,
and the horse's age in days from its foaling date (2yo model).

The owner's ask (1 Dec 2026): "Sire with 2yos, Sire FTO with 2yos, Dam with 2yos, Dam FTO with 2yos, Sire
improvement over 2yo runs, Dam improvement over 2yo runs, DamSire 2yos, Age in Days - use Foal Date. All imagineable
metrics to evaluate pedigree performance with 2yos."

Every record reads two-year-old runs on days strictly before the race (model/race_shape.asof_decayed_mean), half-life
two years unless named, shrunk toward the population's level with the weight of K runs. Outcomes (juvenile/common.py
outcomes, post-race, history only): lbsc race-centred pounds beaten (the primary outcome, owner 18 Nov 2026), nfp
normalised finishing position, win, plc (first three), ae won less the Betfair SP book chance, perf the rating-scale
performance figure. A step is a horse's run against its own previous run (positive = better).

  sire with 2yos
    jp_sire_{lbsc,nfp,win,plc,ae,perf}   the sire's two-year-olds, shrunk to all two-year-olds
    jp_sire_n                            effective runs behind it
    jp_sire_recent_lbsc                  the same over a 120-day half-life (a sire having a good year)
    jp_sire_runners / jp_sire_wtr        his distinct two-year-old runners so far, and winners to runners (shrunk)
    jp_sire_crop                         this foal crop less his earliest crop seen racing (0: first crop)
  sire first time out
    jp_sire_fto_{lbsc,nfp,win,ae}, jp_sire_fto_n
    jp_sire_fto_gap                      his debutants' lbsc less all his two-year-olds' (do they need the run)
  sire by conditions (shrunk to his own two-year-old level)
    jp_sire_sex_lbsc (colts / fillies), jp_sire_dist_lbsc (5f, 6f, 7f+), jp_sire_surf_lbsc (turf / all-weather),
    jp_sire_going_lbsc (firm, good, soft, standard), jp_sire_season_lbsc (Mar-May, Jun-Aug, Sep on)
  sire improvement over two-year-old runs
    jp_sire_step_{lbsc,nfp,perf}         his two-year-olds' step from one run to the next
    jp_sire_step12_lbsc                  the debut-to-second-run step
    jp_sire_step_now_lbsc                the step into today's run number, shrunk to all sires at it
    jp_sire_curve_lbsc                   his two-year-olds' lbsc at run 3 on less at run 1
  dam with 2yos (her other foals only: the horse itself left out; K = 5 runs)
    jp_dam_{lbsc,nfp,win,ae,perf}, jp_dam_n
    jp_dam_foals / jp_dam_winners        her other foals that ran / won at two
    jp_dam_fto_{lbsc,win,ae}, jp_dam_fto_n
    jp_dam_step_lbsc / jp_dam_step_perf  their run-to-run step
  damsire with 2yos
    jp_ds_{lbsc,nfp,win,ae}, jp_ds_fto_lbsc, jp_ds_step_lbsc, jp_ds_n
    jp_nick_lbsc                         sire x damsire two-year-olds, shrunk to the sire's level
  age (foaling date: juvenile/sources/foal_dates.py, the Timeform feed; a fixed fact printed on the card)
    jp_age_days                          days from foaling to the race
    jp_age_vs_field                      that less the race's mean (runners with a date)
    jp_age_pct                           its rank in the race, 1 the oldest
    jp_foal_doy                          the foaling day of the year
  in the race (card-safe: every reading is from earlier days)
    jp_sire_vs_field / jp_dam_vs_field   jp_sire_lbsc / jp_dam_lbsc less the race's mean

Juvenile rows only.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, num, outcomes, run_no
from juvenile.sources.sale_lots import dam_key
from model.blocks.juv_trainer_imp import _horse_history
from model.freshness_features import _col, _Days
from model.race_shape import asof_decayed_mean, day_index, race_key
from model.shrinkage import shrunk_mean

log = logging.getLogger(__name__)

FEATURES = ["jp_sire_lbsc", "jp_sire_nfp", "jp_sire_win", "jp_sire_plc", "jp_sire_ae", "jp_sire_perf", "jp_sire_n",
            "jp_sire_recent_lbsc", "jp_sire_runners", "jp_sire_wtr", "jp_sire_crop",
            "jp_sire_fto_lbsc", "jp_sire_fto_nfp", "jp_sire_fto_win", "jp_sire_fto_ae", "jp_sire_fto_n",
            "jp_sire_fto_gap",
            "jp_sire_sex_lbsc", "jp_sire_dist_lbsc", "jp_sire_surf_lbsc", "jp_sire_going_lbsc", "jp_sire_season_lbsc",
            "jp_sire_step_lbsc", "jp_sire_step_nfp", "jp_sire_step_perf", "jp_sire_step12_lbsc",
            "jp_sire_step_now_lbsc", "jp_sire_curve_lbsc",
            "jp_dam_lbsc", "jp_dam_nfp", "jp_dam_win", "jp_dam_ae", "jp_dam_perf", "jp_dam_n", "jp_dam_foals",
            "jp_dam_winners", "jp_dam_fto_lbsc", "jp_dam_fto_win", "jp_dam_fto_ae", "jp_dam_fto_n",
            "jp_dam_step_lbsc", "jp_dam_step_perf",
            "jp_ds_lbsc", "jp_ds_nfp", "jp_ds_win", "jp_ds_ae", "jp_ds_fto_lbsc", "jp_ds_step_lbsc", "jp_ds_n",
            "jp_nick_lbsc",
            "jp_age_days", "jp_age_vs_field", "jp_age_pct", "jp_foal_doy",
            "jp_sire_vs_field", "jp_dam_vs_field"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "horse_sex", "career_runs", "stallion", "dam",
         "dam_stallion", "dist_furlongs", "surface_type", "going_description", "placing_numerical", "total_dst_bt",
         "number_of_runners", "bfsp", "LB", "official_rating"]
JUV_AGE = 2
DEBUT_RUNS = 0
RUN_DIV = 1
K = 30.0
K_CELL = 20.0
K_DAM = 5.0
K_WTR = 5.0
HALFLIFE = 730.0
RECENT = 120.0
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FOALS_PATH = os.environ.get("JUVENILE_FOALS", os.path.join(_ROOT, "data", "juvenile", "foal_dates.parquet"))
# Fabricated foaling dates for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4, "RUN_DIV": 2,
              "FOALS_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_foals_synthetic.csv")}


@lru_cache(maxsize=2)
def _foals(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        log.warning("juv_pedigree: no foaling dates at %s; the age readings missing", path)
        return None
    t = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
    t["foaling_date"] = pd.to_datetime(t["foaling_date"], errors="coerce")
    t["foal_year"] = pd.to_numeric(t["foal_year"], errors="coerce")
    return t.dropna(subset=["foaling_date", "foal_year"])


def _plc(df: pd.DataFrame) -> np.ndarray:
    from model.form_windows import run_measures
    return run_measures(df)["plc"]


def _excl(fam, horse, hist, value, day, halflife=None):
    """The family's (e.g. the dam's) earlier rows less the horse's own: (mean, effective runs)."""
    halflife = HALFLIFE if halflife is None else halflife
    mf, nf = asof_decayed_mean(np.where(hist, fam, -1), day, value, np.where(fam >= 0, fam, -1), day, halflife)
    mh, nh = asof_decayed_mean(np.where(hist, horse, -1), day, value, np.where(horse >= 0, horse, -1), day, halflife)
    n = np.clip(nf - nh, 0.0, None)
    s = np.nan_to_num(mf) * nf - np.nan_to_num(mh) * nh
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, s / np.where(n > 1e-9, n, 1.0), np.nan), n


def _vs_field(x: np.ndarray, race: np.ndarray) -> np.ndarray:
    return x - pd.Series(x).groupby(race).transform("mean").to_numpy()


def _earliest_crop_before(sire: np.ndarray, day: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Per row, the earliest foaling year among the sire's runners on days strictly before (any age; card fields)."""
    ok = (sire >= 0) & np.isfinite(fy)
    d = pd.DataFrame({"s": sire[ok], "d": day[ok], "fy": fy[ok]})
    g = d.groupby(["s", "d"])["fy"].min().groupby(level="s").cummin()
    prev = g.groupby(level="s").shift(1).rename("prev").reset_index()
    q = pd.DataFrame({"s": sire, "d": day}).merge(prev, on=["s", "d"], how="left")
    return q["prev"].to_numpy(dtype=float)


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    race = pd.factorize(race_key(df))[0]
    o = outcomes(df)
    o["plc"] = _plc(df)
    n_rows = len(df)
    zero = np.zeros(n_rows, dtype=np.int64)
    zq = np.where(juv, 0, -1)
    cols: dict[str, np.ndarray] = {}

    def pop(hist, value, halflife=None):
        return level_mean(zero, hist, value, day, zq, HALFLIFE if halflife is None else halflife)

    sire_name = df["stallion"].map(dam_key)
    s = codes(sire_name)
    sq = np.where(juv, s, -1)

    # --- sire with two-year-olds
    for m in ("lbsc", "nfp", "win", "plc", "ae", "perf"):
        v = o["won"] if m == "win" else o[m]
        cols[f"jp_sire_{m}"], n = cell_mean(s, juv, v, day, sq, pop(juv, v), K, HALFLIFE)
        if m == "lbsc":
            cols["jp_sire_n"] = n
    cols["jp_sire_recent_lbsc"], _ = cell_mean(s, juv, o["lbsc"], day, sq, pop(juv, o["lbsc"], RECENT), K, RECENT)

    # distinct runners and winners at two (a horse's first two-year-old run; its first two-year-old win)
    hcode = codes(df["horse_name"])
    H = _Days(hcode, day)
    first = juv & (H.pos[H.inv] == 0) & H.row_ok
    wb = H.per_block(o["won"], how="max")
    cum = pd.Series(np.nan_to_num(wb)).groupby(H.key).cumsum().to_numpy() - np.nan_to_num(wb)
    first_win = H.to_rows(np.where(np.isfinite(wb), ((wb == 1) & (cum == 0)).astype(float), np.nan))
    ones = np.ones(n_rows)
    _, runners = asof_decayed_mean(np.where(first, s, -1), day, ones, sq, day)
    mw, nw = asof_decayed_mean(np.where(juv, s, -1), day, first_win, sq, day)
    winners = np.nan_to_num(mw) * nw
    _, pr = asof_decayed_mean(np.where(first, 0, -1), day, ones, zq, day)
    pm, pn = asof_decayed_mean(np.where(juv, 0, -1), day, first_win, zq, day)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_wtr = np.where(pr > 0, np.nan_to_num(pm) * pn / np.where(pr > 0, pr, 1.0), np.nan)
    cols["jp_sire_runners"] = runners
    cols["jp_sire_wtr"] = shrunk_mean(winners, runners, p_wtr, K_WTR)

    year = pd.to_datetime(df["race_date"]).dt.year.to_numpy(dtype=float)
    fy = year - num(df, "horse_age")
    cols["jp_sire_crop"] = fy - _earliest_crop_before(s, day, fy)

    # --- sire first time out
    for m in ("lbsc", "nfp", "win", "ae"):
        v = o["won"] if m == "win" else o[m]
        cols[f"jp_sire_fto_{m}"], n = cell_mean(s, deb, v, day, sq, pop(deb, v), K, HALFLIFE)
        if m == "lbsc":
            cols["jp_sire_fto_n"] = n
    cols["jp_sire_fto_gap"] = cols["jp_sire_fto_lbsc"] - cols["jp_sire_lbsc"]

    # --- sire by conditions, shrunk to his own two-year-old level
    sex = _col(df, "horse_sex", "").fillna("").astype(str).str.strip().str.lower().str[:1]
    sex = np.where(sex.isin(["f", "m"]), "f", np.where(sex != "", "c", ""))
    dist = num(df, "dist_furlongs")
    dband = np.select([dist < 5.75, dist < 6.75, dist >= 6.75], ["5", "6", "7"], default="")
    surf = _col(df, "surface_type", "").fillna("").astype(str).str.lower()
    sband = np.where(surf.str.contains("turf"), "t", np.where(surf.str.strip() != "", "a", ""))
    going = _col(df, "going_description", "").fillna("").astype(str).str.lower()
    gband = np.select([going.str.contains("standard|slow|fast \\(aw"), going.str.contains("firm"),
                       going.str.contains("soft|heavy|yielding"), going.str.contains("good")],
                      ["a", "f", "s", "g"], default="")
    month = pd.to_datetime(df["race_date"]).dt.month.to_numpy()
    season = np.select([month <= 5, month <= 8], ["e", "m"], default="l")
    for name, band in (("sex", sex), ("dist", dband), ("surf", sband), ("going", gband), ("season", season)):
        c = codes(sire_name, band)
        cols[f"jp_sire_{name}_lbsc"], _ = cell_mean(c, juv, o["lbsc"], day, np.where(juv, c, -1),
                                                    cols["jp_sire_lbsc"], K_CELL, HALFLIFE)

    # --- sire improvement over two-year-old runs
    steps = {}
    for m in ("lbsc", "nfp", "perf"):
        b, p1, _, _, _ = _horse_history(H, o[m])
        steps[m] = np.where(juv, H.to_rows(b - p1), np.nan)            # post-race: history only
    for m in ("lbsc", "nfp", "perf"):
        cols[f"jp_sire_step_{m}"], _ = cell_mean(s, juv, steps[m], day, sq, pop(juv, steps[m]), K, HALFLIFE)
    k = run_no(df, div=RUN_DIV)
    kk = np.where(np.isfinite(k), np.nan_to_num(k).astype(np.int64), -1)
    two = juv & (k == 2)
    cols["jp_sire_step12_lbsc"], _ = cell_mean(s, two, steps["lbsc"], day, sq, pop(two, steps["lbsc"]), K, HALFLIFE)
    sk = codes(sire_name, k)
    prior_k = level_mean(kk, juv, steps["lbsc"], day, np.where(juv, kk, -1), HALFLIFE)
    cols["jp_sire_step_now_lbsc"], _ = cell_mean(sk, juv, steps["lbsc"], day, np.where(juv, sk, -1), prior_k,
                                                 K_CELL, HALFLIFE)
    late = juv & (k >= 3)
    first_run = juv & (k == 1)
    l3, _ = cell_mean(s, late, o["lbsc"], day, sq, pop(late, o["lbsc"]), K, HALFLIFE)
    l1, _ = cell_mean(s, first_run, o["lbsc"], day, sq, pop(first_run, o["lbsc"]), K, HALFLIFE)
    cols["jp_sire_curve_lbsc"] = l3 - l1

    # --- dam with two-year-olds: her other foals
    dam_name = df["dam"].map(dam_key)
    d = codes(dam_name)
    dh = codes(dam_name, df["horse_name"])
    for m in ("lbsc", "nfp", "win", "ae", "perf"):
        v = o["won"] if m == "win" else o[m]
        mm, n = _excl(d, dh, juv, v, day)
        cols[f"jp_dam_{m}"] = shrunk_mean(np.nan_to_num(mm) * n, n, pop(juv, v), K_DAM)
        if m == "lbsc":
            cols["jp_dam_n"] = n
    _, cols["jp_dam_foals"] = _excl(d, dh, first, ones, day, np.inf)
    mwd, nwd = _excl(d, dh, juv, first_win, day, np.inf)
    cols["jp_dam_winners"] = np.nan_to_num(mwd) * nwd
    for m in ("lbsc", "win", "ae"):
        v = o["won"] if m == "win" else o[m]
        mm, n = _excl(d, dh, deb, v, day)
        cols[f"jp_dam_fto_{m}"] = shrunk_mean(np.nan_to_num(mm) * n, n, pop(deb, v), K_DAM)
        if m == "lbsc":
            cols["jp_dam_fto_n"] = n
    for m in ("lbsc", "perf"):
        mm, n = _excl(d, dh, juv, steps[m], day)
        cols[f"jp_dam_step_{m}"] = shrunk_mean(np.nan_to_num(mm) * n, n, pop(juv, steps[m]), K_DAM)

    # --- damsire with two-year-olds
    ds_name = df["dam_stallion"].map(dam_key)
    ds = codes(ds_name)
    dsq = np.where(juv, ds, -1)
    for m in ("lbsc", "nfp", "win", "ae"):
        v = o["won"] if m == "win" else o[m]
        cols[f"jp_ds_{m}"], n = cell_mean(ds, juv, v, day, dsq, pop(juv, v), K, HALFLIFE)
        if m == "lbsc":
            cols["jp_ds_n"] = n
    cols["jp_ds_fto_lbsc"], _ = cell_mean(ds, deb, o["lbsc"], day, dsq, pop(deb, o["lbsc"]), K, HALFLIFE)
    cols["jp_ds_step_lbsc"], _ = cell_mean(ds, juv, steps["lbsc"], day, dsq, pop(juv, steps["lbsc"]), K, HALFLIFE)
    nick = codes(sire_name, ds_name)
    cols["jp_nick_lbsc"], _ = cell_mean(nick, juv, o["lbsc"], day, np.where(juv, nick, -1), cols["jp_sire_lbsc"],
                                        K_CELL, HALFLIFE)

    # --- age in days from the foaling date
    age = np.full(n_rows, np.nan)
    doy = np.full(n_rows, np.nan)
    foals = _foals(FOALS_PATH)
    if foals is not None:
        from betfair_prices import normalise_horse
        q = pd.DataFrame({"horse_norm": df["horse_name"].map(normalise_horse).to_numpy(), "foal_year": fy})
        hit = q.merge(foals[["horse_norm", "foal_year", "foaling_date"]], on=["horse_norm", "foal_year"], how="left")
        fd = pd.to_datetime(hit["foaling_date"])
        age = (pd.to_datetime(df["race_date"]).to_numpy() - fd.to_numpy()) / np.timedelta64(1, "D")
        age = np.asarray(age, dtype=float)
        doy = fd.dt.day_of_year.to_numpy(dtype=float)
    age_j = np.where(juv, age, np.nan)
    cols["jp_age_days"], cols["jp_foal_doy"] = age, doy
    cols["jp_age_vs_field"] = _vs_field(age_j, race)
    cols["jp_age_pct"] = pd.Series(age_j).groupby(race).rank(ascending=False, pct=True).to_numpy()

    # --- in the race
    cols["jp_sire_vs_field"] = _vs_field(np.where(juv, cols["jp_sire_lbsc"], np.nan), race)
    cols["jp_dam_vs_field"] = _vs_field(np.where(juv, cols["jp_dam_lbsc"], np.nan), race)

    new = pd.DataFrame({c: np.where(juv, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

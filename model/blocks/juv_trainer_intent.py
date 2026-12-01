"""What a yard's choices say about its two-year-old: where, in what, how soon, and when it starts (2yo model).

The owner's ask (1 Dec 2026): "Trainer intent - track placement, race placement, days between runs, debut month
etc". Each reading sets today's choice against the yard's own habit with two-year-olds on earlier days (half-life
two years), and the yard's record when it makes that choice:

  track placement
    ti_track_share_debut   share of the yard's debutants it started at this track
    ti_track_share_all     share of all its two-year-old runs at this track
    ti_track_lbsc_rel      its two-year-olds' pounds beaten (race-centred) here, less its average everywhere
  race placement
    ti_prize_vs_usual      log of today's prize less the yard's usual log prize for a two-year-old at this run number
    ti_class_vs_usual      today's class number less the yard's usual at this run number (negative = higher grade)
    ti_kind_share          share of the yard's two-year-olds at this run number it ran in this kind of race
    ti_field_quality       the field's yards' two-year-old pounds-beaten records, averaged over the other runners
  days between runs
    ti_gap_vs_usual        days since the horse's last run less the yard's usual gap at this run number
    ti_gap_band_ae         the yard's A/E (won less the SP's chance) when it brings a two-year-old back in this
                           band (14 days or less, 15-28, 29-60, more than 60)
  debut month
    ti_debut_doy_vs_usual  on a debut: the day of the year less the yard's usual debut day in earlier seasons
    ti_debut_band_ae       the yard's first-time-out A/E in this part of the season (to May, June-July, later)
  booking
    ti_jockey_share        share of the yard's two-year-old rides that went to today's jockey

Card readings except where a record (lbsc, A/E) is read from earlier days. Juvenile rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, num, outcomes, run_no, subtypes
from model.freshness_features import _col
from model.race_shape import asof_decayed_mean, day_index, race_key

FEATURES = ["ti_track_share_debut", "ti_track_share_all", "ti_track_lbsc_rel", "ti_prize_vs_usual",
            "ti_class_vs_usual", "ti_kind_share", "ti_field_quality", "ti_gap_vs_usual", "ti_gap_band_ae",
            "ti_debut_doy_vs_usual", "ti_debut_band_ae", "ti_jockey_share"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "trainer", "jockey_name",
         "race_name", "race_type", "major", "race_class", "prize_money", "days_since_lr", "dist_furlongs",
         "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "LB", "official_rating"]
JUV_AGE = 2
DEBUT_RUNS = 0
RUN_DIV = 1
# debut timing reads the yard's EARLIER SEASONS: queried from 1 January of the race's year. The block tests'
# synthetic history spans 60 days of one year, so there they query a fixed lag instead (mechanics only).
DEBUT_LAG_DAYS: int | None = None
K = 20.0
HALFLIFE = 730.0
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4, "RUN_DIV": 2, "DEBUT_LAG_DAYS": 10}


def _count(key, hist, day, qkey):
    """Effective earlier rows of each key (decayed), for shares."""
    _, n = asof_decayed_mean(np.where(hist, key, -1), day, np.ones(len(key)), qkey, day, HALFLIFE)
    return n


def _share(num_key, den_key, hist, day, juv):
    a = _count(num_key, hist, day, np.where(juv, num_key, -1))
    b = _count(den_key, hist, day, np.where(juv, den_key, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _kind(df: pd.DataFrame) -> np.ndarray:
    st = subtypes(df)
    out = np.full(len(df), "other", dtype=object)
    for k in ("maiden", "novice", "auction", "nursery", "stakes"):
        out = np.where(st[k] == 1, k, out)
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    o = outcomes(df)
    k = run_no(df, div=RUN_DIV)
    tr = codes(df["trainer"])
    tq = np.where(juv, tr, -1)
    track = df["track"]
    cols = {}

    # track placement
    cols["ti_track_share_debut"] = _share(codes(df["trainer"], track), tr, deb, day, juv)
    cols["ti_track_share_all"] = _share(codes(df["trainer"], track), tr, juv, day, juv)
    base, _ = cell_mean(tr, juv, o["lbsc"], day, tq, 0.0, K, HALFLIFE)
    tt = codes(df["trainer"], track)
    here, _ = cell_mean(tt, juv, o["lbsc"], day, np.where(juv, tt, -1), base, K, HALFLIFE)
    cols["ti_track_lbsc_rel"] = here - base

    # race placement: against the yard's usual at this run number
    tk = codes(df["trainer"], k)
    tkq = np.where(juv, tk, -1)
    prize = pd.to_numeric(_col(df, "prize_money", "").astype(str).str.replace(r"[^0-9.]", "", regex=True),
                          errors="coerce").to_numpy(float)
    lprize = np.where(prize > 0, np.log(prize), np.nan)
    usual = level_mean(tk, juv, lprize, day, tkq, HALFLIFE)
    cols["ti_prize_vs_usual"] = lprize - usual
    cls = pd.to_numeric(_col(df, "race_class", "").astype(str).str.extract(r"(\d)")[0], errors="coerce").to_numpy(float)
    cols["ti_class_vs_usual"] = cls - level_mean(tk, juv, cls, day, tkq, HALFLIFE)
    cols["ti_kind_share"] = _share(codes(df["trainer"], k, _kind(df)), tk, juv, day, juv)
    rec, _ = cell_mean(tr, juv, o["lbsc"], day, tq, 0.0, K, HALFLIFE)   # each yard's 2yo record before today
    rk = race_key(df).to_numpy()
    s = pd.Series(np.where(juv, rec, np.nan))
    tot, cnt = s.groupby(rk).transform("sum").to_numpy(), s.notna().groupby(rk).transform("sum").to_numpy()
    own = np.nan_to_num(np.where(juv, rec, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        cols["ti_field_quality"] = np.where(cnt > 1, (tot - own) / (cnt - np.isfinite(np.where(juv, rec, np.nan))),
                                            np.nan)

    # days between runs
    gap = num(df, "days_since_lr")
    gap = np.where(gap > 0, gap, np.nan)
    cols["ti_gap_vs_usual"] = gap - level_mean(tk, juv & np.isfinite(gap), gap, day, tkq, HALFLIFE)
    band = np.select([gap <= 14, gap <= 28, gap <= 60, gap > 60], ["a", "b", "c", "d"], default="")
    tb = codes(df["trainer"], band)
    ae_all, _ = cell_mean(tr, juv, o["ae"], day, tq, 0.0, K, HALFLIFE)
    cols["ti_gap_band_ae"], _ = cell_mean(tb, juv, o["ae"], day, np.where(juv, tb, -1), ae_all, K, HALFLIFE)

    # debut month: against the yard's debuts in EARLIER SEASONS (queried from 1 January of the race's year)
    d = pd.to_datetime(df["race_date"], errors="coerce")
    doy = d.dt.dayofyear.to_numpy(float)
    jan1 = (pd.to_datetime(d.dt.year.astype("Int64").astype(str) + "-01-01", errors="coerce").values
            .astype("datetime64[D]").astype(np.int64))
    jan1 = np.where(d.isna().to_numpy(), -1, jan1)
    if DEBUT_LAG_DAYS is not None:
        jan1 = np.where(day >= 0, day - DEBUT_LAG_DAYS, -1)
    m, n = asof_decayed_mean(np.where(deb, tr, -1), day, doy, np.where(deb, tr, -1), jan1, HALFLIFE)
    cols["ti_debut_doy_vs_usual"] = np.where(deb & (n > 0), doy - m, np.nan)
    mb = np.select([doy <= 151, doy <= 212, doy > 212], ["early", "mid", "late"], default="")
    tdb = codes(df["trainer"], mb)
    fto_all, _ = cell_mean(tr, deb, o["ae"], day, tq, 0.0, K, HALFLIFE)
    cols["ti_debut_band_ae"], _ = cell_mean(tdb, deb, o["ae"], day, np.where(juv, tdb, -1), fto_all, K, HALFLIFE)

    # booking
    cols["ti_jockey_share"] = _share(codes(df["trainer"], df["jockey_name"]), tr, juv, day, juv)

    new = pd.DataFrame({c: np.where(juv, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

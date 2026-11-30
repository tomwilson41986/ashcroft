"""A yard's record with two-year-olds: first time out, the step from the first run to the next, the races and
courses it targets, and its jockey bookings (2yo model, docs/juvenile_model_plan.md).

The owner's ask (30 Nov 2026): "trainer records with 2yos; first time out, improvement between runs, target
races, target tracks. Jockey combo". Over earlier days only, the trainer's two-year-old runs:

    jt_2yo_lbsc / jt_2yo_ae     every 2yo run: pounds beaten centred in the race; won less the market's chance
    jt_fto_lbsc / jt_fto_ae     its debutants only
    jt_fto_mkt                  how the market rated its debutants: mean log(market probability x field size)
    jt_imp12                    its horses' second run against their first, race-centred pounds (positive = better)
    jt_imp23                    the third against the second
    jt_kind_ae                  the yard's A/E in this kind of 2yo race (maiden, novice, auction, nursery, stakes,
                                other): a target race reads high
    jt_track_ae                 its 2yo A/E at this course
    jt_track_debut_share        the share of its debutants it started at this course: where it brings the good ones
    jt_tj_ae / jt_tj_lbsc       this trainer and jockey together with 2yos
    jt_fto_n                    the effective number of debut runs behind the debut readings

Every reading is a time-decayed mean (half-life two years) shrunk toward its population level (the
nz_trial_figures trainer adjustment's approach: a yard with few runs reads near the average).
Juvenile rows only (horse_age == JUV_AGE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import codes, is_debut, is_juvenile, num, outcomes, subtypes
from model.freshness_features import _Days
from model.race_shape import asof_decayed_mean, day_index, field_size
from model.shrinkage import shrunk_mean

FEATURES = ["jt_2yo_lbsc", "jt_2yo_ae", "jt_fto_lbsc", "jt_fto_ae", "jt_fto_mkt", "jt_imp12", "jt_imp23",
            "jt_kind_ae", "jt_track_ae", "jt_track_debut_share", "jt_tj_ae", "jt_tj_lbsc", "jt_fto_n"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "trainer", "jockey_name",
         "race_name", "race_type", "major", "race_class", "dist_furlongs", "placing_numerical", "total_dst_bt",
         "number_of_runners", "bfsp", "official_rating", "LB"]
JUV_AGE = 2
DEBUT_RUNS = 0
HALFLIFE = 730.0
K = {"all": 30.0, "fto": 20.0, "imp": 15.0, "cell": 20.0}
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4}


def _kind(df: pd.DataFrame) -> np.ndarray:
    st = subtypes(df)
    out = np.full(len(df), "other", dtype=object)
    for k in ("maiden", "novice", "auction", "nursery", "stakes"):   # later wins: stakes over novice, etc.
        out = np.where(st[k] == 1, k, out)
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    o = outcomes(df)
    trainer = codes(df["trainer"])
    tq = np.where(juv, trainer, -1)

    def mean(key, hist_mask, value, prior, k, qkey=None):
        hk = np.where(hist_mask, key, -1)
        m, n = asof_decayed_mean(hk, day, value, tq if qkey is None else qkey, day, HALFLIFE)
        return shrunk_mean(np.nan_to_num(m) * n, n, prior, k), n

    cols = {}
    cols["jt_2yo_lbsc"], _ = mean(trainer, juv, o["lbsc"], 0.0, K["all"])
    cols["jt_2yo_ae"], _ = mean(trainer, juv, o["ae"], 0.0, K["all"])
    cols["jt_fto_lbsc"], n_fto = mean(trainer, juv & deb, o["lbsc"], 0.0, K["fto"])
    cols["jt_fto_ae"], _ = mean(trainer, juv & deb, o["ae"], 0.0, K["fto"])
    with np.errstate(invalid="ignore", divide="ignore"):
        conf = np.log(o["p_mkt"] * field_size(df).to_numpy(dtype=float))
    cols["jt_fto_mkt"], _ = mean(trainer, juv & deb, conf, 0.0, K["fto"])
    cols["jt_fto_n"] = n_fto

    # the step between runs: each horse's run against its previous racing day's, credited on the later day
    horse = codes(df["horse_name"])
    H = _Days(horse, day)
    v = H.per_block(o["lbsc"])
    prev = np.where(H.prev >= 0, v[np.clip(H.prev, 0, None)], np.nan)
    step = H.to_rows(v - prev)
    runs = num(df, "career_runs")
    cols["jt_imp12"], _ = mean(trainer, juv & (runs == 1), step, 0.0, K["imp"])
    cols["jt_imp23"], _ = mean(trainer, juv & (runs == 2), step, 0.0, K["imp"])

    kind = codes(df["trainer"], _kind(df))
    cols["jt_kind_ae"], _ = mean(kind, juv, o["ae"], cols["jt_2yo_ae"], K["cell"], np.where(juv, kind, -1))
    trk = codes(df["trainer"], df["track"])
    cols["jt_track_ae"], _ = mean(trk, juv, o["ae"], cols["jt_2yo_ae"], K["cell"], np.where(juv, trk, -1))
    one = np.ones(len(df))
    _, n_trk = asof_decayed_mean(np.where(juv & deb, trk, -1), day, one, np.where(juv, trk, -1), day, HALFLIFE)
    _, n_all = asof_decayed_mean(np.where(juv & deb, trainer, -1), day, one, tq, day, HALFLIFE)
    with np.errstate(invalid="ignore", divide="ignore"):
        cols["jt_track_debut_share"] = np.where(n_all > 0, n_trk / n_all, np.nan)
    tj = codes(df["trainer"], df["jockey_name"])
    cols["jt_tj_ae"], _ = mean(tj, juv, o["ae"], cols["jt_2yo_ae"], K["cell"], np.where(juv, tj, -1))
    cols["jt_tj_lbsc"], _ = mean(tj, juv, o["lbsc"], cols["jt_2yo_lbsc"], K["cell"], np.where(juv, tj, -1))

    new = pd.DataFrame({k: np.where(juv, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

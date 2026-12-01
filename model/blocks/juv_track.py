"""Where a debutant can win: each course's record with two-year-olds first time out (2yo model).

The owner's ask (30 Nov 2026): "which tracks are possible to win at FTO vs. not". Per course and trip band
(5-6f, 7f and up), over earlier days only, of the two-year-olds running for the first time there:

    jk_fto_lbsc    their race-centred pounds beaten (the primary outcome), shrunk to 0 with K_CELL runs
    jk_fto_nfp     their normalised finishing position, shrunk to 0.5
    jk_fto_ae      won less the market's probability (actual vs expected at the Betfair SP), shrunk to 0
    jk_fto_win_share  of the course's 2yo races, the share won by a debutant, shrunk to the all-course share
    jk_fto_n       the effective number of debut runs behind the readings
    jk_is_debut_x_ae  jk_fto_ae on a debutant's row, 0 on others (the reading where it applies)

Juvenile rows only. A year's half-life: courses change their programmes slowly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import codes, is_debut, is_juvenile, num, outcomes
from model.race_shape import asof_decayed_mean, day_index
from model.shrinkage import shrunk_mean

FEATURES = ["jk_fto_lbsc", "jk_fto_nfp", "jk_fto_ae", "jk_fto_win_share", "jk_fto_n", "jk_is_debut_x_ae"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "dist_furlongs",
         "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB"]
JUV_AGE = 2
DEBUT_RUNS = 0
HALFLIFE = 365.0
K_CELL = 40.0
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4}


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    dist = num(df, "dist_furlongs")
    band = np.where(dist < 6.5, "sprint", np.where(np.isfinite(dist), "seven_up", ""))
    cell = codes(df["track"], band)
    o = outcomes(df)
    hist = juv & deb
    qcell = np.where(juv, cell, -1)

    def reading(value, prior, k=K_CELL):
        m, n = asof_decayed_mean(np.where(hist, cell, -1), day, value, qcell, day, HALFLIFE)
        return shrunk_mean(np.nan_to_num(m) * n, n, prior, k), n

    lbsc, n = reading(o["lbsc"], 0.0)
    nfp, _ = reading(o["nfp"], 0.5)
    ae, _ = reading(o["ae"], 0.0)

    # share of the course's 2yo races won by a debutant: one value per race, on the winner's row
    won = o["won"] == 1
    win_val = np.where(juv & won, deb.astype(float), np.nan)
    all_m, all_n = asof_decayed_mean(np.where(juv, 0, -1), day, win_val, np.where(juv, 0, -1), day, HALFLIFE)
    m, nn = asof_decayed_mean(np.where(juv, cell, -1), day, win_val, qcell, day, HALFLIFE)
    share = shrunk_mean(np.nan_to_num(m) * nn, nn, all_m, 20.0)

    cols = {"jk_fto_lbsc": lbsc, "jk_fto_nfp": nfp, "jk_fto_ae": ae, "jk_fto_win_share": share, "jk_fto_n": n,
            "jk_is_debut_x_ae": np.where(deb, ae, 0.0)}
    new = pd.DataFrame({k: np.where(juv, v, np.nan) for k, v in cols.items()}, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

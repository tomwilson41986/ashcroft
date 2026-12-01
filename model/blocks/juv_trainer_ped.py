"""A yard with a pedigree: its two-year-olds by sire, by damsire, by family, and the sire's own run-number curve.

The owner's ask (1 Dec 2026): "Trainer / Pedigree - trainer by sire with 2yos, trainer by dam other pedigree
related aspects". Over two-year-old runs on earlier days only (half-life two years), shrunk toward the level above
with the weight of K runs:

    tpd_ts_lbsc / tpd_ts_ae   this yard with this sire's two-year-olds: pounds beaten (race-centred), A/E vs SP,
                              shrunk to the yard's own two-year-old level
    tpd_ts_fto_ae             the same on their debuts
    tpd_tds_lbsc / tpd_tds_ae this yard with this damsire's two-year-olds
    tpd_family_lbsc           this yard's earlier runners out of the same dam (the horse itself left out)
    tpd_family_win            their win rate
    tpd_family_n              the effective runs behind them (0: the yard has not trained the family)
    tpd_sire_k_lbsc           the sire's two-year-olds at this run number, all yards (a sire whose stock improve
                              second time out), shrunk to all sires at that run number
    tpd_ts_prec_lbsc          the yard with sires of this precocity band (the sire's two-year-old win rate on
                              earlier days: under 8%, 8-12%, over 12%)

Juvenile rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, outcomes, run_no
from juvenile.sources.sale_lots import dam_key
from model.race_shape import asof_decayed_mean, day_index

FEATURES = ["tpd_ts_lbsc", "tpd_ts_ae", "tpd_ts_fto_ae", "tpd_tds_lbsc", "tpd_tds_ae", "tpd_family_lbsc",
            "tpd_family_win", "tpd_family_n", "tpd_sire_k_lbsc", "tpd_ts_prec_lbsc"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "trainer", "stallion", "dam",
         "dam_stallion", "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "LB",
         "official_rating"]
JUV_AGE = 2
DEBUT_RUNS = 0
RUN_DIV = 1
K = 20.0
HALFLIFE = 730.0
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4, "RUN_DIV": 2}


def family_excluding_self(fam, horse, hist, value, day, qfam, qhorse):
    """The decayed mean over the family's earlier rows less the horse's own earlier rows, and its weight."""
    mf, nf = asof_decayed_mean(np.where(hist, fam, -1), day, value, qfam, day, HALFLIFE)
    mh, nh = asof_decayed_mean(np.where(hist, horse, -1), day, value, qhorse, day, HALFLIFE)
    sf = np.nan_to_num(mf) * nf
    sh = np.nan_to_num(mh) * nh
    n = np.clip(nf - nh, 0.0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 1e-9, (sf - sh) / np.where(n > 1e-9, n, 1.0), np.nan)
    return m, n


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    o = outcomes(df)
    tr = codes(df["trainer"])
    tq = np.where(juv, tr, -1)
    sire = df["stallion"].map(dam_key)
    cols = {}

    t_lbsc, _ = cell_mean(tr, juv, o["lbsc"], day, tq, 0.0, K, HALFLIFE)
    t_ae, _ = cell_mean(tr, juv, o["ae"], day, tq, 0.0, K, HALFLIFE)
    t_fto, _ = cell_mean(tr, deb, o["ae"], day, tq, 0.0, K, HALFLIFE)
    ts = codes(df["trainer"], sire)
    tsq = np.where(juv, ts, -1)
    cols["tpd_ts_lbsc"], _ = cell_mean(ts, juv, o["lbsc"], day, tsq, t_lbsc, K, HALFLIFE)
    cols["tpd_ts_ae"], _ = cell_mean(ts, juv, o["ae"], day, tsq, t_ae, K, HALFLIFE)
    cols["tpd_ts_fto_ae"], _ = cell_mean(ts, deb, o["ae"], day, tsq, t_fto, K, HALFLIFE)
    tds = codes(df["trainer"], df["dam_stallion"].map(dam_key))
    tdsq = np.where(juv, tds, -1)
    cols["tpd_tds_lbsc"], _ = cell_mean(tds, juv, o["lbsc"], day, tdsq, t_lbsc, K, HALFLIFE)
    cols["tpd_tds_ae"], _ = cell_mean(tds, juv, o["ae"], day, tdsq, t_ae, K, HALFLIFE)

    fam = codes(df["trainer"], df["dam"].map(dam_key))
    horse = codes(df["trainer"], df["dam"].map(dam_key), df["horse_name"])
    m, n = family_excluding_self(fam, horse, juv, o["lbsc"], day, np.where(juv, fam, -1), np.where(juv, horse, -1))
    w, _ = family_excluding_self(fam, horse, juv, o["won"], day, np.where(juv, fam, -1), np.where(juv, horse, -1))
    cols["tpd_family_lbsc"], cols["tpd_family_win"], cols["tpd_family_n"] = m, w, n

    k = run_no(df, div=RUN_DIV)
    kk = np.where(np.isfinite(k), np.nan_to_num(k).astype(np.int64), -1)
    sk = codes(sire, k)
    prior = level_mean(kk, juv, o["lbsc"], day, np.where(juv, kk, -1), HALFLIFE)
    cols["tpd_sire_k_lbsc"], _ = cell_mean(sk, juv, o["lbsc"], day, np.where(juv, sk, -1), prior, K, HALFLIFE)

    s_code = codes(sire)
    s_win = level_mean(s_code, juv, o["won"], day, np.where(juv, s_code, -1), HALFLIFE)
    band = np.select([s_win < 0.08, s_win < 0.12, s_win >= 0.12], ["slow", "mid", "fast"], default="")
    tp = codes(df["trainer"], band)
    cols["tpd_ts_prec_lbsc"], _ = cell_mean(tp, juv, o["lbsc"], day, np.where(juv, tp, -1), t_lbsc, K, HALFLIFE)

    new = pd.DataFrame({c: np.where(juv, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

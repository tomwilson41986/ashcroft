"""The vendor juvenile rating: one figure for how good a consignor's draft is as two-year-olds (2yo model).

The owner's ask (2 Dec 2026): "create a composite vendor juvenile rating". Seven records of the vendor's graduates
(two-year-old runners whose latest public lot it consigned, juvenile/lot_rows.py) on earlier days only, each shrunk
toward the average vendor with the weight of K runs (a vendor with few graduates reads near average), are
standardised across the vendors with a graduate running that day and blended with weights fixed before any test
(not fitted, so the rating cannot learn the outcome it is later judged on):

    0.35  race-centred pounds beaten (the primary outcome, owner's rule of 18 Nov 2026)
    0.15  normalised finishing position (a second measure beside the pounds)
    0.15  pounds beaten first time out (does the draft come ready)
    0.10  the step between consecutive runs, pounds (does it improve)
    0.10  winners to runners (distinct graduates that won at two)
    0.10  won less the Betfair SP's chance (A/E: does the market underrate the draft)
    0.05  the winner's prize per run (log pounds; class of the races won)

    vjr_rating     the blend, in standard deviations of the day's vendors (0 = the average vendor)
    vjr_recent     the same on a half-life of 120 days (this season's draft)
    vjr_fto        a debut blend: first-time-out pounds beaten 0.6, first-time-out win rate 0.4, standardised
    vjr_pct        its percentile among the day's vendors (1 = best)
    vjr_vs_field   vjr_rating less the mean of the race's other runners with a vendor
    vjr_lbs        the pounds-beaten component alone, in pounds
    vjr_n          the vendor's effective graduate runs behind it
    vjr_first      the rating of the consignor of the horse's first lot (the breeder's draft), where it went
                   through more than one ring; the same vendor otherwise

Card readings of earlier days' results. Juvenile rows with a lot only.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from juvenile import lot_rows
from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, outcomes
from model.blocks.juv_pedigree_rating import _blend
from model.blocks.juv_sale import extra_outcomes
from model.blocks.juv_sales import _lots
from model.blocks.juv_trainer_imp import _horse_history
from model.freshness_features import _Days
from model.race_shape import asof_decayed_mean, day_index, race_key
from model.shrinkage import shrunk_mean

FEATURES = ["vjr_rating", "vjr_recent", "vjr_fto", "vjr_pct", "vjr_vs_field", "vjr_lbs", "vjr_n", "vjr_first"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "dam", "stallion",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB",
         "prize_money"]
JUV_AGE = 2
DEBUT_RUNS = 0
K = 20.0
K_WTR = 5.0
HALFLIFE = 730.0
RECENT_HALFLIFE = 120.0
WEIGHTS = {"lbsc": 0.35, "nfp": 0.15, "fto": 0.15, "step": 0.10, "wtr": 0.10, "ae": 0.10, "prize": 0.05}
FTO_WEIGHTS = {"fto": 0.6, "fto_win": 0.4}
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOTS_PATH = os.environ.get("JUVENILE_LOTS", os.path.join(_ROOT, "data", "juvenile", "sale_lots.parquet"))
# Fabricated lots for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4,
              "LOTS_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_lots_synthetic.csv")}


def _components(v, has, deb, day, o, step, first, first_win, halflife):
    n_rows = len(v)
    zero = np.zeros(n_rows, dtype=np.int64)
    zq = np.where(has, 0, -1)
    vq = np.where(has, v, -1)
    fto = has & deb

    def pop(hist, x):
        return level_mean(zero, hist, x, day, zq, HALFLIFE)

    c = {}
    c["lbsc"], n = cell_mean(v, has, o["lbsc"], day, vq, pop(has, o["lbsc"]), K, halflife)
    c["nfp"], _ = cell_mean(v, has, o["nfp"], day, vq, pop(has, o["nfp"]), K, halflife)
    c["fto"], _ = cell_mean(v, fto, o["lbsc"], day, vq, pop(fto, o["lbsc"]), K, halflife)
    c["fto_win"], _ = cell_mean(v, fto, o["won"], day, vq, pop(fto, o["won"]), K, halflife)
    c["step"], _ = cell_mean(v, has, step, day, vq, pop(has, step), K, halflife)
    c["ae"], _ = cell_mean(v, has, o["ae"], day, vq, pop(has, o["ae"]), K, halflife)
    c["prize"], _ = cell_mean(v, has, o["prize"], day, vq, pop(has, o["prize"]), K, halflife)
    ones = np.ones(n_rows)
    _, runners = asof_decayed_mean(np.where(first, v, -1), day, ones, vq, day, halflife)
    mw, nw = asof_decayed_mean(np.where(has, v, -1), day, first_win, vq, day, halflife)
    _, pr = asof_decayed_mean(np.where(first, 0, -1), day, ones, zq, day, halflife)
    pm, pn = asof_decayed_mean(np.where(has, 0, -1), day, first_win, zq, day, halflife)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_wtr = np.where(pr > 0, np.nan_to_num(pm) * pn / np.where(pr > 0, pr, 1.0), np.nan)
    c["wtr"] = shrunk_mean(np.nan_to_num(mw) * nw, runners, p_wtr, K_WTR)
    return c, n


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    rec = lot_rows.row_lots(df, juv, _lots(LOTS_PATH))
    o = outcomes(df)
    o.update(extra_outcomes(df, o))
    v = codes(lot_rows.text(rec, "vendor"))
    has = juv & (v >= 0)

    H = _Days(codes(df["horse_name"]), day)
    b, p1, _, _, _ = _horse_history(H, o["lbsc"])
    step = np.where(juv, H.to_rows(b - p1), np.nan)                   # post-race: history only
    first = has & (H.pos[H.inv] == 0) & H.row_ok
    wb = H.per_block(o["won"], how="max")
    cum = pd.Series(np.nan_to_num(wb)).groupby(H.key).cumsum().to_numpy() - np.nan_to_num(wb)
    first_win = H.to_rows(np.where(np.isfinite(wb), ((wb == 1) & (cum == 0)).astype(float), np.nan))

    c, n = _components(v, has, deb, day, o, step, first, first_win, HALFLIFE)
    rating = _blend(c, WEIGHTS, has, day, v)
    cr, _ = _components(v, has, deb, day, o, step, first, first_win, RECENT_HALFLIFE)
    recent = _blend(cr, WEIGHTS, has, day, v)
    fto = _blend(c, FTO_WEIGHTS, has, day, v)

    one = pd.DataFrame({"day": day, "v": v, "r": rating}).dropna().drop_duplicates(["day", "v"])
    one["pct"] = one.groupby("day")["r"].rank(pct=True)
    pct = pd.DataFrame({"day": day, "v": v}).merge(one[["day", "v", "pct"]], on=["day", "v"], how="left")["pct"]

    rk = race_key(df).to_numpy()
    sr = pd.Series(rating)
    tot = sr.groupby(rk).transform("sum").to_numpy()
    cnt = sr.notna().groupby(rk).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        others = np.where(cnt > 1, (tot - np.nan_to_num(rating)) / (cnt - np.isfinite(rating)), np.nan)

    # the breeder's consignor: the same rating read for the vendor of the horse's first lot
    vf = codes(lot_rows.text(rec, "vendor_first"))
    hf = juv & (vf >= 0)
    cf, _ = _components(vf, hf, deb, day, o, step, hf & (H.pos[H.inv] == 0) & H.row_ok, first_win, HALFLIFE)
    first_rating = _blend(cf, WEIGHTS, hf, day, vf)

    cols = {"vjr_rating": rating, "vjr_recent": recent, "vjr_fto": fto, "vjr_pct": pct.to_numpy(float),
            "vjr_vs_field": rating - others, "vjr_lbs": c["lbsc"], "vjr_n": n, "vjr_first": first_rating}
    keep = juv & (has | hf)
    new = pd.DataFrame({k: np.where(keep, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

"""The vendor who sold a two-year-old: its graduates' juvenile record, overall and by sale, sire, dam, price and
run number (2yo model).

The owner's ask (2 Dec 2026): "Vendor Performance Metrics; rating, prize money, normalised finpos, normalised btn
lengths etc. Vendors with 2yos. Vendors with horses from the sale that horse was sold at. Vendors with sire.
Vendors with dam. Vendors with sales price and sales price bracket. Vendor FTO, 2ndTO, 3rdTO. All possible
metrics we can generate with vendor metrics."

The vendor is the consignor of the horse's latest public lot (juvenile/lot_rows.py: the name before any comma,
letters and digits); a graduate is a two-year-old runner whose latest lot that vendor consigned. Every record reads
graduates' two-year-old runs on days strictly before the race, half-life two years, shrunk toward the level above
with the weight of K runs. Outcomes as juv_sale (lbsc first, the owner's rule of 18 Nov 2026; nfp, perf, the
official rating carried, win, A/E against the Betfair SP, the winner's prize per run).

  the vendor with two-year-olds
    vd_{lbsc,nfp,perf,or,win,ae,prize}, vd_n         shrunk to all vendors
    vd_recent_lbsc                                    over a 120-day half-life (this season's draft)
    vd_runners / vd_wtr                               its distinct graduates so far, and winners to runners
    vd_step_lbsc                                      its graduates' step between consecutive runs (do they improve)
  by run number (shrunk to the vendor's own level)
    vd_fto_{lbsc,win,ae}, vd_k2_lbsc, vd_k3_lbsc      first, second and third time out
    vd_now_lbsc                                       at this horse's run number
  the vendor with (shrunk to the vendor's own level)
    vd_sale_lbsc          horses it sold at this horse's sale
    vd_sire_lbsc          this sire's stock
    vd_dam_lbsc, vd_dam_n this dam's other foals (the horse itself left out)
    vd_bracket_lbsc       horses in this price bracket (juvenile/lot_rows.BRACKETS)
    vd_stage_lbsc         horses sold at this kind of sale (foal, yearling, breeze-up, horses in training)
  price
    vd_price_mean         the log price of its graduates so far (how dear its draft is)
    vd_price_gap          this horse's log price less that (a cheap one from a dear draft)
  the breeder's consignor
    vd_first_lbsc         the record of the consignor of the horse's first lot (the same vendor where it went through
                          one ring)
  in the race
    vd_vs_field           vd_lbsc less the race's mean

Juvenile rows only.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from juvenile import lot_rows
from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, outcomes, run_no
from model.blocks.juv_pedigree import _excl
from model.blocks.juv_sale import extra_outcomes
from model.blocks.juv_sales import _lots
from model.blocks.juv_trainer_imp import _horse_history
from model.freshness_features import _Days
from model.race_shape import asof_decayed_mean, day_index, race_key
from model.shrinkage import shrunk_mean

FEATURES = ["vd_lbsc", "vd_nfp", "vd_perf", "vd_or", "vd_win", "vd_ae", "vd_prize", "vd_n", "vd_recent_lbsc",
            "vd_runners", "vd_wtr", "vd_step_lbsc",
            "vd_fto_lbsc", "vd_fto_win", "vd_fto_ae", "vd_k2_lbsc", "vd_k3_lbsc", "vd_now_lbsc",
            "vd_sale_lbsc", "vd_sire_lbsc", "vd_dam_lbsc", "vd_dam_n", "vd_bracket_lbsc", "vd_stage_lbsc",
            "vd_price_mean", "vd_price_gap", "vd_first_lbsc", "vd_vs_field"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "dam", "stallion",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB",
         "prize_money"]
JUV_AGE = 2
DEBUT_RUNS = 0
RUN_DIV = 1
K = 20.0
K_CELL = 10.0
K_DAM = 5.0
K_WTR = 5.0
HALFLIFE = 730.0
RECENT = 120.0
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOTS_PATH = os.environ.get("JUVENILE_LOTS", os.path.join(_ROOT, "data", "juvenile", "sale_lots.parquet"))
# Fabricated lots for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4, "RUN_DIV": 2,
              "LOTS_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_lots_synthetic.csv")}


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    race = pd.factorize(race_key(df))[0]
    rec = lot_rows.row_lots(df, juv, _lots(LOTS_PATH))
    o = outcomes(df)
    o.update(extra_outcomes(df, o))
    n_rows = len(df)
    zero = np.zeros(n_rows, dtype=np.int64)
    cols: dict[str, np.ndarray] = {}

    vname = lot_rows.text(rec, "vendor")
    v = codes(vname)
    has = juv & (v >= 0)
    vq = np.where(has, v, -1)
    zq = np.where(has, 0, -1)

    def pop(hist, x, hl=None):
        return level_mean(zero, hist, x, day, zq, HALFLIFE if hl is None else hl)

    # --- the vendor with two-year-olds
    for m in ("lbsc", "nfp", "perf", "or", "win", "ae", "prize"):
        x = o["won"] if m == "win" else o[m]
        cols[f"vd_{m}"], n = cell_mean(v, has, x, day, vq, pop(has, x), K, HALFLIFE)
        if m == "lbsc":
            cols["vd_n"] = np.where(has, n, np.nan)
    base = cols["vd_lbsc"]
    cols["vd_recent_lbsc"], _ = cell_mean(v, has, o["lbsc"], day, vq, pop(has, o["lbsc"], RECENT), K, RECENT)

    H = _Days(codes(df["horse_name"]), day)
    first = has & (H.pos[H.inv] == 0) & H.row_ok
    wb = H.per_block(o["won"], how="max")
    cum = pd.Series(np.nan_to_num(wb)).groupby(H.key).cumsum().to_numpy() - np.nan_to_num(wb)
    first_win = H.to_rows(np.where(np.isfinite(wb), ((wb == 1) & (cum == 0)).astype(float), np.nan))
    ones = np.ones(n_rows)
    _, runners = asof_decayed_mean(np.where(first, v, -1), day, ones, vq, day)
    mw, nw = asof_decayed_mean(np.where(has, v, -1), day, first_win, vq, day)
    _, pr = asof_decayed_mean(np.where(first, 0, -1), day, ones, zq, day)
    pm, pn = asof_decayed_mean(np.where(has, 0, -1), day, first_win, zq, day)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_wtr = np.where(pr > 0, np.nan_to_num(pm) * pn / np.where(pr > 0, pr, 1.0), np.nan)
    cols["vd_runners"] = np.where(has, runners, np.nan)
    cols["vd_wtr"] = np.where(has, shrunk_mean(np.nan_to_num(mw) * nw, runners, p_wtr, K_WTR), np.nan)

    b, p1, _, _, _ = _horse_history(H, o["lbsc"])
    step = np.where(juv, H.to_rows(b - p1), np.nan)                   # post-race: history only
    cols["vd_step_lbsc"], _ = cell_mean(v, has, step, day, vq, pop(has, step), K, HALFLIFE)

    # --- by run number, shrunk to the vendor's own level
    fto = has & deb
    for m in ("lbsc", "win", "ae"):
        x = o["won"] if m == "win" else o[m]
        cols[f"vd_fto_{m}"], _ = cell_mean(v, fto, x, day, vq, pop(fto, x), K_CELL, HALFLIFE)
    k = run_no(df, div=RUN_DIV)
    for r in (2, 3):
        hk = has & (k == r)
        cols[f"vd_k{r}_lbsc"], _ = cell_mean(v, hk, o["lbsc"], day, vq, base, K_CELL, HALFLIFE)
    vk = np.where(has, codes(vname, k), -1)
    cols["vd_now_lbsc"], _ = cell_mean(vk, has, o["lbsc"], day, vk, base, K_CELL, HALFLIFE)

    # --- the vendor with this sale, sire, dam, price bracket, kind of sale
    from juvenile.sources.sale_lots import dam_key
    sire = df["stallion"].map(dam_key).to_numpy()
    dam = df["dam"].map(dam_key).to_numpy()
    price = lot_rows.num(rec, "price_gbp")
    br = lot_rows.bracket(price)
    for name, part in (("sale", lot_rows.text(rec, "sale_id")), ("sire", sire),
                       ("bracket", np.where(br >= 0, br.astype(str), "")),
                       ("stage", np.where(np.isfinite(lot_rows.num(rec, "stage")),
                                          lot_rows.num(rec, "stage").astype(str), ""))):
        c = np.where(has, codes(vname, part), -1)
        cols[f"vd_{name}_lbsc"], _ = cell_mean(c, has, o["lbsc"], day, c, base, K_CELL, HALFLIFE)
    fam = np.where(has, codes(vname, dam), -1)
    me = np.where(has, codes(vname, dam, df["horse_name"]), -1)
    mm, nd = _excl(fam, me, has, o["lbsc"], day, HALFLIFE)
    cols["vd_dam_lbsc"] = shrunk_mean(np.nan_to_num(mm) * nd, nd, base, K_DAM)
    cols["vd_dam_n"] = np.where(has, nd, np.nan)

    # --- price: the vendor's usual price (its graduates' earlier rows) and this horse against it
    ln = lot_rows.num(rec, "ln")
    pmean, pn_ = asof_decayed_mean(np.where(has, v, -1), day, ln, vq, day, HALFLIFE)
    cols["vd_price_mean"] = np.where(pn_ > 0, pmean, np.nan)
    cols["vd_price_gap"] = ln - cols["vd_price_mean"]

    # --- the first lot's consignor (the breeder's draft)
    vf = codes(lot_rows.text(rec, "vendor_first"))
    hf = juv & (vf >= 0)
    cols["vd_first_lbsc"], _ = cell_mean(vf, hf, o["lbsc"], day, np.where(hf, vf, -1), pop(has, o["lbsc"]), K,
                                         HALFLIFE)

    vl = np.where(has, base, np.nan)
    cols["vd_vs_field"] = vl - pd.Series(vl).groupby(race).transform("mean").to_numpy()

    keep = juv & (has | hf)                        # no lot, no reading (not the population's level)
    new = pd.DataFrame({c: np.where(keep, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

"""The sale a two-year-old came through and what it fetched there: the sale's strength with juveniles, and the
price against the sale's and the sire's market (2yo model).

The owner's ask (2 Dec 2026): "Sales Strength; prize money per runners, ratings, normalised finpos, normalised
beaten lengths, with 2yos. Sales Price; log and raw. Sales Price vs. Sale Median. Sales Price vs. Historic Sale
Median. All other possible metrics and feature engineering we could do off sales data."

The lot is the horse's latest public lot (juvenile/lot_rows.py); a sale is one key across years. The sale's
strength is the two-year-old record of its graduates (runners whose latest lot was at that sale) on days strictly
before the race, half-life two years, shrunk toward all graduates with the weight of K runs. Outcomes (post-race,
history only): lbsc race-centred pounds beaten (the primary outcome, owner 18 Nov 2026), nfp normalised finishing
position, perf the rating-scale performance figure, or the official rating carried, win, ae won less the Betfair
SP's chance, prize the log of the winner's prize when the run won (0 when it did not: prize money per run).

  the sale's strength with two-year-olds
    sa_sale_{lbsc,nfp,perf,or,win,ae,prize}, sa_sale_n
    sa_sale_fto_lbsc        its graduates first time out
    sa_sale_recent_lbsc     the same over a 120-day half-life (this season's crop)
    sa_cohort_lbsc          graduates of the same sale and year only (this horse's own crop)
    sa_sale_bracket_lbsc    graduates of this sale in this price bracket, shrunk to the sale
    sa_sale_vs_field        sa_sale_lbsc less the race's mean
  the price
    sa_price                pounds (raw)
    sa_ln_price             log pounds
    sa_vs_sale_med          log price less the sale's median that year
    sa_vs_hist_med          log price less the sale's median over the three years before
    sa_sale_pct             its percentile among the sale's sold lots that year (1 the dearest)
    sa_vs_sire_med          log price less the median of the sire's lots of the same kind that year
    sa_bracket              price bracket (0 under 10k ... 4 200k and over)
  the sale itself (the market, public when it ends)
    sa_sale_med             the sale's median log price that year
    sa_sale_trend           that median less the three years before (a sale on the up)
    sa_sale_rna             the share of its lots bought back that year
    sa_sale_size            its lots in the store that year
    sa_lot_pos              lot number over the sale's highest (catalogue position: early lots are the select end)
    sa_stage                the lot's kind: 0 foal, 1 yearling, 2 breeze-up, 3 horses in training
    sa_months_since         months from the sale's year-month to the race (lot's public date)

Juvenile rows only.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from juvenile import lot_rows
from juvenile.common import cell_mean, codes, is_debut, is_juvenile, level_mean, num, outcomes
from model.blocks.juv_sales import _lots
from model.race_shape import day_index, race_key

log = logging.getLogger(__name__)

FEATURES = ["sa_sale_lbsc", "sa_sale_nfp", "sa_sale_perf", "sa_sale_or", "sa_sale_win", "sa_sale_ae",
            "sa_sale_prize", "sa_sale_n", "sa_sale_fto_lbsc", "sa_sale_recent_lbsc", "sa_cohort_lbsc",
            "sa_sale_bracket_lbsc", "sa_sale_vs_field",
            "sa_price", "sa_ln_price", "sa_vs_sale_med", "sa_vs_hist_med", "sa_sale_pct", "sa_vs_sire_med",
            "sa_bracket",
            "sa_sale_med", "sa_sale_trend", "sa_sale_rna", "sa_sale_size", "sa_lot_pos", "sa_stage",
            "sa_months_since"]
POST_RACE: set[str] = set()
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "dam", "stallion",
         "dist_furlongs", "placing_numerical", "total_dst_bt", "number_of_runners", "bfsp", "official_rating", "LB",
         "prize_money"]
JUV_AGE = 2
DEBUT_RUNS = 0
K = 30.0
K_CELL = 15.0
HALFLIFE = 730.0
RECENT = 120.0
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOTS_PATH = os.environ.get("JUVENILE_LOTS", os.path.join(_ROOT, "data", "juvenile", "sale_lots.parquet"))
# Fabricated lots for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4,
              "LOTS_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_lots_synthetic.csv")}


def extra_outcomes(df: pd.DataFrame, o: dict) -> dict:
    """The official rating carried and the winner's prize per run (post-race, history only)."""
    orat = num(df, "official_rating")
    prize = np.log1p(np.clip(num(df, "prize_money"), 0, None))
    return {"or": np.where(orat > 0, orat, np.nan),
            "prize": np.where(np.isfinite(o["won"]), np.where(o["won"] == 1, prize, 0.0), np.nan)}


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

    sale = codes(lot_rows.text(rec, "sale_id"))
    has = juv & (sale >= 0)
    sq = np.where(has, sale, -1)
    zq = np.where(has, 0, -1)

    def pop(hist, v, hl=None):
        return level_mean(zero, hist, v, day, zq, HALFLIFE if hl is None else hl)

    # --- the sale's strength with two-year-olds (its graduates' earlier runs)
    for m in ("lbsc", "nfp", "perf", "or", "win", "ae", "prize"):
        v = o["won"] if m == "win" else o[m]
        cols[f"sa_sale_{m}"], n = cell_mean(sale, has, v, day, sq, pop(has, v), K, HALFLIFE)
        if m == "lbsc":
            cols["sa_sale_n"] = np.where(has, n, np.nan)
    fto = has & deb
    cols["sa_sale_fto_lbsc"], _ = cell_mean(sale, fto, o["lbsc"], day, sq, pop(fto, o["lbsc"]), K, HALFLIFE)
    cols["sa_sale_recent_lbsc"], _ = cell_mean(sale, has, o["lbsc"], day, sq, pop(has, o["lbsc"], RECENT), K,
                                               RECENT)
    year = lot_rows.num(rec, "sale_year")
    cohort = codes(lot_rows.text(rec, "sale_id"), np.where(np.isfinite(year), year, np.nan).astype(str))
    cohort = np.where(has & np.isfinite(year), cohort, -1)
    cols["sa_cohort_lbsc"], _ = cell_mean(cohort, has, o["lbsc"], day, cohort, cols["sa_sale_lbsc"], K_CELL,
                                          HALFLIFE)
    price = lot_rows.num(rec, "price_gbp")
    br = lot_rows.bracket(price)
    sb = np.where(has & (br >= 0), codes(lot_rows.text(rec, "sale_id"), br), -1)
    cols["sa_sale_bracket_lbsc"], _ = cell_mean(sb, has, o["lbsc"], day, sb, cols["sa_sale_lbsc"], K_CELL,
                                                HALFLIFE)
    sl = np.where(has, cols["sa_sale_lbsc"], np.nan)
    cols["sa_sale_vs_field"] = sl - pd.Series(sl).groupby(race).transform("mean").to_numpy()

    # --- the price against its markets (card-safe: the sale came before the race)
    ln = lot_rows.num(rec, "ln")
    med, hist = lot_rows.num(rec, "med_ln"), lot_rows.num(rec, "hist_med_ln")
    cols["sa_price"], cols["sa_ln_price"] = price, ln
    cols["sa_vs_sale_med"], cols["sa_vs_hist_med"] = ln - med, ln - hist
    cols["sa_sale_pct"] = lot_rows.num(rec, "sale_pct")
    cols["sa_vs_sire_med"] = np.where(lot_rows.num(rec, "sire_n") >= 3, ln - lot_rows.num(rec, "sire_med_ln"),
                                      np.nan)
    cols["sa_bracket"] = np.where(br >= 0, br.astype(float), np.nan)

    # --- the sale itself
    cols["sa_sale_med"], cols["sa_sale_trend"] = med, med - hist
    cols["sa_sale_rna"], cols["sa_sale_size"] = lot_rows.num(rec, "rna_share"), lot_rows.num(rec, "n_lots")
    with np.errstate(invalid="ignore", divide="ignore"):
        cols["sa_lot_pos"] = lot_rows.num(rec, "lot_no") / lot_rows.num(rec, "max_lot")
    cols["sa_stage"] = lot_rows.num(rec, "stage")
    avail = pd.to_datetime(rec["available_from"], errors="coerce")
    race_date = pd.to_datetime(df["race_date"], errors="coerce")
    cols["sa_months_since"] = ((race_date.dt.year - avail.dt.year) * 12 + race_date.dt.month - avail.dt.month
                               ).to_numpy(dtype=float)

    keep = juv & (has)                        # no lot, no reading (not the population's level)
    new = pd.DataFrame({c: np.where(keep, np.asarray(cols[c], dtype=float), np.nan) for c in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

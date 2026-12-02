"""The sale juvenile rating: one figure for how good a sale's graduates are as two-year-olds (2yo model).

The owner's ask (2 Dec 2026): "create a composite sale juvenile rating". A sale is one key across years
(juvenile/lot_rows.sale_id: the calendar pattern, so 'Goffs Orby' 2023 and 2024 are one sale); a graduate is a
two-year-old runner whose latest public lot was at that sale. The same seven records the vendor juvenile rating
blends (model/blocks/juv_vendor_rating.py, reused rather than re-derived so the two cannot drift), read for the
sale instead of the consignor, on earlier days only, each shrunk toward the average sale, standardised across the
sales with a graduate running that day and blended with the same weights, fixed before any test:

    0.35 race-centred pounds beaten (the primary outcome, owner's rule of 18 Nov 2026)   0.15 normalised finishing
    position   0.15 pounds beaten first time out   0.10 the step between consecutive runs   0.10 winners to runners
    0.10 won less the Betfair SP's chance   0.05 the winner's prize per run

    sjr_rating     the blend, in standard deviations of the day's sales (0 = the average sale)
    sjr_recent     the same on a half-life of 120 days (this season's crop from the sale)
    sjr_fto        a debut blend: first-time-out pounds beaten 0.6, first-time-out win rate 0.4, standardised
    sjr_pct        its percentile among the day's sales (1 = best)
    sjr_vs_field   sjr_rating less the mean of the race's other runners with a sale
    sjr_lbs        the pounds-beaten component alone, in pounds
    sjr_n          the sale's effective graduate runs behind it
    sjr_cohort     the same rating for this sale AND year only (the horse's own crop through that ring)

Card readings of earlier days' results. Juvenile rows with a lot only.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from juvenile import lot_rows
from juvenile.common import codes, is_debut, is_juvenile, outcomes
from model.blocks import juv_vendor_rating as _vjr
from model.blocks.juv_pedigree_rating import _blend
from model.blocks.juv_sale import extra_outcomes
from model.blocks.juv_sales import _lots
from model.blocks.juv_trainer_imp import _horse_history
from model.freshness_features import _Days
from model.race_shape import day_index, race_key

FEATURES = ["sjr_rating", "sjr_recent", "sjr_fto", "sjr_pct", "sjr_vs_field", "sjr_lbs", "sjr_n", "sjr_cohort"]
POST_RACE: set[str] = set()
READS = list(_vjr.READS)
JUV_AGE = 2
DEBUT_RUNS = 0
K = 30.0
HALFLIFE = 730.0
RECENT_HALFLIFE = 120.0
WEIGHTS = _vjr.WEIGHTS
FTO_WEIGHTS = _vjr.FTO_WEIGHTS
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOTS_PATH = os.environ.get("JUVENILE_LOTS", os.path.join(_ROOT, "data", "juvenile", "sale_lots.parquet"))
# Fabricated lots for the synthetic test horses (mechanics only, never scored).
TEST_REACH = {"JUV_AGE": 3, "DEBUT_RUNS": 4,
              "LOTS_PATH": os.path.join(_ROOT, "tests", "fixtures", "juvenile_lots_synthetic.csv")}


def _components(key, has, deb, day, o, step, first, first_win, halflife):
    """The vendor rating's seven records, read for another key with this module's own K and half-lives."""
    saved = (_vjr.K, _vjr.HALFLIFE)
    try:
        _vjr.K, _vjr.HALFLIFE = K, HALFLIFE
        return _vjr._components(key, has, deb, day, o, step, first, first_win, halflife)
    finally:
        _vjr.K, _vjr.HALFLIFE = saved


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    deb = juv & is_debut(df, DEBUT_RUNS)
    day = day_index(df)
    rec = lot_rows.row_lots(df, juv, _lots(LOTS_PATH))
    o = outcomes(df)
    o.update(extra_outcomes(df, o))
    sale_name = lot_rows.text(rec, "sale_id")
    s = codes(sale_name)
    has = juv & (s >= 0)

    H = _Days(codes(df["horse_name"]), day)
    b, p1, _, _, _ = _horse_history(H, o["lbsc"])
    step = np.where(juv, H.to_rows(b - p1), np.nan)                   # post-race: history only
    first0 = (H.pos[H.inv] == 0) & H.row_ok
    wb = H.per_block(o["won"], how="max")
    cum = pd.Series(np.nan_to_num(wb)).groupby(H.key).cumsum().to_numpy() - np.nan_to_num(wb)
    first_win = H.to_rows(np.where(np.isfinite(wb), ((wb == 1) & (cum == 0)).astype(float), np.nan))

    c, n = _components(s, has, deb, day, o, step, has & first0, first_win, HALFLIFE)
    rating = _blend(c, WEIGHTS, has, day, s)
    cr, _ = _components(s, has, deb, day, o, step, has & first0, first_win, RECENT_HALFLIFE)
    recent = _blend(cr, WEIGHTS, has, day, s)
    fto = _blend(c, FTO_WEIGHTS, has, day, s)

    year = lot_rows.num(rec, "sale_year")
    cohort_key = codes(sale_name, np.where(np.isfinite(year), year, np.nan).astype(str))
    hc = has & np.isfinite(year) & (cohort_key >= 0)
    cc, _ = _components(cohort_key, hc, deb, day, o, step, hc & first0, first_win, HALFLIFE)
    cohort = _blend(cc, WEIGHTS, hc, day, cohort_key)

    one = pd.DataFrame({"day": day, "s": s, "r": rating}).dropna().drop_duplicates(["day", "s"])
    one["pct"] = one.groupby("day")["r"].rank(pct=True)
    pct = pd.DataFrame({"day": day, "s": s}).merge(one[["day", "s", "pct"]], on=["day", "s"], how="left")["pct"]

    rk = race_key(df).to_numpy()
    sr = pd.Series(rating)
    tot = sr.groupby(rk).transform("sum").to_numpy()
    cnt = sr.notna().groupby(rk).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        others = np.where(cnt > 1, (tot - np.nan_to_num(rating)) / (cnt - np.isfinite(rating)), np.nan)

    cols = {"sjr_rating": rating, "sjr_recent": recent, "sjr_fto": fto, "sjr_pct": pct.to_numpy(float),
            "sjr_vs_field": rating - others, "sjr_lbs": c["lbsc"], "sjr_n": n,
            "sjr_cohort": np.where(hc, cohort, np.nan)}
    new = pd.DataFrame({k: np.where(has, np.asarray(cols[k], dtype=float), np.nan) for k in FEATURES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

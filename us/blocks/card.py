"""The card block (cd_): HRN's printed morning line and the declared field.

US review of 24 Dec 2026 (reports/us_model_tourney_review_1224.md, section 3): the morning line is the largest block the
Tom US Model lacks. The starter table has held it since 23 Aug 2024 and no member ever read it.

  cd_ml_lp    log of the runner's share of the race's printed lines (1 / decimal line, normalised over the lines held)
  cd_ml_c     cd_ml_lp less the race mean
  cd_ml_rank  its rank within the race, 0 (the favourite) to 1
  cd_ml_gap   the favourite's cd_ml_lp less the runner's (0 for the favourite)
  cd_ml_fav   the favourite's cd_ml_lp: how strong the race's favourite is
  cd_ml_book  the sum of 1 / decimal line over the race: how the line-maker set the race
  cd_ml_held  the share of the market's listed runners with a printed line
  cd_field    runners listed in the market before the off. M0's ``field`` counts runners with a BSP, known only after it
  cd_post     post position (us/blocks/fresh_post.py's rule: HRN's card, else the saddlecloth)
  cd_post_rel the post's rank among the race's posts held, 0 (rail) to 1 (widest)

Pre-off columns of the day's own rows only; no history and no source. The line on HRN's evening page is the morning
page's: 23,418 of 23,418 runners held both ways, 18 Nov - 23 Dec 2026, so a line read from an evening page (the
backfill) is the one printed before the race. NOT in this block: the last speed figure. HRN's evening pages do not
carry it, so it is held from 18 Nov 2026 only and belongs in a second stage (us/tom_plus.py), not in a member.

Not point-in-time in one respect: a scratch can blank a line on a page fetched later. Its share then goes to the rest,
as a scratch does in the market. Missing stays NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "cd_"
COLUMNS = ["cd_ml_lp", "cd_ml_c", "cd_ml_rank", "cd_ml_gap", "cd_ml_fav", "cd_ml_book", "cd_ml_held", "cd_field",
           "cd_post", "cd_post_rel"]
SOURCES: tuple = ()
KEYS = ["market_id", "selection_id"]


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    from us.blocks.fresh_post import post
    s = starters.reset_index(drop=True)
    m = s["market_id"]
    dec = pd.to_numeric(s["hrn_ml_decimal"], errors="coerce") if "hrn_ml_decimal" in s else pd.Series(np.nan, index=s.index)
    inv = (1.0 / dec.where(dec > 1)).astype(float)
    book = inv.groupby(m).transform("sum", min_count=1)
    lp = np.log(inv / book)
    g = lp.groupby(m)
    k = g.transform("count")
    out = s[KEYS].copy()
    out["cd_ml_lp"] = lp
    out["cd_ml_c"] = lp - g.transform("mean")
    out["cd_ml_rank"] = ((g.rank(ascending=False, method="average") - 1) / (k - 1)).where(k >= 2)
    out["cd_ml_gap"] = g.transform("max") - lp
    out["cd_ml_fav"] = g.transform("max")
    out["cd_ml_book"] = book
    listed = s.groupby("market_id")["selection_id"].transform("size").astype(float)
    out["cd_ml_held"] = k / listed
    out["cd_field"] = listed
    p = post(s)
    out["cd_post"], out["cd_post_rel"] = p["fp_post"], p["fp_post_rel"]
    return out[KEYS + COLUMNS].astype({c: float for c in COLUMNS})

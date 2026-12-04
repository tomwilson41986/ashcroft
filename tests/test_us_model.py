"""us/model.py: the early-market features and the early trade's accounting.

Format fixtures only; no figure here is data."""
import numpy as np
import pandas as pd
import pytest

from us.model import EARLY_FORBIDDEN, early_features, early_trade


def _frame():
    return pd.DataFrame({"market_id": [1, 1, 1, 2, 2], "selection_id": [1, 2, 3, 1, 2],
                         "morningwap": [2.0, 4.0, np.nan, 3.0, 1.5], "morningtradedvol": [10, 5, 0, 8, 20],
                         "h_mean3_lp": [-1.0, -1.5, -2.0, -1.2, -0.5]})


def test_the_morning_chance_is_normalised_over_the_runners_priced_in_the_morning():
    d, feats = early_features(_frame())
    assert d.loc[0, "e_p"] == pytest.approx((1 / 2) / (1 / 2 + 1 / 4))
    assert np.isnan(d.loc[2, "e_p"]) and d.loc[0, "e_share"] == pytest.approx(2 / 3)
    assert not EARLY_FORBIDDEN & set(feats) and "ppwap" in EARLY_FORBIDDEN


def test_the_early_trade_backs_and_lays_at_the_morning_price():
    r = pd.DataFrame({"market_id": range(60), "selection_id": 1, "year": 2026, "morningwap": 4.0, "bsp": 5.0,
                      "won": [1] + [0] * 59, "morningtradedvol": 10.0, "p_m0": 0.30, "p_m1": 0.10})
    out = early_trade(r)
    b = out["m0_t00"]["back"]                     # 0.30 > 1/4: every runner backed at 4.0
    assert b["bets"] == 60 and b["roi_pct"] == pytest.approx(100 * ((3 * 0.98) - 59) / 60, abs=0.01)
    assert b["clv_pct"] == pytest.approx(100 * (4 / 5 - 1))
    lay = out["m1_t00"]["lay"]                    # 0.10 < 1/4: every runner laid at 4.0
    assert lay["bets"] == 60 and lay["roi_pct"] == pytest.approx(100 * (59 * 0.98 - 3) / 60, abs=0.01)


def test_the_stored_prices_keep_their_columns_and_gain_the_scorecards():
    from us.model import OOS_COLUMNS
    was = ["market_id", "selection_id", "meeting_date", "off_uk", "track", "horse", "bsp", "won", "p_norm",
           "p_m0", "p_m1", "p_m2"]
    assert OOS_COLUMNS[:len(was)] == was                       # additive: what was stored before is stored as before
    assert OOS_COLUMNS[len(was):] == ["race_family", "field", "h_n", "h_days", "pp_vol"]
    assert len(set(OOS_COLUMNS)) == len(OOS_COLUMNS)


def test_the_scorecard_columns_are_never_features_of_the_fit():
    from au.features import FORBIDDEN
    src = open(__import__("us.model").model.__file__).read()
    assert "pp_vol" in FORBIDDEN                               # today's money stays out of every feature list
    assert src.count("OOS_COLUMNS") == 2                       # defined once, read once: where the prices are stored

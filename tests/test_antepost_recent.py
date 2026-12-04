"""The ante-post recent-weeks look-back (antepost/recent.py). The frames are format fixtures written for the test."""

import pandas as pd

from antepost import recent


def test_the_spread_filter_skips_wide_books():
    snap = pd.DataFrame({"market_id": "m", "selection_id": [1, 2, 3], "day": "2026-12-01", "active": True,
                         "has_price": 1, "marked_out": 0, "back1": [1.03, 8.0, 10.0], "lay1": [1.97, 9.6, 12.5],
                         "days_out": 30.0, "p_ran": 0.8})
    assert list(recent.first_days(snap, 0.6)["selection_id"]) == [2]            # 1.97/1.03 and 12.5/10 are too wide
    assert len(recent.first_days(snap, 0.6, max_spread=None)) == 3

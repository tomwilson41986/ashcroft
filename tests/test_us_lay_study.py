"""us/lay_study.py on a hand-built table (test fixture, not market data)."""
import pandas as pd

from us.lay_study import prepare, returns


def test_lay_returns_both_stakings():
    t = pd.DataFrame({"market_id": [1, 1], "selection_id": [1, 2], "meeting_date": ["2025-01-01"] * 2,
                      "track": ["X"] * 2, "bsp": [3.0, 5.0], "won": [1, 0], "harness": [False, False]})
    r = returns(prepare(t), 0.05).set_index("selection_id")
    assert r.loc[1, "stake"] == -2.0 and r.loc[1, "liab"] == -1.0
    assert abs(r.loc[2, "stake"] - 0.95) < 1e-9 and abs(r.loc[2, "liab"] - 0.95 / 4) < 1e-9
    assert list(r["bsp_rank"]) == [1, 2]

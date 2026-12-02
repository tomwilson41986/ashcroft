"""The US picks backtest (us/backtest_picks.py): the join on program number and the four bet returns.

The rows below are format fixtures in Betfair's price-file layout, written for the code; they are not data and no
figure from them is used anywhere.
"""

import pandas as pd
import pytest

from us.backtest_picks import join, prices, returns
from us.data import KEEP


def _raw(place=False):
    base = {"MENU_HINT": "Philadelphia (US) 2nd Dec", "EVENT_NAME": "R1 6f Clm", "EVENT_DT": "02-12-2026 17:05",
            "WIN_LOSE": "0", "PPTRADEDVOL": "100", "IPTRADEDVOL": "10", "EVENT_ID": "101" if not place else "201"}
    rows = [dict(base, SELECTION_ID="11", SELECTION_NAME="1. Fixture One", WIN_LOSE="1", BSP="5.0" if not place else "2.0", IPMIN="1.01"),
            dict(base, SELECTION_ID="12", SELECTION_NAME="2. Fixture Two", BSP="3.0" if not place else "1.5", IPMIN="2.0",
                 WIN_LOSE="1" if place else "0")]
    return pd.DataFrame(rows)[KEEP + ["IPMIN"]].assign(FILE="f.csv")


def test_picks_join_on_program_and_score_each_bet():
    picks = pd.DataFrame([{"date": "2026-12-02", "track": "PRX", "race": 1, "line": "entry1", "program": "1",
                           "horse": "Fixture One", "ml": "4/1", "how": "pick", "source": "x"},
                          {"date": "2026-12-02", "track": "PRX", "race": 1, "line": "entry2", "program": "2",
                           "horse": "Fixture Two", "ml": "2/1", "how": "pick", "source": "x"},
                          {"date": "2026-12-02", "track": "PRX", "race": 1, "line": "model", "program": "2",
                           "horse": "Someone Else", "ml": "2/1", "how": "pick", "source": "x"}])
    j, rep = join(picks, prices(_raw()), prices(_raw(place=True)))
    assert rep["matched"] == 2 and rep["unmatched"]["name disagrees"] == 1
    r = returns(j, c=0.0).set_index("line")
    assert r.loc["entry1", "win"] == pytest.approx(4.0) and r.loc["entry2", "win"] == -1.0
    assert r.loc["entry1", "place"] == pytest.approx(1.0) and r.loc["entry2", "place"] == pytest.approx(0.5)
    assert r.loc["entry1", "lay"] == pytest.approx(-4.0) and r.loc["entry2", "lay"] == pytest.approx(1.0)
    # entry1: L = 1 + 4*0.5 = 3.0, IPMIN 1.01 < 3 -> matched, 5/3 - 1; entry2: L = 2.0, IPMIN 2.0 not < 2 -> back stands
    assert r.loc["entry1", "b2l_0.5"] == pytest.approx(5 / 3 - 1) and r.loc["entry2", "b2l_0.5"] == -1.0

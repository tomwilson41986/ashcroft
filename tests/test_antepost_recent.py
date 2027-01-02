"""The ante-post recent-weeks look-back (antepost/recent.py). The frames are format fixtures written for the test."""

import numpy as np
import pandas as pd

from antepost import recent


def test_the_spread_filter_skips_wide_books():
    snap = pd.DataFrame({"market_id": "m", "selection_id": [1, 2, 3], "day": "2026-12-01", "active": True,
                         "has_price": 1, "marked_out": 0, "back1": [1.03, 8.0, 10.0], "lay1": [1.97, 9.6, 12.5],
                         "days_out": 30.0, "p_ran": 0.8})
    assert list(recent.first_days(snap, 0.6)["selection_id"]) == [2]            # 1.97/1.03 and 12.5/10 are too wide
    assert len(recent.first_days(snap, 0.6, max_spread=None)) == 3


def _look(day, days_out, lay, active=True, marked=0, sel=1, market="m"):
    return {"market_id": market, "selection_id": sel, "day": day, "days_out": days_out, "active": active,
            "has_price": int(not marked), "marked_out": marked, "lay1": lay}


def _score(looks, label="ran", bsp=5.0, removed=False):
    picks = pd.DataFrame({"market_id": ["m"], "selection_id": [1], "day": ["2026-11-01"], "back1": [10.0]})
    outcome = pd.DataFrame({"market_id": ["m"], "selection_id": [1], "label": [label], "bsp": [bsp],
                            "removed": [removed]})
    return recent.score(picks, pd.DataFrame(looks), outcome).iloc[0]


def test_the_exit_is_the_look_before_the_market_shuts_and_never_an_earlier_one():
    r = _score([_look("2026-11-10", 11.7, 8.0), _look("2026-11-19", 2.7, 9.0)])
    assert r["exit"] == "crossed" and r["exit_lay"] == 9.0 and np.isclose(r["ret_cross"], (10 / 9 - 1) * 0.98)
    held = _score([_look("2026-11-10", 11.7, 8.0), _look("2026-11-19", 2.7, np.nan)])      # an earlier lay is hindsight
    assert held["exit"] == "held" and np.isclose(held["ret_cross"], 0.98) and held["ret_cross"] == held["ret_hold"]


def test_a_recording_gap_at_the_exit_is_not_scored_but_the_hold_is():
    r = _score([_look("2026-11-10", 11.7, 8.0), _look("2026-11-21", 0.7, np.nan, active=False)])
    assert r["exit"] == "no_snapshot" and np.isnan(r["ret_cross"]) and np.isclose(r["ret_hold"], 0.98)


def test_a_marked_out_pick_loses_its_stake_and_a_race_without_a_result_is_pending_for_every_pick():
    out = [_look("2026-11-19", 2.7, np.nan, active=False, marked=1)]
    lost = _score(out, label="no_run", bsp=np.nan)
    assert lost["outcome"] == "lost" and lost["ret_cross"] == -1.0 and lost["ret_hold"] == -1.0
    for looks in (out, [_look("2026-11-19", 2.7, 9.0)]):                 # marked out or not: both wait for the result
        r = _score(looks, label="race_not_found", bsp=np.nan)
        assert r["outcome"] == "pending" and np.isnan(r["ret_cross"]) and np.isnan(r["ret_hold"])
    assert _score([_look("2026-11-19", 2.7, 9.0)], label="no_run", bsp=np.nan, removed=True)["ret_hold"] == 0.0


def test_the_table_says_how_many_it_could_not_score():
    p = pd.DataFrame({"market_id": ["a", "b", "b"], "r": [0.5, -1.0, np.nan]})
    assert recent.table(p, "r")["not_scored"] == 1 and recent.table(p, "r")["picks"] == 2

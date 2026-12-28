"""research/greyhound/sp_lay_equal_risk.py on toy frames: the Harville 2-place price, the scaling to the flat book's
total, the caps, the settlement at the SP and the reading's checks."""
import numpy as np
import pandas as pd
import pytest

from research.greyhound import sp_lay_equal_risk as er


def test_harville_two_places():
    pl = er.harville_place2([0.5, 0.3, 0.2])
    assert pl[0] == pytest.approx(0.5 + 0.3 * 0.5 / 0.7 + 0.2 * 0.5 / 0.8)
    assert pl.sum() == pytest.approx(2.0)                       # two places are paid
    assert np.all(pl < 1)


def _marks():
    base = {"market_type": "WIN", "race_date": "2026-03-02", "track": "Romford", "runner_status": "ACTIVE"}
    rows = [  # race A: every runner priced (2, 4, 4), plus a removed runner with no price
        {**base, "market_id": "1.1", "race_time": "19:00", "trap": 1, "ltp_t_10": 2.0},
        {**base, "market_id": "1.1", "race_time": "19:00", "trap": 2, "ltp_t_10": 4.0},
        {**base, "market_id": "1.1", "race_time": "19:00", "trap": 3, "ltp_t_10": 4.0},
        {**base, "market_id": "1.1", "race_time": "19:00", "trap": 4, "ltp_t_10": None, "runner_status": "REMOVED"},
        # race B: one runner without a price at T-10: the place lays are sized flat
        {**base, "market_id": "1.2", "race_time": "19:20", "trap": 1, "ltp_t_10": 3.0},
        {**base, "market_id": "1.2", "race_time": "19:20", "trap": 2, "ltp_t_10": None},
        {**base, "market_id": "1.2", "race_time": "19:20", "trap": 3, "ltp_t_10": 2.5},
        # race C: two WIN markets share the key: dropped
        {**base, "market_id": "1.3", "race_time": "19:40", "trap": 1, "ltp_t_10": 3.0},
        {**base, "market_id": "1.4", "race_time": "19:40", "trap": 1, "ltp_t_10": 3.0},
    ]
    return pd.DataFrame(rows)


def test_win_prices_harville_and_flat_races():
    wp, notes = er.win_prices(_marks())
    a = wp[wp.race_time == "19:00"].set_index("trap")
    assert list(a.index) == [1, 2, 3]                            # the removed runner is left out
    p = er.harville_place2([0.5, 0.25, 0.25])
    assert a.place_size.to_numpy() == pytest.approx(1 / p)
    assert a.win_size[1] == 2.0
    b = wp[wp.race_time == "19:20"].set_index("trap")
    assert b.place_size.isna().all() and b.win_size[1] == 3.0   # incomplete race: no place sizing price
    assert notes["rows_dropped_shared_key"] == 2 and (wp.race_time == "19:40").sum() == 0
    assert notes["races_complete_at_t10"] == 1


def test_size_scales_to_flat_total_then_caps():
    day = ["d1", "d1", "d1", "d2"]
    price = [2.0, 5.0, np.nan, 3.0]                              # sqrt(P-1): 1, 2; no price; one lay on d2
    out = er.size(day, price, 50.0, np.inf)
    assert out[:2] == pytest.approx([100 / 3, 200 / 3])         # the two priced lays share 2 x 50
    assert out[2] == 50.0 and out[3] == pytest.approx(50.0)      # no price: flat; one priced lay alone: 50
    capped = er.size(day, price, 50.0, 50.0)
    assert capped[:2] == pytest.approx([100 / 3, 50.0])          # PLACE cap: never above 50, excess not laid
    win = er.size(["d"] * 2, [2.0, 101.0], 50.0, 100.0)          # sqrt: 1 and 10 -> 9.09 and 90.9, under the cap
    assert win.sum() == pytest.approx(100.0) and win.max() <= 100.0
    big = er.size(["d"] * 3, [1.5, 2.0, 1000.0], 50.0, 100.0)   # the long price would take ~142: capped at 100
    assert big.max() == pytest.approx(100.0) and big.sum() < 150.0


def test_settle_at_the_sp_with_commission_by_race():
    p = pd.DataFrame({"day": ["d1"] * 3, "race_id": [1, 1, 2], "sp": [3.0, 5.0, 2.0], "outcome": [0, 0, 1]})
    r = er.settle(p, "sp", "outcome", np.array([50.0, 40.0, 20.0]), 0.02).set_index("race_id")
    assert r.gross[1] == pytest.approx(25.0 + 10.0) and r.net[1] == pytest.approx(35.0 * 0.98)
    assert r.net[2] == pytest.approx(-20.0) and r.risk[1] == pytest.approx(90.0)


def _picks():
    rows = []
    for i, d in enumerate(pd.date_range("2026-01-05", periods=40, freq="D").strftime("%Y-%m-%d")):
        for trap, price, won, placed in ((1, 2.0, i % 3 == 0, i % 2 == 0), (2, 4.0, i % 5 == 0, i % 4 == 0)):
            rows.append({"day": d, "race_id": i, "race_date": d, "race_time": "19:00", "track": "Romford",
                         "trap": trap, "bsp": price + (i % 4) * 0.5, "won": float(won), "places_paid": 2.0,
                         "place_bsp": 1.2 + (price - 1) * 0.4, "placed": float(placed), "fold": "x"})
    return pd.DataFrame(rows)


def _day_marks(picks):
    m = []
    for d in picks.day.unique():
        for trap, ltp in ((1, 2.0), (2, 4.0), (3, 4.0)):
            m.append({"market_type": "WIN", "market_id": f"1.{d}", "race_date": d, "race_time": "19:00",
                      "track": "Romford", "trap": trap, "ltp_t_10": ltp, "runner_status": "ACTIVE"})
    return pd.DataFrame(m)


def test_study_reads_one_rule_and_keeps_totals():
    pk = _picks()
    r = er.study(pk, _day_marks(pk), 10, draws=500)
    cov = r["coverage"]
    assert cov["win"]["coverage"] == 1.0 and cov["place"]["coverage"] == 1.0
    assert cov["win"]["liability_sized"] == pytest.approx(cov["win"]["liability_flat"])   # win cap does not bind
    assert cov["place"]["liability_sized"] <= cov["place"]["liability_flat"]
    assert r["rows"]["days"] == 40 and len(r["quarters"]) == 1 and r["quarters"][0]["quarter"] == "2026-Q1"
    assert set(r["checks"]) == {"lower_bound_above_zero", "worst_day_no_worse", "cvar_no_worse", "dsr_at_least_0.95"}
    assert r["verdict"] in ("pass", "fail") and r["sized_dsr"]["n_trials"] == 10
    lo, hi = r["sharpe_diff"]["diff_90%"]
    assert lo <= hi
    assert "Verdict" in er.markdown(r)


def test_outside_the_window_reads_nothing():
    pk = _picks().assign(day="2025-12-01", race_date="2025-12-01")
    r = er.study(pk, _day_marks(pk), 10, draws=100)
    assert r["rows"]["picks_in_window"] == 0 and r["verdict"].startswith("no reading")


def test_cvar_is_the_mean_of_the_worst_five_percent():
    x = np.arange(40, dtype=float) - 20                         # 40 days: the worst 2
    assert er.cvar(x) == pytest.approx(-19.5)


def test_stream_marks_read_win_markets_on_request():
    from research.greyhound import stream_place_marks as sm

    class Store:
        def get_parquet(self, key):
            return pd.DataFrame({"market_id": ["1.1", "1.2", "1.3"], "country": ["GB", "GB", "IE"],
                                 "market_type": ["WIN", "PLACE", "WIN"]})

    assert sm.place_markets(Store(), 2026) == {"1.2"}                   # the default is unchanged
    assert sm.place_markets(Store(), 2026, "WIN") == {"1.1"}
    with pytest.raises(ValueError):
        sm.run(Store(), (2026,), 1, "FORECAST")

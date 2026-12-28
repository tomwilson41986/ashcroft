"""research/greyhound/sp_lay_place_short.py: the place market's pre-off price joins to the picks by runner, the
skipped set is the picks priced under 1.5, a lay risking 1 settles at the place SP and nets by race."""
import numpy as np
import pandas as pd

from research.greyhound import sp_lay_place_short as ps


def _picks():
    return pd.DataFrame({
        "day": ["2024-01-01"] * 4, "race_id": [1, 1, 2, 2], "race_date": ["2024-01-01"] * 4,
        "race_time": ["10:12", "10:12", "10:31", "10:31"], "track": ["Towcester"] * 4, "trap": [1, 2, 1, 2],
        "places_paid": [2.0, 2.0, 2.0, 3.0], "place_bsp": [1.4, 3.0, 1.2, 2.0], "placed": [1.0, 0.0, 0.0, 1.0],
        "fold": ["2024"] * 4})


def _prices():
    return pd.DataFrame({
        "market": ["place", "place", "place", "win"], "country": ["GB"] * 4, "race_date": ["2024-01-01"] * 4,
        "race_time": ["10:12:00", "10:12:00", "10:31:00", "10:12:00"], "track": ["Towcester"] * 4,
        "trap": [1.0, 2.0, 1.0, 1.0], "ppwap": [1.45, 2.8, np.nan, 1.1], "morningwap": [1.5, 3.1, 1.3, 1.2],
        "pp_vol": [10.0, 5.0, 0.0, 99.0]})


def test_join_uses_the_place_market_only():
    out = ps.attach(_picks(), ps.place_prices(_prices()))
    assert out.place_ppwap.tolist()[:2] == [1.45, 2.8]
    assert np.isnan(out.place_ppwap.iloc[2])


def test_rows_skip_and_settlement():
    p = ps.rows(ps.attach(_picks(), ps.place_prices(_prices())))
    assert len(p) == 3                                   # the 3-place market is out
    skip = (p.place_ppwap > 1) & (p.place_ppwap < ps.CUT)
    assert skip.tolist() == [True, False, False]         # no place PPWAP: kept
    pr = ps.settle(p[skip], 0.02)
    assert pr.net.tolist() == [-1.0]                      # laid at 1.4, it placed
    pr = ps.settle(p[~skip], 0.02)
    # race 1 trap 2 unplaced at 3.0: +0.5 gross, 0.49 net; race 2 trap 1 unplaced at 1.2: +5 gross, 4.9 net
    assert np.allclose(sorted(pr.net), [0.49, 4.9])


def test_boot_is_seeded():
    pr = pd.DataFrame({"day": ["a", "b", "c"], "race_id": [1, 2, 3], "risk": [1.0, 1.0, 1.0],
                       "gross": [-1.0, 0.5, 0.2], "net": [-1.0, 0.49, 0.196], "fold": ["x"] * 3})
    a, b = ps.boot(pr, draws=500), ps.boot(pr, draws=500)
    assert a == b and a["lays"] == 3
    assert a["roi_90%"][0] <= a["roi_%"] <= a["roi_90%"][1]


def test_no_place_ppwap_is_no_reading():
    pr = _prices()
    pr.loc[pr.market == "place", "ppwap"] = np.nan
    r = ps.study(_picks(), pr, 10)
    assert r["verdict"].startswith("no reading")
    cov = {(c["market"], c["year"]): c for c in r["price_file_coverage"]}
    assert cov[("place", 2024)]["ppwap>1"] == 0.0 and cov[("win", 2024)]["ppwap>1"] == 1.0

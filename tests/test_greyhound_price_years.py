"""Every price file is read whatever its year: the live residual's BSP history and the monthly refit's rows (24 Dec
2026: the years were a literal ending in 2026)."""
from datetime import date

import pandas as pd

from greyhound import fastloop as fl
from greyhound.model import load_prices
from greyhound.pit import ids


class _Store:
    """The listing and the tables of a price store holding one unit row a year (a unit check, not data)."""
    def __init__(self, years):
        self.t = {f"greyhound_prices/prices_{y}.parquet": pd.DataFrame(
            {"market": ["win"], "country": ["GB"], "event_id": ["1"], "race_date": [f"{y}-01-02"], "race_time": ["18:00"],
             "track": ["Romford"], "trap": [1], "bsp": [4.0], "selection_id": [1], "dog": ["x"]}) for y in years}

    def listing(self, prefix):
        return [k for k in self.t if k.startswith(prefix)]

    def get_parquet(self, key):
        return self.t.get(key)


def test_this_year_and_the_next_are_read():
    now = date.today().year
    years = [2017, 2018, 2026, 2027, now, now + 1]
    s = _Store(sorted(set(years)))
    got = set(load_prices(s, fl.PRICE_YEARS).race_date.str[:4].astype(int))
    assert got == {y for y in years if y >= 2018}
    assert set(ids.load_runners(s).race_date.str[:4].astype(int)) == set(years)


def test_the_full_score_reads_the_same_years():
    from research.greyhound import score_full
    assert score_full.PRICE_YEARS == fl.PRICE_YEARS

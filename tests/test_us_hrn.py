"""us/hrn_feed.py and us/hrn_parse.py: the HRN feed's database, read from a page fixture written for the parser.

The page below is a format fixture (names and figures invented for the code); no figure here is data."""
from us import hrn_feed as f
from us.hrn_parse import SLUG2CODE


def test_morning_lines_convert_to_decimal():
    assert f.ml_decimal("5/2") == 3.5 and f.ml_decimal("8-5") == 2.6 and f.ml_decimal("") is None


def test_the_tracks_include_the_busiest_on_betfair():
    for slug in ("parx-racing", "gulfstream-park", "santa-anita", "charles-town", "turf-paradise"):
        assert slug in SLUG2CODE
    assert len(set(SLUG2CODE.values())) == len(SLUG2CODE)


def test_the_database_has_its_tables(tmp_path):
    con = f.connect(tmp_path / "x.sqlite")
    names = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    assert {"pages", "entries", "results", "exotics"} <= names


def test_the_feed_never_writes_into_the_repository():
    assert "contests" not in str(f.DEFAULT_DB) and f.S3_KEY.startswith("us/hrn/")


def test_the_morning_line_joins_its_betfair_runner():
    import numpy as np
    import pandas as pd

    from us.hrn_join import join
    t = pd.DataFrame({"market_id": [1, 1, 1], "selection_id": [1, 2, 3], "track": ["Philadelphia"] * 3,
                      "meeting_date": ["2026-12-02"] * 3, "race_no": [1, 1, 1],
                      "horse_norm": ["fixtureone", "fixturetwo", "fixturethree"]})
    e = pd.DataFrame({"slug": ["parx-racing"] * 3, "race_date": ["2026-12-02"] * 3, "race": [1, 1, 1],
                      "horse_norm": ["fixtureone", "fixturetwo", "fixturethree"], "ml_decimal": [2.0, 4.0, 3.0],
                      "scratched": [0, 0, 1]})
    out, rep = join(t, e)
    assert rep["matched"] == 2 and np.isnan(out.loc[2, "ml_lp"])             # the scratched horse has no line
    assert np.exp(out.loc[0, "ml_lp"]) == (1 / 2) / (1 / 2 + 1 / 4) and out.loc[0, "race_scratched"] == 1

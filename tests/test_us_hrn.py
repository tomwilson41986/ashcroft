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

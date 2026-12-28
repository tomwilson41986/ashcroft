"""us/hrn_header.py on tests/fixtures/us_hrn_header_fixture.html: the header blocks of five races cut from real HRN
entries pages of 18-19 Nov 2026 (the fixture's first lines say where from). The expected values are what those five
headers print."""
import sqlite3
import zlib
from pathlib import Path

import pytest

from us import config
from us.hrn_header import distance_m, parse_headers, parse_rate, race_class, read_db

FIXTURE = Path(__file__).parent / "fixtures" / "us_hrn_header_fixture.html"


@pytest.fixture(scope="module")
def rows():
    return parse_headers(FIXTURE.read_text(), "fixture", "2026-11-18")


def test_every_header_of_the_fixture_is_read(rows):
    assert [r["race"] for r in rows] == [1, 2, 1, 1, 1]
    rep = parse_rate(rows)
    assert rep["races"] == 5 and rep["all_four_read"] == 5 and rep["read"]["purse_usd"] == 5
    assert rep["class_other"] == 1 and rep["class_other_texts"] == {"Rst40-0 (c5)": 1}


def test_a_maiden_special_weight_on_the_dirt(rows):
    r = rows[0]                                   # Churchill Downs race 1: '5F, Dirt, Maiden Special Weight'
    assert r["distance_m"] == pytest.approx(5 * config.FURLONG_M, abs=0.05) and r["surface"] == "dirt"
    assert r["race_class"] == "maiden" and r["claim_price_usd"] is None and r["purse_usd"] == 92000.0
    assert r["sex_text"] == "Fillies" and r["age_text"] == "2 Year Olds"
    assert r["post_time_utc"] == "2026-11-18T18:00:00Z"


def test_a_named_race_is_a_stakes_and_a_mile_and_seventy_yards_is_two_parts(rows):
    r = rows[1]                                   # Fair Grounds race 2: '1M 70Y, Dirt, John Valene Memorial S.'
    assert r["race_class"] == "stakes" and r["class_text"] == "John Valene Memorial S."
    assert r["distance_m"] == pytest.approx(config.MILE_M + 70 * config.YARD_M, abs=0.05)
    assert r["sex_text"] == "Fillies & Mares" and r["purse_usd"] == 100000.0


def test_the_claiming_price_keeps_its_comma_and_yards_are_read(rows):
    r = rows[2]                                   # Evangeline Downs race 1: '400Y, Dirt, $5,000 Maiden Claiming'
    assert r["distance_m"] == pytest.approx(400 * config.YARD_M, abs=0.05)
    assert r["race_class"] == "maiden claiming" and r["claim_price_usd"] == 5000.0 and r["purse_usd"] == 9000.0


def test_all_weather_is_synthetic_and_a_half_furlong_is_a_fraction(rows):
    r = rows[3]                                   # Woodbine race 1: '6 1/2F, All Weather Track, $25,000 Claiming'
    assert r["surface"] == "synthetic" and r["surface_text"] == "All Weather Track"
    assert r["distance_m"] == pytest.approx(6.5 * config.FURLONG_M, abs=0.05)
    assert r["race_class"] == "claiming" and r["claim_price_usd"] == 25000.0


def test_a_class_not_recognised_is_other_with_its_text_kept(rows):
    r = rows[4]                                   # Happy Valley race 1: '1 3/8 m, Turf, Rst40-0 (c5)'
    assert r["race_class"] == "other" and r["class_text"] == "Rst40-0 (c5)" and r["surface"] == "turf"
    assert r["distance_m"] == pytest.approx(1.375 * config.MILE_M, abs=0.05)
    assert r["age_text"] == "Year Olds"           # HRN prints no age there: kept as printed, not repaired


def test_what_cannot_be_read_is_left_empty_not_guessed():
    assert distance_m("About 6F") is None and distance_m("") is None and distance_m("six furlongs") is None
    assert distance_m("1 1/16M") == pytest.approx(1.0625 * config.MILE_M, abs=0.05)
    assert race_class("") == {"race_class": None, "claim_price_usd": None}
    html = ('<a class="race-header" id="race-3">Somewhere Race # 3,</a>'
            '<div class="race-distance">About 6F, Slop, Something New</div>')
    r = parse_headers(html)[0]
    assert r["distance_m"] is None and r["surface"] is None and r["surface_text"] == "Slop"
    assert r["race_class"] == "other" and r["purse_usd"] is None
    rep = parse_rate([r])
    assert rep["all_four_read"] == 0 and rep["surfaces"] == {"unread: Slop": 1}
    assert rep["unread_distance_texts"] == {"About 6F": 1}


def test_a_page_with_no_card_gives_no_rows():
    assert parse_headers("<html><h1>Horse Racing Entries &amp; Results</h1></html>") == []


def test_the_database_is_read_without_being_written(tmp_path):
    db = tmp_path / "hrn.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table pages (slug text, race_date text, kind text, fetched_at_utc text, url text, "
                "http_status int, body_zlib blob)")
    con.execute("insert into pages values ('fixture', '2026-11-18', 'morning', '', '', 200, ?)",
                (zlib.compress(FIXTURE.read_bytes()),))
    con.execute("insert into pages values ('empty', '2026-11-18', 'morning', '', '', 404, ?)", (b"",))
    con.commit()
    con.close()
    before = db.read_bytes()
    rows, pages = read_db(str(db))
    assert len(rows) == 5 and all(r["kind"] == "morning" for r in rows)
    assert pages["pages"] == 2 and pages["no body"] == 1 and pages["race-header anchors"] == 5
    assert db.read_bytes() == before

"""The US BSP targets (us/data.py): parsing Betfair's US names and the build's accounting.

The rows below are format fixtures in Betfair's price-file layout, written for the parser; they are not data and no
figure from them is used anywhere.
"""

import math

import pandas as pd

from us import config
from us.data import KEEP, build_targets, distance_m, liquidity_report, parse_event_name


def test_us_distances_read_miles_furlongs_and_yards():
    assert round(distance_m("6f")) == 1207
    assert round(distance_m("1m")) == 1609
    assert round(distance_m("1m70y")) == 1673
    assert round(distance_m("1m1f")) == 1810
    assert round(distance_m("5.5f")) == 1106
    assert distance_m("1200m") == 1200.0                 # Betfair's metre form elsewhere
    assert math.isnan(distance_m(""))


def test_the_market_name_gives_race_distance_and_type():
    got = parse_event_name("R3 1m70y Clm")
    assert (got["race_no"], round(got["distance_m"]), got["race_type"], got["harness"]) == (3, 1673, "Clm", False)
    assert parse_event_name("R7 6f Mdn Clm")["race_type"] == "Mdn Clm"
    assert parse_event_name("R2 Allw")["race_no"] == 2
    assert math.isnan(parse_event_name("nothing")["race_no"])


def test_race_families_from_betfair_words():
    assert config.race_family("Mdn Clm") == "maiden claiming"
    assert config.race_family("Mdn") == "maiden"
    assert config.race_family("Clm") == "claiming"
    assert config.race_family("Allw") == "allowance"
    assert config.race_family("Stk") == "stakes"
    assert config.race_family("") == "other"


def _rows():
    base = {"MENU_HINT": "Parx (US) 2nd Dec", "EVENT_NAME": "R1 6f Clm", "EVENT_DT": "02-12-2026 17:05",
            "WIN_LOSE": "0", "BSP": "4.5", "PPTRADEDVOL": "120.5", "IPTRADEDVOL": "10"}
    rows = [dict(base, EVENT_ID="101", SELECTION_ID="11", SELECTION_NAME="1. Fixture One", WIN_LOSE="1"),
            dict(base, EVENT_ID="101", SELECTION_ID="12", SELECTION_NAME="2. Fixture Two"),
            dict(base, EVENT_ID="101", SELECTION_ID="12", SELECTION_NAME="2. Fixture Two"),        # duplicate
            dict(base, EVENT_ID="102", SELECTION_ID="21", SELECTION_NAME="1. Fixture Three", MENU_HINT="WAGGA (AUS) 2ND DEC"),
            dict(base, EVENT_ID="103", SELECTION_ID="31", SELECTION_NAME="1. Fixture Four", MENU_HINT="nothing readable")]
    return pd.DataFrame(rows)[KEEP].assign(FILE="dwbfpricesusawin02122026.csv")


def test_the_build_keeps_us_rows_and_accounts_for_every_drop():
    t, rep = build_targets(_rows())
    assert rep["rows_in"] == 5 and rep["rows_out"] == 2
    assert rep["dropped"]["not American (country in the meeting name)"] == 1
    assert rep["dropped"]["meeting name unreadable"] == 1
    assert rep["dropped"]["duplicate (market, selection): first kept"] == 1
    assert rep["rows_in_minus_out_equals_dropped"] is True
    assert set(t["track"]) == {"Parx"} and t["meeting_date"].iloc[0] == "2026-12-02"
    assert rep["markets_winners"] == {"one": 1, "dead_heat": 0, "none": 0}


def test_the_liquidity_report_counts_runners_and_markets():
    t, _ = build_targets(_rows())
    liq = liquidity_report(t)
    assert liq["all"]["runners"] == 2 and liq["all"]["markets"] == 1
    assert liq["all"]["share_runners_100plus"] == 1.0

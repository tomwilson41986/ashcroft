"""us/blocks/fresh_post.py and us/hrn_post_bias.py on hand-built, labelled FIXTURES: every row below is invented to
exercise one rule; none is market, race, results or report data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us import feature_cache as FC
from us import hrn_post_bias as PB
from us import starters as S
from us.blocks import fresh_post as FP

DAYS = ["2016-03-01", "2016-03-02", "2016-03-03", "2016-03-04"]
NAMES = ["alpha", "bravo", "charlie", "delta"]


def starters_fixture() -> pd.DataFrame:
    """FIXTURE starter rows: four days, two races a day of four runners at a fixture track (DRF code FXD)."""
    rows, mid = [], 5000
    for day in DAYS:
        for race_no in (1, 2):
            mid += 1
            for i, n in enumerate(NAMES if race_no == 1 else ["echo", "foxtrot", "golf", "hotel"]):
                rows.append({"market_id": mid, "selection_id": 100 + i + 10 * race_no, "meeting_date": day,
                             "off_uk": f"{day} 2{race_no}:00", "track": "Fixture Downs",
                             "track_betfair": "Fixture Downs", "track_abbrev": False, "race_no": float(race_no),
                             "horse": n.title(), "horse_norm": n, "cloth": str(i + 1), "distance_m": 1207.0,
                             "race_type": "Clm", "race_family": "claiming", "hrn_slug": None, "drf_code": "FXD",
                             "hrn_pp": float(i + 2) if race_no == 1 else np.nan,
                             "hrn_surface": "dirt" if race_no == 1 else None, "hrn_distance_m": np.nan,
                             "bsp": 2.0 + i, "won": float(i == 0), "hrn_finish_pos": float(i + 1),
                             "drf_finish_pos": np.nan})
    d = pd.DataFrame(rows)
    S.check_spec(d)
    return d


def usdata_fixture() -> pd.DataFrame:
    """FIXTURE US_Data rows: alpha ran on 1 Jan, 1 Feb and 21 Feb 2016 and on each race day; a filler runner every
    day from 1 Jun 2015 keeps the source live."""
    rows = [{"date": d.strftime("%Y-%m-%d"), "horse_norm": "filler"} for d in pd.date_range("2015-06-01", "2016-03-06")]
    rows += [{"date": d, "horse_norm": "alpha"} for d in ("2016-01-01", "2016-02-01", "2016-02-21", *DAYS)]
    rows += [{"date": "2015-12-20", "horse_norm": "bravo"}]
    out = pd.DataFrame(rows)
    out["won"] = 0.0
    return out


def drf_fixture() -> pd.DataFrame:
    """FIXTURE DRF rows: charlie ran on 2016-02-25 and on 2016-03-03."""
    return pd.DataFrame({"race_date": ["2016-02-25", "2016-03-03"], "horse_norm": ["charlie", "charlie"],
                         "race_id": [1, 2], "finish_position": [1.0, 2.0]})


def pb_fixture() -> pd.DataFrame:
    """FIXTURE post-bias lines for FXD 6 furlongs dirt: posts 2 to 5 on each report day, win % rising by day."""
    raw = []
    for k, day in enumerate(DAYS):
        for post in (2, 3, 4, 5):
            raw.append({"date": day, "track": "FXD", "race": "1", "distance": "6 Furlongs", "surface": "Dirt",
                        "post": str(post), "starts": "50", "win_pct": str(10 + k * 10 + post),
                        "impact_pct": str(-20 + k), "win_pct_last25": "12", "file": "fixture.pdf"})
    return PB.clean(pd.DataFrame(raw))[0]


def ctx_all(st=None):
    st = starters_fixture() if st is None else st
    return FC.make_ctx(st, {"usdata": usdata_fixture(), "drf": drf_fixture(), "hrn_post_bias": pb_fixture()})


def built() -> pd.DataFrame:
    st = starters_fixture()
    out = FC.run_block(FP, st, ctx_all(st))
    return out.merge(st[["market_id", "selection_id", "meeting_date", "horse_norm", "race_no"]],
                     on=["market_id", "selection_id"])


def row(o, day, name):
    r = o[(o["meeting_date"] == day) & (o["horse_norm"] == name)]
    assert len(r) == 1
    return r.iloc[0]


# ----------------------------------------------------------------------------------------------------- the contract

def test_registered_and_valid():
    assert FC.BLOCKS["fresh_post"] == "us.blocks.fresh_post"
    assert "hrn_post_bias" in FC.SOURCES and FC.SOURCES["hrn_post_bias"]["date_col"] == "date"
    FC.validate_block(FP)
    assert len(FP.COLUMNS) <= 10 and all(c.startswith("fp_") for c in FP.COLUMNS)
    S.assert_pre_off([c for c in FP.COLUMNS if c in S.COLUMN_SPEC])


def test_output_shape():
    st = starters_fixture()
    out = FC.run_block(FP, st, ctx_all(st))
    assert list(out.columns) == FC.KEYS + FP.COLUMNS
    assert len(out) == len(st)


# ------------------------------------------------------------------------------------------------------- freshness

def test_days_gap_and_counts_from_runs_strictly_before():
    o = built()
    a = row(o, "2016-03-01", "alpha")
    assert a["fp_days"] == 9                                  # 21 Feb -> 1 Mar 2016
    assert a["fp_gap_med"] == 25.5                            # gaps 31 and 20
    assert a["fp_days_vs_med"] == pytest.approx(np.log(9 / 25.5))
    assert a["fp_runs60"] == 3 and a["fp_runs120"] == 3      # 1 Jan is day X-60: inside the 60 days
    br = row(o, "2016-03-01", "bravo")                        # 20 Dec 2015: 72 days back
    assert br["fp_runs60"] == 0 and br["fp_runs120"] == 1
    # the next day: the 1 Mar run is now the last one; the 2 Mar row of US_Data is never read for 2 Mar
    b = row(o, "2016-03-02", "alpha")
    assert b["fp_days"] == 1 and b["fp_runs60"] == 3          # 1 Jan drops out, 1 Mar comes in


def test_drf_runs_count_and_no_run_held_is_nan():
    o = built()
    c = row(o, "2016-03-03", "charlie")
    assert c["fp_days"] == 7 and np.isnan(c["fp_gap_med"])    # one run held: no gap
    assert np.isnan(row(o, "2016-03-01", "delta")["fp_days"])  # no run held: unknown, not filled
    assert row(o, "2016-03-01", "delta")["fp_runs60"] == 0     # the span reaches 60 days back: a true zero
    assert row(o, "2016-03-01", "bravo")["fp_days"] == 72


def test_no_live_source_gives_nan():
    st = starters_fixture()
    u = usdata_fixture()
    u = u[u["date"] < "2016-02-15"]                           # the file stops two weeks before the races
    out = FC.run_block(FP, st, FC.make_ctx(st, {"usdata": u, "drf": drf_fixture().iloc[:0],
                                                "hrn_post_bias": pb_fixture()}))
    assert out[["fp_days", "fp_gap_med", "fp_runs60", "fp_runs120"]].isna().all().all()


def test_short_span_leaves_long_window_nan():
    st = starters_fixture()
    u = usdata_fixture()
    u = u[u["date"] >= "2016-01-15"]                          # 46 days before 1 Mar
    out = FC.run_block(FP, st, FC.make_ctx(st, {"usdata": u, "drf": drf_fixture(), "hrn_post_bias": pb_fixture()}))
    o = out.merge(st[["market_id", "selection_id", "meeting_date", "horse_norm"]], on=FC.KEYS)
    a = row(o, "2016-03-01", "alpha")
    assert np.isnan(a["fp_runs60"]) and np.isnan(a["fp_runs120"])
    assert a["fp_days"] == 9 and a["fp_gap_med"] == 20         # the 1 Jan run is outside the span


# ------------------------------------------------------------------------------------------------------------ post

def test_post_field_and_relative_post():
    o = built()
    r1 = o[(o["meeting_date"] == "2016-03-02") & (o["race_no"] == 1)].sort_values("fp_post")
    assert r1["fp_post"].tolist() == [2.0, 3.0, 4.0, 5.0]     # HRN post position
    assert r1["fp_post_rel"].tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert (o["fp_field"] == 4).all()
    r2 = o[(o["meeting_date"] == "2016-03-02") & (o["race_no"] == 2)]
    assert sorted(r2["fp_post"]) == [1.0, 2.0, 3.0, 4.0]      # no HRN card: the saddlecloth


def test_hrn_no_post_code_is_not_a_post():
    st = starters_fixture()
    st.loc[0, "hrn_pp"] = 99.0                                # HRN's "listed, no post drawn"
    st.loc[0, "cloth"] = "1"
    out = FC.run_block(FP, st, ctx_all(st))
    assert np.isnan(out.loc[0, "fp_post"]) and np.isnan(out.loc[0, "fp_post_rel"])
    assert out.loc[1:3, "fp_post_rel"].tolist() == pytest.approx([0, 0.5, 1])


def test_post_bias_reads_the_report_before_the_day_only():
    o = built()
    assert o.loc[o["meeting_date"] == "2016-03-01", "fp_pb_win"].isna().all()    # no report before 1 Mar
    a = row(o, "2016-03-03", "alpha")                         # post 2; the 2 Mar report (k=1): 10 + 10 + 2
    assert a["fp_pb_win"] == 22 and a["fp_pb_impact"] == -19
    # race 2 has no surface: the report prints one surface for the line, so it is used; post 1 is not printed
    e = row(o, "2016-03-04", "foxtrot")                       # cloth 2; the 3 Mar report (k=2): 10 + 20 + 2
    assert e["fp_pb_win"] == 32
    assert np.isnan(row(o, "2016-03-04", "echo")["fp_pb_win"])


def test_post_bias_too_old_is_not_read():
    st = starters_fixture()
    pb = pb_fixture()
    pb["date"] = "2015-12-01"
    out = FC.run_block(FP, st, FC.make_ctx(st, {"usdata": usdata_fixture(), "drf": drf_fixture(),
                                                "hrn_post_bias": pb}))
    assert out["fp_pb_win"].isna().all()


# ------------------------------------------------------------------------------------------------------ leak check

def test_leak_check_two_days():
    st = starters_fixture()
    rep = FC.leak_check("fresh_post", st, ["2016-03-02", "2016-03-03"], ctx_all(st))
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0
    assert rep["2016-03-03"]["moved_on_day"] == 0


# -------------------------------------------------------------------------------------------------- the report parse

@pytest.mark.parametrize("text, metres", [
    ("6 Furlongs", 1207.0), ("5 1/2 Furlongs", 1106.4), ("1 1/16 Miles", 1709.9), ("1 Mile 70 Yards", 1673.4),
    ("5 7 1/2 Furlongs", 1508.8), ("2, 3, 8 1 1/16 Miles", 1709.9), ("3 1 mile 40 Yards", 1645.9),
    ("10 6 Furlongs", 1207.0), ("About Six", np.nan)])
def test_report_distance(text, metres):
    got = PB.distance_m(text)
    assert (np.isnan(got) and np.isnan(metres)) or got == metres


def test_report_clean_drops_a_key_with_two_records():
    raw = pd.DataFrame([
        {"date": "2016-03-01", "track": "FXD", "race": "1", "distance": "1 Mile", "surface": "Dirt", "post": "1",
         "starts": "10", "win_pct": "10", "impact_pct": "0", "win_pct_last25": "8", "file": "f"},
        {"date": "2016-03-01", "track": "FXD", "race": "3", "distance": "2 1 Mile", "surface": "Dirt", "post": "1",
         "starts": "40", "win_pct": "20", "impact_pct": "5", "win_pct_last25": "8", "file": "f"},
        {"date": "2016-03-01", "track": "FXD", "race": "4", "distance": "6 Furlongs", "surface": "Synth",
         "post": "1", "starts": "40", "win_pct": "20", "impact_pct": "5", "win_pct_last25": "8", "file": "f"},
        {"date": "2016-03-01", "track": "FXD", "race": "5", "distance": "6 Furlongs", "surface": "Synth",
         "post": "1", "starts": "40", "win_pct": "20", "impact_pct": "5", "win_pct_last25": "8", "file": "f"}])
    out, rep = PB.clean(raw)
    assert len(out) == 1 and out.iloc[0]["surface"] == "synthetic"
    assert rep["keys_with_two_records_dropped"] == 1 and rep["repeat_lines_merged"] == 1

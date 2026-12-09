"""us/blocks/class.py on hand-built, labelled FIXTURES: every row below is invented to exercise one rule; none is
market, race or results data. The starter fixtures are tests/test_us_starters.py's."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from us import feature_cache as FC
from us import starters as S
from tests.test_us_starters import SLUG, TRACK, drf, hrn, targets, usdata

CL = importlib.import_module("us.blocks.class")       # 'class' is a keyword: imported by name, as the registry does


def usdata_fx() -> pd.DataFrame:
    """FIXTURE US_Data: tests/test_us_starters.usdata with Alpha's 2016-03-01 purse set to 25,000."""
    u = usdata()
    u.loc[(u["date"] == "2016-03-01") & (u["horse_norm"] == "alpha"), "purse_usd"] = 25000.0
    return u


def hrn_history_fx() -> pd.DataFrame:
    """FIXTURE HRN history rows (us.form_history.history's columns the block reads): three earlier runs of Alpha."""
    base = {"slug": SLUG, "race": 1, "horse": "Alpha", "horse_norm": "alpha", "finish_pos": np.nan, "placed": False,
            "field": 8.0, "fin_share": 0.5, "speed": np.nan, "trainer": "", "jockey": "", "sire": "",
            "distance_m": 1207.0, "surface": "dirt"}
    rows = [{**base, "race_date": "2016-01-10", "race_class": "claiming", "claim_price_usd": 10000.0,
             "purse_usd": 20000.0, "won": 0.0},
            {**base, "race_date": "2016-02-10", "race_class": "claiming", "claim_price_usd": 8000.0,
             "purse_usd": 16000.0, "won": 1.0},
            {**base, "race_date": "2016-03-01", "race_class": "allowance", "claim_price_usd": np.nan,
             "purse_usd": 30000.0, "won": 0.0}]
    return pd.DataFrame(rows)


@pytest.fixture
def st():
    s, _ = S.build(targets(), hrn(), usdata_fx(), drf(), track_map={TRACK.lower(): SLUG}, code_map={TRACK: "FXD"},
                   canon={}, bands=[])
    return s


def sources():
    return {"usdata": usdata_fx(), "hrn_history": hrn_history_fx()}


def run(s):
    out = FC.run_block(CL, s, FC.make_ctx(s, sources()))
    return out.merge(s[["market_id", "selection_id", "meeting_date", "race_no", "horse_norm"]],
                     on=["market_id", "selection_id"])


def row(out, day, race, name):
    r = out[(out["meeting_date"] == day) & (out["race_no"] == race) & (out["horse_norm"] == name)]
    assert len(r) == 1
    return r.iloc[0]


def test_registered_and_meets_the_interface():
    m = FC.load_block("class")
    FC.validate_block(m)
    assert m.PREFIX == "cl_" and len(m.COLUMNS) == 10 and m.SOURCES == ("usdata", "hrn_history")
    assert not set(m.COLUMNS) & set(S.COLUMN_SPEC)


def test_one_numeric_row_a_starter(st):
    out = FC.run_block(CL, st, FC.make_ctx(st, sources()))
    assert len(out) == len(st) and list(out.columns) == FC.KEYS + CL.COLUMNS
    assert all(pd.api.types.is_float_dtype(out[c]) for c in CL.COLUMNS)


def test_purse_and_claim_against_the_last_run_and_the_median_of_three(st):
    a = row(run(st), "2016-03-02", 1, "alpha")
    # today (HRN header): purse 12,000, $5,000 claiming
    assert a["cl_purse"] == pytest.approx(np.log(12000))
    # purses before: 2015-01-05 20,000 (US_Data), 01-10 20,000 (HRN), 02-10 16,000 (HRN), 03-01 25,000 (US_Data
    # ahead of HRN's 30,000 on the same day)
    assert a["cl_purse_last"] == pytest.approx(np.log(12000 / 25000))
    assert a["cl_purse_med3"] == pytest.approx(np.log(12000 / 20000))
    # claim prices before: 01-10 10,000 and 02-10 8,000 (03-01 was an allowance)
    assert a["cl_claim"] == pytest.approx(np.log(5000))
    assert a["cl_claim_last"] == pytest.approx(np.log(5000 / 8000))
    assert a["cl_claim_med3"] == pytest.approx(np.log(5000 / 9000))


def test_family_and_its_move(st):
    a = row(run(st), "2016-03-02", 1, "alpha")
    assert a["cl_family"] == CL.FAMILY_RANK["claiming"]
    # the latest earlier family is HRN's allowance on 03-01 (ahead of Betfair's claiming the same day)
    assert a["cl_family_move"] == CL.FAMILY_RANK["claiming"] - CL.FAMILY_RANK["allowance"]


def test_ae_at_todays_level_and_above(st):
    a = row(run(st), "2016-03-02", 1, "alpha")
    # priced runs with a purse >= 0.9 x 12,000: US_Data 2015-01-05 and 2016-03-01, each won at p 1/3
    assert a["cl_ae_up"] == pytest.approx((2 * (1 - 1 / 3)) / (2 + CL.AE_K))


def test_ae_is_zero_when_no_earlier_run_reaches_the_level(st):
    s = st.copy()
    i = s.index[(s["meeting_date"] == "2016-03-02") & (s["race_no"] == 1) & (s["horse_norm"] == "alpha")]
    s.loc[i, "hrn_purse_usd"] = 100000.0
    a = row(run(s), "2016-03-02", 1, "alpha")
    assert a["cl_ae_up"] == 0.0 and a["cl_purse_last"] == pytest.approx(np.log(100000 / 25000))


def test_field_strength_is_the_mean_of_rivals_prior_win_rates(st):
    a = row(run(st), "2016-03-02", 1, "alpha")
    # Bravo and Charlie: two earlier US_Data runs each, no win -> (0 + 5 x 0.125) / (2 + 5)
    assert a["cl_field_wr"] == pytest.approx(CL.WR_K * CL.PRIOR_WIN / (2 + CL.WR_K))


def test_drf_condition_book_is_the_fallback_for_today(st):
    d = row(run(st), "2016-03-03", 2, "delta")
    assert d["cl_purse"] == pytest.approx(np.log(12000)) and d["cl_claim"] == pytest.approx(np.log(5000))
    assert d["cl_family"] == CL.FAMILY_RANK["claiming"]


def test_missing_stays_nan(st):
    d = row(run(st), "2016-03-02", 2, "delta")                    # no HRN or DRF card for that race
    for c in ("cl_purse", "cl_purse_last", "cl_purse_med3", "cl_claim", "cl_claim_last", "cl_claim_med3",
              "cl_ae_up"):
        assert np.isnan(d[c])
    first = row(run(st), "2016-03-01", 1, "alpha")
    assert np.isnan(first["cl_purse"]) and np.isnan(first["cl_ae_up"])


def test_a_name_reused_by_another_horse_is_kept_apart():
    """FIXTURE: 'alpha' born 2005 ran at 90,000 in 2010; the 2012 Alpha's earlier purses must not include it."""
    u = usdata_fx()
    old = u.iloc[[0]].assign(date="2010-06-01", birth_year=pd.array([2005], dtype="Int64"), purse_usd=90000.0)
    u = pd.concat([old, u], ignore_index=True)
    s, _ = S.build(targets(), hrn(), u, drf(), track_map={TRACK.lower(): SLUG}, code_map={TRACK: "FXD"},
                   canon={}, bands=[])
    out = FC.run_block(CL, s, FC.make_ctx(s, {"usdata": u, "hrn_history": hrn_history_fx()}))
    out = out.merge(s[["market_id", "selection_id", "meeting_date", "race_no", "horse_norm"]], on=FC.KEYS)
    a = row(out, "2016-03-02", 1, "alpha")
    assert a["cl_purse_med3"] == pytest.approx(np.log(12000 / 20000))


def test_the_same_day_and_later_rows_are_never_read(st):
    """Changing every source row and post_off value dated on or after 2016-03-02 leaves that day's features."""
    base = run(st)
    s = st.copy()
    on = s["meeting_date"] >= "2016-03-02"
    s.loc[on, "won"] = 1.0
    s.loc[on, "bsp"] = 1.5
    u = usdata_fx()
    u.loc[u["date"] >= "2016-03-02", ["purse_usd", "won"]] = [999999.0, 1.0]
    h = hrn_history_fx()
    out = FC.run_block(CL, s, FC.make_ctx(s, {"usdata": u, "hrn_history": h}))
    day = base["meeting_date"] == "2016-03-02"
    pd.testing.assert_frame_equal(base.loc[day, CL.COLUMNS].reset_index(drop=True),
                                  out.loc[day.to_numpy(), CL.COLUMNS].reset_index(drop=True))


def test_the_generic_leak_check_passes_and_is_not_vacuous(st):
    rep = FC.leak_check("class", st, ["2016-03-02", "2016-03-03"], FC.make_ctx(st, sources()))
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_on_day"] == 0 and rep["2016-03-02"]["moved_after"] > 0
    assert rep["2016-03-03"]["moved_on_day"] == 0

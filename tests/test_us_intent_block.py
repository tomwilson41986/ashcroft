"""us/blocks/intent.py (the US intent block) on hand-built, labelled FIXTURES: every row below is invented to exercise
one rule; none is market, race or results data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us import feature_cache as FC
from us import starters as S
from us.blocks import intent as IT

KEYS = ["market_id", "selection_id"]


# ----------------------------------------------------------------------------------------------------------- fixtures

def usdata_fixture() -> pd.DataFrame:
    """FIXTURE US_Data clean rows. A filler horse runs every day from 2014-01-01 to 2016-03-10 so every fixture day is
    covered; trainer 'T One' has four earlier runners back from a break that won at a price of 0.2; alpha, bravo and
    echo have their earlier runs here."""
    rows = []
    for d in pd.date_range("2014-01-01", "2016-03-10", freq="D"):
        rows.append({"date": d.strftime("%Y-%m-%d"), "horse_norm": "filler", "trainer": "T Filler", "purse_usd": 9000.0,
                     "won": 0.0, "p_norm": 0.1})
    for i in range(4):
        rows.append({"date": "2015-03-01", "horse_norm": f"one{i}", "trainer": "T One", "purse_usd": 20000.0,
                     "won": 0.0, "p_norm": 0.2})
        rows.append({"date": "2015-06-01", "horse_norm": f"one{i}", "trainer": "T One", "purse_usd": 20000.0,
                     "won": 1.0, "p_norm": 0.2})
    for d, h, t, purse, won, p in (("2015-12-01", "alpha", "T. One", 20000.0, 0.0, 0.3),
                                   ("2015-11-01", "bravo", "T Two", 20000.0, 0.0, 0.3),
                                   ("2016-02-25", "bravo", "T Two", 20000.0, 0.0, 0.3),
                                   ("2016-02-01", "echo", "T Four", 30000.0, 1.0, 0.5)):
        rows.append({"date": d, "horse_norm": h, "trainer": t, "purse_usd": purse, "won": won, "p_norm": p})
    out = pd.DataFrame(rows)
    out["birth_year"] = pd.array([2012] * len(out), dtype="Int64")
    return out


def hrn_history_fixture() -> pd.DataFrame:
    """FIXTURE HRN history rows (us/form_history.history's columns): delta's last run, on turf at a $10,000 claim."""
    return pd.DataFrame([{"slug": "fixture-downs", "race_date": "2016-02-20", "race": 3, "horse_norm": "delta",
                          "finish_pos": 2.0, "placed": True, "field": 8.0, "fin_share": 0.25, "won": 0.0,
                          "speed": 70.0, "trainer": "T Five", "jockey": "J", "sire": "S", "distance_m": 1600.0,
                          "surface": "turf", "race_class": "claiming", "claim_price_usd": 10000.0,
                          "purse_usd": 15000.0}])


def starters_fixture() -> pd.DataFrame:
    """FIXTURE starter rows (COLUMN_SPEC columns only) on three days at Fixture Downs."""
    base = {"track": "Fixture Downs", "track_betfair": "Fixture Downs", "distance_m": 1207.0, "race_type": "Clm",
            "race_family": "claiming", "hrn_surface": "Dirt", "hrn_purse_usd": 20000.0, "hrn_claim_price_usd": np.nan,
            "drf_purse": np.nan, "drf_claim_max": np.nan}
    day2 = [("alpha", "T One"), ("bravo", "T Three"), ("charlie", "T One"), ("delta", "T Five"), ("echo", "T Four"),
            ("foxtrot", None)]
    rows = []
    for i, (h, t) in enumerate(day2):
        r = {**base, "market_id": 1, "selection_id": i + 1, "meeting_date": "2016-03-02", "race_no": 1.0,
             "off_uk": "2016-03-02 20:00", "horse": h.title(), "horse_norm": h, "hrn_trainer": t,
             "bsp": 3.0 + i, "won": float(i == 1)}
        if h == "delta":
            r["hrn_claim_price_usd"] = 5000.0
        if h == "echo":
            r["hrn_purse_usd"], r["drf_purse"] = np.nan, 20000.0
        rows.append(r)
    for i, (h, t) in enumerate([("golf", "T One"), ("hotel", "T Two"), ("bravo", "T Three")]):
        rows.append({**base, "market_id": 2, "selection_id": i + 1, "meeting_date": "2016-03-03", "race_no": 1.0,
                     "off_uk": "2016-03-03 20:00", "horse": h.title(), "horse_norm": h, "hrn_trainer": t,
                     "bsp": 2.0 + i, "won": float(i == 0)})
    for i, (h, t) in enumerate([("alpha", "T One"), ("charlie", "T One"), ("india", "T Two")]):
        rows.append({**base, "market_id": 3, "selection_id": i + 1, "meeting_date": "2016-03-04", "race_no": 1.0,
                     "off_uk": "2016-03-04 20:00", "horse": h.title(), "horse_norm": h, "hrn_trainer": t,
                     "bsp": 2.0 + i, "won": float(i == 2), "hrn_surface": "Turf"})
    d = pd.DataFrame(rows)
    S.check_spec(d)
    return d


def ctx_for(st):
    return FC.make_ctx(st, {"usdata": usdata_fixture(), "hrn_history": hrn_history_fixture()})


@pytest.fixture
def out():
    st = starters_fixture()
    o = FC.run_block(IT, st, ctx_for(st))
    return o.merge(st[KEYS + ["meeting_date", "horse_norm"]], on=KEYS).set_index(["meeting_date", "horse_norm"])


# --------------------------------------------------------------------------------------------------------- the tests

def test_the_block_meets_the_interface_and_is_registered():
    FC.validate_block(IT)
    assert FC.BLOCKS["intent"] == "us.blocks.intent"
    assert FC.load_block("intent") is IT
    assert IT.PREFIX == "it_" and 1 <= len(IT.COLUMNS) <= 10
    assert set(IT.SOURCES) <= set(FC.SOURCES)


def test_layoff_trainer_and_the_trainer_record(out):
    a = out.loc[("2016-03-02", "alpha")]
    assert a["it_layoff"] == 1 and a["it_short_turn"] == 0 and a["it_debut"] == 0 and a["it_second_up"] == 0
    assert a["it_trainer_change"] == 0                                 # 'T. One' and 'T One' are one trainer
    # T One's four earlier runners back from a break won at 0.2: (won - p) = 0.8 each, shrunk toward 0 by K
    four = 4 * 0.8 * 2 ** (-((pd.Timestamp("2016-03-02") - pd.Timestamp("2015-06-01")).days) / IT.INTENT_HALFLIFE_DAYS)
    n = 4 * 2 ** (-((pd.Timestamp("2016-03-02") - pd.Timestamp("2015-06-01")).days) / IT.INTENT_HALFLIFE_DAYS)
    assert a["it_ae_sum"] == pytest.approx(four / (n + IT.INTENT_AE_K))
    assert a["it_ae_best"] == pytest.approx(a["it_ae_sum"]) and a["it_n_angles"] == 1


def test_second_up_short_turnaround_and_a_new_trainer(out):
    b = out.loc[("2016-03-02", "bravo")]
    assert b["it_second_up"] == 1 and b["it_short_turn"] == 1 and b["it_layoff"] == 0
    assert b["it_trainer_change"] == 1 and b["it_n_angles"] == 3
    # a new trainer with no earlier runners: no record, so its A-E is 0, not missing
    assert b["it_ae_sum"] == 0


def test_a_debut_and_the_trainers_debut_record(out):
    c = out.loc[("2016-03-02", "charlie")]
    assert c["it_debut"] == 1 and c["it_layoff"] == 0 and np.isnan(c["it_trainer_change"])
    assert np.isnan(c["it_class_drop"]) and np.isnan(c["it_surface_switch"])
    # two days later charlie's debut is its last run: no longer a debut, a short turnaround
    c4 = out.loc[("2016-03-04", "charlie")]
    assert c4["it_debut"] == 0 and c4["it_short_turn"] == 1 and c4["it_second_up"] == 0


def test_surface_switch_and_a_claim_drop_from_hrn_history(out):
    d = out.loc[("2016-03-02", "delta")]
    assert d["it_surface_switch"] == 1 and d["it_class_drop"] == 1 and d["it_trainer_change"] == 0


def test_a_purse_drop_from_the_drf_condition_book(out):
    e = out.loc[("2016-03-02", "echo")]
    assert e["it_class_drop"] == 1                                     # 20,000 under 90% of 30,000
    assert np.isnan(e["it_surface_switch"])                            # US_Data prints no surface


def test_no_trainer_on_the_card_leaves_the_record_empty(out):
    f = out.loc[("2016-03-02", "foxtrot")]
    assert np.isnan(f["it_ae_sum"]) and np.isnan(f["it_ae_best"])
    assert f["it_debut"] == 1                                          # the flags do not need the trainer


def test_the_starter_history_is_a_last_run(out):
    a = out.loc[("2016-03-04", "alpha")]                               # alpha's 2016-03-02 starter row
    assert a["it_short_turn"] == 1 and a["it_layoff"] == 0 and a["it_second_up"] == 1
    assert a["it_surface_switch"] == 1                                 # dirt on the 2nd, turf on the 4th


def test_an_uncovered_day_leaves_the_gap_angles_empty():
    """FIXTURE: US_Data stops on 2016-02-20, so 2016-03-02 is not covered: a long gap or no run is unknown; a short
    gap is still certain."""
    st = starters_fixture()
    u = usdata_fixture()
    u = u[u["date"] <= "2016-02-20"]
    o = FC.run_block(IT, st, FC.make_ctx(st, {"usdata": u, "hrn_history": hrn_history_fixture()}))
    o = o.merge(st[KEYS + ["meeting_date", "horse_norm"]], on=KEYS).set_index(["meeting_date", "horse_norm"])
    assert np.isnan(o.loc[("2016-03-02", "alpha"), "it_layoff"])
    assert np.isnan(o.loc[("2016-03-02", "charlie"), "it_debut"])
    assert o.loc[("2016-03-04", "alpha"), "it_short_turn"] == 1
    assert o.loc[("2016-03-02", "alpha"), "it_trainer_change"] == 0   # comparisons do not need the cover


def test_a_last_run_too_far_back_is_not_linked():
    """FIXTURE: a name last seen more than LINK_DAYS before is not treated as the same horse."""
    st = starters_fixture()
    u = pd.concat([usdata_fixture(), pd.DataFrame([{"date": "2014-01-05", "horse_norm": "golf", "trainer": "T One",
                                                   "purse_usd": 9000.0, "won": 0.0, "p_norm": 0.1}])],
                  ignore_index=True)
    o = FC.run_block(IT, st, FC.make_ctx(st, {"usdata": u, "hrn_history": hrn_history_fixture()}))
    o = o.merge(st[KEYS + ["meeting_date", "horse_norm"]], on=KEYS).set_index(["meeting_date", "horse_norm"])
    g = o.loc[("2016-03-03", "golf")]
    assert all(np.isnan(g[f"it_{a}"]) for a in IT.ANGLES)


def test_values_and_helpers():
    assert list(IT.trainer_key(pd.Series(["William L. Aylor, Jr.", " ", None]))[:1]) == ["william l aylor jr"]
    assert IT.trainer_key(pd.Series([" ", None])).isna().all()
    assert list(IT.surface_class(pd.Series(["Inner turf", "All Weather Track", "Dirt", "Hurdle", None]))[:3]) == \
        ["turf", "synthetic", "dirt"]
    assert IT.surface_class(pd.Series(["Hurdle", None])).isna().all()


def test_the_generic_leak_check_passes_and_is_not_vacuous():
    st = starters_fixture()
    rep = FC.leak_check("intent", st, ["2016-03-02", "2016-03-03"], ctx_for(st))
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0
    assert rep["2016-03-02"]["moved_on_day"] == 0 and rep["2016-03-03"]["moved_on_day"] == 0


def test_same_day_results_do_not_reach_the_day():
    """FIXTURE: a US_Data row for alpha on its own race day (a results file) must not be alpha's last run."""
    st = starters_fixture()
    u = pd.concat([usdata_fixture(), pd.DataFrame([{"date": "2016-03-02", "horse_norm": "alpha", "trainer": "T Nine",
                                                   "purse_usd": 1000.0, "won": 1.0, "p_norm": 0.9}])],
                  ignore_index=True)
    o = FC.run_block(IT, st, FC.make_ctx(st, {"usdata": u, "hrn_history": hrn_history_fixture()}))
    o = o.merge(st[KEYS + ["meeting_date", "horse_norm"]], on=KEYS).set_index(["meeting_date", "horse_norm"])
    a = o.loc[("2016-03-02", "alpha")]
    assert a["it_layoff"] == 1 and a["it_trainer_change"] == 0


def test_build_matrix_takes_the_block():
    st = starters_fixture()
    m, rep = FC.build_matrix(st, ["intent"], {"usdata": usdata_fixture(), "hrn_history": hrn_history_fixture()})
    assert rep["block_columns"]["intent"] == IT.COLUMNS
    assert rep["matrix"]["duplicate_keys"] == 0 and set(IT.COLUMNS) <= set(m.columns)

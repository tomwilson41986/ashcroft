"""us/us_runs.py: the runs after US_Data, from small made-up databases (test rows, not results)."""

import math
import sqlite3

import pandas as pd
import pytest

from us import us_runs as R
from us.us_data import horse_norm


@pytest.mark.parametrize("text,metres", [
    ("6 F", 6 * R.FURLONG_M), ("5 1/2 Furlongs", 5.5 * R.FURLONG_M), ("1 M", R.MILE_M), ("1 Mile", R.MILE_M),
    ("1 1/16 Ms", 1.0625 * R.MILE_M), ("1 1/16 Miles", 1.0625 * R.MILE_M),
    ("1 M 70 Y", R.MILE_M + 70 * R.YARD_M), ("1 Mile 70 Yards", R.MILE_M + 70 * R.YARD_M),
    ("350 Yards", 350 * R.YARD_M), ("4 Furlongs 70 Yards", 4 * R.FURLONG_M + 70 * R.YARD_M)])
def test_distance_in_metres(text, metres):
    assert R.distance_m(text) == pytest.approx(metres, abs=0.06)


@pytest.mark.parametrize("text", ["", None, "Five Hundred And Seventy", "about a mile", "0 F"])
def test_a_distance_not_read_is_nan(text):
    assert math.isnan(R.distance_m(text))


def _drf(path):
    con = sqlite3.connect(path)
    con.executescript("""
      create table races (id, track_id, race_date, race_number, breed, race_name, race_type_description, purse,
                          distance_description);
      create table runners (race_id, finish_position, horse_name, jockey_first_name, jockey_last_name,
                            trainer_first_name, trainer_last_name, owner_name, sire_name);
      create table also_rans (race_id, list_order, horse_name);
      insert into races values (1,'SAR','2026-07-16',1,'Thoroughbred',null,'CLAIMING',20000,'6 Furlongs'),
                               (2,'SAR','2026-07-17',1,'Thoroughbred',null,'ALLOWANCE',50000,'1 Mile'),
                               (3,'ALB','2026-07-17',1,'Quarterhorse',null,'CLAIMING',9000,'350 Yards');
      insert into runners values (1,1,'Old Day','A','B','C','D','O','S'), (2,1,'Alpha One','Ann','Rider','Tom','Train','Own','Sire A'),
                                 (2,2,'Beta Two','Bob','Rider','Tim','Train','Own','Sire B'), (3,1,'Quick Quarter','Q','R','S','T','O','S');
      insert into also_rans values (2,1,'Gamma Three');
    """)
    con.commit()
    con.close()


def _eqb(path):
    con = sqlite3.connect(path)
    con.executescript("""
      create table eqb_races (track, race_date, race_number, breed, race_type, purse, distance, winner_trainer, winner_jockey);
      create table eqb_runners (track, race_date, race_number, finish, name, sire, dam, yob, sex);
      insert into eqb_races values ('PRX','2026-11-20',1,'TB','Claiming',17000,'6 F','Win Trainer','Win Jockey'),
                                   ('LAD','2026-11-20',1,'QH','Claiming',9000,'350 Y','x','y');
      insert into eqb_runners values ('PRX','2026-11-20',1,1,'Alpha One','Sire A','Dam A',2022,'C'),
                                     ('PRX','2026-11-20',1,2,'Delta Four',null,null,null,null),
                                     ('LAD','2026-11-20',1,1,'Quick Quarter','S','D',2023,'F');
    """)
    con.commit()
    con.close()


def _hrn_frame():
    return pd.DataFrame({
        "source": "hrn", "track": ["PRX", "PRX", "TP", "TP"], "date": ["2026-11-20"] * 4, "race_no": [1, 1, 3, 3],
        "name": ["Alpha One", "Delta Four", "Echo Five", "Foxtrot Six"], "fin_pos_stated": [1, None, 1, 2],
        "trainer": ["Win Trainer", "Other Trainer", "T5", "T6"], "jockey": ["Win Jockey", "Other Jockey", "J5", "J6"],
        "sire": ["Sire A", "Sire D", "Sire E", "Sire F"], "ml_prob": [0.5, 0.2, 0.4, 0.25],
        "distance_m": [1207.0] * 4, "purse_usd": [17000.0] * 4, "race_type": ["claiming"] * 4})


@pytest.fixture
def built(tmp_path):
    _drf(tmp_path / "drf.sqlite")
    _eqb(tmp_path / "eqb.sqlite")
    drf, cd = R.read_drf(str(tmp_path / "drf.sqlite"), "2026-07-16")
    eqb, ce = R.read_equibase(str(tmp_path / "eqb.sqlite"))
    runs, c = R.build(drf, eqb, _hrn_frame())
    return runs, c, cd, ce


def test_drf_leaves_usdata_days_and_quarter_horses(built):
    runs, _, cd, _ = built
    d = runs[runs["source"] == "drf"]
    assert sorted(d["name"]) == ["Alpha One", "Beta Two", "Gamma Three"]
    assert cd["dropped"] == {"not Thoroughbred": 1, "dated on or before 2026-07-16 (US_Data holds the day)": 1}
    also = d[d["name"] == "Gamma Three"].iloc[0]
    assert also["won"] == 0 and pd.isna(also["fin_pos_trusted"]) and pd.isna(also["trainer"])
    assert d[d["name"] == "Alpha One"].iloc[0]["jockey"] == "Ann Rider"
    assert (d["field_size"] == 3).all() and not d["race_order_full"].any()


def test_equibase_runner_takes_its_people_from_hrn_and_hrn_adds_other_races(built):
    runs, c, _, ce = built
    assert ce["dropped"] == {"not Thoroughbred (or no race row)": 1}
    e = runs[runs["source"] == "equibase"].set_index("name")
    assert e.loc["Alpha One", "trainer"] == "Win Trainer" and e.loc["Alpha One", "birth_year"] == 2022
    assert e.loc["Delta Four", "trainer"] == "Other Trainer" and e.loc["Delta Four", "sire"] == "Sire D"
    assert e.loc["Delta Four", "ml_prob"] == pytest.approx(0.2)
    assert e["race_order_full"].all() and e.loc["Alpha One", "won"] == 1 and e.loc["Delta Four", "won"] == 0
    h = runs[runs["source"] == "hrn"]
    assert sorted(h["name"]) == ["Echo Five", "Foxtrot Six"]
    assert c["dropped"]["a horse already held that day from a source read first"] == {"hrn": 2}


def test_one_row_a_day_and_horse_no_price_and_the_clean_columns(built):
    runs, _, _, _ = built
    assert list(runs.columns) == R.COLUMNS
    assert not runs.duplicated(["date", "horse_norm"]).any()
    assert runs["odds_prob"].isna().all() and runs["p_norm"].isna().all()
    assert (runs["horse_norm"] == runs["name"].map(horse_norm)).all()
    from us.blocks_usdata import history
    assert len(history(runs)) == len(runs)


def test_census_reconciles_and_lists_the_days_not_held(built):
    runs, c, cd, ce = built
    cen = R.census(runs, c, "2026-07-16", {"drf": cd, "equibase": ce})
    assert cen["rows_check"] and cen["rows_out"] == 7 and cen["duplicate_day_horse"] == 0
    assert cen["days_since_usdata"]["spans_without_runs"] == [["2026-07-18", "2026-11-19"]]
    assert cen["by_source"]["equibase"]["held"]["fin_pos_trusted"] == 1.0


def test_coverage_reads_only_earlier_days(built):
    runs, _, _, _ = built
    t = pd.DataFrame({"meeting_date": ["2026-11-20", "2026-11-21", "2026-11-21"],
                      "horse_norm": [horse_norm("Echo Five"), horse_norm("Echo Five"), horse_norm("Never Ran")]})
    cov = R.coverage(runs, t)
    assert cov["runners"] == 3 and cov["with_an_earlier_run"] == 1


def test_nothing_built_from_nothing():
    runs, _ = R.build(None, None, None)
    assert len(runs) == 0 and list(runs.columns) == R.COLUMNS

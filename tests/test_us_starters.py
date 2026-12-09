"""us/starters.py (the US starter table) and us/feature_cache.py (blocks, the cache, the leak check), on hand-built,
labelled FIXTURES: every row below is invented to exercise one rule; none is market, race or results data."""

from __future__ import annotations

import sqlite3
import types

import numpy as np
import pandas as pd
import pytest

from sources.common import Store
from us import feature_cache as FC
from us import starters as S

TRACK = "Fixture Downs"
SLUG = "fixture-downs"


# ----------------------------------------------------------------------------------------------------------- fixtures

def targets() -> pd.DataFrame:
    """FIXTURE Betfair targets: four race days, two races a day of three runners at Fixture Downs, plus one harness
    race that the breed filter must drop."""
    rows, mid = [], 1000
    for day in ("2016-03-01", "2016-03-02", "2016-03-03", "2016-03-04"):
        for race_no in (1, 2):
            mid += 1
            names = ["Alpha", "Bravo", "Charlie"] if race_no == 1 else ["Delta", "Echo", "Foxtrot"]
            for i, n in enumerate(names):
                rows.append({"market_id": mid, "selection_id": 10 + i + (3 if race_no == 2 else 0), "horse": n,
                             "horse_norm": n.lower(), "cloth": None, "track": TRACK, "track_abbrev": False,
                             "meeting_date": day, "race_no": race_no, "distance_m": 1207.0, "race_type": "Clm",
                             "off_uk": f"{day} 2{race_no}:00", "bsp": 2.0 + i * 2, "won": float(i == (mid % 3)),
                             "pp_vol": 100.0, "ip_vol": 50.0, "source_file": "fixture.csv", "race_family": "claiming"})
    rows.append({**rows[0], "market_id": 9999, "selection_id": 1, "track": "Fixture Park (Harness)", "horse": "Trotter",
                 "horse_norm": "trotter"})
    return pd.DataFrame(rows)


def hrn() -> dict:
    """FIXTURE HRN tables for 2016-03-02 race 1: a morning and an evening page, the header, the result."""
    base = {"slug": SLUG, "race_date": "2016-03-02", "race": 1, "sire": "Fixture Sire", "scratched": 0,
            "also_eligible": 0}
    e = [{**base, "kind": "morning", "program": "1", "pp": "1", "horse": "Alpha", "trainer": "T One",
          "jockey": "J One", "ml_text": "2/1"},
         {**base, "kind": "morning", "program": "2", "pp": "2", "horse": "Bravo", "trainer": "T Two",
          "jockey": "J Two", "ml_text": "5/2"},
         {**base, "kind": "evening", "program": "3", "pp": "3", "horse": "Charlie", "trainer": "T Three",
          "jockey": "J Three", "ml_text": "3/1"}]
    h = [{"slug": SLUG, "race_date": "2016-03-02", "race": 1, "kind": "morning", "distance_m": 1207.0,
          "surface": "dirt", "race_class": "claiming", "claim_price_usd": 5000.0, "purse_usd": 12000.0}]
    r = [{"slug": SLUG, "race_date": "2016-03-02", "race": 1, "finish": "1", "program": "2", "horse": "Bravo",
          "speed": "80"},
         {"slug": SLUG, "race_date": "2016-03-02", "race": 1, "finish": "", "program": "1", "horse": "Alpha",
          "speed": ""}]
    return {"entries": pd.DataFrame(e), "headers": pd.DataFrame(h), "results": pd.DataFrame(r)}


def usdata() -> pd.DataFrame:
    """FIXTURE US_Data clean rows (us/us_data.py's columns that the joins and the block read)."""
    rows = []
    for day, names in (("2015-01-05", ["alpha", "bravo", "charlie"]), ("2016-03-01", ["alpha", "bravo", "charlie"]),
                       ("2016-03-02", ["alpha", "bravo", "charlie", "alpha"]), ("2016-03-03", ["delta", "echo"])):
        for i, n in enumerate(names):
            rows.append({"date": day, "race_key": f"{day}|{i // 3}", "horse_norm": n,
                         "birth_year": 2012 if not (day == "2016-03-02" and i == 3) else 2013,
                         "trainer": "t", "jockey": "j", "sire": "s", "won": float(i == 0), "odds_prob": 0.3,
                         "p_norm": 1 / 3, "purse_usd": 20000.0})
    out = pd.DataFrame(rows)
    out["birth_year"] = out["birth_year"].astype("Int64")
    return out


def drf() -> pd.DataFrame:
    """FIXTURE DRF starters: 2016-03-03 race 2 with Delta first and two also-rans; race 1 under two cards."""
    race = {"track_id": "FXD", "race_date": "2016-03-03", "breed": "Thoroughbred", "race_type_description": "CLAIMING",
            "purse": 12000, "max_claim_price": 5000, "surface_description": "Dirt", "track_condition": "Fast"}
    rows = [{**race, "race_id": 1, "race_number": 2, "day_evening": "D", "section": "placed", "finish_position": 1,
             "horse_name": "Delta", "weight_carried": 120, "beyer_number": 70, "win_payoff": 6.2},
            {**race, "race_id": 1, "race_number": 2, "day_evening": "D", "section": "also_ran", "horse_name": "Echo"},
            {**race, "race_id": 1, "race_number": 2, "day_evening": "D", "section": "also_ran", "horse_name": "Foxtrot"},
            {**race, "race_id": 2, "race_number": 1, "day_evening": "D", "section": "placed", "finish_position": 1,
             "horse_name": "Alpha"},
            {**race, "race_id": 3, "race_number": 1, "day_evening": "E", "section": "placed", "finish_position": 1,
             "horse_name": "Bravo"}]
    d = pd.DataFrame(rows)
    d["horse_norm"] = d["horse_name"].str.lower()
    return d


@pytest.fixture
def built():
    s, rep = S.build(targets(), hrn(), usdata(), drf(), track_map={TRACK.lower(): SLUG},
                     code_map={TRACK: "FXD"}, canon={}, bands=[])
    return s, rep


# ------------------------------------------------------------------------------------------------------ the starters

def test_one_row_a_thoroughbred_runner_with_unique_keys(built):
    s, rep = built
    assert len(s) == 24 and "trotter" not in set(s["horse_norm"])
    assert rep["breed"]["dropped"]["harness: the track name carries (Harness)"] == 1
    assert rep["census"]["duplicate_keys"] == 0 and rep["census"]["rows"] == 24
    assert rep["census"]["date_range"] == ["2016-03-01", "2016-03-04"]
    assert all(v == 0 for v in rep["census"]["nulls_in_key_fields"].values())


def test_a_key_written_twice_is_refused():
    t = targets()
    with pytest.raises(ValueError, match="written twice"):
        S.build(pd.concat([t, t.iloc[[0]]]), canon={}, bands=[])


def test_every_column_has_a_rule_and_a_new_column_without_one_is_refused(built):
    s, _ = built
    S.check_spec(s)
    with pytest.raises(S.SpecError, match="no available_from rule"):
        S.check_spec(s.assign(mystery=1.0))
    assert S.COLUMN_SPEC["bsp"]["available_from"] == "post_off"
    assert S.COLUMN_SPEC["hrn_ml_lp"]["available_from"] == "pre_off"
    assert S.COLUMN_SPEC["usdata_horse_id_same_day"]["available_from"] == "post_off"


def test_the_pre_off_view_holds_no_post_off_column(built):
    s, _ = built
    v = S.pre_off_view(s)
    assert not set(v.columns) & set(S.columns(S.POST))
    for c in ("bsp", "won", "hrn_finish_pos", "hrn_scratched", "drf_finish_pos", "usdata_horse_id_same_day"):
        assert c in s.columns and c not in v.columns
    with pytest.raises(S.SpecError, match="post_off"):
        S.assert_pre_off(["h_n", "won"])


def test_hrn_line_card_header_and_result(built):
    s, rep = built
    r = s[(s["meeting_date"] == "2016-03-02") & (s["race_no"] == 1)].set_index("horse_norm")
    assert r.loc["alpha", "hrn_ml_decimal"] == 3.0 and r.loc["bravo", "hrn_ml_decimal"] == 3.5
    assert r.loc["alpha", "hrn_card_from"] == "morning" and r.loc["charlie", "hrn_card_from"] == "evening"
    assert r.loc["alpha", "hrn_trainer"] == "t one" and r.loc["alpha", "hrn_pp"] == "1"
    assert r.loc["bravo", "hrn_claim_price_usd"] == 5000.0 and r.loc["bravo", "hrn_surface"] == "dirt"
    assert r.loc["bravo", "hrn_finish_pos"] == 1 and r.loc["bravo", "hrn_speed"] == 80
    assert np.isnan(r.loc["charlie", "hrn_finish_pos"])               # not in the results: not a starter for HRN
    assert (s.loc[s["meeting_date"] != "2016-03-02", "hrn_on_card"] == 0).all()
    assert rep["census"]["joined"]["hrn"] == 3


def test_usdata_id_from_an_earlier_row_and_the_same_day_apart(built):
    s, _ = built
    d1 = s[(s["meeting_date"] == "2016-03-01")].set_index("horse_norm")
    assert d1.loc["alpha", "usdata_horse_id"] == "alpha|2012"          # the 2015 row, strictly before
    assert d1.loc["alpha", "usdata_birth_year"] == 2012
    assert d1.loc["alpha", "usdata_horse_id_same_day"] == "alpha|2012"
    d2 = s[(s["meeting_date"] == "2016-03-02") & (s["race_no"] == 1)].set_index("horse_norm")
    assert d2.loc["alpha", "usdata_same_day_rows"] == 2                 # two birth years under one name that day
    assert pd.isna(d2.loc["alpha", "usdata_horse_id_same_day"])        # ambiguous: left empty, never chosen
    d3 = s[(s["meeting_date"] == "2016-03-03") & (s["race_no"] == 2)].set_index("horse_norm")
    assert pd.isna(d3.loc["delta", "usdata_horse_id"])                  # first seen that day: no earlier row
    assert d3.loc["delta", "usdata_horse_id_same_day"] == "delta|2012"


def test_drf_joins_on_code_day_race_and_name_and_sets_two_cards_aside(built):
    s, rep = built
    d3 = s[(s["meeting_date"] == "2016-03-03")].set_index(["race_no", "horse_norm"])
    assert d3.loc[(2, "delta"), "drf_finish_pos"] == 1 and d3.loc[(2, "delta"), "drf_beyer"] == 70
    assert d3.loc[(2, "echo"), "drf_section"] == "also_ran" and d3.loc[(2, "echo"), "drf_purse"] == 12000
    assert d3.loc[(1, "alpha"), ["drf_race_id"]].isna().all()            # race 1 has a day and an evening card
    assert rep["sources"]["drf"]["drf_rows_set_aside_two_cards"] == 2
    assert rep["sources"]["drf"]["joined"] == 3


def test_read_drf_from_a_fixture_sqlite(tmp_path):
    db = tmp_path / "drf_fixture.sqlite"
    con = sqlite3.connect(db)
    con.executescript("""
        create table races (id integer primary key, track_id text, race_date text, race_number int, day_evening text,
            breed text, race_type_description text, purse int, max_claim_price int, surface_description text,
            track_condition text);
        create table runners (race_id int, finish_position int, horse_name text, weight_carried int,
            beyer_number int, win_payoff real);
        create table also_rans (race_id int, list_order int, horse_name text);
        insert into races values (1, 'FXD', '2016-03-03', 2, 'D', 'Thoroughbred', 'CLAIMING', 12000, 5000, 'Dirt',
            'Fast');
        insert into runners values (1, 1, 'Delta', 120, 70, 6.2);
        insert into also_rans values (1, 1, 'Echo');
    """)
    con.commit()
    con.close()
    d = S.read_drf(str(db))
    assert len(d) == 2 and set(d["section"]) == {"placed", "also_ran"} and set(d["horse_norm"]) == {"delta", "echo"}


def test_a_source_not_given_leaves_its_columns_out():
    s, rep = S.build(targets(), canon={}, bands=[])
    assert not any(c.startswith(("hrn_", "drf_", "usdata_")) for c in s.columns)
    assert rep["sources"]["hrn"].startswith("not given")


def test_the_census_counts_join_rates_by_year(built):
    _, rep = built
    y = rep["census"]["by_year"]["2016"]
    assert y["rows"] == 24 and y["hrn_rate"] == round(3 / 24, 4) and y["drf_rate"] == round(3 / 24, 4)


# -------------------------------------------------------------------------------------------- the block interface

def fixture_block(name="fx", prefix="fx_", cols=("fx_a",), sources=(), fn=None) -> types.ModuleType:
    m = types.ModuleType(f"fixture_block_{name}")
    m.PREFIX, m.COLUMNS, m.SOURCES = prefix, list(cols), tuple(sources)
    m.build = fn or (lambda st, ctx: st[FC.KEYS].assign(**{c: 1.0 for c in cols}).reset_index(drop=True))
    return m


def test_the_registered_usdata_block_meets_the_interface():
    m = FC.load_block("usdata")
    FC.validate_block(m)
    assert m.PREFIX == "ud_" and len(m.COLUMNS) == 10 and m.SOURCES == ("usdata",)


@pytest.mark.parametrize("kw,msg", [
    ({"cols": [f"fx_{i}" for i in range(11)]}, "1 to 10"),
    ({"cols": ["fx_a", "other"]}, "without the prefix"),
    ({"prefix": "hrn_", "cols": ["hrn_new"]}, "shared with starter columns"),
    ({"sources": ["nowhere"]}, "sources not in"),
])
def test_validate_refuses_a_bad_block(kw, msg):
    with pytest.raises(FC.BlockError, match=msg):
        FC.validate_block(fixture_block(**kw))


def test_a_prefix_two_blocks_share_is_refused():
    with pytest.raises(FC.BlockError, match="already used"):
        FC.validate_block(fixture_block(prefix="ud_", cols=["ud_new"]))


def test_build_sees_only_pre_off_columns(built):
    s, _ = built
    seen = {}

    def fn(st, ctx):
        seen["cols"] = set(st.columns)
        seen["history"] = set(ctx["history"].columns)
        return st[FC.KEYS].assign(fx_a=0.0).reset_index(drop=True)

    FC.run_block(fixture_block(fn=fn), s, FC.make_ctx(s))
    assert "bsp" not in seen["cols"] and "won" not in seen["cols"] and "horse_norm" in seen["cols"]
    assert "won" in seen["history"]


def test_check_output_refuses_missing_rows_and_extra_columns(built):
    s, _ = built
    short = fixture_block(fn=lambda st, ctx: st[FC.KEYS].iloc[1:].assign(fx_a=0.0).reset_index(drop=True))
    with pytest.raises(FC.BlockError, match="keys differ"):
        FC.run_block(short, s, FC.make_ctx(s))
    extra = fixture_block(fn=lambda st, ctx: st[FC.KEYS].assign(fx_a=0.0, fx_b=1.0).reset_index(drop=True))
    with pytest.raises(FC.BlockError, match="build returned columns"):
        FC.run_block(extra, s, FC.make_ctx(s))


# ---------------------------------------------------------------------------------------------------- the leak check

def prior_wins(st, ctx):
    """A lag-safe FIXTURE block: the horse's wins on days strictly before."""
    h = ctx["history"]
    out = []
    for _, r in st.iterrows():
        e = h[(h["horse_norm"] == r["horse_norm"]) & (h["meeting_date"] < r["meeting_date"])]
        out.append(float(e["won"].sum()))
    return st[FC.KEYS].assign(fx_a=out).reset_index(drop=True)


def same_day_leak(st, ctx):
    """A LEAKING FIXTURE block: reads the day's own result (<= instead of <)."""
    h = ctx["history"]
    out = [float(h[(h["horse_norm"] == r["horse_norm"]) & (h["meeting_date"] <= r["meeting_date"])]["won"].sum())
           for _, r in st.iterrows()]
    return st[FC.KEYS].assign(fx_a=out).reset_index(drop=True)


def future_entries(st, ctx):
    """A LEAKING FIXTURE block: counts the horse's later starter rows (tomorrow's entries are not known today)."""
    out = [float(((st["horse_norm"] == r["horse_norm"]) & (st["meeting_date"] > r["meeting_date"])).sum())
           for _, r in st.iterrows()]
    return st[FC.KEYS].assign(fx_a=out).reset_index(drop=True)


def source_same_day(st, ctx):
    """A LEAKING FIXTURE block: reads the US_Data row of the day itself."""
    u = ctx["sources"]["usdata"]
    out = [float(u[(u["horse_norm"] == r["horse_norm"]) & (u["date"] <= r["meeting_date"])]["won"].sum())
           for _, r in st.iterrows()]
    return st[FC.KEYS].assign(fx_a=out).reset_index(drop=True)


def test_leak_check_passes_a_lag_safe_block_and_is_not_vacuous(built):
    s, _ = built
    rep = FC.leak_check(fixture_block(fn=prior_wins), s, ["2016-03-02", "2016-03-03"])
    assert rep["pass"]
    assert rep["2016-03-02"]["moved_on_day"] == 0 and rep["2016-03-02"]["starter_rows_on_day"] == 6
    assert rep["2016-03-02"]["moved_after"] > 0


@pytest.mark.parametrize("fn,sources", [(same_day_leak, ()), (future_entries, ()), (source_same_day, ("usdata",))])
def test_leak_check_catches_a_leaking_block(built, fn, sources):
    s, _ = built
    ctx = FC.make_ctx(s, {"usdata": usdata()} if sources else None)
    rep = FC.leak_check(fixture_block(fn=fn, sources=sources), s, ["2016-03-02", "2016-03-03"], ctx)
    assert not rep["pass"]


def test_leak_check_fails_a_day_with_no_rows(built):
    s, _ = built
    assert not FC.leak_check(fixture_block(fn=prior_wins), s, ["2016-05-01"])["pass"]


def test_the_usdata_adapter_passes_the_leak_check(built):
    s, _ = built
    rep = FC.leak_check("usdata", s, ["2016-03-02", "2016-03-03"], FC.make_ctx(s, {"usdata": usdata()}))
    assert rep["pass"], rep


# ------------------------------------------------------------------------------------------------------- the cache

def test_part_keys_move_with_code_data_and_lockbox():
    k = FC.part_key("m0", "code1", {"starters": "a"}, "2026-12-08")
    assert k == FC.part_key("m0", "code1", {"starters": "a"}, "2026-12-08")
    assert k != FC.part_key("m0", "code2", {"starters": "a"}, "2026-12-08")
    assert k != FC.part_key("m0", "code1", {"starters": "b"}, "2026-12-08")
    assert k != FC.part_key("m0", "code1", {"starters": "a"}, None)
    assert k != FC.part_key("usdata", "code1", {"starters": "a"}, "2026-12-08")


def test_the_fingerprint_sees_one_changed_value(built):
    s, _ = built
    a = FC.fingerprint(s)
    s2 = s.copy()
    s2.loc[3, "bsp"] = s2.loc[3, "bsp"] + 0.01
    assert a == FC.fingerprint(s.copy()) and a != FC.fingerprint(s2)


def test_the_code_hash_follows_from_imports():
    _, files = FC.code_hash([FC.module_entry(FC.load_block("usdata"))])
    assert "us/blocks_usdata.py" in files and "us/blocks/usdata.py" in files


def test_build_or_load_builds_once_then_hits(tmp_path):
    store = Store(root=tmp_path)
    calls = []

    def builder():
        calls.append(1)
        return pd.DataFrame({"market_id": [1], "selection_id": [2], "fx_a": [0.5]}), {"note": "fixture"}

    a, m1, hit1 = FC.build_or_load(store, "k1", builder, {"part": "fx"})
    b, m2, hit2 = FC.build_or_load(store, "k1", builder, {"part": "fx"})
    assert (hit1, hit2) == (False, True) and len(calls) == 1 and m2["note"] == "fixture"
    pd.testing.assert_frame_equal(a, b)
    assert (tmp_path / "us/feature_cache/k1/part.parquet").exists()


def test_build_matrix_merges_m0_and_a_block_and_caches(built, tmp_path, monkeypatch):
    s, _ = built
    monkeypatch.setitem(FC.BLOCKS, "fxblock", "tests.test_us_starters")
    store = Store(root=tmp_path)
    m, rep = FC.build_matrix(s, ["fxblock"], store=store, lockbox_start="2016-03-04")
    assert rep["lockbox"]["rows_dropped_lockbox"] == 6
    assert len(m) == 18 and rep["matrix"]["duplicate_keys"] == 0
    assert "fx_a" in m.columns and "h_n" in rep["m0_features"] and "p_norm" in m.columns
    assert not rep["parts"]["m0"]["hit"] and not rep["parts"]["fxblock"]["hit"]
    _, rep2 = FC.build_matrix(s, ["fxblock"], store=store, lockbox_start="2016-03-04")
    assert rep2["parts"]["m0"]["hit"] and rep2["parts"]["fxblock"]["hit"]
    assert rep2["parts"]["m0"]["key"] == rep["parts"]["m0"]["key"]
    s2 = s.copy()
    s2.loc[0, "bsp"] = 9.0
    _, rep3 = FC.build_matrix(s2, ["fxblock"], store=store, lockbox_start="2016-03-04")
    assert not rep3["parts"]["m0"]["hit"] and not rep3["parts"]["fxblock"]["hit"]


def test_build_matrix_refuses_a_block_whose_source_is_missing(built):
    s, _ = built
    with pytest.raises(FC.BlockError, match="sources not given"):
        FC.build_matrix(s, ["usdata"])


# this module doubles as a registered FIXTURE block for test_build_matrix_merges_m0_and_a_block_and_caches
PREFIX = "fx_"
COLUMNS = ["fx_a"]
SOURCES = ()


def build(st, ctx):
    return prior_wins(st, ctx)

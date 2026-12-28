"""us/blocks/form.py (the fw_ form-window block) on hand-built, labelled FIXTURES: every row below is invented to
exercise one rule; none is market, race or results data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us import feature_cache as FC
from us import starters as S
from us.blocks import form as F

TRACK = "Fixture Downs"
KEYS = ["market_id", "selection_id"]


# ----------------------------------------------------------------------------------------------------------- fixtures

def ud_row(day, name, by, won, pos, field, full, p_norm, race=0):
    """One FIXTURE US_Data clean row (us/us_data.py's columns the block reads)."""
    return {"date": day, "race_key": f"{day}|{race}", "horse_norm": name, "birth_year": by, "trainer": "t",
            "jockey": "j", "sire": "s", "won": won, "fin_pos_trusted": pos, "field_size": field,
            "race_order_full": full, "odds_prob": p_norm, "p_norm": p_norm, "purse_usd": 20000.0}


def ud(rows) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    d["birth_year"] = d["birth_year"].astype("Int64")
    d["field_size"] = d["field_size"].astype("Int64")
    return d


def alpha_runs() -> list[dict]:
    """FIXTURE: Alpha (born 2012) runs five trusted races in Feb 2016, then one race with no trusted result."""
    won, pos, pn = [1, 0, 0, 1, 0], [1, 4, 2, 1, 3], [0.5, 0.2, 0.2, 0.4, 0.1]
    rows = [ud_row(f"2016-02-0{i + 1}", "alpha", 2012, float(won[i]), float(pos[i]), 5, True, pn[i])
            for i in range(5)]
    rows.append(ud_row("2016-02-06", "alpha", 2012, np.nan, np.nan, 5, False, np.nan))
    return rows


def targets_min(rows) -> pd.DataFrame:
    """FIXTURE starter rows, only the columns the block reads."""
    return pd.DataFrame([{"market_id": 1 + i, "selection_id": 1, "meeting_date": d, "horse_norm": n,
                          "usdata_horse_id": hid} for i, (d, n, hid) in enumerate(rows)])


def run(starters, clean=None, history=None) -> pd.DataFrame:
    return F.build(starters, {"sources": {"usdata": clean}, "history": history}).set_index(KEYS)


def bf_targets() -> pd.DataFrame:
    """FIXTURE Betfair targets: four race days, two races of three runners a day at Fixture Downs."""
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
    return pd.DataFrame(rows)


def bf_usdata() -> pd.DataFrame:
    """FIXTURE US_Data for the six fixture horses: a race a day from 2016-02-27 to 2016-03-03."""
    rows = []
    for k, day in enumerate(("2016-02-27", "2016-02-28", "2016-02-29", "2016-03-01", "2016-03-02", "2016-03-03")):
        for r, names in enumerate((["alpha", "bravo", "charlie"], ["delta", "echo", "foxtrot"])):
            for i, n in enumerate(names):
                pos = float((i + k) % 3 + 1)
                rows.append(ud_row(day, n, 2012, float(pos == 1), pos, 3, True, [0.5, 0.3, 0.2][i], race=r))
    return ud(rows)


@pytest.fixture
def built():
    s, _ = S.build(bf_targets(), None, bf_usdata(), None, canon={}, bands=[])
    return s


# --------------------------------------------------------------------------------------------------- the interface

def test_the_block_is_registered_and_meets_the_interface():
    assert FC.BLOCKS["form"] == "us.blocks.form"
    mod = FC.load_block("form")
    FC.validate_block(mod)
    assert mod.PREFIX == "fw_" and 1 <= len(mod.COLUMNS) <= 10 and mod.SOURCES == ("usdata",)
    from us import blocks_usdata
    assert not set(mod.COLUMNS) & set(blocks_usdata.COLS)


def test_run_block_on_the_starter_fixture_passes_check_output(built):
    out = FC.run_block(F, built, FC.make_ctx(built, {"usdata": bf_usdata()}))
    assert len(out) == len(built) and list(out.columns) == KEYS + F.COLUMNS
    assert all(pd.api.types.is_float_dtype(out[c]) for c in F.COLUMNS)
    # every fixture horse has US_Data runs before 2016-03-01, so every row is set except the full-order NFP
    assert out[F.COLUMNS].notna().all().all()


# ---------------------------------------------------------------------------------------------------- the windows

def test_windows_count_runs_and_skip_unknown_values():
    t = targets_min([("2016-03-01", "alpha", "alpha|2012")])
    f = run(t, ud(alpha_runs())).iloc[0]
    # the last run (2016-02-06) has no trusted result: it holds its place and adds nothing
    assert np.isnan(f["fw_win_l1"]) and np.isnan(f["fw_nfp_l1"])
    # win, last 5 weighted 5..1: runs 6..2 -> (5*nan + 4*0 + 3*1 + 2*0 + 1*0) / (4+3+2+1)
    assert f["fw_win_w5"] == pytest.approx(0.3)
    assert f["fw_plc_car"] == pytest.approx(0.8)                     # placed in 4 of 5 trusted
    assert f["fw_plc_w5"] == pytest.approx(0.9)                      # (4*1 + 3*1 + 2*1 + 1*0) / 10
    # nfp = (5 - pos) / 4: runs 1..5 -> 1, .25, .75, 1, .5
    assert f["fw_nfp_m3"] == pytest.approx(0.75)                     # runs 6, 5, 4 -> (.5 + 1) / 2
    assert f["fw_nfp_w5"] == pytest.approx((4 * 0.5 + 3 * 1 + 2 * 0.75 + 1 * 0.25) / 10)
    # ae = won - p_norm: .5, -.2, -.2, .6, -.1
    assert f["fw_ae_car"] == pytest.approx(0.6 / 5)
    assert f["fw_ae_m5"] == pytest.approx(0.1 / 4)
    assert f["fw_ae_w5"] == pytest.approx((4 * -0.1 + 3 * 0.6 + 2 * -0.2 + 1 * -0.2) / 10)


def test_the_same_day_and_later_runs_are_never_read():
    rows = alpha_runs() + [ud_row("2016-03-01", "alpha", 2012, 1.0, 1.0, 5, True, 0.5),
                           ud_row("2016-03-05", "alpha", 2012, 1.0, 1.0, 5, True, 0.5)]
    t = targets_min([("2016-02-06", "alpha", "alpha|2012"), ("2016-03-01", "alpha", "alpha|2012"),
                     ("2016-02-01", "alpha", "alpha|2012")])
    f = run(t, ud(rows))
    assert f.iloc[0]["fw_win_l1"] == 0.0 and f.iloc[0]["fw_nfp_l1"] == pytest.approx(0.5)   # 2016-02-05's run
    assert np.isnan(f.iloc[1]["fw_win_l1"])                           # 2016-02-06's run, not the same day's win
    assert f.iloc[2].isna().all()                                     # no run before: NaN, never filled


def test_two_horses_under_one_name_are_split_by_birth_year():
    rows = alpha_runs() + [ud_row("2016-02-10", "alpha", 2013, 1.0, 1.0, 4, True, 0.25)]
    t = targets_min([("2016-03-01", "alpha", "alpha|2012"), ("2016-03-01", "alpha", "alpha|2013"),
                     ("2016-03-01", "alpha", None)])
    f = run(t, ud(rows))
    assert np.isnan(f.iloc[0]["fw_win_l1"]) and f.iloc[1]["fw_win_l1"] == 1.0
    assert f.iloc[1]["fw_nfp_l1"] == 1.0 and f.iloc[1]["fw_ae_car"] == pytest.approx(0.75)
    assert f.iloc[2].isna().all()                                     # no id: name|na, which holds no run


def test_betfair_history_after_usdata_ends(monkeypatch):
    monkeypatch.setattr(F, "USDATA_TO", "2016-02-28")
    rows = alpha_runs() + [ud_row("2016-03-01", "alpha", 2012, 0.0, 3.0, 5, True, 0.2)]   # after the cut: unread
    hist = pd.DataFrame([
        {"market_id": 7, "selection_id": 1, "meeting_date": "2016-03-01", "horse_norm": "alpha",
         "usdata_horse_id": "alpha|2012", "bsp": 2.0, "won": 1.0, "drf_section": "placed"},
        {"market_id": 7, "selection_id": 2, "meeting_date": "2016-03-01", "horse_norm": "bravo",
         "usdata_horse_id": None, "bsp": 4.0, "won": 0.0, "drf_section": "also_ran"},
        {"market_id": 7, "selection_id": 3, "meeting_date": "2016-03-01", "horse_norm": "charlie",
         "usdata_horse_id": None, "bsp": 4.0, "won": 0.0, "hrn_finish_pos": 2.0, "hrn_field_ran": 3.0},
        {"market_id": 7, "selection_id": 4, "meeting_date": "2016-03-01", "horse_norm": "delta",
         "usdata_horse_id": None, "bsp": np.nan, "won": 0.0},                                 # no BSP: not a run
    ])
    t = targets_min([("2016-03-02", "alpha", "alpha|2012"), ("2016-03-02", "bravo", None),
                     ("2016-03-02", "charlie", None), ("2016-03-02", "delta", None)])
    f = run(t, ud(rows), hist)
    a, b, c, d = (f.iloc[i] for i in range(4))
    assert a["fw_win_l1"] == 1.0 and np.isnan(a["fw_nfp_l1"])        # Betfair prints no full order
    assert a["fw_ae_car"] == pytest.approx((0.6 + 0.5) / 6)           # BSP chance 0.5/(0.5+0.25+0.25)
    assert b["fw_plc_car"] == 0.0 and c["fw_plc_car"] == 1.0
    assert b["fw_ae_car"] == pytest.approx(-0.25)
    assert d.isna().all()


# ------------------------------------------------------------------------------------------------- the leak check

def test_the_form_block_passes_the_generic_leak_check(built):
    ctx = FC.make_ctx(built, {"usdata": bf_usdata()})
    rep = FC.leak_check("form", built, ["2016-03-02", "2016-03-03"], ctx)
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0


def test_the_leak_check_with_betfair_history_in_the_windows(built, monkeypatch):
    monkeypatch.setattr(F, "USDATA_TO", "2016-02-29")
    ctx = FC.make_ctx(built, {"usdata": bf_usdata()})
    rep = FC.leak_check(F, built, ["2016-03-02", "2016-03-03"], ctx)
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0


def test_coverage_counts_by_year(built):
    out = FC.run_block(F, built, FC.make_ctx(built, {"usdata": bf_usdata()}))
    rep = F.coverage(out, built)
    assert rep["rows"] == 24 and rep["by_year"]["2016"]["rows"] == 24
    assert rep["share_set"]["fw_win_w5"] == 1.0

"""us/panel.py and us/cramer_parse.py. Every horse, track, price, result and figure here is a FIXTURE written by
hand (or dealt by a seeded generator) for the test: none is a real race, a real HRN pick or a real Cramer figure."""

import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sources.common import Store
from us import benter, cramer_parse, panel

DAY = "2026-12-05"
EARLY, LATE = "2026-12-05T12:07:00Z", "2026-12-06T02:37:00Z"
TMAP = {"FXT": ["Fixture Park"]}
FIELD = ["Alpha Fixture", "Bravo Fixture", "Charlie Fixture Longname", "Delta Fixture", "Echo Fixture", "Foxtrot Fixture"]


def targets(races=(1,), field=FIELD, bsp=5.0, winner=0, track="Fixture Park") -> pd.DataFrame:
    """FIXTURE Betfair targets: the spine columns and, beside them, the price and result the builder must not read."""
    rows = []
    for race in races:
        for i, h in enumerate(field):
            rows.append({"market_id": 100 + race, "selection_id": 1000 * race + i, "horse": h, "cloth": str(i + 1),
                         "track": track, "meeting_date": DAY, "race_no": float(race),
                         "off_uk": f"2026-12-05 {17 + race}:40", "bsp": bsp + i, "won": int(i == winner),
                         "pp_vol": 100.0, "ipmin": 1.01})
    return pd.DataFrame(rows)


def picks(race=1, stamp=EARLY, programs=("1", "2", "3", "4"), names=None, scores=(60, 62, 70, 80), post="12:40") -> pd.DataFrame:
    names = names or [FIELD[int(p) - 1] for p in programs]
    return pd.DataFrame([{"file": f"FXT_{DAY}.pdf", "file_sha256_16": "f" * 16, "track_code": "FXT",
                          "track_name": "Fixture Park", "date": DAY, "title_date": DAY, "race": str(race),
                          "post_time_et": post, "program": p, "horse": n, "name_truncated": "False", "ml": "5/1",
                          "pick_rank": str(k + 1), "score": str(s), "stamp_utc": stamp, "stamp_source": "fixture",
                          "source": "fixture"}
                         for k, (p, n, s) in enumerate(zip(programs, names, scores))])


def cramer(race=1, stamp=EARLY, psr=("80", "70", "FTS", "60", "", "90"), scratched=(0, 0, 0, 0, 0, 0), field=FIELD) -> pd.DataFrame:
    return pd.DataFrame([{"track": "FXT", "date": DAY, "race": str(race), "program": str(i + 1), "pp": str(i + 1),
                          "horse": h, "scratched": str(scratched[i]), "dslr": "30", "ml": "5/1", "factors": "0",
                          "psr": psr[i], "post_time": "12:40 PM", "file": f"FXT_{DAY}_full_pp.pdf",
                          "stamp_utc": stamp, "stamp_source": "fixture", "source": "fixture"}
                         for i, h in enumerate(field)])


# ---------------------------------------------------------------------------------------------------------- features

def test_the_hrn_score_z_is_within_the_four_and_the_lead_is_rank_two_less_rank_one():
    p, bad = panel.hrn_features(picks())
    s = np.array([60.0, 62.0, 70.0, 80.0])
    assert np.allclose(p.sort_values("pick_rank")["hrn_score_z"], (s.mean() - s) / s.std())    # low score, high z
    assert p["hrn_score_z"].iloc[0] > 0 > p["hrn_score_z"].iloc[3] and abs(p["hrn_score_z"].sum()) < 1e-9
    assert set(p["hrn_lead"]) == {2.0} and bad.empty
    flat, _ = panel.hrn_features(picks(scores=(50, 50, 50, 50)))
    assert set(flat["hrn_score_z"]) == {0.0}


def test_a_race_without_ranks_one_to_four_once_each_is_left_out_not_re_ranked():
    two = pd.concat([picks(1), picks(2).iloc[[0, 1, 3]]], ignore_index=True)       # race 2 lost its rank 3
    p, bad = panel.hrn_features(two)
    assert set(p["race"]) == {1} and bad[["race"]].values.tolist() == [[2]]
    _, rep = panel.build(two, pd.DataFrame(), targets((1, 2)), TMAP)
    assert rep["races_in"] == 2 and rep["races_out"] == 1
    assert rep["races_dropped"]["ranks 1 to 4 not held once each"] == 1 and rep["races_in_minus_out_equals_dropped"]


def test_psr_z_and_rank_are_over_the_whole_field_and_a_first_time_starter_has_no_figure():
    c = panel.psr_features(cramer(psr=("80", "70", "FTS", "60", "", "90"), scratched=(0, 0, 0, 0, 0, 1)))
    live = np.array([80.0, 70.0, 60.0])                       # the scratched 90 is outside the mean, the sd and the rank
    assert np.allclose(c["psr_z"].iloc[[0, 1, 3]], (live - live.mean()) / live.std())
    assert c["psr_rank"].iloc[[0, 1, 3]].tolist() == [1.0, 2.0, 3.0]
    fts, none, scr = c.iloc[2], c.iloc[4], c.iloc[5]
    assert fts["psr_fts"] == 1 and np.isnan(fts["psr"]) and fts["psr_z"] == 0 and np.isnan(fts["psr_rank"])
    assert none["psr_missing"] == 1 and none["psr_fts"] == 0 and none["psr_z"] == 0
    assert scr["cramer_scratched"] == 1 and np.isnan(scr["psr_rank"]) and scr["psr"] == 90
    assert set(c["psr_field"]) == {5}
    six = panel.psr_features(cramer(psr=("80", "70", "65", "60", "50", "90")))
    assert six["psr_rank"].tolist() == [2.0, 3.0, 4.0, 5.0, 6.0, 1.0] and abs(six["psr_z"].sum()) < 1e-9   # all six


def test_a_post_time_is_us_eastern_on_a_twelve_hour_clock():
    f = lambda t: panel.post_utc(DAY, t).strftime("%Y-%m-%dT%H:%M")      # noqa: E731
    assert f("12:40") == "2026-12-05T17:40" and f("01:05") == "2026-12-05T18:05" and f("11:15") == "2026-12-05T16:15"
    assert f("07:30") == "2026-12-06T00:30"
    assert panel.post_utc("2026-07-04", "12:40").strftime("%H:%M") == "16:40"          # summer time
    assert panel.post_utc(DAY, "") is None and panel.post_utc(DAY, "25:00") is None
    assert panel.off_utc("2026-12-05 17:40").strftime("%H:%M") == "17:40"
    assert panel.off_utc("2026-07-04 17:40").strftime("%H:%M") == "16:40"


# ---------------------------------------------------------------------------------------------------------- the join

def test_the_join_on_fixtures_one_row_a_betfair_runner():
    pk = picks(programs=("2", "3", "9", "1"), names=["Bravo Fixture", "Charlie Fixture Lo…", "Gone Fixture", "Alpha Fixture"])
    pk.loc[1, "name_truncated"] = "True"
    p, rep = panel.build(pk, cramer(), targets(), TMAP)
    assert len(p) == 6 and list(p.columns) == list(panel.PANEL_COLUMNS)
    assert p["hrn_rank"].tolist() == [4, 1, 2, 0, 0, 0]       # cloth 1 is HRN's fourth, 2 its first, 3 its second
    assert p["hrn_r1"].tolist() == [0, 1, 0, 0, 0, 0] and p["in_top4"].sum() == 3
    assert p["hrn_r1_lead"].tolist() == [0, 0.2, 0, 0, 0, 0] and set(p["hrn_lead"]) == {2.0}
    assert p["hrn_score_z"].iloc[3] == 0 and p["hrn_score_z"].iloc[1] > 0
    assert rep["picks_matched_by_program"] == 3 and rep["picks_not_in_the_betfair_field"] == 1     # rank 3 scratched
    assert p["bf_horse"].tolist() == FIELD and p["bf_track"].eq("Fixture Park").all()
    assert p["psr_held"].all() and p["psr_race_whole"].all() and p["psr_fts"].tolist() == [0, 0, 1, 0, 0, 0]
    assert p["first_post_utc"].eq("2026-12-05T17:40:00Z").all() and p["hrn_stamp_utc"].eq(EARLY).all()
    assert not p["forward"].isna().any() and p["forward"].all()
    assert rep["races_in"] == 1 and rep["races_out"] == 1 and rep["race_join_rate"] == 1.0
    assert rep["duplicate_panel_runners"] == 0 and rep["forward"]["races_out_psr_block"] == 1
    assert rep["by_date_track"][0]["runners_out"] == 6


def test_a_program_number_that_finds_another_horse_drops_the_race():
    pk = picks(names=["Alpha Fixture", "Somebody Else", "Charlie Fixture Longname", "Delta Fixture"])
    p, rep = panel.build(pk, pd.DataFrame(), targets(), TMAP)
    assert p.empty and rep["races_dropped"]["name disagrees (the program number finds another horse)"] == 1
    assert rep["name_disagrees_examples"][0]["betfair"] == "Bravo Fixture"


def test_with_no_cloth_number_on_betfair_the_join_is_by_name_and_a_cut_name_by_prefix():
    """Betfair's US price files carry no cloth number: every runner's cloth is missing in the targets."""
    pk = picks(programs=("2", "3", "9", "1"), names=["Bravo Fixture", "Charlie Fixture Lo…", "Gone Fixture", "Alpha Fixture"])
    t = targets().assign(cloth=np.nan)
    p, rep = panel.build(pk, cramer(), t, TMAP)
    assert p["hrn_rank"].tolist() == [4, 1, 2, 0, 0, 0] and p["psr_race_whole"].all()
    assert p["hrn_matched_by"].tolist()[:3] == ["name", "name", "name prefix"]
    assert rep["picks_matched_by_program"] == 0 and rep["picks_matched_by_name"] == 2
    assert rep["picks_matched_by_name_prefix"] == 1 and rep["picks_not_in_the_betfair_field"] == 1
    assert rep["betfair_runners_without_a_cloth_number"] == 6 == rep["betfair_runners_read"]
    assert rep["picks_not_in_the_betfair_field_examples"][0]["hrn"] == "Gone Fixture"
    # a short name must be the whole name: 'Alpha' is not 'Alpha Fixture', and a prefix shared by two finds neither
    short = picks(names=["Alpha", "Bravo Fixture", "Charlie Fixture Longname", "Delta Fixture"])
    _, rep = panel.build(short, pd.DataFrame(), t, TMAP)
    assert rep["picks_not_in_the_betfair_field"] == 1
    # a name printed whole is never a prefix: 'Northern Star' is not 'Northern Starlight', in either direction
    star = targets(field=["Northern Starlight", "Bravo Fixture", "Charlie Fixture", "Delta Fixture"]).assign(cloth=np.nan)
    p, rep = panel.build(picks(names=["Bravo Fixture", "Charlie Fixture", "Northern Star", "Delta Fixture"]),
                         pd.DataFrame(), star, TMAP)
    assert p["hrn_rank"].tolist() == [0, 1, 2, 4] and "name prefix" not in set(p["hrn_matched_by"])
    assert rep["picks_matched_by_name_prefix"] == 0 and rep["picks_not_in_the_betfair_field"] == 1
    back = targets(field=["Northern Star", "Bravo Fixture", "Charlie Fixture", "Delta Fixture"]).assign(cloth=np.nan)
    p, rep = panel.build(picks(names=["Bravo Fixture", "Charlie Fixture", "Northern Starlight", "Delta Fixture"]),
                         pd.DataFrame(), back, TMAP)
    assert p["hrn_rank"].tolist() == [0, 1, 2, 4] and rep["picks_matched_by_name_prefix"] == 0
    # the flag alone (no ellipsis in the file) marks a cut name; a cut name is never the longer of the two
    flagged = picks(names=["Bravo Fixture", "Charlie Fixture", "Northern Star", "Delta Fixture"])
    flagged.loc[2, "name_truncated"] = "True"
    p, rep = panel.build(flagged, pd.DataFrame(), star, TMAP)
    assert p["hrn_rank"].tolist() == [3, 1, 2, 4] and rep["picks_matched_by_name_prefix"] == 1
    long_cut = picks(names=["Bravo Fixture", "Charlie Fixture", "Northern Starlight…", "Delta Fixture"])
    _, rep = panel.build(long_cut, pd.DataFrame(), back, TMAP)
    assert rep["picks_matched_by_name_prefix"] == 0 and rep["picks_not_in_the_betfair_field"] == 1
    twins = targets(field=["Fixture Runner One", "Fixture Runner Two", "Charlie Fixture", "Delta Fixture"]).assign(cloth=np.nan)
    _, rep = panel.build(picks(names=["Fixture Runner…", "Charlie Fixture", "Delta Fixture", "Nobody Fixture"]),
                         pd.DataFrame(), twins, TMAP)
    assert rep["picks_matched_by_name_prefix"] == 0 and rep["picks_not_in_the_betfair_field"] == 2


def test_one_name_of_four_is_not_the_same_race_and_two_are():
    t = targets().assign(cloth=np.nan)
    one = picks(names=["Alpha Fixture", "Stranger One", "Stranger Two", "Stranger Three"])
    p, rep = panel.build(one, pd.DataFrame(), t, TMAP)
    assert p.empty and rep["races_dropped"]["fewer than two picks found in the Betfair field"] == 1
    assert rep["races_on_betfair_by_picks_found"] == {"1": 1} and rep["races_in_minus_out_equals_dropped"]
    two = picks(names=["Alpha Fixture", "Bravo Fixture", "Stranger Two", "Stranger Three"])
    p, rep = panel.build(two, pd.DataFrame(), t, TMAP)
    assert len(p) == 6 and rep["picks_not_in_the_betfair_field"] == 2 and rep["races_on_betfair_by_picks_found"] == {"2": 1}


def test_a_name_finds_its_horse_when_the_program_number_does_not():
    pk = picks(programs=("1A", "2", "3", "4"), names=FIELD[:4])        # a coupled entry Betfair numbers otherwise
    t = targets()
    t.loc[0, "cloth"] = "7"
    p, rep = panel.build(pk, pd.DataFrame(), t, TMAP)
    assert rep["picks_matched_by_name"] == 1 and p["hrn_rank"].iloc[0] == 1 and p["hrn_matched_by"].iloc[0] == "name"


def test_the_reasons_a_race_is_not_joined_are_counted_apart():
    pk = pd.concat([picks(1), picks(7)], ignore_index=True)
    _, rep = panel.build(pk, pd.DataFrame(), targets(), TMAP)
    assert rep["races_dropped"]["race not found"] == 1 and rep["races_out"] == 1 and rep["race_join_rate"] == 0.5
    _, rep = panel.build(picks(), pd.DataFrame(), targets(), {})
    assert rep["races_dropped"]["track not mapped"] == 1
    _, rep = panel.build(picks(), pd.DataFrame(), targets(track="Elsewhere"), TMAP)
    assert rep["races_dropped"]["meeting not on Betfair that day"] == 1
    assert rep["betfair_tracks_on_our_dates"] == [{"track": "Elsewhere", "days": 1, "markets": 1, "mapped": False}]
    assert rep["track_suggestions"]["FXT"]["same_day"] == [{"betfair_track": "Elsewhere", "names": 4}]
    _, rep = panel.build(picks(), pd.DataFrame(), targets().assign(meeting_date="2026-12-01"), TMAP)
    assert rep["races_dropped"]["date not in the Betfair targets"] == 1


# --------------------------------------------------------------------------------------------------------- the stamp

def test_a_file_stamped_at_or_after_first_post_is_dropped_and_counted():
    for stamp in (LATE, "2026-12-05T17:40:00Z"):              # after the races, and on the minute of first post
        p, rep = panel.build(picks(stamp=stamp), cramer(), targets(), TMAP)
        assert p.empty and rep["races_dropped"]["stamped at or after first post"] == 1
        assert rep["races_found_on_betfair"] == 1 and rep["races_dropped_by_the_stamp_rule"] == 1    # the join held
    p, rep = panel.build(picks(stamp=""), cramer(), targets(), TMAP)
    assert p.empty and rep["races_dropped"]["no stamp"] == 1
    card = rep["stamps_by_card"][0]
    assert card["hrn_stamp_utc"] is None and card["first_post_utc"] == "2026-12-05T17:40:00Z"
    p, rep = panel.build(picks(stamp="2026-12-05T17:39:59Z"), cramer(), targets(), TMAP)
    assert len(p) == 6 and rep["stamps_by_card"][0]["hrn_minutes_before_first_post"] == 0.0


def test_one_late_row_on_a_card_drops_the_card():
    pk = pd.concat([picks(1), picks(2, stamp=LATE)], ignore_index=True)       # the card's file was stored again late
    p, rep = panel.build(pk, pd.DataFrame(), targets((1, 2)), TMAP)
    assert p.empty and rep["races_dropped"]["stamped at or after first post"] == 2


def test_first_post_is_the_earlier_of_hrn_s_and_betfair_s():
    t = targets()
    t["off_uk"] = "2026-12-05 17:10"                          # Betfair's off is before HRN's printed 12:40 ET
    p, _ = panel.build(picks(stamp="2026-12-05T17:20:00Z"), pd.DataFrame(), t, TMAP)
    assert p.empty
    p, _ = panel.build(picks(stamp="2026-12-05T17:00:00Z"), pd.DataFrame(), t, TMAP)
    assert p["first_post_source"].eq("Betfair first scheduled off").all()


def test_a_late_cramer_file_is_left_out_and_the_hrn_rows_stay():
    p, rep = panel.build(picks(), cramer(stamp=LATE), targets(), TMAP)
    assert len(p) == 6 and not p["psr_held"].any() and not p["psr_race_whole"].any() and p["psr_z"].isna().all()
    assert rep["cramer_cards_stamped_late_or_unstamped"] == 1 and rep["forward"]["races_out_psr_block"] == 0
    assert rep["stamps_by_card"][0]["cramer_used"] is False and p["cramer_stamp_utc"].eq("").all()


def test_a_cramer_card_that_misses_a_betfair_runner_is_not_whole():
    p, rep = panel.build(picks(), cramer().iloc[:5], targets(), TMAP)
    assert p["psr_held"].sum() == 5 and not p["psr_race_whole"].any()
    assert rep["by_date_track"][0]["races_psr_any"] == 1 and rep["by_date_track"][0]["races_psr_whole"] == 0


# ------------------------------------------------------------------------------------------------------ no outcomes

def _keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k).lower()
            yield from _keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from _keys(v)


def test_the_builder_s_frame_and_report_hold_no_price_and_no_result():
    t = targets()
    p, rep = panel.build(picks(), cramer(), t, TMAP)
    assert not {"bsp", "won"} & set(p.columns) and not set(map(str.lower, p.columns)) & panel.FORBIDDEN
    assert not set(_keys(rep)) & panel.FORBIDDEN
    assert not {"bsp", "won", "pp_vol", "ipmin"} & set(panel.spine(t).columns)
    # another result and other prices: the same panel and the same report, to the byte
    other = t.assign(bsp=t["bsp"].to_numpy()[::-1] * 3, won=t["won"].to_numpy()[::-1], pp_vol=0.0)
    p2, rep2 = panel.build(picks(), cramer(), other, TMAP)
    pd.testing.assert_frame_equal(p, p2)
    assert json.dumps(rep, sort_keys=True, default=str) == json.dumps(rep2, sort_keys=True, default=str)
    # and with the price and result columns gone altogether
    p3, _ = panel.build(picks(), cramer(), t.drop(columns=["bsp", "won", "pp_vol", "ipmin"]), TMAP)
    pd.testing.assert_frame_equal(p, p3)


def test_a_frame_that_carries_a_price_or_a_result_is_refused():
    p, _ = panel.build(picks(), cramer(), targets(), TMAP)
    for col in ("bsp", "won", "BSP", "p_bsp", "ipmin"):
        with pytest.raises(ValueError, match="may not hold"):
            panel.assert_outcome_free(p.assign(**{col: 1.0}))
    with pytest.raises(ValueError, match="may not hold"):
        panel.store_panel(p.assign(won=0), Store(root="/nonexistent-fixture"))


def test_the_cli_reads_only_the_spine_columns_for_counts(tmp_path):
    f = tmp_path / "targets.parquet"
    targets().to_parquet(f, index=False)
    assert list(panel._targets(str(f), panel.SPINE_COLUMNS).columns) == list(panel.SPINE_COLUMNS)
    assert list(panel._targets(str(f), panel.OUTCOME_KEYS).columns) == ["market_id", "selection_id", "bsp", "won"]


# ---------------------------------------------------------------------------------------------------------- the read

def forward_panel(n_races=60, days=6, seed=4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """FIXTURE: a synthetic forward panel (psr block held on every runner) and its synthetic targets."""
    rng = np.random.default_rng(seed)
    rows, t = [], []
    for m in range(n_races):
        d = f"2026-12-{5 + m % days:02d}"
        n = int(rng.integers(5, 9))
        pb = rng.dirichlet(np.full(n, 2.0))
        w = rng.choice(n, p=pb)
        for i in range(n):
            rows.append({"date": d, "market_id": m, "selection_id": i, "forward": True, "psr_race_whole": True,
                         "psr_z": float(rng.normal()), "psr_fts": 0.0, "hrn_r1": int(i == 0), "hrn_r2": int(i == 1),
                         "hrn_r3": int(i == 2), "hrn_r4": int(i == 3), "hrn_score_z": float(rng.normal()),
                         "hrn_r1_lead": float(i == 0) * 1.5})
            t.append({"market_id": m, "selection_id": i, "bsp": 1.0 / pb[i], "won": int(i == w)})
    return pd.DataFrame(rows), pd.DataFrame(t)


def test_a_read_that_is_not_due_stops_before_any_result_is_joined(monkeypatch):
    p, t = forward_panel()
    monkeypatch.setattr(panel, "outcomes", lambda targets: pytest.fail("a result was read before the read was due"))
    with pytest.raises(SystemExit, match="not due: 60 joined forward races of 2000"):
        panel.read_block(p, t, "hrn", {"from": "2026-12-05", "trigger_races": 2000})
    with pytest.raises(SystemExit, match="not due: 0 joined"):          # cards before 5 Dec never count
        panel.read_block(p.assign(forward=False), t, "hrn", {"from": "2026-12-05", "trigger_races": 10})
    with pytest.raises(SystemExit, match="not due: 0 joined"):          # the psr block counts whole races only
        panel.read_block(p.assign(psr_race_whole=False), t, "psr", {"from": "2026-12-05", "trigger_races": 10})


def test_a_due_read_joins_the_result_last_and_uses_only_the_registered_sample():
    p, t = forward_panel()
    out = panel.read_block(p, t, "psr", {"from": "2026-12-05", "trigger_races": 40})
    s = out["sample"]
    assert s["due"] and s["sample_races"] == 40 and s["fit"] == ["2026-12-05", "2026-12-06"]
    assert s["score"] == ["2026-12-07", "2026-12-08"]        # the days after the trigger day are held, not used
    assert out["prepare"]["races_in"] == 40 and out["prepare"]["races_in_minus_out_equals_dropped"]
    assert out["read"]["fit_fold"]["races"] + out["read"]["score_fold"]["races"] == out["prepare"]["races_out"]
    assert out["read"]["verdict"] in ("pass", "fail", "pass only if the other block's p is at or under 0.025 (Holm)")
    hrn = panel.read_block(p, t, "hrn", {"from": "2026-12-05", "trigger_races": 40})
    assert hrn["read"]["columns"] == ["p_bsp", *benter.BLOCKS["hrn"]] and hrn["read"]["likelihood_ratio"]["df"] == 6


def test_the_registration_in_the_ledger_matches_the_code():
    """The registration only. A block's result line, once committed, must not turn this test red (us-panel.yml runs
    it before every counts run and before the other block's read); the read-once rule is tested on a tmp_path
    ledger below and in tests/test_us_benter.py."""
    reg, _ = benter.registration("us-benter-hrn-psr-1205")
    assert reg is not None and reg["n_rules"] == 2
    b = reg["spec"]["blocks"]
    assert b["hrn"] == {"from": panel.FORWARD_FROM, "trigger_races": 2000, "columns": benter.block_columns("hrn")}
    assert b["psr"] == {"from": panel.FORWARD_FROM, "trigger_races": 3000, "columns": benter.block_columns("psr")}


def test_one_block_s_result_line_stops_that_block_only_and_not_the_registration_test(tmp_path, monkeypatch):
    """FIXTURE ledger: the real registration line and a hand-built result line for the hrn block after it."""
    tag = "us-benter-hrn-psr-1205"
    reg, _ = benter.registration(tag)
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps(reg) + "\n")
    for block in ("hrn", "psr"):
        assert benter.spec_for_block_read(tag, block, led)["from"] == "2026-12-05"
    with led.open("a") as f:
        f.write(json.dumps({"when": "2027-01-01T00:00Z", "kind": "result", "tag": tag, "block": "hrn",
                            "result": {"fixture": True}}) + "\n")
    with pytest.raises(SystemExit, match="already holds the result of block 'hrn'"):
        benter.spec_for_block_read(tag, "hrn", led)
    assert benter.spec_for_block_read(tag, "psr", led)["trigger_races"] == 3000
    monkeypatch.setattr(benter, "LEDGER", led)
    monkeypatch.setattr(benter.registration, "__defaults__", (led,))
    test_the_registration_in_the_ledger_matches_the_code()


# -------------------------------------------------------------------------------------------------------- the inputs

def _put(store, key, df, when=None):
    store.put(key, df.to_csv(index=False).encode())
    if when:
        ts = datetime.strptime(when, panel.STAMP).replace(tzinfo=timezone.utc).timestamp()
        os.utime(store.root / key, (ts, ts))


def test_the_store_s_rows_are_stamped_and_the_history_fills_only_the_cards_the_store_lacks(tmp_path):
    store = Store(root=tmp_path / "s")
    raw = picks().drop(columns=["stamp_utc", "stamp_source", "source"])
    _put(store, f"us/power_picks/parsed/{DAY}.csv", raw.assign(fetched_at_utc=EARLY))
    day2 = raw.assign(date="2026-12-06", file="FXT_2026-12-06.pdf")          # stored before the stamp column existed
    _put(store, "us/power_picks/parsed/2026-12-06.csv", day2, when="2026-12-07T02:37:00Z")
    store.put("us/power_picks/raw/2026-12-06/FXT_2026-12-06.pdf", b"%PDF-fixture")
    ts = datetime(2026, 12, 6, 12, 7, tzinfo=timezone.utc).timestamp()
    os.utime(store.root / "us/power_picks/raw/2026-12-06/FXT_2026-12-06.pdf", (ts, ts))
    hist = tmp_path / "h.csv.gz"
    h = pd.concat([picks().assign(stamp_utc=LATE), picks().assign(track_code="OLD", date="2026-11-20", file="OLD_2026-11-20.pdf",
                                                                  stamp_utc="2026-11-19T09:00:00Z")])
    h.drop(columns="source").to_csv(hist, index=False)
    pp, cr, rep = panel.load_inputs(store, pp_history=hist, cramer_history=tmp_path / "none.csv.gz")
    assert cr.empty and rep["power_picks"]["rows_from_store"] == 8 and rep["power_picks"]["rows_from_history"] == 4
    a = pp[pp["date"] == DAY]
    assert set(a["stamp_utc"]) == {EARLY} and set(a["source"]) == {"s3"}     # the store's card, not the history's
    # the same file and bytes in both with an earlier stamp in the history: the store's rows take the earlier one
    h.assign(stamp_utc="2026-12-05T02:00:00Z", stamp_source="fixture history").drop(columns="source").to_csv(hist, index=False)
    pp2, _, _ = panel.load_inputs(store, pp_history=hist, cramer_history=tmp_path / "none.csv.gz")
    a2 = pp2[pp2["date"] == DAY]
    assert set(a2["stamp_utc"]) == {"2026-12-05T02:00:00Z"} and set(a2["stamp_source"]) == {"fixture history"}
    assert set(a2["source"]) == {"s3"} and len(a2) == 4
    assert set(a["stamp_source"]) == {"fetched_at_utc (first stored)"}
    b = pp[pp["date"] == "2026-12-06"]
    assert set(b["stamp_utc"]) == {"2026-12-06T12:07:00Z"}                   # the raw file's time, not the table's
    assert set(pp[pp["track_code"] == "OLD"]["source"]) == {"history"}


def test_an_s3_stamp_is_the_earliest_version_holding_the_same_bytes():
    t = lambda h: datetime(2026, 12, 5, h, 0, tzinfo=timezone.utc)           # noqa: E731

    class S3:
        def __init__(self, versions):
            self.versions = versions

        def head_object(self, Bucket, Key):
            if Key.endswith("missing.pdf"):
                raise RuntimeError("404")
            return {"LastModified": t(23), "ETag": '"abc"'}

        def list_object_versions(self, Bucket, Prefix):
            if self.versions is None:
                raise RuntimeError("AccessDenied")
            return {"Versions": self.versions}
    key = "sources/us/power_picks/raw/2026-12-05/FXT_2026-12-05.pdf"
    vs = [{"Key": key, "ETag": '"abc"', "LastModified": t(23)}, {"Key": key, "ETag": '"abc"', "LastModified": t(12)},
          {"Key": key, "ETag": '"other"', "LastModified": t(2)}, {"Key": key + "x", "ETag": '"abc"', "LastModified": t(1)}]
    rel = key[len("sources/"):]
    assert panel.s3_stamp(Store(s3=S3(vs), bucket="b"), rel) == ("2026-12-05T12:00:00Z", "S3 earliest version with the same bytes")
    assert panel.s3_stamp(Store(s3=S3(None), bucket="b"), rel) == ("2026-12-05T23:00:00Z", "S3 LastModified")
    assert panel.s3_stamp(Store(s3=S3([]), bucket="b"), rel) == ("2026-12-05T23:00:00Z", "S3 LastModified")
    assert panel.s3_stamp(Store(s3=S3(vs), bucket="b"), "us/power_picks/raw/2026-12-05/missing.pdf") == ("", "")


def test_the_history_inputs_hold_no_outcome_and_every_row_a_stamp():
    pp = pd.read_csv(panel.PP_HISTORY, dtype=str, keep_default_na=False)
    cr = pd.read_csv(panel.CRAMER_HISTORY, dtype=str, keep_default_na=False)
    assert list(pp.columns) == [*panel.PP_COLUMNS, "stamp_utc", "stamp_source"] and len(pp) == 1368
    assert list(cr.columns) == [*panel.CRAMER_COLUMNS, "stamp_utc", "stamp_source"] and len(cr) == 1071
    for d in (pp, cr):
        assert not set(map(str.lower, d.columns)) & panel.FORBIDDEN
        assert d["stamp_utc"].map(lambda s: panel._stamp(s) is not None).all()
        assert d["date"].max() < panel.FORWARD_FROM            # history only: none of it can enter the read
    assert pp.groupby(["date", "track_code", "race"]).ngroups == 342 and not pp.duplicated(["date", "track_code", "race", "program"]).any()
    assert cr.groupby(["date", "track", "race"]).ngroups == 125 and (cr["psr"] == "FTS").sum() == 55


def test_the_forward_cramer_file_is_stamped_forward_rows_and_joins_the_default_inputs(tmp_path):
    cr = pd.read_csv(panel.CRAMER_FORWARD, dtype=str, keep_default_na=False)
    assert list(cr.columns) == [*panel.CRAMER_COLUMNS, "stamp_utc", "stamp_source"] and len(cr) >= 8244
    assert not set(map(str.lower, cr.columns)) & panel.FORBIDDEN and cr["date"].min() == panel.CRAMER_FORWARD_FROM
    assert cr["stamp_utc"].map(lambda s: panel._stamp(s) is not None).all()
    assert not cr.duplicated(["date", "track", "race", "program"]).any()
    old = pd.read_csv(panel.CRAMER_HISTORY, dtype=str, keep_default_na=False)
    assert old["date"].max() < cr["date"].min()                          # the two files never hold one card twice
    _, got, rep = panel.load_inputs(Store(root=str(tmp_path)))
    assert rep["cramer"]["rows_from_history"] == len(got) == len(old) + len(cr)


def test_the_track_map_gives_every_power_picks_code_one_row_and_no_fourth_map():
    from us.power_picks import TRACKS
    m = pd.read_csv(panel.TRACK_MAP, dtype=str, keep_default_na=False, comment="#")
    codes = m.loc[m["hrn_code"] != "", "hrn_code"]
    assert set(TRACKS) <= set(codes)
    assert not m[m["hrn_code"] != ""].duplicated(["hrn_code", "betfair_track"]).any()
    tm = panel.load_track_map()
    assert tm and all(v and all(v) for v in tm.values()) and set(tm) <= set(TRACKS)


# ------------------------------------------------------------------------------------------------------- the Cramer

CRAMER_TEXT = """
                         FXT   Dec 05   Race 1
  Post Time: 12:40 PM ET   Maiden Claiming $10,000
     1    6 Furlongs Dirt
Purse $12,000
  1/4 Par Time : 22.81       1/4 Pace Rating Par : 109
  Final Time Par : 1:11.32   CSR Par : 70
  Scr   Pgm  PP   Horse                      DSLR     ML   Factors   PSR
         1    1   Alpha Fixture                29    5/2      3      80
         2    2   Bravo Fixture                      6/1      0      FTS
  SCR    3    3   Charlie Fixture              40   10/1     -2      90
         4    4   Delta Fixture                35    8/1     -1
         1A   5   Echo Fixture                 12    5/2      1      70
  LT 1 Alpha Fixture
         9    9   Not A Runner Row             11    3/1      1      99
                         FXT   Dec 05   Race 2
  Post Time: 01:10 PM ET   Claiming $5,000
  Scr   Pgm  PP   Horse                      DSLR     ML   Factors   PSR
         1    1   Foxtrot Fixture              20    2/1      2      75
"""


def test_the_cramer_text_parser_on_a_hand_built_card():
    rows = cramer_parse.parse_text(CRAMER_TEXT, "FXT", DAY, "FXT_2026-12-05_full_pp.pdf", "ab" * 8)
    r1 = [r for r in rows if r["race"] == 1]
    assert [r["program"] for r in r1] == ["1", "2", "3", "4", "1A"] and len(rows) == 6      # the row after LT is out
    assert [r["psr"] for r in r1] == ["80", "FTS", "90", "", "70"]
    assert [r["scratched"] for r in r1] == [0, 0, 1, 0, 0] and [r["psr_rank"] for r in r1] == [1, "", "", "", 2]
    assert {r["field"] for r in r1} == {4} and r1[1]["dslr"] == "" and r1[0]["dslr"] == "29"
    assert r1[0]["post_time"] == "12:40 PM" and r1[0]["tz"] == "ET" and r1[0]["purse"] == "12000"
    assert r1[0]["distance_surface"] == "6 Furlongs Dirt" and r1[0]["final_par"] == "1:11.32" and r1[0]["csr_par"] == "70"
    assert rows[5]["race"] == 2 and rows[5]["post_time"] == "01:10 PM" and rows[5]["purse"] == ""
    assert set(rows[0]) == set(cramer_parse.COLUMNS)
    # the panel reads these rows as they are
    f = panel.psr_features(pd.DataFrame(rows).astype(str))
    assert f["psr_fts"].tolist() == [0, 1, 0, 0, 0, 0] and f["psr_missing"].tolist() == [0, 0, 0, 1, 0, 0]


def test_the_cramer_archive_keeps_the_first_stamp_and_never_rewrites_a_raw_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cramer_parse, "pdf_text", lambda path: CRAMER_TEXT)
    src = tmp_path / "in"
    src.mkdir()
    (src / "FXT_2026-12-05_full_pp.pdf").write_bytes(b"%PDF-fixture-1")
    (src / "notes.pdf").write_bytes(b"%PDF-other")
    store = Store(root=tmp_path / "s")
    one = cramer_parse.archive(src, store, EARLY)
    assert one["raw_written"] == ["us/cramer/raw/2026-12-05/FXT_2026-12-05_full_pp.pdf"]
    assert one["days"] == {DAY: {"rows": 6, "tracks": ["FXT"]}} and one["files"][1]["parsed"] == "no"
    got = pd.read_csv(io.BytesIO(store.get("us/cramer/parsed/2026-12-05.csv")), dtype=str, keep_default_na=False)
    assert set(got["fetched_at_utc"]) == {EARLY} and list(got.columns) == [*cramer_parse.COLUMNS, "fetched_at_utc"]
    two = cramer_parse.archive(src, store, LATE)              # the same bytes again: nothing moves
    again = pd.read_csv(io.BytesIO(store.get("us/cramer/parsed/2026-12-05.csv")), dtype=str, keep_default_na=False)
    assert two["raw_written"] == [] and set(again["fetched_at_utc"]) == {EARLY}
    pd.testing.assert_frame_equal(got, again)
    (src / "FXT_2026-12-05_full_pp.pdf").write_bytes(b"%PDF-fixture-2")        # other bytes under the stored name
    three = cramer_parse.archive(src, store, LATE)
    assert three["raw_kept_different_bytes"] == ["us/cramer/raw/2026-12-05/FXT_2026-12-05_full_pp.pdf"]
    assert store.get("us/cramer/raw/2026-12-05/FXT_2026-12-05_full_pp.pdf") == b"%PDF-fixture-1" and three["days"] == {}


# ----------------------------------------------------------------------------------------------------- the workflow

def test_the_workflow_counts_only_on_a_push_and_never_logs_in():
    text = (Path(panel.HERE).parent / ".github" / "workflows" / "us-panel.yml").read_text()
    assert "claude/us-betfair-model-*" in text and "contents: read" in text
    for word in ("BETFAIR", "APP_KEY", "auto_trade", "us.bettor", "us.stream_record", "self-hosted", "us.power_picks"):
        assert word not in text
    # a push, and the schedule, can only ever count: the read needs a manual dispatch that asks for it
    assert "MODE: ${{ github.event_name == 'workflow_dispatch' && inputs.mode || 'counts' }}" in text
    assert text.count("python -m us.panel --read") == 1 and text.count("python -m us.panel --counts") == 1
    assert 'if [ "$EVENT" != "workflow_dispatch" ]' in text and 'if [ "$ATTEMPT" != "1" ]' in text


def test_a_cramer_name_is_matched_whole_so_a_longer_betfair_name_does_not_make_the_race_whole():
    """FIXTURE: Cramer lists 'Northern Star' (a runner Betfair does not hold); Betfair holds 'Northern Starlight'."""
    field = ["Northern Star", *FIELD[1:]]
    t = targets(field=["Northern Starlight", *FIELD[1:]]).assign(cloth=np.nan)
    p, _ = panel.build(picks(programs=("2", "3", "4", "5")), cramer(field=field), t, TMAP)
    assert len(p) == 6 and not p["psr_race_whole"].any()
    assert p["psr_held"].tolist() == [False, True, True, True, True, True]

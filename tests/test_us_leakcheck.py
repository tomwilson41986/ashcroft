"""us/leakcheck.py: same-day name clashes, scramble-a-day on the M0 and M2 features, stored category codes.

Every table here is a fixture made for the code: invented horses, tracks, prices and results. No figure is data."""
import numpy as np
import pandas as pd
import pytest

from au import features as au_features
from us import hrn_feed, hrn_join, leakcheck as lc

CLASH_DAY, PLAIN_DAY = "2026-03-19", "2026-03-27"
TRACKS = ["Fixture Downs", "Philadelphia", "Sample Park"]


def targets(clash: bool = True) -> pd.DataFrame:
    """40 days, three tracks a day, one race of five from a pool of 45 names; each horse runs every third day. On
    CLASH_DAY (with ``clash``) the name 'fx00' is also written into a second market at another track."""
    rng = np.random.default_rng(3)
    rows, sel = [], 0
    for i, day in enumerate(pd.date_range("2026-02-20", periods=40).strftime("%Y-%m-%d")):
        for j, track in enumerate(TRACKS):
            names = [f"fx{(i % 3) * 15 + j * 5 + k:02d}" for k in range(5)]
            if clash and day == CLASH_DAY and j == 1:
                names[0] = "fx00" if "fx00" not in names else "fx01"
            win = int(rng.integers(0, 5))
            for k, n in enumerate(names):
                sel += 1
                rows.append({"market_id": 1000 * (i + 1) + j, "selection_id": sel, "horse": n, "horse_norm": n,
                             "track": track, "meeting_date": day, "off_uk": f"{day} {17 + j}:05", "race_no": 1,
                             "distance_m": 1207.0 + 201 * j, "race_family": ["claiming", "maiden", "allowance"][(i + j) % 3],
                             "bsp": float(np.round(np.exp(rng.uniform(0.5, 3.5)), 2)), "won": float(k == win),
                             "pp_vol": float(rng.integers(10, 900)), "ip_vol": float(rng.integers(0, 90))})
    return pd.DataFrame(rows)


def test_the_fixture_holds_one_same_day_name_clash():
    t = targets()
    got = lc.clash_count(t)
    assert got["clash_rows"] == 1 and got["name_days_with_a_clash"] == 1 and got["markets_holding_a_clash_row"] == 1
    assert got["name_days_on_two_or_more_tracks"] == 1 and got["by_year"] == {"2026": 1}
    assert lc.clash_count(targets(clash=False))["clash_rows"] == 0


def test_the_clash_reads_the_same_days_bsp_and_only_the_us_check_sees_it():
    """Review item 18. au's check keeps the whole day when it cuts, so it passes; scrambling the day's BSPs and
    results moves the clash row's 'last run' features, and with them the ranks of the others in its race."""
    t = targets()
    assert au_features.leak_check(t, [CLASH_DAY])[CLASH_DAY]["ok"] is True
    got = lc.leak_check(t, [CLASH_DAY, PLAIN_DAY])
    clash, plain = got[CLASH_DAY], got[PLAIN_DAY]
    assert plain["nothing_moved"] is True and plain["ok"] is True and plain["rows"] == 15
    assert clash["nothing_moved"] is False and "h_last_lp" in clash["features_that_moved"]
    assert clash["rows_moved"] >= 1 and clash["rows_moved_unexplained"] == 0 and clash["ok"] is True
    assert clash["rows_moved"] == clash["rows_moved_in_a_market_with_a_name_clash"] <= 5
    assert clash["name_clash_rows_on_the_day"] == 1


def test_giving_the_later_row_its_own_history_stops_the_leak():
    t = targets()
    got = lc.leak_check(t, [CLASH_DAY, PLAIN_DAY], split_clashes=True)
    assert got[CLASH_DAY]["nothing_moved"] is True and got[PLAIN_DAY]["nothing_moved"] is True
    s, n = lc.split_name_clashes(t)
    assert n == 1 and (s["horse_name_norm"] == t["horse_norm"]).all()
    assert (s["horse_norm"] != t["horse_norm"]).sum() == 1
    d, _, info = lc.build(t, split_clashes=True)
    assert info["rows_given_their_own_history"] == 1 and set(d["horse_norm"]) == set(t["horse_norm"])
    row = d[(d["meeting_date"] == CLASH_DAY) & (d["track"] == "Philadelphia") & (d["horse_norm"] == "fx00")].iloc[0]
    assert row["h_n"] == 0 and np.isnan(row["h_last_lp"])            # a first starter: it reads no same-day row


def test_a_feature_that_reads_the_days_bsp_fails_the_check(monkeypatch):
    def leaky(t):
        d, feats = au_features.build_features(t)
        d["leak"] = np.log(d["bsp"])
        return d, feats + ["leak"]
    monkeypatch.setattr(lc, "build_features", leaky)
    got = lc.leak_check(targets(clash=False), [PLAIN_DAY])[PLAIN_DAY]
    assert got["ok"] is False and got["rows_moved_unexplained"] == 15 and got["features_that_moved"] == {"leak": 15}


def test_a_feature_that_reads_a_later_day_fails_the_check(monkeypatch):
    def leaky(t):
        d, feats = au_features.build_features(t)
        d["next"] = d.groupby("horse_norm")["bsp"].shift(-1)
        return d, feats + ["next"]
    monkeypatch.setattr(lc, "build_features", leaky)
    got = lc.leak_check(targets(clash=False), [PLAIN_DAY])[PLAIN_DAY]
    assert got["ok"] is False and "next" in got["features_that_moved"]


def test_the_scramble_changes_outcomes_only_and_only_where_asked():
    t = targets()
    unknown = t["meeting_date"] == PLAIN_DAY
    s = lc.scramble(t, unknown, seed=5)
    same = [c for c in t.columns if c not in lc.OUTCOME_COLUMNS]
    pd.testing.assert_frame_equal(s[same], t[same])
    pd.testing.assert_frame_equal(s[~unknown], t[~unknown])
    assert (s.loc[unknown, "bsp"] != t.loc[unknown, "bsp"]).all() and (s.loc[unknown, "bsp"] > 1).all()
    assert (s[unknown].groupby("market_id")["won"].sum() == 1).all()


def test_an_earlier_dated_row_off_after_the_days_first_off_is_scrambled_too():
    t = targets(clash=False)
    late = (t["meeting_date"] == "2026-03-26") & (t["track"] == "Sample Park")
    t.loc[late, "off_uk"] = "2026-03-27 23:00"                        # a card dated the day before, off after it
    got = lc.leak_check(t, [PLAIN_DAY])[PLAIN_DAY]
    assert got["earlier_dated_rows_off_after_the_first_off"] == 5 and got["rows_scrambled"] == 20


# ------------------------------------------------------------------------------------------ M2: the HRN morning line

HRN_TRACKS = {"philadelphia": "parx-racing", "sample park": "fixture-park"}


def _hrn_raw(tmp_path, t):
    """HRN cards for Philadelphia and Sample Park on PLAIN_DAY naming those races' five Betfair runners each (fixture
    pages)."""
    lines = ["Even", "3/1", "4/1", "9/1", "19/1"]
    con = hrn_feed.connect(tmp_path / "hrn.sqlite")
    for track, slug in (("Philadelphia", "parx-racing"), ("Sample Park", "fixture-park")):
        names = list(t[(t["meeting_date"] == PLAIN_DAY) & (t["track"] == track)]["horse_norm"])
        rows = "".join(
            f'<tr><td><img alt="{i + 1}" /></td><td>{i + 1}</td><td><h4><a class="horse-link" href="#">{n}</a></h4><p>Sire</p></td>'
            f'<td><p>Trainer</p><p>Jockey</p></td><td class="table-entries-scratch-col"></td><td><p>{ml}</p></td></tr>'
            for i, (n, ml) in enumerate(zip(names, lines)))
        html = (f'<h2><a class="race-header" id="race-1">Fixture Race # 1,</a></h2>'
                f'<table class="table table-sm table-hrn table-entries"><tbody>{rows}</tbody></table>')
        hrn_feed.store(con, slug, PLAIN_DAY, "evening", html, "fixture", 200, "2026-03-28T06:00:00Z")
    con.close()
    return hrn_join.read_entries(str(tmp_path / "hrn.sqlite"))


def test_the_hrn_scramble_blanks_printed_lines_on_every_page_of_some_races_and_leaves_one_alone(tmp_path):
    """The channel a scratch after the morning reaches the features by is the page blanking the line (US review,
    4 Dec 2026): the scramble blanks ml_text, on every page kind, in one of the day's two races."""
    raw = _hrn_raw(tmp_path, targets(clash=False))
    raw = pd.concat([raw, raw.assign(kind="morning")], ignore_index=True)          # the day held on both page kinds
    got, blanked = lc.scramble_hrn(raw, PLAIN_DAY, 5)
    assert len(got) == len(raw) and len(blanked) == 1
    slug, race = next(iter(blanked))
    hit = (got["slug"] == slug) & (got["race"] == race)
    gone = got[hit & (got["ml_text"] == "")]
    assert len(gone) >= 2 and set(gone.groupby("horse")["kind"].nunique()) == {2} and (gone["scratched"] == 1).all()
    assert (got.loc[~hit, "ml_text"] == raw.loc[~hit, "ml_text"]).all() and (got.loc[~hit, "ml_text"] != "").all()


def test_the_m2_features_do_not_move_when_the_day_and_its_hrn_pages_are_scrambled(tmp_path):
    """One of the day's two HRN races has a line blanked: its line features go empty and nothing takes another
    value; the race left alone does not move at all."""
    t = targets(clash=False)
    got = lc.leak_check(t, [PLAIN_DAY], _hrn_raw(tmp_path, t), track_map=HRN_TRACKS)[PLAIN_DAY]
    assert got["nothing_moved"] is True and got["hrn_rows_on_the_day"] == 10
    assert got["hrn_races_with_a_line_blanked"] == 1 and got["hrn_rows_in_those_races"] == 5
    assert got["hrn_cells_gone_empty"] == 5 * (len(hrn_join.HRN_FEATURES) - 1)      # every line feature; not ml_listed
    assert got["features_checked"] == 55 + len(hrn_join.HRN_FEATURES)   # M0 without its three codes, plus M2's


def test_a_book_over_the_lines_left_after_a_blank_fails_the_m2_check(tmp_path, monkeypatch):
    """The join as it was on 4 Dec 2026 before this fix: a race with a blanked line still normalised over the lines
    left, with the share of lines as a feature. A scratch that blanks a line then moves every runner's features, and
    a check that only redraws the scratch column cannot see it; this one does."""
    whole = hrn_join.ml_features
    monkeypatch.setattr(hrn_join, "ml_features", lambda e: whole(e, complete_only=False))
    monkeypatch.setattr(hrn_join, "HRN_FEATURES", hrn_join.HRN_FEATURES + ["ml_line_share", "ml_missing"])
    t = targets(clash=False)
    got = lc.leak_check(t, [PLAIN_DAY], _hrn_raw(tmp_path, t), track_map=HRN_TRACKS)[PLAIN_DAY]
    assert got["ok"] is False and {"ml_lp", "ml_book", "ml_rank", "ml_line_share"} <= set(got["features_that_moved"])
    assert got["rows_moved"] == 5                                # the blanked race only


def test_the_old_join_on_the_final_field_fails_the_m2_check(tmp_path, monkeypatch):
    """The join as it was before 4 Dec 2026 (review item 13): scratch-marked runners left out of the book and
    counted. Under a scramble of the day's scratch marks its features move."""
    def old_declared(raw):
        e = raw.copy()
        e["horse_norm"] = e["horse"].map(hrn_join.norm)
        return e

    def old_features(e):
        e = e.copy()
        e["race_scratched"] = e.groupby(hrn_join.KEY)["scratched"].transform("sum")
        run = e[e["scratched"].fillna(0) == 0].copy()
        run["ml_inv"] = 1.0 / run["ml_text"].map(hrn_join.line_decimal)
        run["ml_book"] = run.groupby(hrn_join.KEY)["ml_inv"].transform("sum")
        run["ml_lp"] = np.log(run["ml_inv"] / run["ml_book"])
        run["ml_missing"] = run["ml_lp"].isna().astype(float)
        return run
    monkeypatch.setattr(hrn_join, "declared", old_declared)
    monkeypatch.setattr(hrn_join, "ml_features", old_features)
    monkeypatch.setattr(hrn_join, "HRN_FEATURES", ["ml_lp", "ml_book", "race_scratched"])
    t = targets(clash=False)
    got = lc.leak_check(t, [PLAIN_DAY], _hrn_raw(tmp_path, t), track_map=HRN_TRACKS)[PLAIN_DAY]
    assert got["ok"] is False and {"ml_lp", "ml_book"} & set(got["features_that_moved"])


# ------------------------------------------------------------------------------------------------ the stored codes

def test_the_stored_lists_give_the_codes_the_model_was_fitted_on():
    t = targets()
    d0, f0 = au_features.build_features(t)
    d, feats, info = lc.build(t)
    assert feats == f0 and info["categories"]["track_code"] == sorted(TRACKS)
    pd.testing.assert_frame_equal(d[f0], d0[f0])                       # the options off: au's own table
    again, unseen = lc.apply_categories(d0, info["categories"])
    assert not unseen
    for code in lc.CODE_COLUMNS:
        assert (again[code] == d0[code]).all()


def test_a_new_track_takes_a_new_code_and_no_stored_code_shifts():
    """au's codes are alphabetical over the table in hand: a new track early in the alphabet moves every other
    track's code. With the stored lists the old codes stay and the new track is reported."""
    t = targets()
    cats = lc.build(t)[2]["categories"]
    more = t.copy()
    more.loc[more["meeting_date"] == PLAIN_DAY, "track"] = more.loc[more["meeting_date"] == PLAIN_DAY, "track"].replace(
        {"Fixture Downs": "Aardvark Fixture Park"})
    shifted, _ = au_features.build_features(more)
    assert shifted.loc[shifted["track"] == "Philadelphia", "track_code"].iloc[0] == 2.0          # was 1
    d, _, info = lc.build(more, categories=cats)
    assert info["values_not_in_the_stored_lists"] == {"track_code": ["Aardvark Fixture Park"]}
    assert set(d.loc[d["track"] == "Philadelphia", "track_code"]) == {1.0}
    assert set(d.loc[d["track"] == "Aardvark Fixture Park", "track_code"]) == {3.0}
    assert (d.loc[d["h_last_family"].isna(), "last_family_code"] == -1).all()


def test_the_codes_are_checked_under_stored_lists():
    t = targets(clash=False)
    cats = lc.build(t)[2]["categories"]
    got = lc.leak_check(t, [PLAIN_DAY], categories=cats)[PLAIN_DAY]
    assert got["nothing_moved"] is True and got["features_checked"] == 58


def test_a_day_before_the_hrn_archive_begins_is_checked_on_m0_alone(tmp_path):
    """The HRN table cut to a day before its first card is empty: the join then adds no line and nothing moves."""
    t = targets(clash=False)
    raw = _hrn_raw(tmp_path, t)
    early = "2026-03-01"
    got = lc.leak_check(t, [early], raw, track_map=HRN_TRACKS)[early]
    assert got["nothing_moved"] is True and got["hrn_rows_on_the_day"] == 0
    assert hrn_join.ml_features(hrn_join.declared(raw.iloc[0:0]))["ml_lp"].dtype == float

"""us/blocks/speed.py (the speed block) on hand-built, labelled FIXTURES: every row below is invented to exercise one
rule; none is market, race or results data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_us_starters import SLUG, TRACK, drf, hrn, targets, usdata
from us import feature_cache as FC
from us import starters as S
from us.blocks import speed as SP

# ----------------------------------------------------------------------------------------------------------- fixtures

def starters_fixture() -> pd.DataFrame:
    """FIXTURE starter table: four days (1-4 Mar 2016), two races a day at Fixture Downs (tests/test_us_starters)."""
    s, _ = S.build(targets(), hrn(), usdata(), drf(), track_map={TRACK.lower(): SLUG}, code_map={TRACK: "FXD"},
                   canon={}, bands=[])
    return s


def lastfig_fixture() -> pd.DataFrame:
    """FIXTURE us/hrn_lastfig.py rows: runs of alpha, bravo, charlie and delta, each figure known from the fetch of
    the horse's next card. A printed preliminary payout figure sits on one run and must never be read."""
    rows = []

    def run(horse, day, fig, known, printed=np.nan, prelim=None):
        rows.append({"slug": SLUG, "race_date": day, "race": 1, "horse": horse.title(), "horse_norm": horse,
                     "finish": "1", "placed": True, "printed_speed": printed, "printed_preliminary": prelim,
                     "backfig": fig, "next_slug": SLUG, "next_date": known[:10], "next_race": 1,
                     "next_kind": "morning", "available_from": known if not np.isnan(fig) else None,
                     "missing_reason": "" if not np.isnan(fig) else "no later card held"})

    run("alpha", "2015-12-01", 70.0, "2015-12-20T15:00:00Z")
    run("alpha", "2015-12-20", 80.0, "2016-01-10T15:00:00Z")
    run("alpha", "2016-01-10", 90.0, "2016-02-01T15:00:00Z")
    run("alpha", "2016-02-01", 60.0, "2016-02-20T15:00:00Z")
    run("alpha", "2016-02-20", 100.0, "2016-03-02T15:00:00Z", printed=55.0, prelim=True)  # known on the 2nd
    run("bravo", "2016-02-15", 75.0, "2016-03-01T15:00:00Z")
    run("bravo", "2016-03-01", 85.0, "2016-03-03T15:00:00Z")
    run("charlie", "2013-01-01", 99.0, "2013-02-01T15:00:00Z")             # outside the lookback
    run("delta", "2016-02-10", 65.0, "2016-03-02T15:00:00Z")
    run("delta", "2016-02-01", np.nan, "")                                # no next card: no figure
    return pd.DataFrame(rows)


def cramer_fixture() -> pd.DataFrame:
    """FIXTURE parsed Cramer rows: 3 Mar race 1 held on 2 Mar (used); 4 Mar race 2 first held on the day (not
    used); a scratched runner and a first-time starter on 3 Mar."""
    base = {"track": "FXD", "post_time": "1:00 PM", "file": "FXD_fixture_full_pp.pdf", "dslr": "", "ml": "2/1",
            "factors": "0"}
    rows = [
        {**base, "date": "2016-03-03", "race": "1", "program": "1", "pp": "1", "horse": "Alpha", "scratched": "0",
         "psr": "88", "fetched_at_utc": "2016-03-02T20:00:00Z"},
        {**base, "date": "2016-03-03", "race": "1", "program": "2", "pp": "2", "horse": "Bravo", "scratched": "0",
         "psr": "91", "fetched_at_utc": "2016-03-02T20:00:00Z"},
        {**base, "date": "2016-03-03", "race": "1", "program": "3", "pp": "3", "horse": "Charlie", "scratched": "0",
         "psr": "FTS", "fetched_at_utc": "2016-03-02T20:00:00Z"},
        {**base, "date": "2016-03-03", "race": "1", "program": "4", "pp": "4", "horse": "Zulu", "scratched": "1",
         "psr": "99", "fetched_at_utc": "2016-03-02T20:00:00Z"},
        {**base, "date": "2016-03-04", "race": "2", "program": "1", "pp": "1", "horse": "Delta", "scratched": "0",
         "psr": "70", "fetched_at_utc": "2016-03-04T14:00:00Z"},
    ]
    return pd.DataFrame(rows)


def sources_fixture() -> dict:
    lf, _ = SP.lastfig_events(lastfig_fixture())
    cr, _ = SP.cramer_events(cramer_fixture(), track_map={"FXD": [TRACK]})
    return {"hrn_lastfig": lf, "cramer": cr}


@pytest.fixture
def built():
    s = starters_fixture()
    src = sources_fixture()
    return s, src, FC.run_block(SP, s, FC.make_ctx(s, src))


def _row(out, s, day, horse):
    k = s[(s["meeting_date"] == day) & (s["horse_norm"] == horse)][["market_id", "selection_id"]].iloc[0]
    return out.set_index(["market_id", "selection_id"]).loc[(k["market_id"], k["selection_id"])]


# --------------------------------------------------------------------------------------------------------- the tests

def test_the_block_meets_the_interface_and_is_registered(built):
    s, _, out = built
    FC.validate_block(SP)
    assert FC.BLOCKS["speed"] == "us.blocks.speed"
    assert FC.load_block("speed") is SP
    assert list(out.columns) == FC.KEYS + SP.COLUMNS and len(out) == len(s) and 1 <= len(SP.COLUMNS) <= 10
    assert all(c.startswith("sp_") for c in SP.COLUMNS)
    assert set(SP.SOURCES) <= set(FC.SOURCES)
    assert FC.SOURCES["hrn_lastfig"]["date_col"] == "known_date" and FC.SOURCES["cramer"]["date_col"] == "known_date"


def test_figures_known_strictly_before_the_day(built):
    s, _, out = built
    # 1 Mar: alpha's figures known before the 1st are runs of 1 Dec, 20 Dec, 10 Jan and 1 Feb (70, 80, 90, 60)
    a = _row(out, s, "2016-03-01", "alpha")
    assert a["sp_last"] == 60.0 and a["sp_best3"] == 90.0 and a["sp_mean4"] == pytest.approx(75.0)
    assert a["sp_n_figs"] == 4.0
    # 2 Mar: the 20 Feb run's figure (100) is fetched on the 2nd itself, so it is not yet read
    a2 = _row(out, s, "2016-03-02", "alpha")
    assert a2["sp_last"] == 60.0 and a2["sp_n_figs"] == 4.0
    # 3 Mar: now it is; the printed preliminary 55 is never read
    a3 = _row(out, s, "2016-03-03", "alpha")
    assert a3["sp_last"] == 100.0 and a3["sp_best3"] == 100.0 and a3["sp_mean4"] == pytest.approx(82.5)
    assert a3["sp_n_figs"] == 5.0
    # bravo: 15 Feb run known 1 Mar -> read from the 2nd; 1 Mar run known 3 Mar -> read from the 4th
    assert np.isnan(_row(out, s, "2016-03-01", "bravo")["sp_last"])
    assert _row(out, s, "2016-03-02", "bravo")["sp_last"] == 75.0
    assert _row(out, s, "2016-03-03", "bravo")["sp_last"] == 75.0
    assert _row(out, s, "2016-03-04", "bravo")["sp_last"] == 85.0


def test_missing_stays_missing_and_the_lookback_holds(built):
    s, _, out = built
    c = _row(out, s, "2016-03-01", "charlie")                # a 2013 run only: outside 730 days
    assert np.isnan(c["sp_last"]) and np.isnan(c["sp_last_z"]) and c["sp_n_figs"] == 0.0
    e = _row(out, s, "2016-03-04", "echo")                   # no figure ever
    assert np.isnan(e["sp_last"]) and np.isnan(e["sp_mean4"]) and e["sp_n_figs"] == 0.0


def test_scaled_within_the_race(built):
    s, _, out = built
    # 3 Mar race 1: alpha 100, bravo 75, charlie none -> z +1 and -1; charlie NaN
    assert _row(out, s, "2016-03-03", "alpha")["sp_last_z"] == pytest.approx(1.0)
    assert _row(out, s, "2016-03-03", "bravo")["sp_last_z"] == pytest.approx(-1.0)
    assert np.isnan(_row(out, s, "2016-03-03", "charlie")["sp_last_z"])
    # 1 Mar race 1: alpha alone has a figure -> no z
    assert np.isnan(_row(out, s, "2016-03-01", "alpha")["sp_last_z"])


def test_cramer_only_when_held_before_the_day(built):
    s, _, out = built
    a, b, c = (_row(out, s, "2016-03-03", h) for h in ("alpha", "bravo", "charlie"))
    assert a["sp_has_cramer"] == b["sp_has_cramer"] == c["sp_has_cramer"] == 1.0
    assert a["sp_psr"] == 88.0 and b["sp_psr"] == 91.0 and np.isnan(c["sp_psr"])      # FTS: no figure
    assert b["sp_psr_rank"] == 1.0 and a["sp_psr_rank"] == 2.0                        # scratched Zulu not ranked
    assert np.isnan(c["sp_psr_rank"])
    d = _row(out, s, "2016-03-04", "delta")                  # file first held on the race day: not used
    assert d["sp_has_cramer"] == 0.0 and np.isnan(d["sp_psr"])
    assert _row(out, s, "2016-03-03", "delta")["sp_has_cramer"] == 0.0                 # race 2: no file


def test_cramer_events_report_and_track_map():
    cr, rep = SP.cramer_events(cramer_fixture().assign(track=["FXD"] * 4 + ["NOPE"]), track_map={"FXD": [TRACK]})
    assert rep["rows_track_not_on_betfair"] == 1 and rep["tracks_not_on_betfair"] == ["NOPE"]
    assert len(cr) == 4 and set(cr["track_betfair"]) == {TRACK}
    cr2, rep2 = SP.cramer_events(cramer_fixture().assign(fetched_at_utc=""), track_map={"FXD": [TRACK]})
    assert rep2["dropped_no_stamp"] == 5 and len(cr2) == 0


def test_lastfig_events_drop_printed_figures():
    lf, rep = SP.lastfig_events(lastfig_fixture())
    assert rep["printed_figures_left_out"] == 1 and rep["printed_figures_left_out_preliminary"] == 1
    assert rep["runs_with_a_card_figure"] == 9 and 55.0 not in set(lf["fig"])
    assert list(lf.columns) == SP.LASTFIG_COLUMNS


def test_the_generic_leak_check_passes():
    s = starters_fixture()
    ctx = FC.make_ctx(s, sources_fixture())
    rep = FC.leak_check("speed", s, ["2016-03-02", "2016-03-03"], ctx)
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0
    assert rep["2016-03-02"]["moved_on_day"] == 0 and rep["2016-03-03"]["moved_on_day"] == 0


def test_a_leaky_variant_is_caught():
    """The same block reading figures known ON the day (<= in place of <) must fail the leak check."""
    import types
    s = starters_fixture()
    src = sources_fixture()
    leaky = types.ModuleType("us.blocks.speed_leaky_fixture")
    leaky.PREFIX, leaky.COLUMNS, leaky.SOURCES = "spx_", ["spx_last"], SP.SOURCES

    def build(st, ctx):
        f = ctx["sources"]["hrn_lastfig"]
        out = st[["market_id", "selection_id"]].copy()
        day = st["meeting_date"].astype(str).str[:10]
        vals = []
        for h, d in zip(st["horse_norm"], day):
            g = f[(f["horse_norm"] == h) & (f["known_date"] <= d)]
            vals.append(float(pd.to_numeric(g["fig"], errors="coerce").sum()) if len(g) else np.nan)
        out["spx_last"] = vals
        return out.reset_index(drop=True)
    leaky.build = build
    rep = FC.leak_check(leaky, s, ["2016-03-02"], FC.make_ctx(s, src))
    assert not rep["pass"]

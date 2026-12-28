"""us/blocks/pedigree.py on hand-built, labelled FIXTURES: every row below is invented to exercise one rule; none is
market, race or results data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_us_starters import SLUG, TRACK, drf, hrn, targets
from us import feature_cache as FC
from us import starters as S
from us.blocks import pedigree as P
from us.form_features import PRIOR_WIN

K = P.AE_K


def ped_usdata() -> pd.DataFrame:
    """FIXTURE US_Data clean rows: Big Sire's progeny (out of Mare One and Mare Two) around the fixture race days.
    (date, horse, birth year, sire, dam, distance, won, p_norm)."""
    rows = [("2015-01-01", "sibone", 2011, "Big Sire", "Mare One", 1200.0, 1.0, 0.25),   # file's first day: no debut
            ("2016-02-01", "sibtwo", 2012, "Big Sire", "Mare One", 1700.0, 0.0, 0.50),   # a debut, route band
            ("2016-02-15", "alpha", 2013, "Big Sire", "Mare Two", 1200.0, 1.0, 0.50),    # alpha's own debut win
            ("2016-02-20", "sibfive", 2012, "Big Sire", "Mare Two", 1200.0, np.nan, np.nan),  # untrusted result
            ("2016-03-02", "sibthree", 2012, "Big Sire", "Mare One", 1200.0, 1.0, 0.20),  # on the day: unread then
            ("2016-03-03", "sibfour", 2012, "Big Sire", "Mare Two", 1200.0, 0.0, 0.40)]
    d = pd.DataFrame(rows, columns=["date", "horse_norm", "birth_year", "sire", "dam", "distance_m", "won", "p_norm"])
    d["birth_year"] = d["birth_year"].astype("Int64")
    d["race_key"] = d["date"] + "|" + d.index.astype(str)
    for c in ("trainer", "jockey"):
        d[c] = "t"
    d["odds_prob"], d["purse_usd"] = d["p_norm"], 20000.0
    return d


@pytest.fixture
def built():
    s, _ = S.build(targets(), hrn(), ped_usdata(), drf(), track_map={TRACK.lower(): SLUG},
                   code_map={TRACK: "FXD"}, canon={}, bands=[])
    return s


def _run(s):
    out = FC.run_block(P, s, FC.make_ctx(s, {"usdata": ped_usdata()}))
    return out.merge(s[FC.KEYS + ["meeting_date", "horse_norm"]], on=FC.KEYS)


def _row(o, day, horse):
    r = o[(o["meeting_date"] == day) & (o["horse_norm"] == horse)]
    assert len(r) == 1
    return r.iloc[0]


def test_registered_and_valid():
    assert FC.BLOCKS["pedigree"] == "us.blocks.pedigree"
    FC.validate_block(P)
    assert FC.load_block("pedigree") is P and 1 <= len(P.COLUMNS) <= FC.MAX_COLUMNS


def test_sire_and_dam_records_are_crop_lagged_and_leave_the_horse_out(built):
    o = _run(built)
    a = _row(o, "2016-03-01", "alpha")
    # relatives before the day: sibone (1 win, 0.25) and sibtwo (0, 0.5); alpha's own win is taken out; sibfive's
    # untrusted result is not counted
    assert a["pd_sire_ae"] == pytest.approx((1 + K) / (0.75 + K))
    assert a["pd_sire_runs"] == pytest.approx(np.log1p(2))
    assert a["pd_sire_debut_ae"] == pytest.approx((0 + K) / (0.5 + K))       # sibtwo only: sibone ran on day one
    assert a["pd_sire_dist_ae"] == pytest.approx((1 + K) / (0.25 + K))       # sprint band (1207 m): sibone only
    # Mare Two: no other trusted produce run before the day, so the prior and 0 runs
    assert a["pd_dam_wr"] == pytest.approx(PRIOR_WIN) and a["pd_dam_ae"] == pytest.approx(1.0)
    assert a["pd_dam_runs"] == 0.0
    assert a["pd_age"] == 3.0


def test_the_days_own_rows_are_never_read_and_the_next_day_sees_them(built):
    o = _run(built)
    a2, a3, a4 = (_row(o, d, "alpha") for d in ("2016-03-02", "2016-03-03", "2016-03-04"))
    assert a2["pd_sire_ae"] == pytest.approx((1 + K) / (0.75 + K))           # sibthree's run that day unread
    assert a3["pd_sire_ae"] == pytest.approx((2 + K) / (0.95 + K))           # read the next day
    assert a4["pd_sire_ae"] == pytest.approx((2 + K) / (1.35 + K))           # sibfour's 2016-03-03 loss added
    assert a4["pd_dam_runs"] == pytest.approx(np.log1p(1))
    assert a4["pd_dam_wr"] == pytest.approx((0 + 20 * PRIOR_WIN) / (1 + 20))


def test_missing_stays_nan_and_the_card_sire_fills_a_debut_runner(built):
    o = _run(built)
    d = _row(o, "2016-03-01", "delta")                                       # no earlier row, no card: nothing
    assert o.loc[o.index[(o["meeting_date"] == "2016-03-01") & (o["horse_norm"] == "delta")], P.COLUMNS].isna().all(axis=None)
    assert np.isnan(d["pd_age"])
    card = built[(built["meeting_date"] == "2016-03-02") & (built["horse_norm"] == "bravo")]
    assert card["hrn_sire"].iloc[0] == "Fixture Sire"
    b = _row(o, "2016-03-02", "bravo")                                       # sire from the HRN card, no produce
    assert b["pd_sire_ae"] == pytest.approx(1.0) and b["pd_sire_runs"] == 0.0
    assert np.isnan(b["pd_dam_wr"]) and np.isnan(b["pd_age"])


def test_nothing_on_or_before_the_files_first_day():
    st = pd.DataFrame({"market_id": [1, 2], "selection_id": [1, 1], "meeting_date": ["2015-01-01", "2016-03-01"],
                       "horse_norm": ["alpha", "alpha"], "distance_m": [1207.0, 1207.0]})
    o = P.build(st, FC.make_ctx(st, {"usdata": ped_usdata()}))
    assert list(o.columns) == FC.KEYS + P.COLUMNS
    assert o.loc[0, P.COLUMNS].isna().all() and o.loc[1, "pd_age"] == 3.0


def test_the_generic_leak_check_passes_and_is_not_vacuous(built):
    ctx = FC.make_ctx(built, {"usdata": ped_usdata()})
    rep = FC.leak_check("pedigree", built, ["2016-03-02", "2016-03-03"], ctx)
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0 and rep["2016-03-03"]["moved_after"] > 0


def test_coverage_counts(built):
    o = FC.run_block(P, built, FC.make_ctx(built, {"usdata": ped_usdata()}))
    c = P.coverage(o, built)
    assert c["rows"] == len(built) and set(c["by_year"]) == {"2016"}
    assert 0 < c["share"]["pd_sire_ae"] < 1

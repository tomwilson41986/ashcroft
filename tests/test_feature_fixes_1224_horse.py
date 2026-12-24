"""The horse group of the 24 Dec 2026 feature repairs (model/feature_fixes.py, ASHCROFT_FEATURE_FIXES=1224): D3, D6,
D11, D12 and D14. Off, or at 1130, every feature is what it was; at 1224 the hand-worked cases of the review; and at
1224 a day's own results still move none of that day's features, on the matrix and on the live card alike.

Toy frames test mechanics only; nothing here is trained or evaluated for use.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model import blocks, form_windows
from model.blocks import (form_variants, future_form, handicap_angles, hrb_machine, kalman, nbl_rating, placement)
from model.custom_metrics import CustomMetricsEngine
from model.feature_fixes import CARD_ROW, FLAG
from tests import test_feature_blocks as SH

ROOT = Path(__file__).resolve().parents[1]

BLOCKS = ["form_variants", "nbl_rating", "kalman", "hrb_machine", "handicap_angles", "placement", "future_form"]
FW = form_windows.FORM_WINDOW_FEATURES
BEFORE = "cb76bf89"                 # the last commit before the repairs
KEY = SH.KEY


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(FLAG, "1224")


@pytest.fixture()
def reach(monkeypatch):
    """The toys and the synthetic history are of 2025: fit the pre-2023 constants on their first weeks."""
    for mod in (form_windows, kalman, hrb_machine):
        monkeypatch.setattr(mod, "FIT_UNTIL", "2025-02-01")
    monkeypatch.setattr(form_windows, "MIN_POOR_RUNS", 2)
    monkeypatch.setattr(kalman, "MIN_RATED", 2)
    monkeypatch.setattr(hrb_machine, "MIN_BAND_RACES", 1)


def _row(rid, date, horse, pos=np.nan, lb=None, n=2, **k):
    d = dict(raceid=rid, race_date=pd.Timestamp(date), race_time="3.00", track="Ayr", horse_name=horse,
             placing_numerical=pos, total_dst_bt=None if lb is None else str(lb), number_of_runners=n,
             race_type="Handicap", race_name="", major="", surface_type="Turf", going_description="Good",
             race_class="Class 4", prize_money=6000.0, official_rating=60.0, median_or=60.0, pounds=130.0,
             jockeys_claim=0.0, jockey_name="j" + horse, trainer="t" + horse, stallion="s" + horse, bfsp=6.0,
             dist_furlongs=20.0, comptime_numeric=np.nan, horse_age=6, comment=None)
    d.update(k)
    return d


def _at(out, rid, horse):
    return out[(out.raceid == rid) & (out.horse_name == horse)].iloc[0]


CHASE = dict(race_type="Handicap Chase")
HURDLE = dict(race_type="Handicap Hurdle")


# ---------------------------------------------------------------------------
# off, or at 1130: what it was
# ---------------------------------------------------------------------------

def _switching_history():
    """The synthetic history with horses that change code, claims, Irish and pattern races, unrated runners."""
    d = SH._history()
    h = d["horse_name"].str[1:].astype(int)
    d["horse_name"] = "h" + (h % 100).astype(str)
    race = pd.factorize(d["race_date"].astype(str) + d["track"])[0]
    d["race_class"] = np.where(race % 4 == 0, "Irish", "Class " + pd.Series(d.groupby(race)["race_class"].transform("first")))
    d["major"] = np.where(race % 13 == 0, "Grade 2", "")
    d["prize_money"] = 2000.0 + 700.0 * (race % 9)
    d["jockeys_claim"] = np.where(h % 7 == 0, 5, 0)
    d["official_rating"] = np.where(h % 11 == 0, 0, d["official_rating"] + 40 * d["track"].eq("Cheltenham"))
    d.loc[d["comment"].eq("pulled up") & (h % 5 == 0), "comment"] = "fell 2 out"
    return d


_BUILD = """
import sys, pandas as pd
from model import blocks
from model.custom_metrics import CustomMetricsEngine
d = pd.read_pickle(sys.argv[1])
out = CustomMetricsEngine().calculate_all(d)
fw = [c for c in out.columns if c.startswith("fw_")]
out, cols = blocks.attach(out, sys.argv[3].split(","))
out[["race_date", "track", "race_time", "horse_name"] + fw + cols].to_pickle(sys.argv[2])
"""


@pytest.mark.parametrize("value", ["", "1130"])
def test_off_or_at_1130_every_feature_is_bit_for_bit_what_it_was(value, tmp_path):
    """The code of BEFORE and this one, each in its own process, on the same history."""
    git = shutil.which("git")
    old = tmp_path / "old"
    old.mkdir()
    got = git and subprocess.run([git, "-C", str(ROOT), "archive", "-o", str(tmp_path / "m.tar"), BEFORE, "model"],
                                 capture_output=True)
    if not got or got.returncode:
        pytest.skip(f"commit {BEFORE} is not in this clone")
    shutil.unpack_archive(str(tmp_path / "m.tar"), str(old))
    _switching_history().to_pickle(tmp_path / "in.pkl")
    out = {}
    for name, root in (("old", old), ("new", ROOT)):
        env = {**os.environ, "PYTHONPATH": str(root), "OMP_NUM_THREADS": "1", FLAG: value}
        r = subprocess.run([sys.executable, "-c", _BUILD, str(tmp_path / "in.pkl"), str(tmp_path / name) + ".pkl",
                            ",".join(BLOCKS)], env=env, cwd=root, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = pd.read_pickle(tmp_path / f"{name}.pkl")
    assert list(out["old"].columns) == list(out["new"].columns)
    assert len(out["old"].columns) > 250
    for c in out["old"].columns[4:]:
        np.testing.assert_array_equal(out["old"][c].to_numpy(float), out["new"][c].to_numpy(float), err_msg=c)


# ---------------------------------------------------------------------------
# D3: a run not finished
# ---------------------------------------------------------------------------

def _chase_history():
    """Two early 11-runner chases, 2 lengths between each: at 20f (0.75 lb a length) the ninth and tenth, who beat 20%
    and 10% of the field, are beaten 12 and 13.5 lb: a pulled-up run reads 12.75. Then ZED second, and out of luck."""
    rows = []
    for r in range(2):
        rows += [_row(f"e{r}", f"2025-01-0{r + 1}", f"e{r}_{p}", p, 2 * (p - 1), 11, **CHASE) for p in range(1, 12)]
    for h, ends in {"PU": "tailed off when pulled up 3 out", "FELL": "fell 4 out", "BOTH": "fell, remounted, pulled up",
                    "LAST": None}.items():
        for k in range(3):
            bad = k > 0
            rid = f"{h}{k}"
            finished = not bad or ends is None
            rows += [_row(rid, f"2025-03-0{k + 1}", h, (3 if bad else 2) if finished else np.nan,
                          (30 if bad else 1) if finished else None, 3, comment=ends if bad else "kept on", **CHASE),
                     _row(rid, f"2025-03-0{k + 1}", f"w{h}", 1, 0, 3, **CHASE),
                     _row(rid, f"2025-03-0{k + 1}", f"x{h}", 2 if bad else 3, 4, 3,
                          comment="refused to settle, pulled up quickly after the line", **CHASE)]
    rows += [_row("today", "2025-04-01", h, n=5, **CHASE) for h in ("PU", "FELL", "BOTH", "LAST", "xPU")]
    return pd.DataFrame(rows)


def test_d3_only_a_non_finisher_with_the_words_is_pulled_up(reach):
    d = _chase_history()
    assert set(d.horse_name[form_windows.pulled_up(d)]) == {"PU"}
    void = pd.DataFrame([_row("v", "2025-01-01", "a", comment="pulled up"), _row("v", "2025-01-01", "b")])
    assert not form_windows.pulled_up(void).any()          # a race with no result says nothing


def test_d3_the_form_windows(reach, monkeypatch):
    d = _chase_history()
    old = form_windows.add_form_windows(d)[0]
    assert np.isnan(_at(old, "today", "PU").fw_lbs_l1) and _at(old, "today", "PU").fw_lbs_m3 == 0.75
    monkeypatch.setenv(FLAG, "1224")
    new = form_windows.add_form_windows(d)[0]
    assert _at(new, "today", "PU").fw_lbs_l1 == pytest.approx(12.75)
    assert _at(new, "today", "PU").fw_lbs_m3 == pytest.approx((0.75 + 12.75 * 2) / 3)
    # race mean of 0, 1.5 ... 15 lb is 7.5: the ninth and tenth read -4.5 and -6
    assert _at(new, "today", "PU").fw_lbsc_l1 == pytest.approx(-5.25)
    for h in ("FELL", "BOTH"):
        assert np.isnan(_at(new, "today", h).fw_lbs_l1)      # a fall is no reading, whatever else is said
    assert _at(new, "today", "LAST").fw_lbs_l1 == pytest.approx(20.0)
    assert _at(new, "today", "xPU").fw_lbs_l1 == pytest.approx(3.0)      # a finisher keeps its own
    same = [c for c in FW if not c.startswith(("fw_lbs", "fw_perf"))]
    pd.testing.assert_frame_equal(old[same], new[same], check_exact=True)
    # no level where the code has too few such runs before FIT_UNTIL: left unknown
    monkeypatch.setattr(form_windows, "MIN_POOR_RUNS", 5)
    assert np.isnan(_at(form_windows.add_form_windows(d)[0], "today", "PU").fw_lbs_l1)


def test_d3_the_variants_the_rating_and_hrbs_pounds(reach, monkeypatch):
    d = _chase_history()
    d["race_type"] = d["race_type"].where(d.raceid != "x", "")
    monkeypatch.setenv(FLAG, "1130")
    f0, n0, h0 = form_variants.build(d), nbl_rating.build(d), hrb_machine.build(d)
    monkeypatch.setenv(FLAG, "1224")
    f1, n1, h1 = form_variants.build(d), nbl_rating.build(d), hrb_machine.build(d)
    assert np.isnan(_at(f0, "today", "PU").fv_lbc_l1) and np.isnan(_at(h0, "today", "PU").hm_lbs_l1)
    assert _at(f1, "today", "PU").fv_lbc_l1 == pytest.approx(17.0)               # beaten 16 and 18 lengths
    assert _at(f1, "today", "PU").fv_lbpf_l1 == pytest.approx(17.0 / 20)
    assert _at(f1, "today", "PU").fv_lblog_l1 == pytest.approx((np.log(17) + np.log(19)) / 2)
    assert _at(h1, "today", "PU").hm_lbs_l1 == pytest.approx(12.75)
    # the review's toy: pulled up twice read better than last twice, because the runs vanished
    assert _at(n0, "today", "PU").nb_m3 > _at(n0, "today", "LAST").nb_m3 + 0.3
    assert np.isnan(_at(n0, "today", "PU").nb_l1)
    assert _at(n1, "today", "PU").nb_l1 == pytest.approx(-5.25 / 8)               # s(n) 8: too few to fit; class at par
    assert _at(n1, "today", "PU").nb_m3 < _at(n0, "today", "PU").nb_m3
    assert np.isnan(_at(n1, "today", "FELL").nb_l1)
    # the position-0 readings already said it: untouched
    for c in ("fv_nfp0_l1", "fv_nfp_e3"):
        pd.testing.assert_series_equal(f0[c], f1[c], check_exact=True)
    pd.testing.assert_series_equal(h0["hm_nonfin_l5"], h1["hm_nonfin_l5"], check_exact=True)


def test_d3_the_trend_leaves_the_last_run_out_of_its_base(on):
    rows = []
    for k, lb in enumerate((8, 4, 2)):
        rows += [_row(f"r{k}", f"2025-03-0{k + 1}", "Z", 2, lb), _row(f"r{k}", f"2025-03-0{k + 1}", f"w{k}", 1, 0)]
    rows += [_row("t", "2025-04-01", "Z"), _row("t", "2025-04-01", "w0")]
    o = nbl_rating.build(pd.DataFrame(rows))
    z = _at(o, "t", "Z")
    assert z.nb_trend == pytest.approx(z.nb_l1 - (z.nb_l2 + z.nb_l3) / 2) and z.nb_trend > 0
    assert np.isnan(_at(o, "t", "w0").nb_trend)              # one figure held: no trend, not a level one


# ---------------------------------------------------------------------------
# D6: weight for age
# ---------------------------------------------------------------------------

def _hcap(ages, ors, wts, **k):
    return pd.DataFrame([_row("w", "2025-06-01", f"h{i}", n=len(ages), official_rating=o, pounds=w, horse_age=a, **k)
                         for i, (a, o, w) in enumerate(zip(ages, ors, wts))])


def _wvm(d):
    return handicap_angles.build(d)["hca_wt_vs_mark"].tolist()


def test_d6_the_mark_is_read_within_the_age_group(monkeypatch):
    ors = [70, 68, 66, 64]
    three_old = _hcap([3, 3, 3, 7], ors, [122, 120, 118, 124])             # an 8 lb allowance for the three-year-olds
    one_young = _hcap([3, 5, 6, 7], ors, [122, 128, 126, 124])
    monkeypatch.setenv(FLAG, "1130")
    assert _wvm(three_old) == [0, 0, 0, 8] and _wvm(one_young) == [-8, 0, 0, 0]
    monkeypatch.setenv(FLAG, "1224")
    np.testing.assert_array_equal(_wvm(three_old), [0, 0, 0, np.nan])
    np.testing.assert_array_equal(_wvm(one_young), [np.nan, 0, 0, 0])
    # a 6 lb penalty beside level older horses, and one within the three-year-olds, both still read 6
    assert _wvm(_hcap([3, 3, 3, 5, 5, 5], [70, 69, 68, 70, 69, 68], [128, 121, 120, 130, 135, 128])) == [6, 0, 0, 0, 6, 0]
    # a four-year-old is an older horse on the Flat, its own group over jumps
    ages, w = [4, 4, 6, 6], [130, 128, 126, 124]
    assert _wvm(_hcap(ages, ors, w)) == [0, 0, 0, 0]
    over_jumps = [126, 124, 126, 124]
    assert _wvm(_hcap(ages, ors, over_jumps, **HURDLE)) == [0, 0, 0, 0]
    # the claim is still put back (FA-02)
    d = _hcap([5, 6, 7], [70, 68, 66], [123, 128, 126])
    d["jockeys_claim"] = [7, 0, 0]
    assert _wvm(d) == [0, 0, 0]


def test_d6_a_tie_goes_to_the_level_not_the_penalty(monkeypatch):
    # two on 6 lb penalties, one of them the top rated, two on their marks
    d = _hcap([5, 5, 5, 5], [70, 68, 66, 64], [136, 134, 126, 124])
    monkeypatch.setenv(FLAG, "1130")
    assert _wvm(d) == [0, 0, -6, -6]
    monkeypatch.setenv(FLAG, "1224")
    assert _wvm(d) == [6, 6, 0, 0]
    # two of an age group, one on a 6 lb penalty: 6 and 0, not 3 and -3
    assert _wvm(_hcap([3, 3, 5, 5, 5], [70, 68, 66, 64, 62], [128, 120, 126, 124, 122])) == [6, 0, 0, 0, 0]
    # three runners on three values: the middle one, as at 1130
    assert _wvm(_hcap([5, 5, 5], [70, 68, 66], [130, 131, 132])) == [-3, 0, 3]


def test_d6_the_age_is_read_only_at_1224(monkeypatch):
    monkeypatch.setenv(FLAG, "1130")
    assert "horse_age" not in handicap_angles.READS
    monkeypatch.setenv(FLAG, "1224")
    assert "horse_age" in handicap_angles.READS
    d = _hcap([3, 5, 6, 7], [70, 68, 66, 64], [122, 128, 126, 124])
    out, _ = blocks.attach_as_trained(d, ["handicap_angles"], card=np.ones(len(d), bool))
    np.testing.assert_array_equal(out["hca_wt_vs_mark"], [np.nan, 0, 0, 0])


# ---------------------------------------------------------------------------
# D11: marks and figures within the Flat with the all-weather, or within jumps
# ---------------------------------------------------------------------------

def _switcher():
    """ZED: Flat off 63 (won), all-weather off 68, hurdles off 125 (won), then the Flat today off 70."""
    rows = [_row("a", "2025-02-01", "ZED", 1, 0, official_rating=63), _row("a", "2025-02-01", "p", 2, 4, official_rating=66),
            _row("b", "2025-03-01", "ZED", 2, 2, official_rating=68, surface_type="Polytrack"),
            _row("b", "2025-03-01", "p", 1, 0, official_rating=72, surface_type="Polytrack"),
            _row("c", "2025-04-01", "ZED", 1, 0, official_rating=125, **HURDLE),
            _row("c", "2025-04-01", "q", 2, 4, official_rating=130, **HURDLE),
            _row("t", "2025-05-01", "ZED", official_rating=70), _row("t", "2025-05-01", "q", official_rating=100),
            _row("t", "2025-05-01", "n", official_rating=61)]
    return pd.DataFrame(rows)


def test_d11_the_marks_of_todays_pool(monkeypatch):
    d = _switcher()
    monkeypatch.setenv(FLAG, "1130")
    hm, hc, pl = (_at(b.build(d), "t", "ZED") for b in (hrb_machine, handicap_angles, placement))
    assert (hm.hm_or_chg_lr, hm.hm_or_chg_lw, hm.hm_topor_l1, hm.hm_winor_l1) == (-55, -55, 130, 125)
    assert (hc.hca_mark_vs_last_win, hc.hca_wins_off_higher_mark) == (-55, 1)
    assert (pl.pl_mark_d1, pl.pl_mark_d3) == (-55, -55)
    monkeypatch.setenv(FLAG, "1224")
    hm, hc, pl = (b.build(d) for b in (hrb_machine, handicap_angles, placement))
    z = _at(hm, "t", "ZED")
    assert (z.hm_or_chg_lr, z.hm_or_chg_lw, z.hm_topor_l1, z.hm_winor_l1) == (2, 7, 72, 72)
    assert z.hm_won_l1 == 1 and z.hm_runs == 3                       # the last run itself is still the hurdle win
    z = _at(hc, "t", "ZED")
    assert (z.hca_mark_vs_last_win, z.hca_wins_off_higher_mark, z.hca_mark_unchanged_after_win) == (7, 0, 0)
    assert z.hca_lr_won == 1 and z.hca_days_since_lr == 30
    z = _at(pl, "t", "ZED")
    assert (z.pl_mark_d1, z.pl_mark_d3) == (2, 2)
    # q's only run was over hurdles: nothing to set its Flat mark against
    for out, cols in ((hm, ["hm_or_chg_lr", "hm_or_chg_lw", "hm_topor_l1"]), (pl, ["pl_mark_d1", "pl_mark_d3"]),
                      (hc, ["hca_mark_vs_last_win", "hca_mark_unchanged_after_win"])):
        assert _at(out, "t", "q")[cols].isna().all()


def test_d11_placement_reads_the_last_rated_runs(on):
    d = pd.DataFrame([_row(f"r{k}", f"2025-02-0{k + 1}", h, k + 1, 1, official_rating=o)
                      for h in ("Z", "y") for k, o in enumerate((80, 74, 0, 72))] +
                     [_row("t", "2025-03-01", "Z", official_rating=70)])
    z = _at(placement.build(d), "t", "Z")
    assert (z.pl_mark_d1, z.pl_mark_d3) == (-2, -10)                  # the unrated run is stepped over


def test_d11_the_figures_against_todays_mark(monkeypatch):
    d = _switcher()
    lpl = 0.75                                                         # 20 furlongs
    monkeypatch.delenv(FLAG, raising=False)
    assert _at(form_windows.add_form_windows(d)[0], "t", "ZED").fw_perf_l1_vs_or == 125 + 4 * lpl - 70
    monkeypatch.setenv(FLAG, "1224")
    z = _at(form_windows.add_form_windows(d)[0], "t", "ZED")
    flat, aw = 63 + 4 * lpl, 68 - 2 * lpl
    assert z.fw_perf_l1_vs_or == pytest.approx(aw - 70)
    assert z.fw_perf_w5_vs_or == pytest.approx((5 * aw + 4 * flat) / 9 - 70)
    assert z.fw_perf_car_vs_or == pytest.approx((aw + flat) / 2 - 70)
    assert z.fw_perf_l1 == 125 + 4 * lpl                               # the plain window is over every run, as named
    assert np.isnan(_at(form_windows.add_form_windows(d)[0], "t", "q").fw_perf_l1_vs_or)


def test_d11_future_form_compares_a_rivals_runs_in_one_pool(monkeypatch):
    # ZED and rivals A and B off 60 on the Flat; A next runs 105 over hurdles, B next on the Flat and improves 6 lb
    rows = [_row("a", "2025-02-01", h, p, lb, 3) for h, p, lb in (("ZED", 1, 0), ("A", 2, 0), ("B", 3, 0))]
    rows += [_row("h", "2025-02-10", "A", 2, 0, official_rating=105, **HURDLE),
             _row("h", "2025-02-10", "k", 1, 0, official_rating=105, **HURDLE),
             _row("f", "2025-02-11", "B", 2, 0, official_rating=66), _row("f", "2025-02-11", "m", 1, 0),
             _row("t", "2025-03-01", "ZED"), _row("t", "2025-03-01", "m")]
    d = pd.DataFrame(rows)
    monkeypatch.setenv(FLAG, "1130")
    a = _at(future_form.build(d), "t", "ZED")
    monkeypatch.setenv(FLAG, "1224")
    b = _at(future_form.build(d), "t", "ZED")
    assert a.ff_l1_n1_perf == pytest.approx((45 + 6) / (2 + 5))
    assert b.ff_l1_n1_perf == pytest.approx(6 / (1 + 5))
    assert b.ff_l1_n1_adj == pytest.approx(a.ff_l1_n1_adj - a.ff_l1_n1_perf + b.ff_l1_n1_perf)
    same = [c for c in future_form.FEATURES if not c.endswith(("_perf", "_adj"))]
    assert a[same].astype(float).equals(b[same].astype(float))         # the wins, chances and positions of both count


# ---------------------------------------------------------------------------
# D12: the class ladder
# ---------------------------------------------------------------------------

def test_d12_pattern_races_and_irish_races_have_a_level(reach):
    fit = [("Class 1", 40000.0, "Grade 1"), ("Class 2", 12000.0, ""), ("Class 4", 6000.0, ""), ("Class 6", 3000.0, "")]
    rows = [_row(f"f{i}", "2025-01-05", f"f{i}", 1, 0, race_class=c, prize_money=p, major=m)
            for i, (c, p, m) in enumerate(fit)]
    cases = {  # name: (race_class, major, race_name, prize) -> level
        "g1": (("Class 1", "Group 1", "", 9e4), 10), "g2": (("Class 1", None, "July Stakes (Group 2)", 9e4), 9),
        "grade3": (("Irish", "Grade 3", "", 3e4), 8), "listed": (("Class 1", "", "Panoramic Hurdle (Listed)", 2e4), 7),
        "card": (("Grade 2", np.nan, "", 9e4), 9), "one": (("Class 1", "", "Heritage Handicap", 5e4), 6.5),
        "two": (("Class 2", "", "Racing 2 Day Handicap", 2e4), 6), "bare": (("4", "", "", 5e3), 4),
        "name": (("Class 5", "", "Watch Group 1 Racing Here Handicap", 5e3), 3),
        "irish": (("Irish", "", "Maiden", 6000.0), 4), "blank": ((np.nan, "", "Maiden", 6000.0), 4),
        # tenths 87 (level 4) and 94 (level 6) are held: tenth 90 reads three sevenths of the way
        "between": (("Irish", "", "", np.expm1(9.0)), 4 + 2 * 3 / 7),
        "rich": (("Irish", "", "", 9e5), 10), "poor": (("Irish", "", "", 100.0), 2),
        "no prize": (("Irish", "", "", np.nan), np.nan), "hurdle": (("Irish", "", "", 6000.0), np.nan)}
    for k, ((c, m, name, p), _) in cases.items():
        rows.append(_row(k, "2025-03-01", k, race_class=c, major=m, race_name=name, prize_money=p,
                         **(HURDLE if k == "hurdle" else {})))
    d = pd.DataFrame(rows)
    race = pd.factorize(d.raceid)[0]
    lvl = dict(zip(d.raceid, hrb_machine.class_ladder(d, race, np.log1p(d.prize_money.to_numpy(float)))))
    for k, (_, want) in cases.items():
        assert lvl[k] == pytest.approx(want, nan_ok=True), k


def test_d12_the_class_columns_read_the_ladder(reach, monkeypatch):
    rows = [_row(f"b{c}", "2025-01-03", f"b{c}", 1, 0, race_class=f"Class {c}", prize_money=p)
            for c, p in ((4, 6000.0), (5, 4000.0))]
    rows += [_row("i", "2025-02-10", "Z", 1, 0, race_class="Irish", prize_money=6000.0),
             _row("g", "2025-02-20", "Z", 2, 1, race_class="Class 1", major="Group 3"),
             _row("t", "2025-03-01", "Z", race_class="Irish", prize_money=4000.0)]
    d = pd.DataFrame(rows)
    monkeypatch.setenv(FLAG, "1130")
    z = _at(hrb_machine.build(d), "t", "Z")
    assert z.hm_cls_l1 == 7 and z.hm_cls_m3 == 7 and np.isnan(z.hm_cls_move)
    monkeypatch.setenv(FLAG, "1224")
    z = _at(hrb_machine.build(d), "t", "Z")
    assert z.hm_cls_l1 == 8 and z.hm_cls_m3 == 6 and z.hm_cls_move == 3 - 8
    assert np.isnan(z.hm_h_win_cls)                                    # no run at today's level


# ---------------------------------------------------------------------------
# D14: the Kalman rating
# ---------------------------------------------------------------------------

def test_d14_a_pulled_up_run_is_a_bad_run_and_a_fall_no_reading(monkeypatch):
    rows = []
    for h, pos, lb, words in (("BEATEN", 2, 40, None), ("PU", np.nan, None, "pulled up"), ("FELL", np.nan, None, "fell")):
        for k in range(4):
            rows += [_row(f"{h}{k}", f"2025-0{k + 1}-01", h, pos, lb, official_rating=120, comment=words, **CHASE),
                     _row(f"{h}{k}", f"2025-0{k + 1}-01", f"w{h}", 1, 0, official_rating=120, **CHASE)]
        rows.append(_row("t", "2025-05-01", h, official_rating=120, **CHASE))
    d = pd.DataFrame(rows).drop(columns="median_or").assign(median_or=120.0)
    monkeypatch.setenv(FLAG, "1130")
    o = kalman.build(d)
    assert _at(o, "t", "PU").kr_rating == 120 and _at(o, "t", "PU").kr_n == 4          # the fault: four runs to its mark
    beaten = _at(o, "t", "BEATEN").kr_rating
    assert beaten < 105                                                                  # 40 lengths read at the 20 lb floor
    monkeypatch.setenv(FLAG, "1224")
    o = kalman.build(d)
    assert _at(o, "t", "BEATEN").kr_rating == beaten == _at(o, "t", "PU").kr_rating
    fell = _at(o, "t", "FELL")
    assert fell.kr_rating == 120 and fell.kr_n == 0 and fell.kr_sd > 10.0              # no reading, only time passed


def test_d14_an_unrated_horse_is_not_in_the_starting_median(monkeypatch):
    d = pd.DataFrame([_row("a", "2025-02-01", f"h{i}", i + 1, i, 4, official_rating=o, median_or=30.0)
                      for i, o in enumerate((0, 0, 60, 80))] + [_row("t", "2025-03-01", "h0", official_rating=0, median_or=0)])
    monkeypatch.setenv(FLAG, "1130")
    assert kalman.build(d)["kr_rating"].iloc[0] == 30
    monkeypatch.setenv(FLAG, "1224")
    o = kalman.build(d)
    assert o["kr_rating"].iloc[:4].tolist() == [70, 70, 70, 70]
    assert _at(o, "t", "h0").kr_rating > 70                             # won: its figure is on the rated runners' median


def test_d11_the_kalman_rating_has_a_state_a_pool(reach, monkeypatch):
    rows = [_row(f"j{i}", "2025-01-05", f"j{i}", 1, 0, official_rating=o, **HURDLE) for i, o in enumerate((100, 110, 120))]
    rows += [_row("a", "2025-02-01", "ZED", 1, 0), _row("a", "2025-02-01", "p", 2, 3),
             _row("b", "2025-02-15", "ZED", 1, 0, official_rating=66), _row("b", "2025-02-15", "p", 2, 3),
             _row("m", "2025-03-01", "ZED", 2, 5, official_rating=0, median_or=0, race_type="Maiden Hurdle"),
             _row("m", "2025-03-01", "q", 1, 0, official_rating=0, median_or=0, race_type="Maiden Hurdle"),
             _row("h", "2025-04-01", "r", 1, 0, official_rating=105, **HURDLE), _row("h", "2025-04-01", "ZED", 2, 1, official_rating=105, **HURDLE),
             _row("f", "2025-05-01", "ZED"), _row("f", "2025-05-01", "p")]
    d = pd.DataFrame(rows)
    monkeypatch.setenv(FLAG, "1130")
    assert _at(kalman.build(d), "m", "ZED").kr_rating < 70              # the Flat rating carried over hurdles
    monkeypatch.setenv(FLAG, "1224")
    o = kalman.build(d)
    z = _at(o, "m", "ZED")
    assert z.kr_rating == 110 and z.kr_n == 0                           # no rated runner: the usual jumps rating
    assert _at(o, "h", "ZED").kr_n == 0                                 # nor any figure in that race
    z = _at(o, "f", "ZED")
    assert 60 < z.kr_rating < 70 and z.kr_n == 2                        # back on the Flat: the two Flat wins


# ---------------------------------------------------------------------------
# at 1224: earlier days only, the card as the table, no row-order effect, no name moved
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def frames():
    mp = pytest.MonkeyPatch()
    mp.setenv(FLAG, "1224")
    for mod in (form_windows, kalman, hrb_machine):
        mp.setattr(mod, "FIT_UNTIL", "2025-02-01")
    mp.setattr(form_windows, "MIN_POOR_RUNS", 2)
    mp.setattr(kalman, "MIN_RATED", 2)
    mp.setattr(hrb_machine, "MIN_BAND_RACES", 1)
    base = _switching_history()
    assert form_windows.pulled_up(base).sum() > 5
    card = SH._blanked(base)
    today = card["race_date"] == SH.FLIP_DAY
    card.loc[today, "pounds"] += card.loc[today, "jockeys_claim"]        # the card prints the weight before the claim
    card[CARD_ROW] = np.where(today, 1.0, np.nan)
    runs = {"base": base, "scrambled": SH._scrambled(base, np.random.default_rng(5)), "blanked": SH._blanked(base),
            "shuffled": base.sample(frac=1.0, random_state=3).reset_index(drop=True)}
    out = {}
    for k, f in runs.items():
        e, cols = blocks.attach(CustomMetricsEngine().calculate_all(f), BLOCKS)
        out[k] = e.set_index(KEY)[FW + cols].sort_index()
    e = CustomMetricsEngine().calculate_all(card)
    e, cols = blocks.attach_as_trained(e, BLOCKS, card=(e["race_date"] == SH.FLIP_DAY).to_numpy())
    out["card"] = e.set_index(KEY)[FW + cols].sort_index()
    monkey_off = pytest.MonkeyPatch()
    monkey_off.setenv(FLAG, "1130")
    e, _ = blocks.attach(CustomMetricsEngine().calculate_all(base), BLOCKS)
    out["at1130"] = e.set_index(KEY)[FW + cols].sort_index()
    monkey_off.undo()
    yield out
    mp.undo()


@pytest.mark.parametrize("change", ["scrambled", "blanked", "card"])
def test_a_days_own_results_move_none_of_its_features_at_1224(change, frames):
    a, b = frames["base"], frames[change]
    day = a.index.get_level_values("race_date") == SH.FLIP_DAY
    assert day.sum() > 10
    pd.testing.assert_frame_equal(a[day], b[day], check_exact=False, rtol=0, atol=SH.LEAK_ATOL)


def test_every_repair_moves_something_and_nothing_else_moves(frames):
    a, b = frames["at1130"], frames["base"]
    moved = {c for c in a.columns if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=1e-12,
                                                     equal_nan=True)}
    want = {c for c in a.columns
            if c.startswith(("fw_lbs", "fv_lb", "nb_", "kr_", "hm_lbs_", "hm_cls_", "hm_h_win_cls", "hm_h_plc_cls"))
            or (c.startswith("fw_perf") and c.endswith("_vs_or"))
            or (c.startswith("ff_") and c.endswith(("_perf", "_adj")))}
    want |= {"hm_topor_l1", "hm_winor_l1", "hm_or_chg_lr", "hm_or_chg_lw", "pl_mark_d1", "pl_mark_d3",
             "pl_tr_mark_drop_s", "hca_wt_vs_mark", "hca_mark_unchanged_after_win", "hca_penalty_edge_lbs",
             "hca_mark_vs_last_win", "hca_wins_off_higher_mark"}
    # placement's records of a yard and a campaign stage are the people group's (D8), under the same switch
    theirs = {c for c in placement.FEATURES if c == "pl_cycle_s" or c.startswith("pl_tr_")}
    assert moved <= want | theirs, sorted(moved - want - theirs)
    rare = {"hca_mark_unchanged_after_win", "hca_penalty_edge_lbs"}      # a win off the same mark is rare here
    assert want - moved <= rare, sorted(want - moved - rare)


def test_the_row_order_does_not_matter_at_1224(frames):
    one_run = ~frames["base"].index.droplevel(["track", "race_time"]).duplicated(keep=False)      # no horse twice a day
    twice = set(frames["base"].index.get_level_values("horse_name")[~one_run])
    keep = ~frames["base"].index.get_level_values("horse_name").isin(twice)
    own = [c for c in frames["base"].columns if c.startswith(("fw_", "fv_", "hca_"))]
    assert keep.sum() > 50
    pd.testing.assert_frame_equal(frames["base"].loc[keep, own], frames["shuffled"].loc[keep, own], check_exact=False,
                                  rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", BLOCKS)
def test_reads_names_every_column_the_block_reads_at_1224(name, on, reach):
    mod = blocks.load(name)
    frame = CustomMetricsEngine().calculate_all(_switching_history())
    full, narrow = mod.build(frame.copy()), mod.build(frame[list(dict.fromkeys(mod.READS))].copy())
    for c in mod.FEATURES:
        np.testing.assert_array_equal(full[c].to_numpy(float), narrow[c].to_numpy(float), err_msg=c)

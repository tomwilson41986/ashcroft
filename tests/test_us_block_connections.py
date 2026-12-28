"""us/blocks/connections.py (trainer, jockey, owner, pair and trainer-at-track A-E) on hand-built, labelled FIXTURES:
every row below is invented to exercise one rule; none is market, race or results data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us import feature_cache as FC
from us import starters as S
from us.blocks import connections as C
from us.blocks_usdata import AE_K

TRACK = "Fixture Downs"


# ----------------------------------------------------------------------------------------------------------- fixtures

def usdata() -> pd.DataFrame:
    """FIXTURE US_Data clean rows. Its last day is 2016-03-03; 2015-02-10 and 2016-02-20 are days it holds no row."""
    tr = {"alpha": "T One", "bravo": "T Two", "charlie": "T One"}
    jk = {"alpha": "J One", "bravo": "J Two", "charlie": "J Two"}
    own = {"alpha": "O One", "bravo": "O Two", "charlie": "O One"}
    races = [("2015-01-05", {"alpha": (1, .5), "bravo": (0, .3), "charlie": (0, .2)}),
             ("2016-02-15", {"alpha": (0, .4), "bravo": (1, .35), "charlie": (0, .25)}),
             ("2016-03-01", {"alpha": (1, .5), "bravo": (0, .3), "charlie": (0, .2)}),
             ("2016-03-02", {"alpha": (0, .5), "bravo": (1, .3), "charlie": (0, .2)}),
             ("2016-03-03", {"alpha": (0, .5), "bravo": (0, .3), "charlie": (1, .2)})]
    rows = []
    for day, res in races:
        for h, (won, p) in res.items():
            rows.append({"date": day, "race_key": f"{day}|1", "horse_norm": h, "birth_year": 2012,
                         "trainer": tr[h], "jockey": jk[h] if day != "2016-02-15" or h != "bravo" else "J One",
                         "owner": own[h], "sire": "s", "won": float(won), "p_norm": p, "odds_prob": p,
                         "purse_usd": 20000.0})
    u = pd.DataFrame(rows)
    u.loc[(u["date"] == "2016-02-15") & (u["horse_norm"] == "charlie"), "trainer"] = "William L. Aylor jr."
    u["birth_year"] = u["birth_year"].astype("Int64")
    return u


def starters() -> pd.DataFrame:
    """FIXTURE starter table (COLUMN_SPEC columns only): six Betfair races at Fixture Downs."""
    card = {  # day -> horse -> (hrn_trainer, hrn_jockey) as us.form_history.person writes them; None = not on a card
        "2015-02-10": {"alpha": ("t one", "j one"), "bravo": ("t two", "j two"), "charlie": ("t one", "j two")},
        "2016-02-20": {"alpha": ("t one", "j one"), "bravo": ("t two", "j two"), "charlie": ("t one", "j two")},
        "2016-03-02": {"alpha": ("t one", "j one"), "bravo": ("t three", "j two"), "charlie": None},
        "2016-03-03": {"alpha": ("t one", "j one"), "bravo": ("t three", "j two"), "charlie": None,
                       "echo": ("william l. aylor, jr.", "j two")},
        "2016-03-04": {"alpha": ("t one", "j one"), "bravo": ("t three", "j two"), "charlie": None},
        "2016-03-15": {"alpha": ("t one", "j one"), "bravo": ("t three", "j two"), "charlie": None},
    }
    bsp = {"2015-02-10": (2.0, 4.0, 4.0, 9.0), "2016-02-20": (3.0, 3.0, 3.0, 9.0)}
    winner = {"2015-02-10": "alpha", "2016-02-20": "charlie", "2016-03-02": "bravo", "2016-03-03": "charlie",
              "2016-03-04": "alpha", "2016-03-15": "bravo"}
    rows, mid = [], 2000
    for day, horses in card.items():
        mid += 1
        for i, (h, c) in enumerate(horses.items()):
            rows.append({"market_id": mid, "selection_id": 10 + i, "meeting_date": day, "off_uk": f"{day} 20:00",
                         "track": TRACK, "race_no": 1.0, "horse": h.title(), "horse_norm": h, "distance_m": 1207.0,
                         "race_type": "Clm", "race_family": "claiming",
                         "hrn_trainer": c[0] if c else None, "hrn_jockey": c[1] if c else None,
                         "bsp": bsp.get(day, (2.0, 4.0, 4.0, 9.0))[i], "won": float(h == winner[day])})
    s = pd.DataFrame(rows)
    S.check_spec(s)
    return s


@pytest.fixture
def feats():
    s = starters()
    f = C.features(S.pre_off_view(s), s, usdata())
    return s, f


def _row(s, f, day, horse):
    m = ((s["meeting_date"] == day) & (s["horse_norm"] == horse)).to_numpy()
    return f[m].iloc[0]


# -------------------------------------------------------------------------------------------------------- the block

def test_the_block_is_registered_and_meets_the_interface():
    m = FC.load_block("connections")
    FC.validate_block(m)
    assert m.PREFIX == "cn_" and len(m.COLUMNS) == 10 and m.SOURCES == ("usdata",)
    assert not set(m.COLUMNS) & {"ud_tr_ae", "ud_jk_ae"}


def test_person_key_matches_hrn_and_usdata_spellings():
    k = C.person_key(pd.Series(["william l. aylor, jr.", "William L. Aylor jr.", "  ", None, "Russell E Davis III"]))
    assert k[0] == k[1] == "william l aylor jr" and pd.isna(k[2]) and pd.isna(k[3])
    assert k[4] == C.person_key(pd.Series(["Russell E. Davis III"]))[0]


def test_hand_computed_values_for_alpha_on_2016_03_02(feats):
    s, f = feats
    r = _row(s, f, "2016-03-02", "alpha")
    # trainer t one, 2016-02-01 to 2016-03-01: US_Data 02-15 alpha -.4, 03-01 alpha +.5, charlie -.2; Betfair
    # 02-20 (a day US_Data holds no row) alpha 0 - 1/3, charlie 1 - 1/3
    tr = -.4 + .5 - .2 - 1 / 3 + 2 / 3
    assert r["cn_tr_ae30"] == pytest.approx(tr / (5 + AE_K))
    assert r["cn_tr_n30"] == pytest.approx(np.log1p(5))
    # trainer at Fixture Downs, 365 days: Betfair 02-20 only (2015-02-10 is outside the window)
    assert r["cn_trk_ae365"] == pytest.approx((1 / 3) / (2 + AE_K))
    assert r["cn_trk_n365"] == pytest.approx(np.log1p(2))
    # owner o one (alpha's last US_Data row): 02-15 alpha -.4, charlie -.25; 03-01 alpha +.5, charlie -.2
    assert r["cn_ow_ae30"] == pytest.approx(-.35 / (4 + AE_K))
    assert r["cn_ow_ae365"] == pytest.approx(-.35 / (4 + AE_K))
    # pair t one|j one: 02-15 alpha -.4, 03-01 alpha +.5, Betfair 02-20 alpha -1/3
    assert r["cn_tj_ae365"] == pytest.approx((-.4 + .5 - 1 / 3) / (3 + AE_K))
    # jockey j one: 02-15 alpha -.4, bravo +.65; 03-01 alpha +.5; Betfair 02-20 alpha -1/3
    assert r["cn_jk_ae30"] == pytest.approx((-.4 + .65 + .5 - 1 / 3) / (4 + AE_K))
    assert r["cn_tr_change"] == 0.0 and r["cn_jk_change"] == 0.0


def test_card_trainer_first_else_the_last_run_and_the_change_flag(feats):
    s, f = feats
    b = _row(s, f, "2016-03-02", "bravo")
    assert b["cn_tr_change"] == 1.0 and b["cn_src_trainer"] == "card"
    assert b["cn_tr_n30"] == pytest.approx(np.log1p(0)) and b["cn_tr_ae30"] == 0.0   # t three: known, no runs held
    c = _row(s, f, "2016-03-02", "charlie")
    assert c["cn_src_trainer"] == "last_run" and np.isnan(c["cn_tr_change"])
    assert c["cn_tr_ae30"] == _row(s, f, "2016-03-02", "alpha")["cn_tr_ae30"]           # t one from 03-01


def test_hrn_and_usdata_spellings_of_one_trainer_meet(feats):
    s, f = feats
    e = _row(s, f, "2016-03-03", "echo")
    assert e["cn_tr_n30"] == pytest.approx(np.log1p(1))                                 # charlie, 2016-02-15
    assert e["cn_tr_ae30"] == pytest.approx(-.25 / (1 + AE_K))
    assert np.isnan(e["cn_tr_change"]) and np.isnan(e["cn_ow_ae30"])                    # no earlier run held


def test_missing_stays_nan_before_a_full_window_and_after_usdata_goes_stale(feats):
    s, f = feats
    early = f[(s["meeting_date"] == "2015-02-10").to_numpy()]                          # 36 days into US_Data
    assert early[["cn_tj_ae365", "cn_ow_ae365", "cn_trk_ae365", "cn_trk_n365"]].isna().all().all()
    assert early[["cn_tr_ae30", "cn_tr_n30", "cn_jk_ae30"]].isna().all().all()        # 30 days with no run held
    late = _row(s, f, "2016-03-15", "alpha")
    assert np.isnan(late["cn_ow_ae30"]) and np.isnan(late["cn_ow_ae365"]) and not late["cn_owner_valid"]
    assert np.isfinite(late["cn_tr_ae30"]) and np.isfinite(late["cn_trk_ae365"])
    assert _row(s, f, "2016-03-04", "alpha")["cn_owner_valid"]                           # one day after: not stale


def test_betfair_rows_count_for_trainers_only_on_days_usdata_holds_none(feats):
    s, f = feats
    # 2016-03-15, t one, 2016-02-14 to 2016-03-14: US_Data 02-15, 03-01, 03-02, 03-03 alpha and charlie runs, plus
    # Betfair 02-20 only (03-02, 03-03 and 03-04 Betfair rows: 03-02/03 are US_Data days; 03-04 has no trainer known
    # for charlie and alpha's card says t one, so it counts)
    u = usdata()
    u["k"] = C.person_key(u["trainer"])
    w = u[(u["k"] == "t one") & (u["date"] >= "2016-02-14") & (u["date"] <= "2016-03-14")]
    tot = float((w["won"] - w["p_norm"]).sum()) + (-1 / 3 + 2 / 3) + (1 - 0.5)          # 02-20 pair, 03-04 alpha won
    r = _row(s, f, "2016-03-15", "alpha")
    assert r["cn_tr_ae30"] == pytest.approx(tot / (len(w) + 3 + AE_K))


def test_run_block_and_the_generic_leak_check():
    s, u = starters(), usdata()
    ctx = FC.make_ctx(s, {"usdata": u})
    mod = FC.load_block("connections")
    FC.validate_block(mod)
    out = FC.run_block(mod, s, ctx)
    assert list(out.columns) == FC.KEYS + C.COLUMNS and len(out) == len(s)
    rep = FC.leak_check("connections", s, ["2016-03-02", "2016-03-03"], ctx)
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0 and rep["2016-03-03"]["moved_after"] > 0


def test_the_leak_check_on_the_spine_fixture():
    from tests.test_us_starters import SLUG, drf, hrn, targets
    from tests.test_us_starters import TRACK as T2
    from tests.test_us_starters import usdata as spine_usdata
    s, _ = S.build(targets(), hrn(), spine_usdata(), drf(), track_map={T2.lower(): SLUG}, code_map={T2: "FXD"},
                   canon={}, bands=[])
    u = spine_usdata().assign(owner="o")
    rep = FC.leak_check("connections", s, ["2016-03-02", "2016-03-03"], FC.make_ctx(s, {"usdata": u}))
    assert rep["pass"], rep
    assert rep["2016-03-02"]["moved_after"] > 0


def test_a_same_day_read_would_be_caught(monkeypatch):
    """The check is not vacuous for this block: reading US_Data on the day itself (<= in place of <) fails it."""
    s, u = starters(), usdata()
    orig = C._asof

    def leaky(t, on, right, cols):
        return orig(t.assign(**{on: t[on] + pd.Timedelta(days=1)}), on, right, cols).set_axis(t["_i"])

    monkeypatch.setattr(C, "_asof", leaky)
    rep = FC.leak_check(C, s, ["2016-03-02", "2016-03-03"], FC.make_ctx(s, {"usdata": u}))
    assert not rep["pass"]


def test_the_matrix_carries_the_block(tmp_path):
    from sources.common import Store
    s = starters()
    m, rep = FC.build_matrix(s, ["connections"], {"usdata": usdata()}, store=Store(root=tmp_path))
    assert rep["block_columns"]["connections"] == C.COLUMNS and rep["matrix"]["duplicate_keys"] == 0
    assert set(C.COLUMNS) <= set(m.columns)


def test_coverage_counts_by_year(feats):
    s, f = feats
    rep = C.coverage(s, f)
    assert rep["rows"] == len(s) and set(rep["by_year"]) == {"2015", "2016"}
    assert rep["by_year"]["2015"]["share_non_null"]["cn_tj_ae365"] == 0.0

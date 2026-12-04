"""us/model.py: the early-market features and the early trade's accounting.

Format fixtures only; no figure here is data."""
import numpy as np
import pandas as pd
import pytest

from us import config
from us.model import EARLY_FORBIDDEN, early_features, early_trade


def _frame():
    return pd.DataFrame({"market_id": [1, 1, 1, 2, 2], "selection_id": [1, 2, 3, 1, 2],
                         "morningwap": [2.0, 4.0, np.nan, 3.0, 1.5], "morningtradedvol": [10, 5, 0, 8, 20],
                         "h_mean3_lp": [-1.0, -1.5, -2.0, -1.2, -0.5]})


def test_the_morning_chance_is_normalised_over_the_runners_priced_in_the_morning():
    d, feats = early_features(_frame())
    assert d.loc[0, "e_p"] == pytest.approx((1 / 2) / (1 / 2 + 1 / 4))
    assert np.isnan(d.loc[2, "e_p"]) and d.loc[0, "e_share"] == pytest.approx(2 / 3)
    assert not EARLY_FORBIDDEN & set(feats) and "ppwap" in EARLY_FORBIDDEN


def test_the_early_trade_backs_and_lays_at_the_morning_price():
    r = pd.DataFrame({"market_id": range(60), "selection_id": 1, "year": 2026, "morningwap": 4.0, "bsp": 5.0,
                      "won": [1] + [0] * 59, "morningtradedvol": 10.0, "p_m0": 0.30, "p_m1": 0.10})
    out = early_trade(r)
    b = out["m0_t00"]["back"]                     # 0.30 > 1/4: every runner backed at 4.0
    assert b["bets"] == 60 and b["roi_pct"] == pytest.approx(100 * ((3 * (1 - config.COMMISSION_US)) - 59) / 60, abs=0.01)
    assert b["clv_pct"] == pytest.approx(100 * (4 / 5 - 1))
    lay = out["m1_t00"]["lay"]                    # 0.10 < 1/4: every runner laid at 4.0
    assert lay["bets"] == 60 and lay["roi_pct"] == pytest.approx(100 * (59 * (1 - config.COMMISSION_US) - 3) / 60, abs=0.01)


def test_the_score_charges_the_us_rate_and_leaves_au_as_it_was(monkeypatch):
    """us.model.score wraps au.model.score: the value-at-the-BSP block is charged at us.config.COMMISSION_US while
    the call runs, and au/model.py's own constant is back afterwards (au/ is never edited)."""
    import au.model as aum
    import us.model as usm
    before = aum.COMMISSION
    monkeypatch.setattr(usm, "_au_score", lambda res: {"rate_inside": aum.COMMISSION})
    out = usm.score(pd.DataFrame())
    assert out["rate_inside"] == config.COMMISSION_US and out["value_at_bsp_commission"] == config.COMMISSION_US
    assert aum.COMMISSION == before

    def boom(res):
        raise RuntimeError("fixture failure")
    monkeypatch.setattr(usm, "_au_score", boom)
    with pytest.raises(RuntimeError):
        usm.score(pd.DataFrame())
    assert aum.COMMISSION == before                                 # put back when the score fails too


def test_the_stored_prices_keep_their_columns_and_gain_the_scorecards():
    from us.model import OOS_COLUMNS
    was = ["market_id", "selection_id", "meeting_date", "off_uk", "track", "horse", "bsp", "won", "p_norm",
           "p_m0", "p_m1", "p_m2"]
    assert OOS_COLUMNS[:len(was)] == was                       # additive: what was stored before is stored as before
    assert OOS_COLUMNS[len(was):] == ["race_family", "field", "h_n", "h_days", "pp_vol"]
    assert len(set(OOS_COLUMNS)) == len(OOS_COLUMNS)


def test_the_scorecard_columns_are_never_features_of_the_fit():
    from au.features import FORBIDDEN
    src = open(__import__("us.model").model.__file__).read()
    assert "pp_vol" in FORBIDDEN                               # today's money stays out of every feature list
    assert src.count("OOS_COLUMNS") == 2                       # defined once, read once: where the prices are stored


def test_every_run_reports_the_name_clashes_and_the_us_leak_check_and_stores_its_category_lists(tmp_path, monkeypatch, capsys):
    """us/model.py main on a fixture table with the fit stubbed out (no model is fitted here): the report carries
    the same-day name clash count over the whole table and the scramble-a-day check, and the run writes the track
    and family lists behind its codes beside the report (US review items 18 and 21)."""
    import json

    import sources.common as common
    from tests.test_us_leakcheck import CLASH_DAY, PLAIN_DAY, targets
    from us import model

    t = targets()
    t.loc[t.index[:3], "bsp"] = np.nan                                  # non-runners: in the table, not modelled
    t.to_parquet(tmp_path / "t.parquet")
    real = common.Store
    monkeypatch.setattr(common, "Store", lambda *a, **k: real(root=tmp_path / "store"))
    monkeypatch.setattr(model, "walk_forward", lambda d, feats, years, rounds: d.assign(p_model=0.2, year=2026))
    monkeypatch.setattr(model, "score", lambda r: {"stub": True})
    rc = model.main(["--targets", str(tmp_path / "t.parquet"), "--years", "2026-2026", "--leak-days",
                     f"{CLASH_DAY},{PLAIN_DAY}", "--out-key", "us/model_report.json"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["same_day_name_clashes"]["targets_table"]["clash_rows"] == 1
    assert rep["same_day_name_clashes"]["targets_table"]["rows"] == len(t)
    assert rep["same_day_name_clashes"]["rows_with_a_bsp"]["rows"] == len(t) - 3
    assert rep["leak_check_us"][PLAIN_DAY]["nothing_moved"] is True
    assert rep["leak_check_us"][CLASH_DAY]["rows_moved_unexplained"] == 0 and not rep["leak_check_us"][CLASH_DAY]["nothing_moved"]
    cats = json.loads((tmp_path / "store" / "us" / "model_report_categories.json").read_text())
    assert cats["categories"]["track_code"] == ["Fixture Downs", "Philadelphia", "Sample Park"]
    assert cats["code_columns"]["track_code"] == "track"
    # the same run with the later row given its own history: nothing moves on the clash day
    rc = model.main(["--targets", str(tmp_path / "t.parquet"), "--years", "2026-2026", "--leak-days", CLASH_DAY,
                     "--split-name-clashes", "--categories", "us/model_report_categories.json"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["leak_check_us"][CLASH_DAY]["nothing_moved"] is True
    assert rep["features_built"] == {"split_name_clashes": True, "frozen_categories": True,
                                     "rows_given_their_own_history": 1, "values_not_in_the_stored_lists": {}}

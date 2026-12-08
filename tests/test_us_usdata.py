"""us/us_data.py (the trust rules and census) and us/blocks_usdata.py (the point-in-time block), on hand-built,
labelled fixtures: every row below is invented to exercise one rule, none is market or race data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us import blocks_usdata as B
from us import us_data as U

ROOT = Path(__file__).resolve().parent.parent


def raw_row(**kw) -> dict:
    """One FIXTURE row in US_Data's layout, every field a string as read_raw gives it."""
    r = {c: None for c in U.COLUMNS}
    r.update({"raceType": "G", "raceTypeDetail": "FLT", "distance": "1206.0", "purse": "20000", "purseCurrency": "USD",
              "trackGoing": "0.0", "country": "US", "age": "4.0", "gender": "M", "sire": "Fixture Sire",
              "dam": "Fixture Dam", "owner": "Fixture Owner", "Date": "2016-03-01", "jockey_name": "Fixture Jockey",
              "trainer_name": "Fixture Trainer", "Runs": "1.0", "NumberofRunners": "3", "Win": "0.0",
              "Odds_winprob": "0.3", "BirthYear": "2012.0", "Date_original": "2016-03-01", "xWR": "0.1"})
    r.update({k: (None if v is None else str(v)) for k, v in kw.items()})
    return r


def race(date, names, positions, odds=None, n=None, purse="20000", **kw) -> list[dict]:
    n = n if n is not None else len(names)
    odds = odds or ["0.3"] * len(names)
    return [raw_row(Date=date, name=a, finalPosition=f"{p}.0", Odds_winprob=o, NumberofRunners=str(n), purse=purse,
                    **kw) for a, p, o in zip(names, positions, odds)]


def frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=U.COLUMNS)


# ------------------------------------------------------------------------------------------------------- the cleaner

def test_rows_dropped_by_rule_and_counted():
    rows = race("2016-03-01", ["Alpha", "Bravo", "Charlie"], [1, 2, 3])
    rows += [rows[0].copy()]                                                   # an exact duplicate
    rows += [raw_row(name="Hurdler", raceTypeDetail="HRD", finalPosition="1.0", purse="9", distance="3000")]
    rows += [raw_row(name="Euro", purseCurrency="EUR", finalPosition="1.0", purse="8")]
    rows += [raw_row(name="Blank Currency", purseCurrency=None, finalPosition="1.0", purse="7")]
    rows += [raw_row(name="7", finalPosition="1.0", purse="6")]                 # a program number in the name column
    rows += [raw_row(name="Bad Date", Date="2016-13-45", finalPosition="1.0", purse="5")]
    t, c = U.clean(frame(rows))
    assert c["rows_in"] == 9 and c["rows_out"] == 3 and c["rows_check"]
    assert c["dropped"]["exact duplicate row"] == 1
    assert c["dropped"]["raceTypeDetail not FLT"] == 1
    assert c["dropped"]["purseCurrency not USD (EUR or blank)"] == 2
    assert c["dropped"]["name a bare number (a program number)"] == 1
    assert c["dropped"]["Date not a valid YYYY-MM-DD"] == 1
    assert set(t["horse_norm"]) == {"alpha", "bravo", "charlie"}
    for gone in ("xWR", "xWM", "%RB2", "DateDiff", "Win"):
        assert gone not in t.columns and gone in c["columns_dropped"]


def test_trust_rules_win_placeholder_and_full_order():
    rows = race("2016-03-01", ["A1", "A2", "A3", "A4"], [1, 2, 4, 4])         # two rows at field size: placeholders
    rows += race("2016-03-01", ["B1", "B2", "B3"], [1, 1, 3], purse="30000")  # two winners: no trusted win
    rows += race("2016-03-01", ["C1", "C2", "C3"], [1, 3, 2], purse="40000")  # a full order
    rows += race("2016-03-01", ["D1", "D2"], [1, 2], n=3, purse="50000")      # group 2, field 3: size fails
    rows += race("2016-03-01", ["E1", "E2", "E3"], [0, 1, 5], purse="60000")  # 0 and above the field: unknown
    t, c = U.clean(frame(rows))
    by = t.set_index("horse_norm")
    assert by.loc["a1", "won"] == 1 and by.loc["a2", "won"] == 0 and by.loc["a3", "won"] == 0
    assert by.loc["a2", "fin_pos_trusted"] == 2 and np.isnan(by.loc["a3", "fin_pos_trusted"])
    assert np.isnan(by.loc["a4", "fin_pos_trusted"]) and not by.loc["a1", "race_order_full"]
    assert by.loc[["b1", "b2", "b3"], "won"].isna().all()
    assert by.loc[["c1", "c2", "c3"], "race_order_full"].all() and by.loc["c3", "fin_pos_trusted"] == 2
    assert not by.loc["d1", "race_size_ok"] and by.loc[["d1", "d2"], "won"].isna().all()
    assert by.loc[["d1", "d2"], "fin_pos_trusted"].isna().all()
    assert np.isnan(by.loc["e1", "fin_pos_trusted"]) and np.isnan(by.loc["e3", "fin_pos_trusted"])
    assert not by.loc["e2", "race_order_full"] and by.loc["e2", "won"] == 1
    assert c["races"] == {"total": 5, "race_size_ok": 4, "trusted_one_winner": 3, "full_order": 1}
    assert c["rows_trust"]["placeholder_rows"] == 2


def test_odds_inf_dropped_and_p_norm_only_where_every_runner_has_one():
    rows = race("2016-03-01", ["P1", "P2"], [1, 2], odds=["0.6", "0.6"], n=2)
    rows += race("2016-03-01", ["Q1", "Q2"], [1, 2], odds=["inf", "0.5"], n=2, purse="1")
    t, c = U.clean(frame(rows))
    by = t.set_index("horse_norm")
    assert by.loc["p1", "p_norm"] == pytest.approx(0.5) and by.loc["p2", "p_norm"] == pytest.approx(0.5)
    assert np.isnan(by.loc["q1", "odds_prob"]) and by.loc["q2", "odds_prob"] == pytest.approx(0.5)
    assert by.loc[["q1", "q2"], "p_norm"].isna().all()
    assert c["odds_prob"]["infinite"] == 1


def test_names_and_purses_normalised():
    rows = race("2016-03-01", ["Air Alaska (Pa", "Casts Tasha (IRE)", "Plain"], [1, 2, 3], purse="$1,500")
    t, _ = U.clean(frame(rows))
    assert set(t["horse_norm"]) == {"airalaska", "caststasha", "plain"}
    assert (t["purse_usd"] == 1500).all() and t["race_key"].nunique() == 1


def test_read_raw_refuses_another_layout(tmp_path):
    p = tmp_path / "other.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit):
        U.read_raw(p)


# --------------------------------------------------------------------------------------------------------- the block

def _history() -> pd.DataFrame:
    """A FIXTURE history: the first day 2015-01-01 opens the valid window on 2016-01-01."""
    rows = race("2015-01-01", ["Opener", "Other"], [1, 2], n=2, purse="1")
    rows += race("2016-01-10", ["Horse", "Rival", "Third"], [1, 2, 3], odds=["0.5", "0.3", "0.2"],
                 purse="10000", trainer_name="T One", sire="S One")
    rows += race("2016-02-10", ["Horse", "Rival", "Third"], [2, 1, 3], odds=["0.4", "0.4", "0.2"],
                 purse="20000", trainer_name="T One", sire="S One")
    rows += race("2016-03-10", ["Horse", "Rival", "Third"], [3, 3, 3], odds=["0.2", "0.3", "0.5"],
                 purse="40000", trainer_name="T One", sire="S One")               # placeholders: no trusted win
    rows += race("2016-04-10", ["Horse", "Rival", "Third"], [1, 2, 3], odds=["0.6", "0.2", "0.2"],
                 purse="5000", trainer_name="T Two", sire="S One")                 # the target's own day
    rows += race("2017-06-01", ["Late One", "Late Two"], [1, 2], n=2, purse="2")   # the file's last day
    return U.clean(frame(rows))[0]


def _targets(dates, name="horse") -> pd.DataFrame:
    return pd.DataFrame({"market_id": [f"m{i}" for i in range(len(dates))], "selection_id": range(len(dates)),
                         "meeting_date": dates, "horse_norm": name, "won": 0.0})


def test_block_values_from_earlier_rows_only():
    h = _history()
    f = B.features(h, _targets(["2016-04-10"])).iloc[0]
    assert f["ud_runs"] == pytest.approx(np.log1p(3))                 # three earlier runs; the day's own row not read
    assert f["ud_wins"] == pytest.approx(np.log1p(1))                 # 10 Jan won; 10 Mar untrusted
    from us.form_features import PRIOR_K, PRIOR_WIN
    assert f["ud_wr"] == pytest.approx((1 + PRIOR_K * PRIOR_WIN) / (2 + PRIOR_K))
    assert f["ud_days"] == pytest.approx(np.log1p(31))
    assert f["ud_odds3"] == pytest.approx((0.5 + 0.4 + 0.2) / 3)
    assert f["ud_purse_chg"] == pytest.approx(np.log(40000 / 20000))   # the move into the last run, not into today
    assert f["ud_debut"] == 0 and f["ud_sire_ae"] == 0                 # three runs held: past the early runs
    # the trainer of the last run held (T One), not today's (T Two): its known rows 10 Jan and 10 Feb
    tr = h[(h["trainer"] == "T One") & h["won"].notna() & h["p_norm"].notna()]
    assert f["ud_tr_ae"] == pytest.approx((tr["won"] - tr["p_norm"]).sum() / (len(tr) + B.AE_K))


def test_trainer_window_is_365_days_and_sire_early_runs():
    h = _history()
    # 2017-01-10 is 366 days after 2016-01-10: that race leaves the trainer's window; 10 Feb stays
    f = B.features(h, _targets(["2017-01-10"])).iloc[0]
    tr = h[(h["trainer"] == "T One") & (h["date"] == "2016-02-10")]
    assert f["ud_tr_ae"] == pytest.approx((tr["won"] - tr["p_norm"]).sum() / (len(tr) + B.AE_K))
    # a runner with one earlier run held gets its sire's early-run A-E from rows before its day
    g = B.features(h, _targets(["2016-02-10"], "rival")).iloc[0]
    s1 = h[(h["sire"] == "S One") & (h["date"] < "2016-02-10")]
    assert g["ud_sire_ae"] == pytest.approx((s1["won"] - s1["p_norm"]).sum() / (len(s1) + B.AE_K))


def test_debut_unknown_horse_and_the_valid_window():
    h = _history()
    f = B.features(h, _targets(["2016-04-10", "2015-06-01", "2017-08-01"], "newcomer"))
    assert f.iloc[0]["ud_debut"] == 1 and f.iloc[0]["ud_runs"] == 0 and not f.iloc[0]["ud_held"]
    assert f.iloc[0][B.COLS].notna().all()
    assert f.iloc[1][B.COLS].isna().all() and not f.iloc[1]["ud_valid"]           # inside the warm-up year
    assert f.iloc[2][B.COLS].isna().all() and f.iloc[2]["ud_stale_days"] > 0      # after the file's last day + 1


def test_no_lookahead_same_day_and_later_rows_never_move_a_feature():
    """The no-lookahead test: every row dated on or after D changed (and some removed, and an invented later run
    added) leaves the features of D exactly as they were."""
    h = _history()
    t = _targets(["2016-03-10", "2016-04-10", "2016-04-11"])
    base = B.features(h, t)
    for d in ("2016-03-10", "2016-04-10"):
        late = h["date"] >= d
        g = h.copy()
        g.loc[late, "won"] = 1 - g.loc[late, "won"].fillna(0)
        g.loc[late, "p_norm"] = 0.01
        g.loc[late, "odds_prob"] = 0.9
        g.loc[late, "purse_usd"] = 1.0
        g.loc[late, "trainer"] = "Someone Else"
        g = pd.concat([g[~late | (g.index % 2 == 0)], g[g["horse_norm"] == "horse"].assign(date="2016-05-01")])
        new = B.features(g, t)
        on = (t["meeting_date"] == d).to_numpy()
        assert np.allclose(base.loc[on, B.COLS].to_numpy(float), new.loc[on, B.COLS].to_numpy(float), equal_nan=True)
    rep = B.leak_check(h, t, ["2016-03-10", "2016-04-10"])
    assert rep["pass"] and all(rep[d]["moved_on_day"] == 0 for d in ("2016-03-10", "2016-04-10"))


def test_join_report_counts_same_day_and_win_agreement():
    h = _history()
    t = _targets(["2016-04-10", "2016-04-11"])
    t.loc[0, "won"] = 1.0
    rep = B.join_report(h, t, B.features(h, t))
    assert rep["match_same_day"] == 1 and rep["match_day_before"] == 1 and rep["match_day_before_not_same_day"] == 1
    assert rep["trusted_win_vs_target"] == {"rows_both_known": 1, "agree": 1, "share": 1.0}


def test_block_has_at_most_ten_columns():
    assert len(B.COLS) <= 10 and all(c.startswith("ud_") for c in B.COLS)


# ------------------------------------------------------------------------------------------------------ the workflow

def test_ingest_workflow_is_dispatch_only_and_takes_the_link_from_a_secret():
    import yaml
    text = (ROOT / ".github" / "workflows" / "us-data-ingest.yml").read_text()
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"}
    assert "url" not in (on["workflow_dispatch"] or {}).get("inputs", {})   # a dispatch's inputs are public
    assert "${{ secrets.US_DATA_URL }}" in text
    assert "drive.google.com/file/d/" not in text and "id=" not in text
    runs = "\n".join(str(s.get("run", "")) for j in wf["jobs"].values() for s in j["steps"])
    assert "${{ inputs.url }}" not in runs and "github.event.inputs.url" not in runs      # passed by env, not inlined
    assert "BETFAIR" not in text

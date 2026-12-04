"""us/gate.py: the deflated-Sharpe gate with every US trial counted. Every P&L series and ledger line below is a
hand-built test fixture: none is a result, and no figure from this file is used anywhere."""

import json

import pytest

from research.overfit import DSR_THRESHOLD, MIN_OBS
from us import gate

# fixture: 30 days, +1.2 and -0.8 in turn: a small mean (0.2 a day) against a daily swing of 1
WEAK_30_DAYS = [1.2, -0.8] * 15
# fixture: 30 days, 5.5 and 4.5 in turn: never a losing day
STRONG_30_DAYS = [5.5, 4.5] * 15


def test_the_count_is_the_ledgers_us_rules_plus_the_150_contest_variants(tmp_path):
    led = tmp_path / "ledger.jsonl"                                # fixture ledger
    led.write_text("\n".join(json.dumps(x) for x in [
        {"kind": "preregistration", "tag": "us-a", "sport": "horse_racing", "n_rules": 7},
        {"kind": "result", "tag": "us-a", "sport": "horse_racing"},
        {"kind": "preregistration", "tag": "us-b", "sport": "horse_racing", "n_rules": 1},
        {"kind": "result", "tag": "us-b", "sport": "horse_racing", "n_rules": 20},     # a run that scored more cells
        {"kind": "preregistration", "tag": "uk-c", "sport": "horse_racing", "n_rules": 500},
        {"kind": "preregistration", "tag": "us-d", "sport": "horse_racing"}]) + "\n")
    t = gate.us_trials(led)
    assert t["by_tag"] == {"us-a": 7, "us-b": 21} and t["ledger_rules"] == 28
    assert gate.CONTEST_RULE_VARIANTS == 4 + len(range(0, 41, 2)) + 6 * 4 * 5 + 5 == 150
    assert t["n_trials"] == 28 + 150
    assert gate.us_trials(led, extra_trials=3)["n_trials"] == 28 + 150 + 3
    with pytest.raises(ValueError):
        gate.us_trials(led, extra_trials=-1)
    led.write_text("not json\n")
    with pytest.raises(ValueError):
        gate.us_trials(led)


def test_the_real_ledger_counts_every_us_registration():
    t = gate.us_trials()
    for tag in ("us-picks-bsp-1202", "us-bsp-model-1202", "us-bsp-m2-hrn-1202", "us-b2l-stream-1203", "us-lay-bsp-1204"):
        assert t["by_tag"].get(tag, 0) >= 1, tag
    assert t["n_trials"] >= 7 + 16 + 1 + 6 + 1 + gate.CONTEST_RULE_VARIANTS


def test_a_small_mean_over_30_days_fails_at_the_current_count():
    g = gate.gate(WEAK_30_DAYS)
    assert g["days"] == 30 and g["mean_daily_pnl"] == pytest.approx(0.2)
    assert g["passed"] is False and g["dsr"] < gate.DSR_PASS and g["sharpe_daily"] < g["sharpe_needed"]
    assert g["n_trials"] == g["trials"]["n_trials"] >= 150 and "below" in g["reason"]


def test_an_obviously_strong_series_passes():
    g = gate.gate(STRONG_30_DAYS)
    assert g["passed"] is True and g["dsr"] >= gate.DSR_PASS and g["reason"] == ""


def test_fewer_than_30_days_never_passes_and_the_bar_is_overfits():
    g = gate.gate(STRONG_30_DAYS[:MIN_OBS - 1])
    assert g["passed"] is False and g["dsr"] is None and "fewer than" in g["reason"]
    assert gate.DSR_PASS == DSR_THRESHOLD and g["min_days"] == MIN_OBS
    assert gate.gate({"2026-01-01": 1.0})["days"] == 1             # a day -> P&L mapping is read too


def test_more_trials_raise_the_bar():
    a, b = gate.gate(WEAK_30_DAYS), gate.gate(WEAK_30_DAYS, extra_trials=5000)
    assert b["n_trials"] == a["n_trials"] + 5000 and b["sharpe_needed"] > a["sharpe_needed"] and b["dsr"] < a["dsr"]

"""predict_bfsp_today's serving checks (audit MS-3, MS-4, BF-3; 24 Nov 2026): toy frames and a toy booster only.

They say what on the card the model will read wrongly, in the log, a JSON sidecar and the job summary; they never
change a value or a price."""
import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import predict_bfsp_today as P


def _toy_booster(tmp_path, xz=False):
    """A tiny booster on two features: `w` never missing in training, `m` with NaNs (a missing direction)."""
    rng = np.random.default_rng(0)
    n = 400
    w = rng.uniform(105, 170, n)
    m = rng.uniform(0, 10, n)
    m[::5] = np.nan
    y = (w - 140) / 10 + np.nan_to_num(m, nan=5.0) / 5 + rng.normal(0, 0.1, n)
    b = lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 4, "min_data_in_leaf": 5},
                  lgb.Dataset(pd.DataFrame({"w": w, "m": m}), y), num_boost_round=20)
    path = tmp_path / "toy.lgb"
    b.save_model(str(path))
    if xz:
        import lzma
        with lzma.open(str(path) + ".xz", "wt") as f:
            f.write(path.read_text())
        return P._read_booster(str(path) + ".xz")
    return P._read_booster(str(path))


@pytest.mark.parametrize("xz", [False, True])
def test_the_booster_profile_names_features_without_a_missing_direction(tmp_path, xz):
    b = _toy_booster(tmp_path, xz)
    prof = b.serving_profile
    assert prof["never_missing"] == ["w"]
    lo, hi = prof["ranges"]["w"]
    assert 105 <= lo < 106 and 169 < hi <= 170
    assert P.model_profile(b) == prof


def test_the_checks_count_what_the_model_reads_wrongly_and_change_nothing(tmp_path):
    b = _toy_booster(tmp_path)
    card = pd.DataFrame({"w": [120.0, np.nan, 200.0], "m": [1.0, np.nan, 2.0], "e": [np.nan] * 3,
                         "track": ["Ascot", "Newtrack", None], "track_cat": [0, -1, -1]})
    before = card.copy()
    fresh = {"gap_days": 8, "last_result_day": "2026-11-16", "runners_in_gap": 1, "runners": 3}
    out = P.serving_checks(card, ["w", "m", "e", "track_cat", "gone"], b, missing=["gone"], freshness=fresh)
    pd.testing.assert_frame_equal(card, before)                      # nothing in the frame is changed
    assert out["missing_features"] == ["gone"] and out["all_nan_features"] == ["e"]
    assert out["unseen_categories"] == {"track_cat": {"Newtrack": 1, "<missing>": 1}}
    assert out["nan_in_never_missing"] == {"w": 1}                   # m holds a missing direction: not counted
    assert out["out_of_range"] == {"w": 1}
    flags = " | ".join(out["flags"])
    for word in ("not built", "NaN for every runner", "outside the vocabulary", "read as 0.0", "14 and 30-day"):
        assert word in flags
    assert "out of range" not in flags                               # counted, never flagged


def test_a_clean_card_flags_nothing(tmp_path):
    b = _toy_booster(tmp_path)
    card = pd.DataFrame({"w": [120.0, 130.0], "m": [np.nan, 2.0]})
    out = P.serving_checks(card, ["w", "m"], b, missing=[], freshness={"gap_days": 1})
    assert out["flags"] == [] and out["nan_in_never_missing"] == {} and out["profile_read"]


def test_the_checks_are_logged_written_and_summarised(tmp_path, caplog):
    checks = {"flags": ["1 served features not built (priced as missing): gone"], "missing_features": ["gone"]}
    side, summ = tmp_path / "d" / "checks.json", tmp_path / "summary.md"
    with caplog.at_level(logging.INFO, logger=P.log.name):
        P.report_serving_checks(checks, "2026-11-24", str(side), str(summ))
    doc = json.loads(side.read_text())
    assert doc["target_date"] == "2026-11-24" and doc["missing_features"] == ["gone"]
    assert "not built" in summ.read_text()
    line = next(r.message for r in caplog.records if r.message.startswith("SERVING CHECKS "))
    assert json.loads(line[len("SERVING CHECKS "):])["flags"] == checks["flags"]
    assert any(r.levelno == logging.ERROR and "not built" in r.message for r in caplog.records)
    P.report_serving_checks(checks, "2026-11-24", str(tmp_path / "x" / "\0bad"))   # never raises


def test_the_gap_message_names_the_short_calendar_windows(caplog):
    hist = pd.Series(pd.to_datetime(["2026-11-16"]))
    with caplog.at_level(logging.INFO, logger=P.log.name):
        P.results_freshness(hist, pd.Timestamp("2026-11-24").date())
    assert any("14 and 30-day window" in r.message for r in caplog.records if r.levelno == logging.WARNING)


# --- the review's serving fixes (the owner, 17 Dec 2026) -------------------------------------------------------------

def test_a_nan_the_trees_would_read_as_a_value_never_seen_takes_its_races_median(tmp_path):
    b = _toy_booster(tmp_path)                                       # w: never missing, range 105-170 (0.0 outside)
    card = pd.DataFrame({"raceid": [1, 1, 1, 2, 2], "w": [120.0, np.nan, 130.0, np.nan, np.nan],
                         "m": [1.0, np.nan, 2.0, 3.0, np.nan]})
    before = card.copy()
    out, filled = P.fill_never_missing(card, b)
    pd.testing.assert_frame_equal(card, before)                      # the caller's frame is not changed
    assert filled == {"w": 3}
    assert out["w"].tolist() == [120.0, 125.0, 130.0, 125.0, 125.0]  # the race's median, else the card's
    assert out["m"].isna().sum() == 2                                # m holds a missing direction: left alone
    clean, none = P.fill_never_missing(before.dropna(subset=["w"]), b)
    assert none == {} and clean["w"].notna().all()


def test_a_nan_is_left_where_zero_is_a_value_the_trees_know(tmp_path):
    b = _toy_booster(tmp_path)
    b.serving_profile = {"never_missing": ["w"], "ranges": {"w": (0.0, 170.0)}}
    card = pd.DataFrame({"raceid": [1, 1], "w": [120.0, np.nan]})
    out, filled = P.fill_never_missing(card, b)
    assert filled == {} and out is card


def test_the_cards_headgear_is_written_as_the_results_table_writes_it():
    from model.card_enrich import HEADGEAR_LEVELS, normalise_headgear
    meta = json.load(open("data/models/bfsp_model_meta.json"))
    assert tuple(meta["categorical_vocab"]["headgear"]) == HEADGEAR_LEVELS      # the default is the served vocabulary
    raw = pd.Series(["CkPcTT", "H+BTT", "BlnkEyeTT", "hood tt", "Blnk", "", None, "CkPc TT", "Unknown", "CkPcXX"])
    out = normalise_headgear(raw)
    assert out.tolist()[:6] == ["CkPc TT", "H+B TT", "Blnk Eye TT", "Hood TT", "Blnk", ""]
    assert pd.isna(out[6]) and out[7] == "CkPc TT"
    assert out[8] == "Unknown" and out[9] == "CkPcXX"                # not all known words: left as it came
    assert set(normalise_headgear(pd.Series(HEADGEAR_LEVELS))) == set(HEADGEAR_LEVELS)   # the table's own: unchanged
    assert normalise_headgear(pd.Series(["CkPcTT"]), ["", "CkPc"]).tolist() == ["CkPcTT"]  # no such level: left


def test_a_day_without_the_miss_memory_is_flagged(tmp_path, monkeypatch):
    """The memory is in the served price from 26 Dec 2026: a day it fails is priced as before, and the alert job is told."""
    path = tmp_path / "checks.json"
    monkeypatch.setenv(P.SERVING_CHECKS_ENV, str(path))
    monkeypatch.setenv("MISS_MEMORY_FILE", "data/models/miss_memory.json")
    without, applied = pd.DataFrame({"predicted_bfsp": [3.0]}), pd.DataFrame({"predicted_bfsp": [3.0], "predicted_bfsp_pre_memory": [3.1]})

    def flags(card, replace):
        monkeypatch.setattr(P, "LAST_SERVING_CHECKS", {"flags": []})
        monkeypatch.setenv("MISS_MEMORY_REPLACE", replace)
        path.unlink(missing_ok=True)
        P._say_memory_missing(card, "2026-12-26")
        return json.loads(path.read_text())["flags"] if path.exists() else []
    assert any("miss memory NOT applied" in f for f in flags(without, "yes"))
    assert flags(applied, "yes") == [] and flags(without, "") == []
    monkeypatch.setattr(P, "LAST_SERVING_CHECKS", None)                  # no checks were made: silent, never an error
    P._say_memory_missing(without, "2026-12-26")

"""us/benter.py: the Benter model-plus-market test. Every race here is a FIXTURE: synthetic runners drawn from a
seeded generator with weights we chose, or a few rows written by hand. None is a real race or a real price."""

import json

import numpy as np
import pandas as pd
import pytest

from us import benter


def synthetic_races(n_races: int, beta: float, alpha: float, seed: int, first_market: int = 1) -> pd.DataFrame:
    """FIXTURE. Races of 5-12 runners; the winner is drawn from p ~ p_bsp^beta * p_model^alpha."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(first_market, first_market + n_races):
        n = int(rng.integers(5, 13))
        pb = rng.dirichlet(np.full(n, 2.0))
        pm = rng.dirichlet(np.full(n, 2.0))
        z = beta * np.log(pb) + alpha * np.log(pm)
        p = np.exp(z - z.max())
        p /= p.sum()
        w = rng.choice(n, p=p)
        for i in range(n):
            rows.append({"market_id": m, "selection_id": i, "p_bsp": pb[i], "p_model": pm[i], "bsp": 1.0 / pb[i],
                         "won": int(i == w)})
    return pd.DataFrame(rows)


SPEC = {"fit": ["2026-01-01", "2026-01-31"], "score": ["2026-02-01", "2026-02-28"], "columns": ["p_bsp", "p_model"],
        "min_score_races": 2500}


def two_folds(alpha: float, n: int = 4000, shuffle: bool = False) -> pd.DataFrame:
    a = synthetic_races(n, 1.0, alpha, seed=11).assign(date="2026-01-15")
    b = synthetic_races(n, 1.0, alpha, seed=12, first_market=n + 1).assign(date="2026-02-15")
    d = pd.concat([a, b], ignore_index=True)
    if shuffle:                                     # the model column dealt at random within each race
        rng = np.random.default_rng(5)
        d["p_model"] = d.groupby("market_id")["p_model"].transform(lambda s: rng.permutation(s.to_numpy()))
    return d


def test_the_fit_recovers_known_weights():
    d = synthetic_races(6000, beta=0.9, alpha=0.4, seed=1)
    f = benter.fit(d, ["p_bsp", "p_model"])
    assert f["races"] == 6000 and f["runners"] == len(d)
    assert abs(f["coef"][0] - 0.9) < 3 * f["se"][0] and abs(f["coef"][0] - 0.9) < 0.06
    assert abs(f["coef"][1] - 0.4) < 3 * f["se"][1] and abs(f["coef"][1] - 0.4) < 0.06
    alone = benter.fit(synthetic_races(6000, beta=1.0, alpha=0.0, seed=2), ["p_bsp"])
    assert abs(alone["coef"][0] - 1.0) < 0.06


def test_the_fit_matches_the_australian_blend_it_generalises():
    from au.model import _fit_blend
    d = synthetic_races(1500, beta=1.0, alpha=0.3, seed=3)
    a, b = _fit_blend(d.rename(columns={"p_bsp": "p_norm"}))
    f = benter.fit(d, ["p_bsp", "p_model"])
    assert abs(f["coef"][0] - a) < 5e-3 and abs(f["coef"][1] - b) < 5e-3


def test_a_real_column_passes_and_a_shuffled_one_does_not():
    good = benter.evaluate(two_folds(alpha=0.4), SPEC)
    assert good["verdict"] == "pass"
    assert good["delta_logloss_per_race"] < 0 and good["ci90"][1] < 0
    assert good["stage_b"]["coef"]["p_model"] > 0.3
    assert good["fit_fold"]["races"] == 4000 and good["score_fold"]["races"] == 4000
    bad = benter.evaluate(two_folds(alpha=0.4, shuffle=True), SPEC)
    assert abs(bad["stage_b"]["coef"]["p_model"]) < 0.05
    assert bad["ci90"][1] >= 0 and bad["delta_logloss_per_race"] > -0.001
    assert bad["verdict"] == "fail"


def test_too_few_scored_races_is_underpowered_whatever_the_numbers():
    r = benter.evaluate(two_folds(alpha=0.4, n=600), SPEC)
    assert r["score_fold"]["races"] == 600 and r["verdict"] == "underpowered"


def test_the_whitelist_rejects_an_outcome_column():
    d = synthetic_races(50, 1.0, 0.2, seed=4).assign(win_pay=3.0, pos=2, speed=0.5)
    for col in ("won", "win_pay", "pos"):
        with pytest.raises(ValueError, match="outcome"):
            benter.fit(d, ["p_bsp", col])
        with pytest.raises(ValueError, match="outcome"):               # even if someone whitelists it
            benter.fit(d, ["p_bsp", col], whitelist=("p_bsp", col))
    with pytest.raises(ValueError, match="whitelist"):
        benter.fit(d, ["p_bsp", "speed"])
    with pytest.raises(ValueError, match="outcome"):
        benter.evaluate(d.assign(date="2026-01-15"), {**SPEC, "columns": ["p_bsp", "won"]})


def test_a_predictions_file_with_a_result_column_is_refused(tmp_path):
    p = tmp_path / "preds.csv"
    p.write_text("date,track,race,horse,p_model,won\n2026-07-15,FL,1,Fixture Horse,0.5,1\n")
    with pytest.raises(ValueError, match="not allowed"):
        benter.load_preds(p)
    held = benter.load_preds()                       # the file in the repository holds the five columns only
    assert tuple(held.columns) == benter.PRED_COLUMNS
    assert not held.duplicated(["date", "track", "race", "horse"]).any()
    assert abs(held.groupby(["date", "track", "race"])["p_model"].sum() - 1).max() < 1e-4


# ---------------------------------------------------------------------------------------------------------- the join
# FIXTURE: two hand-written meetings. 'won' is set on the Betfair side to prove the join never carries it.

def _bf(market, track, race, names, date="2026-07-15", bsp=4.0):
    return [{"market_id": market, "selection_id": market * 100 + i, "horse": n, "track": track,
             "meeting_date": date, "race_no": race, "bsp": bsp, "won": int(i == 0), "ipmin": 1.01}
            for i, n in enumerate(names)]


def _pr(track, race, names, date="2026-07-15"):
    return [{"date": date, "track": track, "race": race, "horse": n, "p_model": 1.0 / len(names)} for n in names]


def _fixture():
    targets = pd.DataFrame(
        _bf(1, "Fixture Park", 1, ["Alpha One", "Bravo's Two", "Charlie Three (IRE)"])
        + _bf(2, "Fixture Park", 2, ["Delta Four", "Echo Five", "Foxtrot Sicks"])
        + _bf(3, "Fixture Park", 3, ["Golf Seven", "Hotel Eight", "India Nine"])
        + _bf(5, "Fixture Park", 5, ["Kilo Eleven", "Lima Twelve"])
        + [{"market_id": 5, "selection_id": 599, "horse": "Mike Thirteen", "track": "Fixture Park",
            "meeting_date": "2026-07-15", "race_no": 5, "bsp": np.nan, "won": 0, "ipmin": np.nan}])
    preds = pd.DataFrame(
        _pr("FIX", 1, ["Alpha One", "Bravos Two", "Charlie Three"])              # whole: punctuation, suffix
        + _pr("FIX", 2, ["Delta Four", "Echo Five", "Foxtrot Six"])              # one name differs by a letter
        + _pr("FIX", 3, ["Golf Seven", "Hotel Eight", "India Nine", "Juliet Ten"])   # a starter Betfair lacks
        + _pr("FIX", 4, ["November", "Oscar"])                                   # no such race on Betfair
        + _pr("FIX", 5, ["Kilo Eleven", "Lima Twelve", "Mike Thirteen"])         # a runner without a BSP
        + _pr("FIX", 1, ["Papa", "Quebec"], date="2026-07-16")                   # no meeting that day
        + _pr("ZZZ", 1, ["Romeo", "Sierra"]))                                    # a code with no Betfair name
    return preds, targets, {"FIX": ["Fixture Park"]}


def test_the_join_keeps_whole_races_and_counts_every_drop():
    preds, targets, tmap = _fixture()
    j, rep = benter.join(preds, targets, tmap)
    assert rep["rows_in"] == 19 and rep["races_in"] == 7
    assert rep["races_joined"] == 1 and rep["rows_joined"] == 3 and set(j["market_id"]) == {1}
    assert rep["rows_dropped"] == {"track not mapped": 2, "meeting not on Betfair that day": 2, "race not found": 2,
                                   "more than one Betfair market for the race": 0, "runner not found": 1,
                                   "name disagrees": 1, "no BSP": 1,
                                   "race incomplete (another runner unmatched)": 7}
    assert rep["rows_in_minus_joined_equals_dropped"] is True
    assert rep["name_disagrees_examples"] == [{"date": "2026-07-15", "track": "FIX", "race": 2,
                                               "drf": "Foxtrot Six", "betfair": "Foxtrot Sicks"}]
    fix = next(r for r in rep["by_track"] if r["drf_code"] == "FIX")
    assert fix["races"] == 6 and fix["races_on_betfair"] == 4 and fix["races_joined_whole"] == 1
    assert rep["names_matched_by_prefix"] == 0
    assert benter._match_names(["longnamecutsh", "other"], ["longnamecutshort", "other"])[:2] == ({1: 1, 0: 0}, [0])
    assert rep["track_suggestions"]["FIX"]["same_day"][0] == {"betfair_track": "Fixture Park", "names": 11}


def test_the_join_never_carries_or_prints_a_result():
    preds, targets, tmap = _fixture()
    j, rep = benter.join(preds, targets, tmap)
    assert not (set(j.columns) & benter.OUTCOME_COLUMNS)
    assert set(benter.join_columns(targets).columns) == set(benter.JOIN_COLUMNS)
    assert not (set(benter.JOIN_COLUMNS) & benter.OUTCOME_COLUMNS)
    text = json.dumps(rep, default=str)
    for word in ('"won"', "win_pay", "ipmin", "logloss"):
        assert word not in text
    # a result moved on the Betfair side changes nothing in the join
    j2, rep2 = benter.join(preds, targets.assign(won=1 - targets["won"]), tmap)
    assert j.equals(j2) and rep == rep2


def test_prepare_takes_the_label_from_betfair_and_drops_races_it_cannot_score():
    rows = pd.DataFrame(
        [{"market_id": 1, "selection_id": i, "date": "2026-07-15", "bsp": b, "p_model": p, "won": w}
         for i, (b, p, w) in enumerate([(2.0, 0.5, 1), (4.0, 0.3, 0), (4.0, 0.2, 0)])]
        + [{"market_id": 2, "selection_id": i, "date": "2026-07-15", "bsp": 3.0, "p_model": 0.5, "won": 1}
           for i in range(2)]                                                     # FIXTURE: a dead heat
        + [{"market_id": 3, "selection_id": i, "date": "2026-07-15", "bsp": 3.0, "p_model": 0.5, "won": 0}
           for i in range(2)])                                                    # FIXTURE: no winner
    d, rep = benter.prepare(rows)
    assert set(d["market_id"]) == {1} and rep["races_in_minus_out_equals_dropped"]
    assert rep["dropped_races"]["dead heat (more than one winner)"] == 1
    assert rep["dropped_races"]["no winner in the Betfair result"] == 1
    assert np.allclose(d["p_bsp"], [0.5, 0.25, 0.25]) and abs(d["p_model"].sum() - 1) < 1e-12


# -------------------------------------------------------------------------------------------------------- the ledger

def test_the_read_needs_its_registration_and_runs_once(tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps({"kind": "result", "tag": "other"}) + "\n")
    with pytest.raises(SystemExit, match="not registered"):
        benter.spec_for_read("fixture-tag", led)
    reg = {"kind": "preregistration", "tag": "fixture-tag", "spec": SPEC}
    led.write_text(json.dumps(reg) + "\n")
    assert benter.spec_for_read("fixture-tag", led) == SPEC
    led.write_text(json.dumps(reg) + "\n" + json.dumps({"kind": "result", "tag": "fixture-tag"}) + "\n")
    with pytest.raises(SystemExit, match="read once"):
        benter.spec_for_read("fixture-tag", led)
    led.write_text(json.dumps({"kind": "preregistration", "tag": "fixture-tag"}) + "\n")
    with pytest.raises(SystemExit, match="no spec"):
        benter.spec_for_read("fixture-tag", led)


def test_on_actions_a_read_needs_a_manual_dispatch_and_a_first_attempt():
    benter.read_guard({})                                                    # off Actions: nothing to check
    on = {"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_RUN_ATTEMPT": "1"}
    benter.read_guard(on)
    with pytest.raises(SystemExit, match="only from workflow_dispatch"):
        benter.read_guard({**on, "GITHUB_EVENT_NAME": "push"})
    with pytest.raises(SystemExit, match="not re-run"):
        benter.read_guard({**on, "GITHUB_RUN_ATTEMPT": "2"})
    with pytest.raises(SystemExit, match="not re-run"):
        benter.read_guard({"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "workflow_dispatch"})


def test_a_pushed_read_stops_before_anything_is_loaded(tmp_path, monkeypatch):
    led = tmp_path / "ledger.jsonl"                                          # a fixture: registered, no result yet
    led.write_text(json.dumps({"kind": "preregistration", "tag": "fixture-tag", "spec": SPEC}) + "\n")
    monkeypatch.setattr(benter, "load_preds", lambda *a, **k: pytest.fail("the read went on to load its inputs"))
    for event, attempt in (("push", "1"), ("workflow_dispatch", "2")):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
        with pytest.raises(SystemExit):
            benter.main(["--read", "--tag", "fixture-tag", "--ledger", str(led), "--targets", "nowhere.parquet"])


def test_the_workflow_reads_only_on_a_dispatch_against_the_tip_ledger():
    from pathlib import Path
    text = (Path(benter.HERE).parent / ".github" / "workflows" / "us-benter.yml").read_text()
    assert "PUSH_MODE" not in text                                           # no committed switch to a read
    assert "github.event_name == 'workflow_dispatch' && inputs.mode || 'join-only'" in text
    read = text[text.index('if [ "$MODE" = "read" ]'):text.index("else")]
    assert '"$EVENT" != "workflow_dispatch"' in read and '"$ATTEMPT" != "1"' in read
    assert "git show FETCH_HEAD:reports/research_ledger.jsonl" in read
    assert read.index("git show FETCH_HEAD") < read.index("python -m us.benter --read")
    assert "--ledger" in read[read.index("python -m us.benter --read"):]


def test_the_track_map_is_one_row_a_pair_with_no_code_left_out():
    m = pd.read_csv(benter.TRACK_MAP, dtype=str, keep_default_na=False, comment="#")
    assert list(m.columns) == ["drf_code", "drf_name", "betfair_track"]
    assert not m.duplicated(["drf_code", "betfair_track"]).any()
    assert set(benter.load_preds()["track"]) <= set(m["drf_code"])


def test_the_workflow_reads_only_and_never_logs_in():
    from pathlib import Path
    text = (Path(benter.HERE).parent / ".github" / "workflows" / "us-benter.yml").read_text()
    assert "claude/us-betfair-model-*" in text and "contents: read" in text
    for word in ("BETFAIR", "APP_KEY", "auto_trade", "us.bettor", "us.stream_record", "self-hosted"):
        assert word not in text

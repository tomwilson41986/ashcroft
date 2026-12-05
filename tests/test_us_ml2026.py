"""us/ml2026.py and us/model.py's date-split read: the morning line beside the BSP on the HRN months held (ledger
us-ml-benter-1205 and us-m2-2026-1205).

Every table here is a FIXTURE made for the code: invented horses, tracks, prices, lines and results (the targets
are tests/test_us_leakcheck.targets; the HRN cards are written below). No figure is data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.test_us_leakcheck import targets
from us import benter, hrn_join, ml2026, model

ROOT = Path(__file__).resolve().parent.parent
TRACKS = {"philadelphia": "parx-racing", "sample park": "fixture-park", "fixture downs": ""}
LINES = ["Even", "3/1", "4/1", "9/1", "19/1"]
SPEC = {"fit": ["2026-02-20", "2026-03-15"], "score": ["2026-03-16", "2026-03-27"], "columns": ["p_bsp", "p_ml"],
        "min_score_races": 5}


@pytest.fixture(autouse=True)
def off_actions(monkeypatch):
    """The fixture reads below run as if off GitHub Actions (us.benter.read_guard stops a read on a push there);
    the tests of the guard set the variables themselves."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)


def cards(t: pd.DataFrame, skip_day: str = "2026-03-01", blank=("2026-03-02", "parx-racing")) -> pd.DataFrame:
    """FIXTURE. An evening HRN card for Philadelphia and Sample Park on every day of ``t`` but ``skip_day``, naming
    the race's five Betfair runners with the lines of LINES in name order. On ``blank`` one runner's line is empty
    (a page that marked a scratch). The table has us.hrn_join.read_entries' columns."""
    rows = []
    for (day, track), g in t.groupby(["meeting_date", "track"]):
        slug = TRACKS[track.lower()]
        if not slug or day == skip_day:
            continue
        for i, (name, line) in enumerate(zip(sorted(g["horse_norm"]), LINES)):
            gone = (day, slug) == tuple(blank) and i == 4
            rows.append({"slug": slug, "race_date": day, "kind": "evening", "race": 1, "program": str(i + 1),
                         "horse": name, "ml_text": "" if gone else line, "scratched": int(gone), "also_eligible": 0})
    return pd.DataFrame(rows)


def _covered(t=None):
    t = targets(clash=False) if t is None else t
    w = ml2026.window(t, "2026-02-20", "2026-03-27", ml2026.JOIN_COLUMNS)
    return t, ml2026.covered(w, hrn_join.declared(cards(t)), TRACKS)


def test_nothing_after_the_last_scored_day_is_loaded():
    t = targets(clash=False)
    w = ml2026.window(t, "2026-02-20", "2026-03-27")
    assert w["meeting_date"].max() == "2026-03-27" and t["meeting_date"].max() == "2026-03-31"
    assert len(w) == 36 * 15
    t.loc[t.index[0], "bsp"] = np.nan                                  # a non-runner is no row of the window
    assert len(ml2026.window(t, "2026-02-20", "2026-03-27")) == 36 * 15 - 1


def test_the_join_reads_no_result_and_counts_every_race_left_out():
    assert "won" not in ml2026.JOIN_COLUMNS and not set(ml2026.JOIN_COLUMNS) & benter.OUTCOME_COLUMNS
    _, (rows, rep) = _covered()
    assert "won" not in rows
    assert rep["races_in"] == 36 * 3 and rep["races_covered"] == 36 * 2 - 3
    assert rep["races_left_out"] == {"track has no HRN slug": 36, "no HRN card for the track-day": 2,
                                     "a runner with a BSP is not on the card": 0,
                                     "a runner without a line (or a race with a listed line missing)": 1}
    assert rep["races_in_minus_covered_equals_left_out"] and rep["duplicate_runners"] == 0
    assert rep["runners_covered"] == 5 * rep["races_covered"] and rows["ml_lp"].notna().all()
    folds = ml2026.by_fold(rows, SPEC)
    assert folds["fit"]["races"] + folds["score"]["races"] == rep["races_covered"]
    assert folds["score"] == {"dates": SPEC["score"], "races": 24, "runners": 120, "track_days": 24,
                              "first_day_held": "2026-03-16", "last_day_held": "2026-03-27"}


def test_a_runner_missing_from_the_card_drops_its_whole_race():
    t = targets(clash=False)
    c = cards(t)
    gone = c[(c["race_date"] == "2026-03-10") & (c["slug"] == "parx-racing")].index[0]
    w = ml2026.window(t, "2026-02-20", "2026-03-27", ml2026.JOIN_COLUMNS)
    rows, rep = ml2026.covered(w, hrn_join.declared(c.drop(index=gone)), TRACKS)
    assert rep["races_left_out"]["a runner with a BSP is not on the card"] == 1
    assert not ((rows["meeting_date"] == "2026-03-10") & (rows["track"] == "Philadelphia")).any()


def test_the_line_is_a_chance_over_the_listed_runners_and_renormalised_over_those_with_a_bsp():
    t, (rows, _) = _covered()
    d, rep = ml2026.prepare(rows.merge(t[["market_id", "selection_id", "won"]], on=["market_id", "selection_id"]))
    assert rep["races_in_minus_out_equals_dropped"] and rep["races_out"] == rep["races_in"]
    g = d[d["market_id"] == d["market_id"].iloc[0]].sort_values("horse_norm")
    inv = np.array([1 / 2, 1 / 4, 1 / 5, 1 / 10, 1 / 20])
    assert np.allclose(g["p_ml"], inv / inv.sum()) and np.allclose(g["p_ml_n"], inv / inv.sum())
    assert np.allclose(d.groupby("market_id")["p_bsp"].sum(), 1) and np.allclose(d.groupby("market_id")["p_ml_n"].sum(), 1)


def test_a_race_without_one_winner_is_dropped_and_counted():
    t, (rows, _) = _covered()
    res = t[["market_id", "selection_id", "won"]].copy()
    first, second = rows["market_id"].unique()[:2]
    res.loc[res["market_id"] == first, "won"] = 0.0
    res.loc[res["market_id"] == second, "won"] = 1.0
    d, rep = ml2026.prepare(rows.merge(res, on=["market_id", "selection_id"]))
    assert rep["dropped_races"] == {"no winner in the Betfair result": 1, "dead heat (more than one winner)": 1}
    assert rep["races_in_minus_out_equals_dropped"] and not d["market_id"].isin([first, second]).any()


def test_the_descriptive_table_is_the_lines_error_and_its_favourite_by_fold():
    """Hand-built: two races of two. Race 1: the line agrees with the BSP exactly. Race 2: the line has joint
    favourites and the BSP does not."""
    d = pd.DataFrame({"market_id": [1, 1, 2, 2], "date": ["2026-03-16"] * 4, "bsp": [2.0, 2.0, 1.5, 3.0],
                      "p_bsp": [0.5, 0.5, 2 / 3, 1 / 3], "p_ml_n": [0.5, 0.5, 0.5, 0.5]})
    d.loc[[0, 1], ["bsp", "p_bsp", "p_ml_n"]] = [[1.25, 0.8, 0.8], [5.0, 0.2, 0.2]]
    got = ml2026.descriptive(d, SPEC)
    assert got["fit"] == "no data found" and got["score"]["races"] == 2 and got["both"]["runners"] == 4
    e = [0, 0, abs(np.log(0.5) - np.log(2 / 3)), abs(np.log(0.5) - np.log(1 / 3))]
    w = [0.8, 0.2, 2 / 3, 1 / 3]
    assert got["score"]["mae_log"] == pytest.approx(np.mean(e), abs=1e-4)
    assert got["score"]["mae_log_weighted"] == pytest.approx(np.dot(e, w) / 2, abs=1e-4)
    assert got["score"]["by_bsp_band"]["[1.0, 2.0)"]["runners"] == 2
    fav = got["score"]["favourite"]
    assert fav["races_with_one_line_favourite"] == 1 and fav["races_with_joint_line_favourites"] == 1
    assert fav["bsp_favourite_is_the_line_favourite_or_a_joint_one"] == 2
    assert fav["sole_line_favourite_is_the_bsp_favourite"] == 1 and fav["share_of_races_with_one_line_favourite"] == 1.0


def _files(tmp_path, t=None, result=False, spec=SPEC, tag="fixture-ml"):
    t = targets(clash=False) if t is None else t
    t.to_parquet(tmp_path / "t.parquet")
    import sqlite3
    con = sqlite3.connect(tmp_path / "hrn.sqlite")
    cards(t).to_sql("entries", con, index=False, if_exists="replace")
    con.close()
    led = tmp_path / "ledger.jsonl"
    lines = [{"kind": "preregistration", "tag": tag, "spec": spec}] + ([{"kind": "result", "tag": tag}] if result else [])
    led.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return ["--targets", str(tmp_path / "t.parquet"), "--hrn-db", str(tmp_path / "hrn.sqlite"), "--ledger", str(led)]


def test_the_read_runs_end_to_end_on_a_fixture_and_the_join_only_run_prints_no_result(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(hrn_join, "load_track_map", lambda *a, **k: TRACKS)
    base = _files(tmp_path)
    assert ml2026.main(["--join-only", "--tag", "fixture-ml", *base]) == 0
    out = capsys.readouterr().out
    rep = json.loads(out)
    assert rep["mode"] == "join-only" and "read" not in rep and "prepare" not in rep and "descriptive_zero_trials" not in rep
    assert "logloss" not in out and "mae" not in out and rep["join"]["by_fold"]["score"]["races"] == 24
    assert rep["hrn_dates_in_window"][1] <= SPEC["score"][1]
    assert ml2026.main(["--read", "--tag", "fixture-ml", *base]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["read"]["score_fold"]["races"] == 24 and rep["read"]["verdict"] in ("pass", "fail")
    assert set(rep["read"]["stage_b"]["coef"]) == {"p_bsp", "p_ml"}
    assert rep["descriptive_zero_trials"]["score"]["races"] == 24


def test_the_read_is_read_once_and_only_from_a_first_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(ml2026, "_load", lambda *a, **k: pytest.fail("the read went on to load its inputs"))
    with pytest.raises(SystemExit, match="read once"):
        ml2026.main(["--read", "--tag", "fixture-ml", *_files(tmp_path, result=True)])
    base = _files(tmp_path)
    for event, attempt in (("push", "1"), ("workflow_dispatch", "2")):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
        with pytest.raises(SystemExit):
            ml2026.main(["--read", "--tag", "fixture-ml", *base])
    monkeypatch.delenv("GITHUB_ACTIONS")
    with pytest.raises(SystemExit, match="not registered"):
        ml2026.main(["--read", "--tag", "no-such-tag", *base])


def test_the_two_reads_are_registered_before_their_runs():
    reg, _ = benter.registration("us-ml-benter-1205")
    assert reg["spec"] == {"fit": ["2026-02-06", "2026-07-31"], "score": ["2026-08-01", "2026-11-30"],
                           "columns": ["p_bsp", "p_ml"], "min_score_races": 2500}
    reg, _ = benter.registration("us-m2-2026-1205")
    assert reg["spec"]["fit_until"] == "2026-08-01" and reg["spec"]["score"] == ["2026-08-01", "2026-11-30"]
    assert reg["spec"]["rounds"] == 400 and reg["spec"]["hrn_rows_only"] and reg["spec"]["split_name_clashes"]
    old, results = benter.registration("us-bsp-m2-hrn-1202")
    assert old is not None and results == []                       # closed unread: it never has a result line


# ------------------------------------------------------------------------------ us/model.py: the date-split read

def _res():
    """Hand-built: three markets of two priced runners. Market 3 has a runner without a line."""
    return pd.DataFrame({"market_id": [1, 1, 2, 2, 3, 3], "selection_id": [1, 2, 1, 2, 1, 2],
                         "bsp": [2.0, 2.0, 1.25, 5.0, 2.0, 2.0], "won": [1, 0, 0, 1, 1, 0],
                         "p_norm": [0.5, 0.5, 0.8, 0.2, 0.5, 0.5],
                         "p_m0": [0.6, 0.4, 0.5, 0.5, 0.5, 0.5], "p_m2": [0.5, 0.5, 0.8, 0.2, 0.5, 0.5],
                         "ml_lp": np.log([0.3, 0.3, 0.6, 0.2, 0.5, np.nan])})


def test_the_split_scores_are_the_weighted_error_on_whole_covered_races():
    got = model.split_scores(_res(), min_races=2)
    assert got["priced_races"] == 3 and got["races"] == 2 and got["runners"] == 4
    assert got["races_left_out_a_runner_without_a_line"] == 1 and got["weights_sum_to_one_a_race"] is True
    m0 = [0.5 * abs(np.log(0.6 / 0.5)) + 0.5 * abs(np.log(0.4 / 0.5)), 0.8 * abs(np.log(0.5 / 0.8)) + 0.2 * abs(np.log(0.5 / 0.2))]
    ml = [0.0, 0.8 * abs(np.log(0.75 / 0.8)) + 0.2 * abs(np.log(0.25 / 0.2))]        # the line renormalised in the race
    assert got["primary_weighted_mae_log"] == {"m2": 0.0, "m0": pytest.approx(np.mean(m0), abs=1e-5),
                                               "ml": pytest.approx(np.mean(ml), abs=1e-5)}
    assert got["primary_paired"]["m2_minus_m0"]["diff"] == pytest.approx(-np.mean(m0), abs=1e-5)
    assert got["winners_logloss"]["races"] == 2 and got["winners_logloss"]["m2"] == got["winners_logloss"]["bsp"]
    assert got["by_bsp_band"]["[1.0, 2.0)"]["runners"] == 1 and got["by_bsp_band"]["[5.0, 8.0)"]["mae_m2"] == 0.0
    assert model.split_scores(_res(), min_races=3)["verdict"] == "underpowered"


def test_m2_passes_only_when_it_is_below_both_with_both_intervals_clear():
    rng = np.random.default_rng(4)                                   # FIXTURE: 300 invented races of four
    rows = []
    for m in range(300):
        p = rng.dirichlet(np.full(4, 3.0))
        for i in range(4):
            rows.append({"market_id": m, "selection_id": i, "bsp": 1 / p[i], "won": int(i == 0), "p_norm": p[i]})
    r = pd.DataFrame(rows)

    def noisy(sd, seed):
        z = np.log(r["p_norm"]) + np.random.default_rng(seed).normal(0, sd, len(r))
        e = np.exp(z)
        return e / e.groupby(r["market_id"]).transform("sum")
    r["p_m0"], r["p_m2"], r["ml_lp"] = noisy(0.5, 1), noisy(0.1, 2), np.log(noisy(0.3, 3))
    good = model.split_scores(r, 100)
    assert good["verdict"] == "pass" and good["primary_paired"]["m2_minus_ml"]["ci90"][1] < 0
    r["p_m2"] = noisy(0.4, 2)                                        # better than M0, worse than the line
    bad = model.split_scores(r, 100)
    assert bad["verdict"] == "fail" and bad["primary_paired"]["m2_minus_m0"]["ci90"][1] < 0
    assert bad["primary_paired"]["m2_minus_ml"]["diff"] > 0


def test_one_fit_before_the_date_prices_the_dates_from_it(monkeypatch):
    import au.model as aum
    from us import leakcheck
    monkeypatch.setitem(aum.PARAMS, "min_data_in_leaf", 5)
    d, f0, _ = leakcheck.build(targets(clash=False), split_clashes=True)
    te, info = model.fit_split(d, f0, "2026-03-16", "2026-03-16", "2026-03-27", 20)
    assert info["fit_dates"] == ["2026-02-20", "2026-03-15"] and info["fit_rows"] == 24 * 15
    assert info["priced_rows"] == len(te) == 12 * 15 and te["meeting_date"].min() == "2026-03-16"
    assert np.allclose(te.groupby("market_id")["p_model"].sum(), 1.0)
    with pytest.raises(ValueError, match="before the fit ends"):
        model.fit_split(d, f0, "2026-03-16", "2026-03-10", "2026-03-27", 20)


M2_SPEC = {"fit_until": "2026-03-16", "score": ["2026-03-16", "2026-03-27"], "rounds": 20, "hrn_rows_only": True,
           "split_name_clashes": True, "leak_days": ["2026-03-10", "2026-03-20"], "min_score_races": 5}


def test_the_date_split_read_runs_end_to_end_on_a_fixture_and_reads_nothing_later(tmp_path, monkeypatch, capsys):
    import au.model as aum
    import sources.common as common
    monkeypatch.setitem(aum.PARAMS, "min_data_in_leaf", 5)
    monkeypatch.setattr(hrn_join, "load_track_map", lambda *a, **k: TRACKS)
    real = common.Store
    monkeypatch.setattr(common, "Store", lambda *a, **k: real(root=tmp_path / "store"))
    base = _files(tmp_path, spec=M2_SPEC, tag="fixture-m2")
    rc = model.main([*base, "--read-tag", "fixture-m2", "--split-name-clashes", "--hrn-rows-only",
                     "--oos-out", str(tmp_path / "oos.parquet")])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["targets_dates"] == ["2026-02-20", "2026-03-27"]          # the last four days never loaded
    assert rep["leak_check_us"]["2026-03-20"]["nothing_moved"] is True
    assert rep["leak_check_us"]["2026-03-20"]["hrn_rows_on_the_day"] == 10
    rd = rep["read"]
    assert rd["m0_fit"]["fit_dates"][1] == "2026-03-15" and rd["m2_fit"]["features"] == rd["m0_fit"]["features"] + 6
    assert rd["scores"]["priced_races"] == 36 and rd["scores"]["races"] == 24 and rd["scores"]["verdict"] in ("pass", "fail")
    assert rd["fit_rows_with_a_line"] == 5 * (24 * 2 - 3)
    oos = pd.read_parquet(tmp_path / "oos.parquet")
    assert len(oos) == 36 * 5 and oos["meeting_date"].max() == "2026-03-27" and {"p_m0", "p_m2", "ml_lp"} <= set(oos)
    assert not (tmp_path / "store").exists() or not list((tmp_path / "store").rglob("*.*"))    # nothing stored


def test_the_date_split_read_is_refused_without_its_guards(tmp_path, monkeypatch):
    monkeypatch.setattr("sources.common.Store", lambda *a, **k: pytest.fail("the store was opened"))
    dates = ["--fit-until", "2026-08-01", "--score-until", "2026-11-30"]
    with pytest.raises(SystemExit, match="split-name-clashes"):
        model.main([*dates, "--hrn-rows-only"])
    with pytest.raises(SystemExit, match="hrn-rows-only"):
        model.main([*dates, "--split-name-clashes"])
    with pytest.raises(SystemExit, match="only with --read-tag"):
        model.main([*dates, "--split-name-clashes", "--hrn-rows-only"])
    with pytest.raises(SystemExit, match="runs alone"):
        model.main([*dates, "--split-name-clashes", "--hrn-rows-only", "--out-key", "us/x.json"])
    flags = ["--split-name-clashes", "--hrn-rows-only"]
    with pytest.raises(SystemExit, match="read once"):
        model.main([*_files(tmp_path, result=True, spec=M2_SPEC, tag="fixture-m2"), "--read-tag", "fixture-m2", *flags])
    base = _files(tmp_path, spec=M2_SPEC, tag="fixture-m2")
    with pytest.raises(SystemExit, match="not the registered"):
        model.main([*base, "--read-tag", "fixture-m2", *flags, "--score-until", "2026-03-31"])
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with pytest.raises(SystemExit, match="only from workflow_dispatch"):
        model.main([*base, "--read-tag", "fixture-m2", *flags])


# ------------------------------------------------------------------------------------------------- the workflow

def test_the_workflow_reads_only_on_a_first_dispatch_against_the_tip_ledger_and_writes_nothing():
    text = (ROOT / ".github" / "workflows" / "us-ml2026.yml").read_text()
    wf = yaml.safe_load(text)
    assert wf[True]["push"]["branches"] == ["claude/us-betfair-model-*"] and "schedule" not in wf[True]
    assert wf[True]["workflow_dispatch"]["inputs"]["read"]["default"] == "none"
    assert wf["permissions"] == {"contents": "read"}
    step = next(s for s in wf["jobs"]["ml2026"]["steps"] if "us.ml2026" in str(s.get("run", "")))
    assert step["env"]["READ"] == "${{ github.event_name == 'workflow_dispatch' && inputs.read || 'none' }}"
    run = step["run"]
    guard = run[run.index('if [ "$READ" != "none" ]'):run.index('case "$READ"')]
    assert '"$EVENT" != "workflow_dispatch"' in guard and '"$ATTEMPT" != "1"' in guard
    assert "git show FETCH_HEAD:reports/research_ledger.jsonl" in guard
    reads = [ln for ln in run.splitlines() if "--read" in ln and "python -m" in ln]
    assert len(reads) == 2 and all("--ledger" in ln and run.index(ln) > run.index("git show FETCH_HEAD") for ln in reads)
    m2 = next(ln for ln in reads if "us.model" in ln)
    assert "--split-name-clashes" in m2 and "--hrn-rows-only" in m2 and "--out-key" not in m2
    for word in ("BETFAIR", "APP_KEY", "auto_trade", "us.bettor", "us.stream_record", "self-hosted", "store.put"):
        assert word not in text

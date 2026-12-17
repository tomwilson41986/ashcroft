"""The US review's read-only diagnostics (us/review_diag.py, ledger us-review-diag-1217).

Every frame, ledger line, catalogue, tape line and report here is a hand-built or seeded FIXTURE, never market data."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us import review_diag as D

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "us" / "review_diag.py"
WORKFLOW = ROOT / ".github" / "workflows" / "us-review-diag.yml"
DAY = "2026-12-10"


# ------------------------------------------------------------------------------------------- read-only, no Betfair

def test_the_module_reads_and_never_writes_s3_or_reaches_betfair():
    text = MODULE.read_text()
    for w in ("BetfairData", ".login(", "placeOrders", "cancelOrders", "replaceOrders", "import trading", "from trading",
              "put_object", ".put(", "put_parquet", "us.bettor import", "import us.bettor"):
        assert w not in text, w


def test_the_workflow_is_a_manual_dispatch_with_aws_read_and_no_betfair():
    import yaml
    wf = yaml.safe_load(WORKFLOW.read_text())
    assert set(wf.get("on", wf.get(True))) == {"workflow_dispatch"}                  # no push, no schedule
    job = wf["jobs"]["diag"]
    assert job["runs-on"] == "ubuntu-latest" and wf["permissions"] == {"contents": "read"}
    blob = WORKFLOW.read_text()
    assert "BETFAIR" not in blob and "LIVE_APP_KEY" not in blob and "US_LIVE" not in blob
    assert "AWS_ACCESS_KEY_ID" in blob and "upload-artifact" in blob
    run = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "python -m us.review_diag" in run and "tests/test_us_review_diag.py" in run
    assert "us.block_batch" not in run and "us-blocks-batch2-1208" not in run        # the registered read is not here
    for line in run.splitlines():                                                   # no input reaches the shell unquoted
        assert "${{" not in line, line


def test_the_diagnostic_is_registered_as_a_diagnostic_with_no_trial():
    from desk import trials
    lines = [json.loads(x) for x in trials.LEDGER.read_text().splitlines() if D.TAG in x]
    reg = [x for x in lines if x.get("tag") == D.TAG]
    assert reg and reg[0]["kind"] == "diagnostic" and "n_rules" not in reg[0]
    assert reg[0]["kind"] not in trials.TRIAL_KINDS and reg[0]["spec"]["trials"] == 0
    assert "us-blocks-batch2-1208" in reg[0]["design"]                               # named as not in this job


# ------------------------------------------------------------------------------------------------ a. model by fold

def _oos():
    """FIXTURE: two folds, two runners a race; fold B holds the split day. Chances are round numbers."""
    rows = []
    for mid, day, fold, scored in ((1, "2026-01-10", "A", False), (2, "2026-07-10", "B", True), (3, "2026-07-20", "B", True)):
        rows += [{"market_id": mid, "selection_id": 1, "meeting_date": day, "fold": fold, "scored": scored, "won": 1.0,
                  "p_norm": 0.5, "p_tom_blind": 0.25, "p_m0": 0.5, "p_ens": 0.25},
                 {"market_id": mid, "selection_id": 2, "meeting_date": day, "fold": fold, "scored": scored, "won": 0.0,
                  "p_norm": 0.5, "p_tom_blind": 0.75, "p_m0": 0.5, "p_ens": 0.75}]
    return pd.DataFrame(rows)


def test_the_fold_that_holds_the_split_day_is_read_on_each_side_of_it():
    sp = D.spans(_oos(), "2026-07-17")
    assert [s["span"] for s in sp] == ["A", "B", "B to 2026-07-16", "B from 2026-07-17"]
    assert sp[2]["to"] == "2026-07-16" and sp[3]["from"] == "2026-07-17"
    assert [s["span"] for s in D.spans(_oos(), "2027-01-01")] == ["A", "B"]          # a split outside every fold


def test_the_scores_by_span_and_the_gain_only_on_scored_folds():
    seen = []

    def gain(prev, te, col):                                   # FIXTURE gain: one race, a fixed difference
        seen.append((sorted(prev["fold"].unique()), sorted(te["market_id"].unique())))
        return pd.DataFrame({"market_id": te["market_id"].unique(), "d_ll": -0.1})
    r = D.model_by_fold(_oos(), "2026-07-17", gain=gain)
    by = {s["span"]: s for s in r["spans"]}
    a = by["A"]
    assert a["scored"] is False and "benter_gain_beside_bsp" not in a               # the warm-up fold: no gain
    w = (0.5 * abs(np.log(0.25) - np.log(0.5)) + 0.5 * abs(np.log(0.75) - np.log(0.5)))
    assert a["mae_log_weighted"] == {"tom_blind": round(w, 5), "m0": 0.0, "ens": round(w, 5)}
    assert a["winners_logloss"] == {"races": 1, "bsp": round(-np.log(0.5), 5), "tom_blind": round(-np.log(0.25), 5),
                                    "m0": round(-np.log(0.5), 5), "ens": round(-np.log(0.25), 5)}
    assert by["B"]["runners"] == 4 and by["B to 2026-07-16"]["runners"] == 2 and by["B from 2026-07-17"]["runners"] == 2
    assert by["B from 2026-07-17"]["benter_gain_beside_bsp"]["delta_logloss_per_race"] == -0.1
    # every gain is fitted on the earlier fold only, never on the span's own fold
    assert seen and all(p == ["A"] for p, _ in seen)


def test_the_real_benter_stage_runs_on_a_seeded_fixture():
    """FIXTURE (seeded): 260 races a fold, the model's chance a noisy copy of the market's."""
    rng = np.random.default_rng(3)
    rows = []
    for k in range(520):
        day = (pd.Timestamp("2026-01-01") + pd.Timedelta(days=k // 2)).strftime("%Y-%m-%d")
        p = rng.dirichlet(np.ones(6) * 2)
        q = p * np.exp(rng.normal(0, 0.2, 6))
        won = np.zeros(6)
        won[rng.choice(6, p=p)] = 1.0
        rows += [{"market_id": k, "selection_id": i, "meeting_date": day, "fold": "F1" if k < 260 else "F2",
                  "scored": k >= 260, "won": won[i], "p_norm": p[i], "p_tom_blind": q[i] / q.sum(), "p_m0": 1 / 6}
                 for i in range(6)]
    r = D.model_by_fold(pd.DataFrame(rows), "2027-01-01")
    g = r["spans"][1]["benter_gain_beside_bsp"]
    assert g["races"] == 260 and g["ci90"][0] <= g["delta_logloss_per_race"] <= g["ci90"][1]


def test_a_file_without_the_columns_is_no_data_found():
    assert D.model_by_fold(pd.DataFrame({"market_id": [1]}))["status"] == D.NONE


def test_the_nan_share_of_each_feature_in_each_span():
    d = pd.DataFrame({"meeting_date": ["2026-07-10", "2026-07-11", "2026-07-20", "2026-07-21"],
                      "f_a": [1.0, 2.0, np.nan, np.nan], "ud_x": [1.0, np.nan, np.nan, np.nan]})       # FIXTURE
    sp = [{"span": "before", "from": "2026-07-01", "to": "2026-07-16"}, {"span": "after", "from": "2026-07-17", "to": "2026-12-07"},
          {"span": "empty", "from": "2027-01-01", "to": "2027-01-02"}]
    t = D.nan_by_fold(d, ["f_a", "ud_x", "not_there"], sp, {"ud_x": "usdata"})
    got = {(r.span, r.feature): (r.rows, r.nan_share, r.block) for r in t.itertuples()}
    assert got == {("before", "f_a"): (2, 0.0, "m0"), ("before", "ud_x"): (2, 0.5, "usdata"),
                   ("after", "f_a"): (2, 1.0, "m0"), ("after", "ud_x"): (2, 1.0, "usdata")}
    s = D.nan_summary(t)
    assert s["after"]["features_nan_on_99pc_or_more"] == ["f_a", "ud_x"] and s["before"]["mean_nan_share_by_block"] == {"m0": 0.0, "usdata": 0.5}


def test_the_feature_table_is_built_as_the_fit_builds_it_and_cut_at_the_fit_s_last_day(tmp_path):
    """FIXTURE store (seeded): a starter table with one day past the fit's last day, a stored model naming one
    block, that block's export with a column NaN on half its rows, and no export for a second block."""
    from sources.common import Store
    from tests.test_us_tom_paper import _history_catalogue
    from us import starters as S
    from us import tom_model as T
    from us import tom_paper as P
    rng = np.random.default_rng(5)
    horses = [f"Horse {chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(30)]
    frames = []
    for k, day in enumerate(pd.date_range("2026-11-28", "2026-12-08")):
        t, _ = P.tonight(_history_catalogue(day.strftime("%Y-%m-%d"), k, horses, rng), day.strftime("%Y-%m-%d"))
        t["bsp"], t["won"] = np.round(rng.uniform(2, 20, len(t)), 2), 0.0
        frames.append(t)
    st, _ = S.build(pd.concat(frames, ignore_index=True))
    store = Store(tmp_path / "s")
    store.put_parquet(S.STARTERS_KEY, st)
    assert (st["meeting_date"].astype(str) > T.FREEZE_LAST_DAY).any()
    with pytest.raises(SystemExit, match=D.NONE):
        D.feature_table(Store(tmp_path / "empty"))
    d0, feats0, _, info0 = D.feature_table(store)                                 # no stored model: M0 alone, said so
    assert info0["blocks_from"].startswith(D.NONE) and info0["block_columns"] == 0 and len(feats0) == info0["m0_features"]
    assert d0["meeting_date"].astype(str).max() <= T.FREEZE_LAST_DAY               # the lockbox day is never read
    blk = d0[T.KEYS].copy()
    blk["zz_x"] = np.where(np.arange(len(blk)) % 2 == 0, 1.0, np.nan)
    store.put_parquet(f"{T.EXPORT_PREFIX}/fake.parquet", blk)
    store.put(D.MODEL_JSON_KEY, json.dumps({"blocks": {"fake": ["zz_x"], "gone": ["yy"]}}).encode())
    d, feats, block_of, info = D.feature_table(store)
    assert block_of == {"zz_x": "fake"} and feats[-1] == "zz_x" and len(d) == len(d0)
    assert len(info["blocks_missing"]) == 1 and info["blocks_missing"][0].startswith(D.NONE)
    t = D.nan_by_fold(d, feats, [{"span": "all", "from": "2026-11-28", "to": T.FREEZE_LAST_DAY}], block_of)
    assert abs(t.loc[t["feature"] == "zz_x", "nan_share"].iloc[0] - 0.5) < 0.01


# ----------------------------------------------------------------------------------------------- b. name clashes

def test_a_same_day_name_clash_is_counted_and_the_split_is_reported_off():
    st = pd.DataFrame({"horse_norm": ["ALPHA", "ALPHA", "BETA", "ALPHA"], "meeting_date": [DAY, DAY, DAY, "2026-12-09"],
                       "off_uk": ["18:00", "19:00", "18:00", "18:00"], "market_id": [1, 2, 1, 3],
                       "track": ["Aqueduct", "Tampa", "Aqueduct", "Aqueduct"], "bsp": [3.0, 4.0, 5.0, np.nan]})   # FIXTURE
    r = D.name_clashes(st)
    assert r["every_row"]["rows"] == 4 and r["every_row"]["clash_rows"] == 1
    assert r["every_row"]["name_days_on_two_or_more_tracks"] == 1
    assert r["rows_with_a_bsp"]["rows"] == 3 and r["rows_the_frozen_fit_read"]["rows"] == 0   # the fit ends 2026-12-07
    assert r["split_clashes"]["us.leakcheck.build default"] is False
    assert r["split_clashes"]["us.tom_model passes it"] is False
    assert D.name_clashes(st.drop(columns=["off_uk"]))["status"] == D.NONE


# ---------------------------------------------------------------------------------------- c. picks against bets

def test_a_status_is_read_into_its_class_and_reason():
    assert D.status_class("SUCCESS") == ("SUCCESS", "")
    assert D.status_class("SUCCESS (reconciled from Betfair's record: MATCHED)")[0] == "SUCCESS"
    assert D.status_class("SKIPPED: over 30-1") == ("SKIPPED", "over 30-1")
    assert D.status_class("NOT PLACED (reconciled: absent)")[0] == "NOT PLACED"
    assert D.status_class("UNKNOWN (reconcile failed: timeout)") == ("UNKNOWN", "reconcile failed: timeout")
    assert D.status_class(None) == ("NO STATUS", "") and D.status_class("settled")[0] == "OTHER"


def _line(ref, status, track="AQU", race=1, program="2", kind="win", t="2026-12-10T18:00:00Z"):
    return {"ref": ref, "status": status, "track": track, "race": race, "program": program, "kind": kind, "time_utc": t}


def _picks():
    return pd.DataFrame({"track": ["AQU", "AQU", "TAM", "TAM"], "race": [1, 2, 1, 2], "program": ["2", "5", "1A", "3"],
                         "horse": ["A", "B", "C", "D"], "lines": ["entry1", "entry2", "entry1+entry2", "entry1"]})   # FIXTURE


def test_a_day_is_reconciled_by_status_and_the_last_line_of_a_reference_stands():
    live = [_line("r1", "UNKNOWN (reconcile failed: timeout)"), _line("r1", "SUCCESS (from Betfair's record)"),
            _line("r2", "SKIPPED: over 30-1", race=2, program="5"), _line("r3", "NOT PLACED (reconciled: absent)", "TAM", 1, "1A")]
    settled = {"bets_logged": 4, "settled": 1, "profit_gbp": -2.0,
               "cleared": [{"customerOrderRef": "r1", "profit": -2.0, "betOutcome": "LOST"}]}
    review = pd.DataFrame({"track": ["AQU", "GP"], "race": [1, 4], "program": ["2", "7"], "status": ["SUCCESS", "SUCCESS"]})
    d = D.reconcile_day(DAY, _picks(), live, [_line("p1", "PAPER")], settled, review)
    assert d["picks"]["picks"] == 4 and d["picks"]["by_lines"]["entry1"] == 2
    lv = d["ledger_live"]
    assert lv["lines"] == 4 and lv["references"] == 3
    assert lv["by_status"] == {"SUCCESS": 1, "SKIPPED": 1, "NOT PLACED": 1}
    assert lv["by_status_every_line"]["UNKNOWN"] == 1 and lv["skipped_reasons"] == {"over 30-1": 1}
    assert d["ledger_paper"]["by_status"] == {"PAPER": 1}
    j = d["picks_against_the_live_ledger"]
    assert (j["with_a_win_line"], j["with_a_SUCCESS_win_line"], j["with_no_line"]) == (3, 1, 1)
    assert j["with_no_line_by_track"] == {"TAM": 1}
    bs = d["betfair_settled"]
    assert bs["settled"] == 1 and bs["settled_not_in_the_ledger"] == 0 and bs["ledger_SUCCESS_not_settled"] == 0
    rv = d["review_bets_file"]
    assert rv["rows"] == 2 and rv["ledger_SUCCESS_not_in_the_review_file"] == 0 and rv["review_rows_not_a_ledger_SUCCESS"] == 1
    assert d["review_1217"] == {"rows": 2, "settled": 2, "winners": 1}                # the review's count for 10 Dec
    assert "1 picks never reached the ledger" in d["reading"] and "2 rows against 1 SUCCESS" in d["reading"]


def test_a_day_with_nothing_in_s3_says_no_data_found_and_does_not_stop():
    d = D.reconcile_day("2026-12-12", None, [], [], None, None)
    assert d["picks"].startswith(D.NONE) and d["betfair_settled"].startswith(D.NONE)
    assert d["review_bets_file"].startswith(D.NONE) and d["review_1217"].startswith(D.NONE)
    assert d["ledger_live"] == {"lines": 0} and "no live ledger" in d["reading"]


def test_the_review_s_counts_sum_to_its_653_settled():
    assert tuple(sum(v[i] for v in D.REVIEW_1217.values()) for i in range(3)) == (681, 653, 152)
    assert D.REVIEW_TOTAL["settled"] == 653 and D.BRIEF_TOTAL["settled"] == 652
    assert "2026-12-12" not in D.REVIEW_1217 and "2026-12-06" not in D.REVIEW_1217
    assert D.RECONCILE_DAYS[0] == "2026-12-03" and D.RECONCILE_DAYS[-1] == "2026-12-16" and len(D.RECONCILE_DAYS) == 14


def test_the_days_are_reconciled_from_a_store_and_the_gap_is_located(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    store.put(D.PICKS_KEY.format(day=DAY), _picks().to_csv(index=False).encode())
    store.put(f"{D.BETS_PREFIX}/{DAY}.jsonl", (json.dumps(_line("r1", "SUCCESS")) + "\nnot json\n").encode())
    store.put(f"{D.BETS_PREFIX}/{DAY}_settled.json", json.dumps({"settled": 1, "profit_gbp": 3.5, "cleared": [
        {"customerOrderRef": "r1", "profit": 3.5}]}).encode())
    r = D.reconcile(store, [DAY, "2026-12-12"], repo=tmp_path / "norepo")
    assert r["days"][DAY]["ledger_live"]["by_status"] == {"SUCCESS": 1, "OTHER": 1}   # the damaged line is counted, not lost
    assert r["totals"]["picks"] == 4 and r["totals"]["betfair_settled"] == 1 and r["totals"]["betfair_profit_gbp"] == 3.5
    assert r["days_where_they_differ"] == {DAY: {"betfair_settled": 1, "review_1217_settled": 2}}
    assert r["days"]["2026-12-12"]["picks"].startswith(D.NONE)
    # a day with no settled file has no count to compare: it is named apart, never as a difference
    assert r["days_with_no_settled_file"] == ["2026-12-12"] and r["days_not_read"] == {}
    # FIXTURE: a settled file cut short. That day is named as not read and the other days still are
    store.put(f"{D.BETS_PREFIX}/2026-12-11_settled.json", b'{"settled": 7, "cleared": [')
    r = D.reconcile(store, [DAY, "2026-12-11", "2026-12-12"], repo=tmp_path / "norepo")
    assert list(r["days"]) == [DAY, "2026-12-12"] and r["days_not_read"]["2026-12-11"]["status"] == "failed"
    assert r["totals"]["betfair_settled"] == 1


# --------------------------------------------------------------------------------------------- d. market census

CAT = [{"market_id": "1.1", "type": "WIN", "venue": "Aqueduct"}, {"market_id": "1.2", "type": "WIN", "venue": "Tampa Bay Downs"},
       {"market_id": "1.3", "type": "PLACE", "venue": "Aqueduct"}]                   # FIXTURE


def test_the_catalogue_is_counted_by_type_and_a_place_market_is_named():
    m = D.market_types(CAT)
    assert m["by_type"] == {"WIN": 2, "PLACE": 1} and m["place_markets"] == 1 and m["venues_with_a_place_market"] == ["Aqueduct"]
    assert D.market_types(CAT[:2])["place_markets"] == 0


def _runners():
    """FIXTURE: a runner table in us/review_day.scan's shape, two markets."""
    rows = []
    for mid, sid, status, bb, size, mm in (("1.1", 1, "WINNER", 3.0, 10.0, 100.0), ("1.1", 2, "LOSER", 5.0, 1.0, 100.0),
                                           ("1.1", 3, "REMOVED", 9.0, 50.0, 100.0), ("1.2", 4, "LOSER", 2.0, 30.0, 40.0)):
        r = {"market_id": mid, "selection_id": sid, "status": status}
        for k in (60, 30, 15, 10, 5, 2):
            r.update({f"bb_t{k}": bb if k <= 30 else np.nan, f"bbsize_t{k}": size, f"backd3_t{k}": size * 2,
                      f"layd3_t{k}": size * 3, f"rmatched_t{k}": mm / 2, f"mmatched_t{k}": mm})
        rows.append(r)
    return pd.DataFrame(rows)


def test_the_money_on_the_book_by_track_and_checkpoint():
    t = D.liquidity_by_track(_runners(), CAT, DAY)
    assert set(t["checkpoint"]) == {"T-30", "T-15", "T-5", "T-2"}                    # no best back at T-60: no row
    a = t[(t["track"] == "Aqueduct") & (t["checkpoint"] == "T-2")].iloc[0]
    assert (a["markets"], a["runners"]) == (1, 2)                                    # the removed runner is left out
    assert a["market_matched_median"] == 100.0 and a["best_back_size_median"] == 5.5
    assert a["best_back_takes_gbp2"] == 0.5 and a["best_back_takes_gbp10"] == 0.5 and a["best_back_takes_gbp20"] == 0.0
    b = t[(t["track"] == "Tampa Bay Downs") & (t["checkpoint"] == "T-30")].iloc[0]
    assert b["best_back_takes_gbp20"] == 1.0 and b["lay_depth3_median"] == 90.0


def _tl(t: datetime, msg: dict) -> str:
    return json.dumps({"rt": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "m": json.dumps({**msg, "pt": int(t.timestamp() * 1000)})})


def _mc(t, mid, rc, inplay=False, mtype="WIN", bsp=None):
    d = {"marketTime": "2026-12-10T18:00:00.000Z", "status": "OPEN", "inPlay": inplay, "marketType": mtype,
         "runners": [{"id": 1, "status": "ACTIVE", **({"bsp": bsp} if bsp else {})}]}
    return _tl(t, {"op": "mcm", "mc": [{"id": mid, "marketDefinition": d, "rc": rc}]})


def _tape_lines():
    """FIXTURE tape: SP backs and lays build before the turn; what arrives with or after the turn is not counted."""
    t0 = datetime(2026, 12, 10, 17, 50, tzinfo=timezone.utc)
    return [_mc(t0, "1.1", [{"id": 1, "spb": [[1000, 4.0]], "spl": [[1.01, 6.0]], "trd": [[3.0, 20.0]]}]),
            _mc(t0 + timedelta(minutes=5), "1.1", [{"id": 1, "spb": [[50, 2.5]], "spn": 3.1, "spf": 3.4}]),
            _mc(t0 + timedelta(minutes=6), "1.3", [{"id": 1, "spb": [[1000, 9.0]]}], mtype="PLACE"),
            _mc(t0 + timedelta(minutes=12), "1.1", [{"id": 1, "spb": [[1000, 0], [50, 0]], "trd": [[3.0, 90.0]]}], inplay=True, bsp=3.2),
            _mc(t0 + timedelta(minutes=13), "1.3", [], inplay=True, mtype="PLACE")]


def test_the_sp_bets_resting_in_the_last_book_before_the_turn():
    p = D.sp_pool([_tape_lines()], win_ids={"1.1"})
    assert len(p) == 1
    r = p.iloc[0]
    assert (r["market_id"], r["selection_id"]) == ("1.1", 1)
    assert r["sp_back_stake"] == 6.5 and r["sp_lay_liability"] == 6.0 and r["matched_before_the_turn"] == 20.0
    assert r["sp_near"] == 3.1 and r["sp_far"] == 3.4 and r["bsp"] == 3.2 and r["turn_utc"] == "2026-12-10T18:02:00Z"
    assert len(D.sp_pool([_tape_lines()])) == 1                                      # without the catalogue: WIN by its definition
    assert D.sp_pool([[]]).empty                                                     # a market that never turned: no row


def test_a_ladder_emptied_before_the_in_play_message_is_seen_in_the_peak():
    """FIXTURE tape: the BSP is reconciled in its own message before the in-play one, and a message before that
    empties the SP ladders. The last book holds 0; the peak holds what was asked for."""
    t0 = datetime(2026, 12, 10, 17, 50, tzinfo=timezone.utc)

    def mc(t, rc, **defn):
        d = {"marketTime": "2026-12-10T18:00:00.000Z", "status": "OPEN", "inPlay": False, "marketType": "WIN",
             "runners": [{"id": 1, "status": "ACTIVE"}], **defn}
        return _tl(t, {"op": "mcm", "mc": [{"id": "1.1", "marketDefinition": d, "rc": rc}]})
    lines = [mc(t0, [{"id": 1, "spb": [[1000, 4.0]], "spl": [[1.01, 6.0]]}]),
             mc(t0 + timedelta(minutes=10), [{"id": 1, "spb": [[1000, 0]], "spl": [[1.01, 0]]}], status="SUSPENDED"),
             mc(t0 + timedelta(minutes=11), [], status="SUSPENDED", bspReconciled=True),
             mc(t0 + timedelta(minutes=12), [{"id": 1, "spb": [[1000, 99.0]]}], inPlay=True, bspReconciled=True)]
    p = D.sp_pool([lines], win_ids={"1.1"})
    assert len(p) == 1                                                                # one turn, at the reconciliation
    r = p.iloc[0]
    assert r["turn_utc"] == "2026-12-10T18:01:00Z"
    assert (r["sp_back_stake"], r["sp_lay_liability"]) == (0.0, 0.0)
    assert (r["sp_back_stake_peak"], r["sp_lay_liability_peak"]) == (4.0, 6.0)        # nothing after the turn counts
    t = D.sp_pool_by_track(p, CAT, DAY).iloc[0]
    assert t["markets_with_no_sp_bet"] == 0 and t["markets_with_the_ladders_cleared_before_the_turn"] == 1


def test_the_census_over_every_stream_day_with_a_missing_runner_table(tmp_path):
    from sources.common import Store
    root, store = tmp_path / "b", Store(tmp_path / "s")
    for day, cat in ((DAY, CAT), ("2026-12-11", CAT[:2])):
        p = root / D.STREAM_PREFIX / day
        p.mkdir(parents=True)
        (p / "catalogue.json").write_text(json.dumps(cat))
        (p / "part-001.jsonl.gz").write_bytes(gzip.compress("\n".join(_tape_lines()).encode()))
    (root / D.STREAM_PREFIX / "2026-12-12").mkdir()
    (root / D.STREAM_PREFIX / "2026-12-12" / "part-001.jsonl.gz").write_bytes(b"not gzip")      # a damaged part, no catalogue
    store.put_parquet(D.RUNNERS_KEY.format(day=DAY), _runners())
    ticks = iter([0.0, 0.0, 1e9, 1e9, 1e9])
    rep, tables = D.census(store, D.Root(root), tape_days="all", budget_min=150.0, clock=lambda: next(ticks))
    assert rep["stream_days"] == 3 and rep["market_types_all_days"] == {"WIN": 4, "PLACE": 1}
    assert rep["place_markets_all_days"] == 1 and rep["days_with_a_place_market"] == [DAY]
    assert rep["by_day"][DAY]["liquidity"]["tracks"] == 2
    assert rep["by_day"]["2026-12-11"]["liquidity"].startswith(D.NONE)                # no runner table: said, not fatal
    assert rep["by_day"]["2026-12-12"]["catalogue"].startswith(D.NONE)
    # FIXTURE: a catalogue that cannot be read on one day is said for that day and the census still ends
    (root / D.STREAM_PREFIX / "2026-12-11" / "catalogue.json").write_text("[{")
    bad, _ = D.census(store, D.Root(root))
    assert bad["by_day"]["2026-12-11"]["catalogue"]["status"] == "failed" and bad["market_types_all_days"] == {"WIN": 2, "PLACE": 1}
    assert bad["days_with_a_place_market"] == [DAY]
    assert rep["by_day"][DAY]["sp_pool"]["runners_with_an_sp_bet"] == 1
    assert rep["sp_pool_days_left_for_time"] == ["2026-12-11", "2026-12-12"]          # the budget stops new tape days
    assert rep["bsp_matched_volume"].startswith(D.NONE)
    assert len(tables["liquidity_by_track"]) == len(tables["liquidity_by_track_day"]) == 8
    assert tables["sp_pool_by_track_day"].iloc[0]["sp_back_stake_median"] == 6.5
    none, _ = D.census(store, D.Root(tmp_path / "nothing"))
    assert none["status"].startswith(D.NONE)


# ------------------------------------------------------------------------------------- e. forecast against replay

def test_the_forecast_gap_and_the_inputs_that_differ():
    live = pd.DataFrame({"bf_market_id": ["1.1", "1.1", "1.2"], "selection_id": [1, 2, 3], "p_tom_blind": [0.5, 0.5, 1.0]})   # FIXTURE
    rep = pd.DataFrame({"bf_market_id": ["1.1", "1.1", "1.9"], "selection_id": [1, 2, 9], "p_tom_blind": [0.6, 0.4, 1.0]})
    lrep = {"built_utc": "2026-12-12T14:08:34Z", "targets": {"history_dates": ["2012-09-18", "2026-12-10"], "history_rows": 10},
            "starters": {"rows": 12, "tonight_rows": 3, "hrn_on_card_tonight": 3}}
    rrep = {"built_utc": "2026-12-16T09:00:00Z", "forecast": {
        "targets": {"history_dates": ["2012-09-18", "2026-12-11"], "history_rows": 11}, "hrn_cut": {"pages_dropped": 5},
        "starters": {"rows": 13, "tonight_rows": 3, "hrn_on_card_tonight": 0},
        "leak_guard": {"targets_history": {"rows": 11, "latest": "2026-12-11"}}}}
    g = D.forecast_gap(live, rep, lrep, rrep)
    assert (g["in_both"], g["live_only"], g["replay_only"]) == (2, 1, 1)
    assert g["max_abs_diff"] == 0.1 and g["mean_abs_diff"] == 0.1 and g["markets_differing"] == 1
    assert g["inputs"]["live"]["hrn_on_card_tonight"] == 3 and g["inputs"]["replay"]["hrn_on_card_tonight"] == 0
    assert g["inputs"]["replay"]["sources_latest"] == {"targets_history": "2026-12-11"}
    assert len(g["inputs_that_differ"]) == 2 and "HRN cards: 3" in g["inputs_that_differ"][0]
    assert "to 2026-12-10 in the forecast job, to 2026-12-11" in g["inputs_that_differ"][1]
    same = D.forecast_gap(live, live, lrep, None)
    assert same["max_abs_diff"] == 0.0 and same["inputs_that_differ"] == [D.NONE + ": a report is missing"]


def test_each_day_s_forecast_is_set_against_its_replays_or_said_missing(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    fc = pd.DataFrame({"bf_market_id": ["1.1"], "selection_id": [1], "p_tom_blind": [0.5]})
    store.put_parquet(f"{D.FORECAST_PREFIX}/{DAY}.parquet", fc)
    store.put_parquet(f"{D.REPLAY_PREFIX}/forecasts/{DAY}.parquet", fc.assign(p_tom_blind=0.4))
    r = D.forecast_gaps(store, [DAY, "2026-12-11"])
    assert r[DAY]["replay"]["max_abs_diff"] == 0.1 and r[DAY]["replay_as_live"].startswith(D.NONE)
    assert r["2026-12-11"].startswith(D.NONE)


# ----------------------------------------------------------------------------------------------------- the whole job

def test_with_nothing_to_read_every_part_says_no_data_found_and_the_job_ends_well(tmp_path, capsys):
    out = tmp_path / "o"
    assert D.main(["--out", str(out), "--store-root", str(tmp_path / "s"), "--bucket-root", str(tmp_path / "b")]) == 0
    rep = json.loads((out / "us_review_diag.json").read_text())
    assert rep["tag"] == "us-review-diag-1217" and rep["a_model_by_fold"].startswith(D.NONE)
    assert rep["b_name_clashes"].startswith(D.NONE) and rep["e_forecast_gap"].startswith(D.NONE)
    assert rep["d_census"]["status"].startswith(D.NONE) and "a_feature_nan_by_fold" not in rep
    assert all(isinstance(v["picks"], str) and v["picks"].startswith(D.NONE) or v["picks_from"].startswith("us/picks/live")
               for v in rep["c_reconcile"]["days"].values())
    assert set(json.loads(capsys.readouterr().out)) >= {"a", "b", "c", "d", "e"}
    assert not (tmp_path / "s").exists() or not any((tmp_path / "s").rglob("*.*"))  # nothing was written to the store
    with pytest.raises(SystemExit):
        D.main(["--out", str(out), "--parts", "z"])


def test_the_job_writes_its_tables_from_a_fixture_store(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    store.put_parquet(D.OOS_KEY, _oos().assign(scored=False))
    rep = D.run(store, D.Root(tmp_path / "b"), tmp_path / "o", parts=("a",), features=False)
    assert [s["span"] for s in rep["a_model_by_fold"]["spans"]][-1] == "B from 2026-07-17"
    assert rep["tables"] == {"model_by_fold.csv": 4} and (tmp_path / "o" / "model_by_fold.csv").exists()
    b = D.brief(rep)
    assert b["a"][0]["span"] == "A" and b["c"] is None

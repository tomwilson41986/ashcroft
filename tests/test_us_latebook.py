"""us/latebook.py: the late US book in the Betfair Historic BASIC tables. Every market, runner, price and stream
message here is a FIXTURE: a few rows written by hand, or races drawn from a seeded generator with weights we
chose. None is a real race or a real price."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from us import benter, latebook

ROOT = Path(__file__).resolve().parent.parent
OFF = 1_750_000_000                                  # FIXTURE scheduled off, seconds (2025-06-15T15:06:40Z)
OFF_ISO = "2025-06-15T15:06:40.000Z"


def _msg(sec_before_off: float, mc: dict) -> str:
    return json.dumps({"op": "mcm", "pt": int((OFF - sec_before_off) * 1000), "mc": [mc]})


def _defn(in_play=False, country="US", market_type="WIN", status=("ACTIVE", "ACTIVE")):
    return {"marketType": market_type, "countryCode": country, "marketTime": OFF_ISO, "inPlay": in_play,
            "venue": "Fixture Park", "name": "R1 6f Claim",
            "runners": [{"id": 11, "status": status[0]}, {"id": 22, "status": status[1]}]}


def stream_file(in_play_sec_before_off: float = -120.0, **kw) -> bytes:
    """FIXTURE stream file: runner 11 trades 40 and 20 minutes out and 90 seconds out; runner 22 once, 16 minutes
    out. The market turns in play 2 minutes after the scheduled off unless told otherwise."""
    lines = [_msg(7200, {"id": "1.500", "marketDefinition": _defn(**kw)}),
             _msg(2400, {"id": "1.500", "rc": [{"id": 11, "ltp": 5.0}]}),
             _msg(1200, {"id": "1.500", "rc": [{"id": 11, "ltp": 4.0}]}),
             _msg(960, {"id": "1.500", "rc": [{"id": 22, "ltp": 9.0}]}),
             _msg(90, {"id": "1.500", "rc": [{"id": 11, "ltp": 3.5}]}),
             _msg(in_play_sec_before_off, {"id": "1.500", "marketDefinition": _defn(in_play=True, **kw)})]
    return "\n".join(lines).encode()


def test_the_bundle_pass_gives_the_price_before_each_mark_and_its_age():
    rows = {r["selection_id"]: r for r in latebook.marks_of_file(("f.bz2", stream_file()))}
    a, b = rows[11], rows[22]
    assert (a["seen_t_60"], a["seen_t_15"], a["seen_t_1"]) == (None, 4.0, 3.5)
    assert a["age_t_15_min"] == 5.0 and a["age_t_1_min"] == 0.5        # 20 min out at T-15; 90 s out at T-1
    assert (b["seen_t_60"], b["seen_t_15"], b["seen_t_1"]) == (None, 9.0, 9.0)
    assert b["age_t_15_min"] == 1.0 and b["age_t_1_min"] == 15.0       # one trade, 16 min out: stale at T-1
    assert a["off_lag_min"] == 2.0


def test_a_mark_reached_in_play_has_no_price_and_other_markets_are_skipped():
    early = latebook.marks_of_file(("f.bz2", stream_file(in_play_sec_before_off=300.0)))   # off 5 min early
    r = {x["selection_id"]: x for x in early}[11]
    assert r["seen_t_15"] == 4.0 and r["seen_t_1"] is None and r["off_lag_min"] == -5.0
    assert latebook.marks_of_file(("f.bz2", stream_file(country="GB"))) == []
    assert latebook.marks_of_file(("f.bz2", stream_file(market_type="PLACE"))) == []
    assert latebook.marks_of_file(("f.bz2", b"not a stream file {")) in ([], None)


# ----------------------------------------------------------------------------------------------------------- build

def hist_fixture() -> pd.DataFrame:
    """FIXTURE table rows: market 1.1 (thoroughbred, both priced at T-1, one late removal), 1.2 (a runner with no
    price at T-1), 1.3 (a harness track by name), 1.4 (not in the M0 file), 1.9 (a GB market)."""
    def row(mid, sid, status, bsp, t60, t15, t1, venue="Fixture Park", country="US", name="R1 6f Claim"):
        return {"market_id": mid, "event_id": 1, "country": country, "venue": venue,
                "market_time": "2025-06-15T15:06:40.000Z", "market_name": name, "selection_id": sid,
                "runner_name": f"h{sid}", "runner_status": status, "won": {"WINNER": 1, "LOSER": 0}.get(status),
                "bsp": bsp, "ltp_first": t60, "ltp_t_1440": None, "ltp_t_60": t60, "ltp_t_15": t15, "ltp_t_1": t1,
                "ltp_close": t1}
    return pd.DataFrame([
        row("1.1", 11, "WINNER", 3.0, None, 4.0, 3.5), row("1.1", 22, "LOSER", 1.6, None, 1.7, 1.65),
        row("1.1", 33, "REMOVED", None, None, 9.0, 9.0),
        row("1.2", 11, "WINNER", 2.0, None, 2.2, 2.1), row("1.2", 22, "LOSER", 2.2, None, None, None),
        row("1.3", 11, "WINNER", 2.0, None, 2.2, 2.1), row("1.3", 22, "LOSER", 2.2, None, 2.0, 2.3),
        row("1.4", 11, "WINNER", 2.0, None, 2.2, 2.1), row("1.4", 22, "LOSER", 2.2, None, 2.0, 2.3),
        row("1.9", 11, "WINNER", 2.0, 2.0, 2.2, 2.1, country="GB"),
    ])


def oos_fixture() -> pd.DataFrame:
    """FIXTURE M0 file rows for markets 1, 2 and 3 (market 3 at a track Betfair marks as harness)."""
    rows = []
    for mid, track in ((1, "Fixture Park"), (2, "Fixture Park"), (3, "Fixture Downs (Harness)")):
        for sid, p, won in ((11, 0.6, 1), (22, 0.4, 0)):
            rows.append({"market_id": mid, "selection_id": sid, "meeting_date": "2025-06-15", "track": track,
                         "p_m0": p, "won": won, "bsp": 2.0})
    return pd.DataFrame(rows)


def ages_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"market_id": "1.1", "selection_id": 11, "off_lag_min": 2.0, "seen_t_60": None, "age_t_60_min": None,
         "seen_t_15": 4.0, "age_t_15_min": 5.0, "seen_t_1": 3.5, "age_t_1_min": 0.5},
        {"market_id": "1.1", "selection_id": 22, "off_lag_min": 2.0, "seen_t_60": None, "age_t_60_min": None,
         "seen_t_15": 1.7, "age_t_15_min": 1.0, "seen_t_1": 1.99, "age_t_1_min": 15.0},   # disagrees with the table
    ])


def built():
    return latebook.build(latebook.us_rows(hist_fixture()), oos_fixture(), ages_fixture())


def test_build_accounts_for_every_row_and_sets_markets_aside_by_name():
    rows, rep = built()
    assert rep["rows_in"] == 9 and rep["rows_out"] == 8 and rep["rows_in_minus_out_equals_dropped"]
    assert rep["rows_dropped"] == {"not a runner (status not WINNER or LOSER)": 1, "ran without a usable BSP (none, or infinite)": 0}
    kind = rows.groupby("market_id")["kind"].first().to_dict()
    assert kind == {1: latebook.THOROUGHBRED, 2: latebook.THOROUGHBRED, 3: latebook.OTHER_BREED, 4: latebook.NO_MODEL}
    assert rep["m0_join"]["runners_with_m0"] == 6 and rep["m0_join"]["result_agrees_with_m0_file"] == [6, 6]
    assert rep["removed_runners_with_a_price"]["t_1"] == 1
    assert rows.loc[rows["market_id"] == 1, "removed_after_t_1"].all()
    assert not rep["census_check"]["markets"]["agrees"]             # a fixture is not the census


def test_an_infinite_bsp_is_no_price_and_its_race_is_not_sampled():
    """Betfair writes a BSP of Infinity where nothing matched at the SP (FIXTURE: market 1.2's loser)."""
    h = hist_fixture()
    h.loc[(h["market_id"] == "1.2") & (h["selection_id"] == 22), ["bsp", "ltp_t_1"]] = [float("inf"), 2.3]
    rows, rep = latebook.build(latebook.us_rows(h), oos_fixture())
    assert rep["rows_with_an_infinite_bsp"] == 1 and rep["rows_in_minus_out_equals_dropped"]
    assert rep["rows_dropped"]["ran without a usable BSP (none, or infinite)"] == 1
    assert rep["markets_with_a_starter_without_a_usable_bsp"] == 1
    d, srep = latebook.sample(rows, "t_1")
    assert set(d["market_id"]) == {1} and srep["dropped_races"]["a starter without a usable BSP"] == 1
    assert srep["races_in_minus_out_equals_dropped"] and np.isfinite(np.log(d["p_bsp"])).all()
    assert latebook.fold_counts(rows)["t_1"]["races"] == 1


def test_an_age_is_kept_only_for_the_price_the_table_holds():
    rows, rep = built()
    m1 = rows[rows["market_id"] == 1].set_index("selection_id")
    assert m1.loc[11, "age_t_1_min"] == 0.5 and np.isnan(m1.loc[22, "age_t_1_min"])
    assert rep["ages_join"]["t_1"] == {"table_prices": 7, "bundle_pass_agrees": 1}
    assert rep["ages_join"]["runners_found_in_the_bundle_pass"] == 2


def test_full_book_needs_a_price_on_every_runner_that_ran():
    rows, _ = built()
    full = rows.assign(f=latebook.full_book(rows, "t_1")).groupby("market_id")["f"].first().to_dict()
    assert full == {1: True, 2: False, 3: True, 4: True}            # the removed runner of market 1 is not counted
    fresh = rows.assign(f=latebook.fresh_book(rows, "t_1")).groupby("market_id")["f"].first().to_dict()
    assert fresh == {1: False, 2: False, 3: False, 4: False}        # an unknown age is not fresh


def test_step1_reads_no_result_and_counts_the_full_books():
    rows, _ = built()
    s = latebook.step1(rows.drop(columns=["won", "won_m0_file"]))    # would raise if a table read the result
    assert s["by_kind"][latebook.THOROUGHBRED]["markets"] == 2
    assert s["full_book_proxy"]["t_1"]["every_runner_has_a_price"] == 1
    assert s["full_book_proxy"]["t_1"]["share"] == 0.5
    assert s["registered_fold_sizes"]["t_1"]["fit"]["races"] == 1 and s["registered_fold_sizes"]["t_1"]["score"]["races"] == 0
    assert s["set_aside_by_name"] == {"Fixture Downs (Harness) | Fixture Park": 1}
    assert s["ltp_over_bsp_thoroughbred"]["t_1"]["all"]["runners"] == 3
    assert s["thoroughbred_market_name_shapes"] == {"R# #f Claim": 2}
    assert s["thoroughbred_markets_named_in_yards"]["markets"] == 0
    assert latebook.YARDS_RE.search("R3 350y Mdn") and not latebook.YARDS_RE.search("R3 6f Claim")
    md = latebook.step1_markdown({"built_at": "FIXTURE", "step1": s, "build": built()[1]})
    assert "| thoroughbred | 2 | 4 |" in md and "\u2014" not in md


def test_the_sample_normalises_within_the_race():
    rows, _ = built()
    d, rep = latebook.sample(rows, "t_1")
    assert rep["races_out"] == 1 and rep["races_in_minus_out_equals_dropped"]
    assert rep["dropped_races"]["a runner without a last traded price at the mark"] == 1
    for c in ("p_bsp", "p_ltp", "p_m0"):
        assert d[c].sum() == pytest.approx(1.0)
    assert d.set_index("selection_id").loc[11, "p_ltp"] == pytest.approx((1 / 3.5) / (1 / 3.5 + 1 / 1.65))


# ------------------------------------------------------------------------------------------------ the two measures

def synthetic(n_races: int, seed: int, date: str, first: int = 1, shuffle: bool = False) -> pd.DataFrame:
    """FIXTURE. Races of 5-10 runners. The BSP chance is drawn; M0 is the BSP chance with heavy noise; the last
    traded price is the BSP chance with its own noise, so that M0 holds something the price does not.
    The winner is drawn from the BSP chance. shuffle deals M0 at random within the race."""
    rng = np.random.default_rng(seed)
    out = []
    for m in range(first, first + n_races):
        n = int(rng.integers(5, 11))
        p = rng.dirichlet(np.full(n, 2.0))
        m0 = p * np.exp(rng.normal(0, 0.5, n))
        if shuffle:
            m0 = rng.permutation(m0)
        ltp = p * np.exp(rng.normal(0, 0.25, n))
        w = rng.choice(n, p=p)
        for i in range(n):
            out.append({"market_id": m, "selection_id": i, "date": date, "won": int(i == w), "bsp": 1 / p[i],
                        "p_bsp": p[i], "p_ltp": ltp[i] / ltp.sum(), "p_m0": m0[i] / m0.sum()})
    return pd.DataFrame(out)


SPEC = {"fit": ["2024-01-01", "2025-06-30"], "score": ["2025-07-01", "2026-09-30"], "columns": ["p_ltp", "p_m0"],
        "min_score_races": 500}


def folds(shuffle=False, n=3000):
    return pd.concat([synthetic(n, 21, "2025-01-15", shuffle=shuffle),
                      synthetic(n, 22, "2025-08-15", first=n + 1, shuffle=shuffle)], ignore_index=True)


def test_a_forecast_with_its_own_information_passes_both_measures():
    d = folds()
    a = latebook.forecast_test(d, SPEC)
    assert a["verdict"] == "pass" and a["exponents"]["blend_b_m0"] > 0
    assert a["blend_minus_ltp"]["ci90"][1] < 0 and a["blend_minus_ltp_rescaled"]["ci90"][1] < 0
    assert a["score_fold_mae"]["blend"] < a["score_fold_mae"]["ltp_rescaled"] <= a["score_fold_mae"]["ltp_as_it_stands"] + 1e-9
    b = latebook.winner_test(d, SPEC)
    assert b["stage_b"]["coef"]["p_m0"] > 0 and b["score_fold"]["races"] == 3000
    assert b["verdict"] in ("pass", "fail")                 # a noisy copy of the BSP may or may not clear the bar


def test_a_shuffled_forecast_fails_both_measures():
    d = folds(shuffle=True)
    a = latebook.forecast_test(d, SPEC)
    assert a["verdict"] == "fail" and abs(a["exponents"]["blend_b_m0"]) < 0.05 + 1e-9
    assert latebook.winner_test(d, SPEC)["verdict"] == "fail"


def test_too_few_scored_races_is_underpowered_whatever_the_numbers():
    d = folds(n=300)
    assert latebook.forecast_test(d, SPEC)["verdict"] == "underpowered"
    assert latebook.winner_test(d, SPEC)["verdict"] == "underpowered"


def test_the_winner_test_drops_dead_heats_and_cannot_fit_an_outcome():
    d = folds(n=600)
    d.loc[d["market_id"] == 1, "won"] = 1
    b = latebook.winner_test(d, SPEC)
    assert b["dropped_races"] == {"not exactly one winner": 1}
    with pytest.raises(ValueError):
        benter.fit(d[d["market_id"] > 1], ["p_ltp", "won"], latebook.WHITELIST)


def test_the_drift_table_is_five_equal_fifths_and_shows_the_noise_caveat():
    d = folds(n=400)
    t = latebook.drift(d)
    assert len(t["by_fifth"]) == 5 and sum(v["runners"] for v in t["by_fifth"].values()) == t["runners"] == len(d)
    assert t["slope_of_move_on_disagreement"] > 0           # the fixture's price noise alone gives a slope
    shuffled = latebook.drift(folds(shuffle=True, n=400))
    assert shuffled["slope_of_move_on_disagreement"] > 0    # even a forecast dealt at random: the caveat, shown
    assert "No P&L" in latebook.DRIFT_CAVEAT


# ------------------------------------------------------------------------------------------------- read once, guarded

def _ledger(tmp_path, *lines) -> str:
    p = tmp_path / "ledger.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return str(p)


REG = {"kind": "preregistration", "tag": "us-latebook-FIXTURE", "spec": SPEC}


def test_a_read_needs_its_registration_and_is_read_once(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(SystemExit, match="not registered"):
        latebook.main(["--read", "--tag", "us-latebook-FIXTURE", "--ledger", _ledger(tmp_path, {"kind": "x", "tag": "y"}),
                       "--store-root", str(tmp_path), "--out", str(tmp_path / "o")])
    done = _ledger(tmp_path, REG, {"kind": "result", "tag": "us-latebook-FIXTURE"})
    with pytest.raises(SystemExit, match="read once"):
        latebook.main(["--read", "--tag", "us-latebook-FIXTURE", "--ledger", done, "--store-root", str(tmp_path),
                       "--out", str(tmp_path / "o")])


def _store(tmp_path) -> Path:
    """FIXTURE store: the hand-built table and M0 file under a folder, enough for a read to finish."""
    store = tmp_path / "store"
    (store / "betfair_historic").mkdir(parents=True)
    (store / "us").mkdir()
    hist_fixture().to_parquet(store / "betfair_historic" / "horse_racing_win_2025.parquet", index=False)
    oos_fixture().to_parquet(store / "us" / "model_report_oos.parquet", index=False)
    return store


def _read_on_actions(tmp_path, monkeypatch, event, attempt) -> int:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    return latebook.main(["--read", "--tag", "us-latebook-FIXTURE", "--ledger", _ledger(tmp_path, REG),
                          "--store-root", str(_store(tmp_path)), "--out", str(tmp_path / "o")])


@pytest.mark.parametrize("event,attempt,why", [("push", "1", "only from workflow_dispatch"),
                                               ("workflow_dispatch", "2", "not re-run")])
def test_on_actions_a_read_runs_only_from_a_first_dispatch(tmp_path, monkeypatch, event, attempt, why):
    """The store is populated and the tag registered, so the guard is the only thing that can stop the read: with
    the guard taken out of main() the read would finish and this would fail."""
    with pytest.raises(SystemExit, match=why):
        _read_on_actions(tmp_path, monkeypatch, event, attempt)
    assert not (tmp_path / "o" / "us_latebook_read.json").exists()         # stopped before anything was read


def test_on_actions_a_first_dispatch_reads(tmp_path, monkeypatch):
    assert _read_on_actions(tmp_path, monkeypatch, "workflow_dispatch", "1") == 0
    assert (tmp_path / "o" / "us_latebook_read.json").exists()


def test_the_cli_runs_end_to_end_on_a_local_store(tmp_path, monkeypatch):
    """FIXTURE store: the hand-built table and M0 file under a folder; step 1, then the read against a registration."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    store = _store(tmp_path)
    out = tmp_path / "out"
    assert latebook.main(["--step1", "--store-root", str(store), "--out", str(out)]) == 0
    s = json.loads((out / "us_latebook_step1.json").read_text())
    assert s["build"]["rows_in"] == 9 and s["step1"]["full_book_proxy"]["t_1"]["every_runner_has_a_price"] == 1
    assert latebook.main(["--read", "--tag", "us-latebook-FIXTURE", "--ledger", _ledger(tmp_path, REG),
                          "--store-root", str(store), "--out", str(out)]) == 0
    r = json.loads((out / "us_latebook_read.json").read_text())
    assert r["read"]["judged"] == {"a_bsp_forecast": "no data found: a fold is empty",
                                   "b_winner": "no data found: a fold is empty"}
    assert "drift" in r["riders"]


def test_the_read_runs_end_to_end_on_tables_with_a_bundle(tmp_path, monkeypatch):
    """FIXTURE store built from the seeded races: the historic table, the M0 file and a small tar of stream files,
    through the CLI as the workflow runs it (step 1 with the bundle pass, then the read with its riders)."""
    import io
    import tarfile
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    d = folds(n=700)
    off = np.where(d["date"] == "2025-01-15", "2025-01-15T18:00:00.000Z", "2025-08-15T18:00:00.000Z")
    hist = pd.DataFrame({"market_id": "1." + d["market_id"].astype(str), "event_id": 1, "country": "US",
                         "venue": "Fixture Park", "market_time": off, "market_name": "R1 6f Claim",
                         "selection_id": d["selection_id"], "runner_name": "h",
                         "runner_status": np.where(d["won"] == 1, "WINNER", "LOSER"), "won": d["won"],
                         "bsp": d["bsp"], "ltp_first": None, "ltp_t_1440": None, "ltp_t_60": None,
                         "ltp_t_15": 1 / d["p_ltp"], "ltp_t_1": 1 / d["p_ltp"], "ltp_close": 1 / d["p_ltp"]})
    oos = pd.DataFrame({"market_id": d["market_id"], "selection_id": d["selection_id"], "meeting_date": d["date"],
                        "track": "Fixture Park", "p_m0": d["p_m0"], "won": d["won"], "bsp": d["bsp"]})
    store = tmp_path / "store"
    (store / "betfair_historic").mkdir(parents=True)
    (store / "us").mkdir()
    hist.to_parquet(store / "betfair_historic" / "horse_racing_win_2025.parquet", index=False)
    oos.to_parquet(store / "us" / "model_report_oos.parquet", index=False)
    tar = tmp_path / "bundle.tar"
    with tarfile.open(tar, "w") as t:
        for i, raw in enumerate((stream_file(), stream_file(country="GB"))):
            info = tarfile.TarInfo(f"BASIC/2025/Jun/15/1/1.50{i}.bz2")
            info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
    ages, rep = latebook.stream_bundle(str(tar))
    assert rep["files"] == 2 and rep["markets"] == 1 and len(ages) == 2
    out = tmp_path / "out"
    spec = dict(SPEC, min_score_races=500)
    led = _ledger(tmp_path, dict(REG, spec=spec))
    assert latebook.main(["--step1", "--store-root", str(store), "--bundle", str(tar), "--out", str(out)]) == 0
    s = json.loads((out / "us_latebook_step1.json").read_text())
    assert s["step1"]["registered_fold_sizes"]["t_1"]["fit"]["races"] == 700
    assert s["step1"]["registered_fold_sizes"]["t_1"]["score"]["races"] == 700
    assert s["build"]["sources"]["bundle_pass"]["runners"] == 2
    assert latebook.main(["--read", "--tag", "us-latebook-FIXTURE", "--ledger", led, "--store-root", str(store),
                          "--bundle", str(tar), "--out", str(out)]) == 0
    r = json.loads((out / "us_latebook_read.json").read_text())
    assert r["read"]["judged"]["a_bsp_forecast"] == "pass"
    assert r["read"]["marks"]["t_1"]["b_winner"]["score_fold"]["races"] == 700
    assert r["read"]["marks"]["t_15"]["role"].startswith("secondary")
    assert "error" not in r["riders"] and len(r["riders"]["drift"]["t_1"]["score_fold"]["by_fifth"]) == 5
    assert r["riders"]["fresh_prices"]["t_1"]["sample"]["races_out"] == 0      # no age in the fixture bundle: none is fresh


def test_the_workflow_reads_only_on_a_first_dispatch_and_writes_nothing():
    text = (ROOT / ".github" / "workflows" / "us-latebook.yml").read_text()
    wf = yaml.safe_load(text)
    on = wf[True] if True in wf else wf["on"]
    assert on["push"]["branches"] == ["claude/us-betfair-model-*"]
    assert wf["permissions"] == {"contents": "read"}
    step = next(s for s in wf["jobs"]["latebook"]["steps"] if s.get("name") == "Late book")
    assert "github.event_name == 'workflow_dispatch' && inputs.mode || 'step1'" in step["env"]["MODE"]
    run = step["run"]
    assert '"$EVENT" != "workflow_dispatch"' in run and '"$ATTEMPT" != "1"' in run
    assert "FETCH_HEAD:reports/research_ledger.jsonl" in run
    for banned in ("BETFAIR", "put_object", "aws s3 cp", "aws s3 sync", "us.bettor", "us-stream"):
        assert banned not in text
    assert "put" not in (ROOT / "us" / "latebook.py").read_text().replace("output", "").replace("input", "")

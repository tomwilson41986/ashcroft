"""us/tom_plus.py. Every horse, line, figure, pick, rating, forecast, price flag and result here is a FIXTURE dealt
by a seeded generator for the test: none is a real race, a real HRN or Cramer figure, a real forecast or a real
result. No coefficient fitted here is the registered one."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from us import hc_inputs
from us import tom_plus as M

ROOT = Path(M.__file__).resolve().parents[1]
SLUG, BF_TRACK, CODE = "belmont-park", "Belmont Park", "BEL"
FIT_DAYS = ["2026-12-15", "2026-12-16", "2026-12-17"]
SCORE_DAYS = ["2026-12-18", "2026-12-19", "2026-12-20"]
LINES = ["6/5", "2/1", "5/2", "7/2", "9/2", "6/1", "8/1", "10/1", "15/1", "20/1"]


def fixture(days=FIT_DAYS + SCORE_DAYS, seed=11, races_a_day=10, field=6) -> dict:
    """FIXTURE tables: the HRN feed's entries (a morning page at 16:18 UTC and an evening page), Betfair targets,
    the nightly forecasts and the panel. The winner is drawn from the morning line's chance, so the line carries
    information and the dealt forecast carries less."""
    from us.hrn_join import line_decimal
    rng = np.random.default_rng(seed)
    ent, tg, fc, pan = [], [], [], []
    sel = 1000
    for d, day in enumerate(days):
        for race in range(1, races_a_day + 1):
            mid = f"9{d:02d}{race:03d}"
            ml = rng.choice(LINES, field, replace=True)
            p = np.array([1 / line_decimal(x) for x in ml])
            p = p / p.sum()
            win = int(rng.choice(field, p=p))
            noisy = p * np.exp(rng.normal(0, 0.8, field))
            noisy = noisy / noisy.sum()
            figs = rng.integers(60, 100, field)
            top = int(rng.integers(0, field))
            for i in range(field):
                sel += 1
                horse = f"Fixture {day[-2:]} R{race} H{i}"
                for kind, stamp, spd in (("morning", f"{day}T16:18:00Z", "" if i == 0 else str(figs[i])),
                                         ("evening", f"{day}T23:59:00Z", "150")):
                    ent.append({"slug": SLUG, "race_date": day, "kind": kind, "race": race, "program": str(i + 1),
                                "pp": str(i + 1), "horse": horse, "sire": "", "trainer": "", "jockey": "",
                                "ml_text": ml[i], "scratched": 0, "also_eligible": 0, "last_speed": spd,
                                "fetched_at_utc": stamp})
                tg.append({"market_id": mid, "selection_id": sel, "horse": horse, "track": BF_TRACK,
                           "meeting_date": day, "race_no": race, "bsp": 5.0, "won": int(i == win)})
                fc.append({"market_id": mid, "selection_id": sel, "horse": horse, "track": BF_TRACK,
                           "race_no": race, "meeting_date": day, "p_tom_blind": float(noisy[i])})
                if race % 2:                                            # the panel holds the odd races only
                    pan.append({"date": day, "market_id": mid, "selection_id": sel, "forward": True,
                                "hrn_r1": float(i == top), "in_top4": float(i in (top, (top + 1) % field)),
                                "psr_z": float(rng.normal()), "psr_held": race % 4 == 1})
    return {"entries": pd.DataFrame(ent), "targets": pd.DataFrame(tg), "forecasts": pd.DataFrame(fc),
            "panel": pd.DataFrame(pan)}


def assembled(fx, lo, hi, hc=None):
    hrn, _ = M.hrn_rows(fx["entries"])
    return M.assemble(M.spine(fx["targets"], lo, hi), hrn, fx["forecasts"], fx["panel"], hc)


def labelled(fx, lo=FIT_DAYS[0], hi=FIT_DAYS[-1]):
    q, rep = M.qualify(assembled(fx, lo, hi), need_hc=False)
    r, lrep = M.with_labels(q, fx["targets"])
    return r, rep, lrep


COEF = {"ln_tom": 0.4, "ml_lp": 0.6, "spd_last_z": 0.1, "spd_none": -0.2, "pp_r1": 0.3, "pp_top4": 0.1, "psr_z": 0.05}


# ------------------------------------------------------------------------------------------------------ the chance

def test_the_chance_is_a_softmax_within_each_race():
    r, rep, _ = labelled(fixture())
    assert rep["races_out"] == 30 and rep["runners_out"] == 180 and rep["races_in_minus_out_equals_left_out"]
    r["p"] = M.probabilities(r, COEF)
    assert np.allclose(r.groupby("market_id")["p"].sum().to_numpy(), 1.0, atol=1e-12) and (r["p"] > 0).all()
    assert np.allclose(np.exp(r["ln_tom"]).groupby(r["market_id"]).sum().to_numpy(), 1.0, atol=1e-12)
    assert rep["races_with_power_picks"] == 15 and 0 < rep["races_with_cramer"] < 15
    assert (r.loc[r["has_pp"] == 0, ["pp_r1", "pp_top4", "psr_z"]] == 0).all().all()   # a race the panel lacks takes 0
    assert (r.loc[r["has_psr"] == 0, "psr_z"] == 0).all() and (r.loc[r["has_psr"] == 1, "psr_z"] != 0).any()


def test_a_scratched_runner_is_a_renormalisation_and_nothing_else():
    fx = fixture()
    full, _, _ = labelled(fx)
    full["p"] = M.probabilities(full, COEF)
    mid = full["market_id"].iloc[0]
    race = full[full["market_id"] == mid]
    out = race[race["won"] == 0].iloc[0]                      # a runner that did not win is scratched: no BSP
    t = fx["targets"].copy()
    t.loc[t["selection_id"].astype(str) == out["selection_id"], "bsp"] = np.nan
    cut, _, _ = labelled(dict(fx, targets=t))
    cut["p"] = M.probabilities(cut, COEF)
    left = cut[cut["market_id"] == mid].set_index("selection_id")["p"]
    assert len(left) == len(race) - 1 and abs(left.sum() - 1) < 1e-12
    ref = race[race["selection_id"] != out["selection_id"]].set_index("selection_id")["p"] / (1 - out["p"])
    assert np.allclose(left.to_numpy(), ref.loc[left.index].to_numpy(), atol=1e-12)
    same = cut[cut["market_id"] != mid]
    assert np.allclose(same["p"].to_numpy(), full[full["market_id"] != mid]["p"].to_numpy(), atol=1e-12)


def test_only_an_early_morning_page_is_read():
    fx = fixture()
    m = M.morning_entries(fx["entries"])
    assert set(m["kind"]) == {"morning"} and len(m) == len(fx["entries"]) // 2
    base, _ = M.hrn_rows(fx["entries"])
    assert base["spd_last_z"].abs().max() < 5                 # the evening page's 150 was never read
    early_evening = fx["entries"].copy()                      # an evening page stamped early is still not a morning page
    early_evening.loc[early_evening["kind"] == "evening", "fetched_at_utc"] = early_evening["race_date"] + "T16:00:00Z"
    assert set(M.morning_entries(early_evening)["kind"]) == {"morning"}
    assert M.hrn_rows(early_evening)[0]["spd_last_z"].abs().max() < 5
    late = fx["entries"].copy()
    late.loc[late["kind"] == "morning", "fetched_at_utc"] = late["race_date"] + "T16:30:00Z"   # at the cut: too late
    rows, rep = M.hrn_rows(late)
    assert len(rows) == 0 and rep["rows_on_an_early_morning_page"] == 0
    q, qrep = M.qualify(M.assemble(M.spine(fx["targets"], FIT_DAYS[0], FIT_DAYS[-1]), rows, fx["forecasts"],
                                   fx["panel"]), need_hc=False)
    assert len(q) == 0 and qrep["races_left_out"][M.REASONS[1]] == 30


def test_a_race_missing_a_forecast_or_a_p_hc_is_left_out_and_counted():
    fx = fixture()
    drop = fx["forecasts"]["selection_id"].iloc[0]
    q, rep = M.qualify(assembled(dict(fx, forecasts=fx["forecasts"][fx["forecasts"]["selection_id"] != drop]),
                                 FIT_DAYS[0], FIT_DAYS[-1]), need_hc=False)
    assert rep["races_left_out"][M.REASONS[2]] == 1 and rep["races_out"] == 29
    q, rep = M.qualify(assembled(fx, FIT_DAYS[0], FIT_DAYS[-1]), need_hc=True)
    assert rep["races_left_out"][M.REASONS[3]] == 30 and len(q) == 0


def test_no_outcome_column_reaches_a_feature():
    fx = fixture()
    sp = M.spine(fx["targets"], FIT_DAYS[0], SCORE_DAYS[-1])
    assert not {"bsp", "won"} & set(sp.columns)
    q, _ = M.qualify(assembled(fx, FIT_DAYS[0], FIT_DAYS[-1]), need_hc=False)
    assert not {"bsp", "won"} & set(q.columns)
    flipped = fx["targets"].assign(won=1 - fx["targets"]["won"])
    q2, _ = M.qualify(assembled(dict(fx, targets=flipped), FIT_DAYS[0], FIT_DAYS[-1]), need_hc=False)
    assert np.array_equal(M.design(q), M.design(q2))


# --------------------------------------------------------------------------------------------------------- the fit

def test_the_fit_reads_nothing_after_the_cut_and_finds_the_fixture_signal():
    fx = fixture()
    r, _, lrep = labelled(fx)
    assert lrep["races_out"] == 30
    model = M.fit(r)
    assert model["converged"] and model["sample"]["dates"] == [FIT_DAYS[0], FIT_DAYS[-1]]
    assert model["coef"]["ml_lp"] > 0                          # the fixture's winner is drawn from the line
    assert list(model["coef"]) == list(M.COLUMNS) and len(M.COLUMNS) == 7
    late, _, _ = labelled(fx, FIT_DAYS[0], SCORE_DAYS[0])
    with pytest.raises(AssertionError, match="outside"):
        M.fit(late)


def test_the_frozen_file_is_refused_unless_its_hash_is_the_registered_one(tmp_path):
    r, _, _ = labelled(fixture())
    model = M.fit(r)
    path = tmp_path / M.FROZEN_NAME
    sha = M.write_frozen(model, path)
    assert M.load_frozen(path, sha)["coef"] == model["coef"]
    assert M.write_frozen(model, tmp_path / "again.json") == sha          # the same bytes on a rerun
    with pytest.raises(ValueError, match="no frozen sha256"):
        M.load_frozen(path, "")
    with pytest.raises(ValueError, match="is not the registered"):
        M.load_frozen(path, "0" * 64)
    edited = dict(model, coef=dict(model["coef"], ml_lp=9.0))
    path.write_bytes(M.frozen_bytes(edited))
    with pytest.raises(ValueError, match="is not the registered"):
        M.load_frozen(path, sha)
    for other in (dict(model, train_cut="2026-12-30"), dict(model, **{"lambda": 0.1}), dict(model, tag="another"),
                  dict(model, fit_from="2026-11-01")):
        with pytest.raises(ValueError, match="not this module's"):
            M.load_frozen(path, M.write_frozen(other, path))


# ------------------------------------------------------------------------------------------------------- the guards

REG = {"when": "2026-12-17T12:16Z", "kind": "preregistration", "tag": M.TAG, "question": "fixture", "design": "fixture",
       "spec": M.code_spec()}
AMEND = {"when": "2026-12-19T09:00Z", "kind": "preregistration-amendment", "tag": M.TAG,
         "spec": {"frozen_sha256": "a" * 64}}
RESULT = {"when": "2027-01-20T09:00Z", "kind": "result", "tag": M.TAG}
DISPATCH = {"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_RUN_ATTEMPT": "1"}


def _ledger(tmp_path, *lines):
    p = tmp_path / "ledger.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return p


def test_the_read_guard(tmp_path):
    from sources.common import Store
    store = Store(root=tmp_path / "store")
    with pytest.raises(SystemExit, match="not registered"):
        M.read_gate(_ledger(tmp_path, {"when": "x", "kind": "result", "tag": "another-tag"}), store, DISPATCH)
    with pytest.raises(SystemExit, match="no frozen sha256"):
        M.read_gate(_ledger(tmp_path, REG), store, DISPATCH)
    with pytest.raises(SystemExit, match="read once"):
        M.read_gate(_ledger(tmp_path, REG, AMEND, RESULT), store, DISPATCH)
    ok = _ledger(tmp_path, REG, AMEND)
    assert M.read_gate(ok, store, DISPATCH)["frozen_sha256"] == "a" * 64
    with pytest.raises(SystemExit, match="not the registered spec on \\['lambda', 'n_races'\\]"):
        M.read_gate(_ledger(tmp_path, dict(REG, spec=dict(REG["spec"], n_races=800, **{"lambda": 0.5})), AMEND),
                    store, DISPATCH)
    refit = dict(AMEND, when="2026-12-25T09:00Z", spec={"frozen_sha256": "b" * 64})
    with pytest.raises(SystemExit, match="2 different frozen hashes"):                # a refit is a new registration
        M.read_gate(_ledger(tmp_path, REG, AMEND, refit), store, DISPATCH)
    assert M.read_gate(_ledger(tmp_path, REG, AMEND, dict(AMEND)), store, DISPATCH)   # the same hash twice is one
    with pytest.raises(SystemExit, match="only from workflow_dispatch"):
        M.read_gate(ok, store, dict(DISPATCH, GITHUB_EVENT_NAME="push"))
    with pytest.raises(SystemExit, match="not re-run"):
        M.read_gate(ok, store, dict(DISPATCH, GITHUB_RUN_ATTEMPT="2"))
    store.put(M.READ_MARK_KEY, b"{}")
    with pytest.raises(SystemExit, match="already been started"):
        M.read_gate(ok, store, DISPATCH)


def test_the_registration_is_in_the_ledger_and_matches_the_module():
    r = M.registered()
    reg = r["registration"]
    assert reg is not None and reg["n_rules"] == 2 and reg["sport"] == "horse_racing"
    s = reg["spec"]
    assert (s["columns"], s["fit_from"], s["train_cut"], s["score_from"], s["n_races"], s["lambda"]) == (
        list(M.COLUMNS), M.FIT_FROM, M.TRAIN_CUT, M.SCORE_FROM, M.N_RACES, M.LAMBDA)
    M.spec_check(reg)                                          # every key of code_spec, as the fit and score check
    assert s["bet"] is False and s["bootstrap"] == {"n": M.BOOT_N, "seed": M.BOOT_SEED, "unit": "whole race days"}
    assert s["power"] == M.power_table()
    assert M.TRAIN_CUT < M.SCORE_FROM and reg["when"][:10] <= M.TRAIN_CUT      # registered before the scoring days
    assert "nothing to bet at the BSP" in reg["question"]
    if not r["results"]:
        assert M.FROZEN.exists() == bool(r["frozen_sha256"])    # no frozen file in the repo without its hash


def test_the_forecast_prefix_is_the_paper_trade_s():
    from us import tom_paper
    assert M.FORECAST_PREFIX == f"{tom_paper.PREFIX}/forecasts"


# ------------------------------------------------------------------------------------------------------- the scorer

def toy(days=8, races=5, gap=0.1, seed=3) -> pd.DataFrame:
    """A TOY set of winners' rows: p_tom_plus above p_tom_blind by a fixed log gap on every race."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        for k in range(races):
            p = float(rng.uniform(0.1, 0.4))
            rows.append({"market_id": f"{d}-{k}", "date": f"2026-12-{18 + d:02d}", "won": 1, "p_tom_blind": p,
                         "p_tom_plus": p * np.exp(gap), "p_hc": p * np.exp(rng.normal(-0.3, 0.2))})
    return pd.DataFrame(rows)


def test_the_scorer_on_a_toy_set():
    r = toy()
    ll = M.winners_ll(r)
    assert len(ll) == 40 and np.allclose(ll["plus"] - ll["tom_blind"], -0.1)
    pair = M.paired_by_day(ll, "plus", "tom_blind")
    assert pair["races"] == 40 and pair["days"] == 8 and pair["diff"] == pytest.approx(-0.1)
    assert pair["ci90"] == pytest.approx([-0.1, -0.1]) and pair["p_two_sided"] == 0.0
    rep = M.read(r)
    assert rep["pass"] and all(v["pass"] for v in rep["pairs"].values()) and rep["days"] == 8
    assert rep["winners_logloss"]["plus"] < rep["winners_logloss"]["tom_blind"]
    line = M.result_line(rep, "fixture-run", "a" * 64)
    assert line["tag"] == M.TAG and line["outcome"] == "pass" and line["result"]["plus_vs_tom"]["pass"]
    same = M.read(r.assign(p_tom_plus=r["p_tom_blind"]))
    assert not same["pass"] and not same["pairs"]["plus_vs_tom"]["pass"]         # no difference is not a pass
    worse = M.read(r.assign(p_tom_plus=r["p_tom_blind"] * np.exp(-0.1)))
    assert not worse["pass"] and worse["pairs"]["plus_vs_tom"]["ci90"][0] > 0   # Holm rejects, the wrong way


def test_holm_can_refuse_a_pair_whose_interval_is_below_zero(monkeypatch):
    """FIXTURE p values. 0.06 with 0.50 beside it: the 90% interval is below zero but Holm's first bar is 0.05, so
    the pair is not passed. 0.06 with 0.01 beside it: 0.01 clears 0.05, then 0.06 clears 0.10, and both pass."""
    def pairs(p_tom, p_hc):
        fixed = {"tom_blind": p_tom, "hc": p_hc}
        monkeypatch.setattr(M, "paired_by_day", lambda ll, a, b: {"races": 40, "days": 8, "diff": -0.1,
                                                                  "ci90": [-0.2, -0.01], "p_two_sided": fixed[b]})
        return M.read(toy())
    lone = pairs(0.06, 0.50)
    assert not lone["pairs"]["plus_vs_tom"]["pass"] and not lone["pairs"]["plus_vs_hc"]["pass"] and not lone["pass"]
    both = pairs(0.06, 0.01)
    assert both["pairs"]["plus_vs_tom"]["pass"] and both["pairs"]["plus_vs_hc"]["pass"] and both["pass"]


def test_the_bootstrap_resamples_whole_days():
    """One day carries the whole gap: by race the interval would be narrow, by day it must reach zero."""
    r = toy(days=6, races=20, gap=0.0)
    r.loc[r["date"] == "2026-12-18", "p_tom_plus"] *= np.exp(0.6)
    ll = M.winners_ll(r)
    by_day = M.paired_by_day(ll, "plus", "tom_blind")
    assert by_day["diff"] == pytest.approx(-0.1) and by_day["ci90"][1] == 0.0 and by_day["p_two_sided"] > 0.1
    one_day_each = M.paired_by_day(ll.assign(date=ll["market_id"]), "plus", "tom_blind")     # a race bootstrap
    assert one_day_each["ci90"][1] < 0


def test_the_power_figures():
    assert M.detectable(0.6956) == pytest.approx(0.0487, abs=5e-5)
    assert M.power(0.6956, M.detectable(0.6956)) == pytest.approx(M.POWER, abs=1e-9)
    assert M.power(0.5066, 0.020) < 0.5 < M.power(0.5066, 0.068)


# ------------------------------------------------------------------------------------------------ end to end, local

def _store(tmp_path, fx, monkeypatch):
    """FIXTURE files where the workflow's are: a store folder, the feed database and two empty CSVs."""
    monkeypatch.setattr(M, "FROZEN", tmp_path / "no_repo_copy.json")      # the real frozen file is not the fixture's
    from sources.common import Store
    from us import config
    from us import panel as P
    store = Store(root=tmp_path / "store")
    store.put_parquet(config.TARGETS_KEY, fx["targets"])
    for day, g in fx["forecasts"].groupby("meeting_date"):
        store.put_parquet(f"{M.FORECAST_PREFIX}/{day}.parquet", g)
    for day, g in fx["panel"].groupby("date"):
        store.put_parquet(f"{P.PANEL_PREFIX}/{day}.parquet", g)
    db = tmp_path / "feed.sqlite"
    con = sqlite3.connect(db)
    fx["entries"].to_sql("entries", con, index=False)
    pd.DataFrame(columns=list(hc_inputs.RESULTS_COLUMNS)).to_sql("results", con, index=False)
    con.close()
    pd.DataFrame(columns=list(hc_inputs.PP_KEEP)).to_csv(tmp_path / "pp.csv", index=False)
    pd.DataFrame(columns=list(hc_inputs.CRAMER_KEEP)).to_csv(tmp_path / "cramer.csv", index=False)
    for k, v in (("US_HRN_DB", db), ("US_PP_CSV", tmp_path / "pp.csv"), ("US_CRAMER_CSV", tmp_path / "cramer.csv")):
        monkeypatch.setenv(k, str(v))
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return store


def test_fit_then_score_end_to_end_on_fixtures(tmp_path, monkeypatch):
    fx = fixture()
    store = _store(tmp_path, fx, monkeypatch)
    root, out = str(tmp_path / "store"), tmp_path / "out"
    with pytest.raises(SystemExit, match="not registered"):
        M.main(["--task", "fit", "--store-root", root, "--ledger", str(_ledger(tmp_path, RESULT | {"tag": "x"}))])
    ledger = _ledger(tmp_path, REG)
    assert M.main(["--task", "fit", "--store-root", root, "--ledger", str(ledger), "--out", str(out)]) == 0
    rep = json.loads((out / "us_tom_plus_fit.json").read_text())
    assert rep["model"]["sample"]["races"] == 30 and rep["model"]["sample"]["dates"][1] == M.TRAIN_CUT
    assert rep["cut"]["entries"]["rows_dropped_on_or_after"] == len(fx["entries"]) // 2
    sha = rep["frozen_sha256"]
    assert M.H.sha256(out / M.FROZEN_NAME) == sha and store.get(M.FROZEN_KEY) == (out / M.FROZEN_NAME).read_bytes()
    with pytest.raises(SystemExit, match="frozen once"):
        M.main(["--task", "fit", "--store-root", root, "--ledger", str(ledger)])
    with pytest.raises(SystemExit, match="no frozen sha256"):                  # no read before the hash is registered
        M.main(["--task", "score", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1]])
    ledger = _ledger(tmp_path, REG, rep["ledger_amendment"])
    with pytest.raises(SystemExit, match="not due: 30 of 1600"):
        M.main(["--task", "score", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1]])
    assert store.get(M.READ_MARK_KEY) is None                                    # a refusal reads and marks nothing
    assert M.main(["--task", "count", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1],
                   "--out", str(out)]) == 0
    counted = json.loads((out / "us_tom_plus_count.json").read_text())
    assert counted["sample"] == {"qualifying_races": 30, "trigger_races": 1600, "dates": [SCORE_DAYS[0], SCORE_DAYS[-1]],
                                 "due": False}
    assert "read" not in counted and set(counted["by_date"].values()) == {10}
    monkeypatch.setattr(M, "code_spec", lambda spec=M.code_spec(): spec)      # the fixture runs a smaller count
    monkeypatch.setattr(M, "N_RACES", 30)
    with pytest.raises(SystemExit, match=f"no day after {SCORE_DAYS[-1]}"):   # the last day's results may not be in
        M.main(["--task", "score", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1]])
    assert store.get(M.READ_MARK_KEY) is None
    monkeypatch.setattr(M, "N_RACES", 20)
    assert M.main(["--task", "score", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1],
                   "--out", str(out)]) == 0
    read = json.loads((out / "us_tom_plus_score.json").read_text())
    assert read["sample"]["sample_to"] == SCORE_DAYS[1] and read["read"]["races"] == 20      # no later date is read
    assert read["read"]["days"] == 2 and set(read["read"]["pairs"]) == {"plus_vs_tom", "plus_vs_hc"}
    assert read["ledger_result_line"]["result"]["frozen_sha256"] == sha
    assert store.get(M.READ_MARK_KEY) is not None and store.get(M.RESULT_KEY) is not None
    with pytest.raises(SystemExit, match="already been started"):
        M.main(["--task", "score", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1]])
    tampered = dict(rep["model"], coef=dict(rep["model"]["coef"], ml_lp=3.0))
    (tmp_path / "store" / M.FROZEN_KEY).write_bytes(M.frozen_bytes(tampered))
    (tmp_path / "store" / M.READ_MARK_KEY).unlink()
    with pytest.raises(SystemExit, match="is not the registered"):
        M.main(["--task", "score", "--store-root", root, "--ledger", str(ledger), "--to", SCORE_DAYS[-1]])


def test_predict_for_a_day_prices_the_forecast_runners_without_a_result(tmp_path, monkeypatch):
    fx = fixture()
    store = _store(tmp_path, fx, monkeypatch)
    r, _, _ = labelled(fx)
    frame, rep = M.predict_day(store, SCORE_DAYS[0], M.fit(r))
    assert len(frame) == 60 and rep["qualify"]["races_out"] == 10
    assert np.allclose(frame.groupby("market_id")["p_tom_plus"].sum().to_numpy(), 1.0, atol=1e-12)
    assert not {"bsp", "won"} & set(frame.columns)


# ----------------------------------------------------------------------------------------------------- the workflow

def test_the_workflow_runs_only_from_a_dispatch_and_reaches_no_market():
    text = (ROOT / ".github" / "workflows" / "us-tom-plus.yml").read_text()
    wf = yaml.safe_load(text)
    assert set(wf[True]) == {"workflow_dispatch"}                               # yaml reads the key 'on' as True
    assert wf[True]["workflow_dispatch"]["inputs"]["task"]["options"] == ["count", "fit", "predict", "score"]
    assert wf["permissions"] == {"contents": "read"}
    assert "BETFAIR" not in text and "horsetourneys" not in text and "us.bettor" not in text
    job = wf["jobs"]["tom_plus"]
    assert job["runs-on"] == "ubuntu-latest"
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert "python -m us.tom_plus --task" in runs and "tests/test_us_tom_plus.py" in runs

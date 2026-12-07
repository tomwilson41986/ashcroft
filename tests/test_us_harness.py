"""us/folds.py and us/block_batch.py on hand-built tables (test fixtures: no figure here is market data, except where
a test reads a stored read JSON from reports/, named in the test)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from us import block_batch as B
from us import folds as F

ROOT = Path(__file__).resolve().parents[1]


def _days(lo, hi):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(lo, hi)]


# ------------------------------------------------------------------------------------------------------------- splits

def test_monthly_folds_boundaries_purge_and_inner_folds():
    fl = F.monthly_folds("2025-04", "2025-06", "2025-01-01")
    assert [f.name for f in fl] == ["2025-04", "2025-05", "2025-06"]
    a = fl[0]
    assert (a.fit_before, a.test_from, a.test_to) == ("2025-03-31", "2025-04-01", "2025-04-30")
    assert a.purged() == ["2025-03-31"]
    # inner folds: the last three months of the fit window (Jan has nothing to fit before it, so it is not one)
    assert [(i.name, i.fit_before, i.test_from, i.test_to) for i in a.inner] == [
        ("inner-2025-02", "2025-01-31", "2025-02-01", "2025-02-28"),
        ("inner-2025-03", "2025-02-28", "2025-03-01", "2025-03-30")]
    c = fl[2]
    assert [i.name for i in c.inner] == ["inner-2025-03", "inner-2025-04", "inner-2025-05"]
    assert c.inner[-1].test_to == "2025-05-30"              # the inner test stops at the outer purge
    for f in fl:
        for i in f.inner:
            assert pd.Timestamp(i.test_to) < pd.Timestamp(f.fit_before)     # no inner fold reads the outer test


def test_masks_keep_the_purged_day_out_of_both_sides():
    dates = pd.Series(_days("2025-01-01", "2025-05-31"))
    f = F.monthly_folds("2025-04", "2025-04", "2025-01-01")[0]
    fit, test = f.fit_mask(dates), f.test_mask(dates)
    assert not (fit & test).any()
    assert dates[fit].max() == "2025-03-30" and dates[test].min() == "2025-04-01" and dates[test].max() == "2025-04-30"
    assert "2025-03-31" not in set(dates[fit | test])
    assert F.monthly_folds("2025-04", "2025-04", "2025-01-01", purge_days=0)[0].fit_before == "2025-04-01"


def test_folds_stop_the_day_before_the_lockbox_and_the_date_is_an_argument():
    fl = F.monthly_folds("2026-11", "2027-01", "2026-01-01")
    assert [f.name for f in fl] == ["2026-11", "2026-12"]
    assert fl[-1].test_to == "2026-12-07"
    other = F.monthly_folds("2026-11", "2027-01", "2026-01-01", lockbox_start="2027-01-15")
    assert [f.name for f in other] == ["2026-11", "2026-12", "2027-01"] and other[-1].test_to == "2027-01-14"
    assert F.LOCKBOX_START == "2026-12-08"


def test_lockbox_guard_raises_on_any_row_on_or_after_the_start():
    ok = pd.DataFrame({"meeting_date": ["2026-11-30", "2026-12-07"]})
    assert F.lockbox_guard(ok)["last_date"] == "2026-12-07"
    with pytest.raises(F.LockboxError, match="1 rows dated on or after"):
        F.lockbox_guard(pd.DataFrame({"meeting_date": ["2026-12-07", "2026-12-08"]}))
    with pytest.raises(F.LockboxError):
        F.lockbox_guard(ok, start="2026-12-01")              # overridable by argument
    with pytest.raises(F.LockboxError, match="no 'meeting_date'"):
        F.lockbox_guard(pd.DataFrame({"x": [1]}))
    with pytest.raises(F.LockboxError, match="no meeting_date"):
        F.lockbox_guard(pd.DataFrame({"meeting_date": ["2026-11-30", None]}))
    kept, rep = F.cut_lockbox(pd.DataFrame({"meeting_date": ["2026-12-06", "2026-12-08", "2027-01-01"]}))
    assert len(kept) == 1 and rep["rows_dropped_lockbox"] == 2 and rep["rows"] == 1
    with pytest.raises(F.LockboxError):
        F.folds_for(pd.DataFrame({"meeting_date": ["2026-01-01", "2026-12-09"]}), "2026-06")


def test_yearly_folds_are_walk_forwards_own_split():
    d = pd.DataFrame({"meeting_date": _days("2016-12-25", "2018-01-05")})
    d["date"] = pd.to_datetime(d["meeting_date"])
    assert B.same_rows_as_walk_forward(d, [2017, 2018]) == {2017: True, 2018: True}
    f = F.yearly_folds([2018])[0]
    assert f.purged() == [] and f.inner == ()


# ---------------------------------------------------------------------------------------------- correction and void

def test_holm_step_down():
    h = B.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}, alpha=0.05)
    assert [h[k]["reject"] for k in "dacb"] == [True, True, False, False]
    assert h["d"]["bar"] == pytest.approx(0.0125) and h["a"]["bar"] == pytest.approx(0.05 / 3)
    assert h["c"]["p_holm"] == pytest.approx(0.06) and h["b"]["p_holm"] == pytest.approx(0.06)
    # a later small p cannot be rejected once an earlier step has failed
    h2 = B.holm({"x": 0.03, "y": 0.04}, alpha=0.05)
    assert not h2["x"]["reject"] and not h2["y"]["reject"]          # 0.04 is under 0.05, but x failed its 0.025
    assert B.FAMILY_ALPHA == 0.05


def _read(p, lr=1.0):
    return {"m": {"p_one_sided": p}, "benter": {"p_one_sided": p, "lr_out_of_sample": lr}}


def test_a_placebo_that_passes_voids_the_batch():
    real = {"a": _read(0.001), "b": _read(0.5)}
    clean = B.verdicts(real, {"a~noise": _read(0.4), "a~shuffled_date": _read(0.6)})
    assert not clean["void"] and clean["reads"]["a:m"]["pass"] and clean["reads"]["a:benter"]["pass"]
    assert clean["reads_passed"] == ["a:benter", "a:m"] and not clean["reads"]["b:m"]["pass"]
    # the first Holm bar with four real hypotheses is 0.0125: a placebo at 0.01 passes it and voids everything
    bad = B.verdicts(real, {"a~noise": _read(0.4), "a~shuffled_date": {"m": {"p_one_sided": 0.01},
                                                                     "benter": {"p_one_sided": 0.9}}})
    assert bad["void"] and bad["reads_passed"] == [] and bad["verdict"].startswith("void")
    assert bad["placebos"]["a~shuffled_date:m"]["bar"] == pytest.approx(0.0125)
    # a Benter read with a small p but a likelihood ratio below zero out of sample does not pass
    neg = B.verdicts({"a": {"m": {"p_one_sided": 0.9}, "benter": {"p_one_sided": 0.001, "lr_out_of_sample": -2.0}}}, {})
    assert neg["reads"]["a:benter"]["reject"] and not neg["reads"]["a:benter"]["pass"]


# -------------------------------------------------------------------------------------------------------------- power

def test_power_helper():
    # z(0.95) + z(0.80) = 1.644854 + 0.841621 = 2.486475; 1000 x 2.486475^2 = 6182.56 -> 6183
    assert B.n_needed(0.001, 1000, 0.001) == 6183
    assert B.n_needed(0.001, 1000, -0.001) == 6183
    assert B.n_needed(0.001, 1000, 0.002) == 1546
    assert B.n_needed(0.001, 1000, 0.001, tests=4) > 6183            # a Holm family raises the bar
    with pytest.raises(ValueError):
        B.n_needed(0.0, 1000, 0.001)
    src = B.se_from_read({"se": 0.002, "races": 500})
    assert src == {"se": 0.002, "races": 500, "from": "se as given"}


def test_power_from_the_stored_morning_line_read():
    # the stored read of us-ml-benter-1205 (run 47337798316): ci90 [-0.001422, -0.000231] on 7,751 scored races
    path = ROOT / "reports" / "us_ml2026" / "us-ml-benter-1205_read_run47337798316.json"
    rep = B.power_from_read(str(path), effect=0.0005)
    assert rep["races"] == 7751
    assert rep["se"] == pytest.approx((-0.000231 + 0.001422) / (2 * 1.6448536), rel=1e-6)
    assert rep["races_needed"] == B.n_needed(rep["se"], 7751, 0.0005)


# ----------------------------------------------------------------------------------------------------------- placebos

def _runners(n_races=40, field=(5, 6), start="2025-01-01", seed=0):
    rng = np.random.default_rng(seed)
    rows, sid = [], 0
    days = pd.date_range(start, periods=n_races, freq="7D")
    for r in range(n_races):
        k = field[r % len(field)]
        p = rng.dirichlet(np.ones(k))
        win = rng.choice(k, p=p)
        for j in range(k):
            sid += 1
            rows.append((1000 + r, sid, days[r].strftime("%Y-%m-%d"), f"h{sid}", float(p[j]), int(j == win),
                         float(rng.normal()), float(rng.normal())))
    return pd.DataFrame(rows, columns=["market_id", "selection_id", "meeting_date", "horse", "p_norm", "won", "x1", "x2"])


def test_noise_placebo_has_the_blocks_width_and_is_fixed_by_the_runner():
    d = _runners()
    a, cols = B.noise_placebo(d, 12, prefix="pbn_t")
    assert cols == [f"pbn_t_{k}" for k in range(1, 13)] and a[cols].notna().all().all()
    b, _ = B.noise_placebo(d.sample(frac=1, random_state=3), 12, prefix="pbn_t")
    pd.testing.assert_frame_equal(a.set_index(B.KEYS)[cols].sort_index(), b.set_index(B.KEYS)[cols].sort_index())
    assert abs(float(a[cols].to_numpy().mean())) < 0.2              # noise: no level


def test_shuffled_date_placebo_moves_real_values_whole_race():
    d = _runners()
    s, names, rep = B.shuffled_date_placebo(d, ["x1", "x2"], seed=7)
    assert names == ["pbs_x1", "pbs_x2"] and len(s) == len(d) and s[names].notna().all().all()
    for k in (5, 6):                                                # values stay inside their field-size cell
        cell = s.groupby("market_id")["selection_id"].transform("size") == k
        assert sorted(s.loc[cell, "pbs_x1"]) == sorted(d.loc[d.groupby("market_id")["selection_id"].transform("size") == k, "x1"])
    assert rep["races"] == 40 and rep["races_given_their_own_values"] < 40
    s2, _, _ = B.shuffled_date_placebo(d, ["x1", "x2"], seed=7)
    pd.testing.assert_frame_equal(s, s2)


# -------------------------------------------------------------------------------------------------------------- batch

def _fake_fitter(d, feats, folds, rounds):
    """Prices each fold's test rows at p_norm moved by the mean of the extra columns: no fit."""
    out = []
    extra = [c for c in feats if c not in ("f0",)]
    for f in folds:
        te = d[f.test_mask(d["meeting_date"])].copy()
        shift = te[extra].mean(axis=1) * 0.01 if extra else 0.0
        p = te["p_norm"] * np.exp(shift)
        te["p_model"] = p / p.groupby(te["market_id"]).transform("sum")
        te["fold"] = f.name
        out.append(te)
    return pd.concat(out, ignore_index=True)


def test_run_batch_guards_the_lockbox_and_reads_both_ways():
    d = _runners(n_races=60, start="2025-01-01")
    d["f0"] = 0.0
    fl = F.monthly_folds("2025-06", "2026-01", "2025-01-01")
    rep = B.run_batch(d, ["f0"], {"blk": ["x1", "x2"]}, fl, rounds=1, fitter=_fake_fitter)
    assert set(rep["real"]) == {"blk"} and set(rep["placebos"]) == {"blk~noise", "blk~shuffled_date"}
    for r in list(rep["real"].values()) + list(rep["placebos"].values()):
        assert r["m"]["races"] > 0 and r["benter"]["races"] > 0
    assert rep["decision"]["family"]["hypotheses"] == 2
    late = pd.concat([d, d.tail(1).assign(meeting_date="2026-12-08")], ignore_index=True)
    with pytest.raises(F.LockboxError):
        B.run_batch(late, ["f0"], {"blk": ["x1"]}, fl, rounds=1, fitter=_fake_fitter)
    bad = [F.Fold("x", "2026-12-01", "2026-12-01", "2026-12-31")]
    with pytest.raises(F.LockboxError, match="tests to"):
        B.run_batch(d, ["f0"], {"blk": ["x1"]}, bad, rounds=1, fitter=_fake_fitter)


def test_fit_folds_prices_only_the_test_month():
    pytest.importorskip("lightgbm")
    d = _runners(n_races=120, start="2024-01-01")
    d["f0"] = d["x1"]
    fl = F.monthly_folds("2025-10", "2025-12", "2024-01-01")
    got = B.fit_folds(d, ["f0"], fl, rounds=5)
    assert set(got["fold"]) <= {"2025-10", "2025-11", "2025-12"}
    for name, g in got.groupby("fold"):
        f = next(x for x in fl if x.name == name)
        assert g["meeting_date"].between(f.test_from, f.test_to).all()
    assert np.allclose(got.groupby("market_id")["p_model"].sum(), 1.0)


# ------------------------------------------------------------------------------------------------------- reproduction

def test_reproduction_scores_and_the_non_zero_exit(tmp_path, monkeypatch):
    t = _runners(n_races=20, start="2026-06-01")
    t["bsp"] = 1.0 / t["p_norm"]
    t = pd.concat([t, t.tail(5).assign(meeting_date="2026-12-09", market_id=9999)], ignore_index=True)
    seen = {}

    def fake_build(tt, **kw):
        seen["last"] = tt["meeting_date"].max()
        dd = tt.copy()
        dd["date"] = pd.to_datetime(dd["meeting_date"])
        return dd, ["x1"], {}

    def fake_wf(dd, feats, years, rounds):
        r = dd.copy()
        r["p_model"] = r["p_norm"]                    # a perfect forecast: error 0, not the ledger's 0.7235
        return r

    monkeypatch.setattr("us.leakcheck.build", fake_build)
    monkeypatch.setattr("au.model.walk_forward", fake_wf)
    path = tmp_path / "t.parquet"
    t.to_parquet(path)
    code = B.main(["--reproduce", "--targets", str(path), "--out", str(tmp_path)])
    assert code == 1
    rep = json.loads((tmp_path / "us_harness_reproduce.json").read_text())
    assert seen["last"] <= B.REPRODUCE_LAST_DAY                       # December never reaches the build
    assert rep["targets"]["rows_after_last_day_dropped"] == 5
    assert rep["original_scheme"]["mae_log_pooled"] == 0.0 and rep["original_scheme"]["mae_log_weighted"] == 0.0
    assert rep["checks"]["mae_log_pooled_4dp"] is False and rep["ok"] is False
    s = B.reproduction_scores(pd.DataFrame({"market_id": [1, 1], "selection_id": [1, 2],
                                            "meeting_date": ["2026-01-01"] * 2,
                                            "p_norm": [0.5, 0.5], "p_model": [0.25, 0.75]}))
    lo, hi = abs(np.log(0.5)), abs(np.log(1.5))
    assert s["mae_log_pooled"] == pytest.approx((lo + hi) / 2, abs=1e-6)
    assert s["mae_log_weighted"] == pytest.approx((lo + hi) / 2, abs=1e-6)
    assert (B.EXPECTED_MAE, B.EXPECTED_MAE_W, B.REPRODUCE_LAST_DAY) == (0.7235, 0.5671, "2026-11-30")


# --------------------------------------------------------------------------------------------- registration, workflow

def test_the_harness_registration_matches_the_code():
    lines = [json.loads(x) for x in (ROOT / "reports" / "research_ledger.jsonl").read_text().splitlines() if x.strip()]
    reg = [x for x in lines if x.get("tag") == "us-harness-1208" and x.get("kind") == "preregistration"]
    assert len(reg) == 1
    spec = reg[0]["spec"]
    assert spec["lockbox_start"] == F.LOCKBOX_START and spec["lockbox_confirmed_by_owner"] is False
    assert spec["purge_days"] == F.PURGE_DAYS and spec["inner_months"] == F.INNER_MONTHS
    assert spec["family_alpha_one_sided"] == B.FAMILY_ALPHA
    assert spec["reproduce"]["mae_log_pooled"] == B.EXPECTED_MAE
    assert spec["reproduce"]["mae_log_weighted"] == B.EXPECTED_MAE_W
    assert spec["reproduce"]["last_day"] == B.REPRODUCE_LAST_DAY


def test_the_harness_workflow_is_dispatch_only_and_reproduces():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "us-harness.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"}
    text = (ROOT / ".github" / "workflows" / "us-harness.yml").read_text()
    assert "python -m us.block_batch --reproduce" in text
    assert "BETFAIR" not in text and "TRADING_LIVE" not in text

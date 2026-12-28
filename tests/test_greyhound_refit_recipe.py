"""research/greyhound/refit_recipe.py: the current refit recipe against the full one (all fit days, rounds x 1.1, the
lay cut from the previous month's out-of-sample scores). Synthetic toy frames only: no figure here is a reading."""

import json

import numpy as np
import pandas as pd

from research.greyhound import refit_recipe as rr


def test_the_full_fit_runs_the_early_stops_rounds_times_1_1_half_up():
    assert rr.full_rounds(100) == 110 and rr.full_rounds(60) == 66
    assert rr.full_rounds(5) == 6                     # 5.5 half up
    assert rr.full_rounds(15) == 17                   # 16.5 half up (Python's round would give 16)
    assert rr.full_rounds(0) == 1 and rr.full_rounds(None) == 1


def test_the_halves_split_the_cadence_months():
    assert [m[0][:7] for m in rr.part_months(2024, 1)] == [f"2024-0{i}" for i in range(1, 7)]
    assert rr.part_months(2024, 2)[0] == ("2024-07-01", "2024-07-31") and len(rr.part_months(2024, 2)) == 6
    assert rr.part_months(2026, 2)[-1] == ("2026-11-01", "2026-11-30") and len(rr.part_months(2026, 2)) == 5
    assert rr.prev_month("2024-01") == "2023-12"


def test_the_cut_comes_from_the_previous_months_scores_and_falls_back_only_without_them():
    scores = {"2023-12": np.arange(100.0), "2024-01": np.arange(100.0) - 50.0}
    es = {"2024-01": -7.0, "2024-02": -8.0, "2024-04": -9.0}
    c = rr.lay_cuts(["2024-01", "2024-02", "2024-04"], scores, es)
    assert c["2024-01"] == {"cut": float(np.quantile(np.arange(100.0), 0.10)), "source": "previous_month"}
    assert c["2024-02"]["cut"] == float(np.quantile(np.arange(100.0) - 50.0, 0.10))
    assert c["2024-04"] == {"cut": -9.0, "source": "early_stop_fallback"}     # March has no scores


def _fake_fold(month_gain):
    def fold(P, lo, hi, seeds=None):
        te = P[(P.day >= lo) & (P.day <= hi)]
        if not len(te):
            return {"note": "no data found"}
        m = lo[:7]
        per = pd.DataFrame({"race_id": te.race_id, "day": te.day, "ll_bsp": 1.6, "ll_current": 1.59,
                            "ll_full": 1.59 - month_gain})
        run = pd.DataFrame({"day": te.day, "race_id": te.race_id, "won": 0.0, "bsp": 3.0, "p": 0.3,
                            "s_current": 0.0, "s_full": np.linspace(-1, 1, len(te)) + (0.5 if m == "2023-12" else 0)})
        return {"per_race": per, "runners": run, "es_cut": -0.123, "best_iteration": [10, 20], "full_rounds": [11, 22]}
    return fold


def test_a_part_reads_its_months_and_takes_the_first_cut_from_the_warm_up_month():
    days = pd.date_range("2023-12-01", "2024-06-30", freq="D").strftime("%Y-%m-%d")
    P = pd.DataFrame({"day": days, "race_id": [f"r{i}" for i in range(len(days))]})
    races, runners, cuts = rr.run_part(P, 2024, 1, fold_fn=_fake_fold(0.002))
    assert set(races.month) == {f"2024-0{i}" for i in range(1, 7)} and "2023-12" not in set(runners.month)
    assert cuts["2023-12"]["warm_up"] and "full" not in cuts["2023-12"]
    dec = np.linspace(-1, 1, 31) + 0.5
    assert np.isclose(cuts["2024-01"]["full"], np.quantile(dec, 0.10))
    assert all(cuts[m]["full_source"] == "previous_month" for m in races.month.unique())
    assert cuts["2024-03"]["current"] == -0.123


def test_the_paired_read_is_full_minus_current_with_a_day_bootstrap():
    rng = np.random.default_rng(1)
    days = np.repeat(pd.date_range("2024-01-01", periods=200).strftime("%Y-%m-%d"), 5)
    r = pd.DataFrame({"race_id": np.arange(len(days)), "day": days, "ll_bsp": 1.6 + rng.normal(0, 0.3, len(days))})
    r["ll_current"] = r.ll_bsp - 0.001 + rng.normal(0, 0.01, len(r))
    r["ll_full"] = r.ll_current - 0.003 + rng.normal(0, 0.01, len(r))
    res = rr.paired(r)
    g = res["full_over_current"]
    assert np.isclose(g["gain"], (r.ll_current - r.ll_full).mean(), atol=1e-6) and 0 < g["90%"][0] < g["gain"] < g["90%"][1]
    same = rr.paired(r.assign(ll_full=r.ll_current))
    assert same["full_over_current"]["gain"] == 0 and same["full_over_current"]["90%"] == [0, 0]
    # the bootstrap is fixed by its seed
    a = rr.day_bootstrap(r.day, r.ll_current - r.ll_full)
    assert a == rr.day_bootstrap(r.day, r.ll_current - r.ll_full) and a["days"] == 200


def test_the_collect_reads_the_rule_and_the_lays_beside_it(tmp_path):
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", "2024-02-29", freq="D").strftime("%Y-%m-%d")
    n = len(days) * 4
    r = pd.DataFrame({"race_id": [f"r{i}" for i in range(n)], "day": np.repeat(days, 4),
                      "ll_bsp": 1.6 + rng.normal(0, 0.3, n)})
    r["ll_current"] = r.ll_bsp - 0.001 + rng.normal(0, 0.01, n)
    r["ll_full"] = r.ll_current - 0.004 + rng.normal(0, 0.01, n)
    r["month"] = r.day.str[:7]
    r.to_parquet(tmp_path / "races_2024-1.parquet", index=False)
    run = pd.DataFrame({"day": np.repeat(r.day, 2), "race_id": np.repeat(r.race_id, 2), "won": np.tile([1.0, 0.0], n),
                        "bsp": np.tile([2.0, 4.0], n), "p": np.tile([0.6, 0.4], n),
                        "s_current": np.tile([-1.0, 1.0], n), "s_full": np.tile([1.0, -1.0], n),
                        "month": np.repeat(r.month, 2)})
    run.to_parquet(tmp_path / "runners_2024-1.parquet", index=False)
    cuts = {"2023-12": {"warm_up": True, "current": 0.0},
            "2024-01": {"current": 0.0, "full": 0.0, "full_source": "previous_month", "best_iteration": [10], "full_rounds": [11]},
            "2024-02": {"current": 0.0, "full": 0.0, "full_source": "early_stop_fallback", "best_iteration": [8], "full_rounds": [9]}}
    (tmp_path / "cuts_2024-1.json").write_text(json.dumps(cuts))
    res = rr.collect(tmp_path)
    assert res["rule"]["passed"] and res["cut_sources"] == {"months": 2, "previous_month": 1, "early_stop_fallback": 1}
    cur, full = res["beside"]["current"], res["beside"]["full"]
    # current lays every winner at 2.0 (each loses 1); full lays every loser at 4.0 (each wins 1/3, 2% off)
    assert cur["lays"] == full["lays"] == n and cur["roi_%"] == -100.0
    assert np.isclose(full["roi_%"], 100 * (1 / 3) * 0.98, atol=1e-3)
    assert cur["ae"]["ae"] == round(1 / 0.6, 4) and full["ae"]["A"] == 0
    md = rr.markdown(res)
    assert "full_beats_current: **passed**" in md and "1 from the early-stop fallback" in md
    assert rr.collect(tmp_path / "none")["note"].startswith("no data found")


def test_the_real_fold_runs_both_recipes_on_a_toy_frame():
    rng = np.random.default_rng(3)
    days = pd.date_range("2023-10-01", "2024-01-31", freq="D").strftime("%Y-%m-%d")
    rows = []
    for i, dd in enumerate(days):
        for k in range(20):
            p = rng.dirichlet(np.ones(6))
            w = np.zeros(6)
            w[rng.choice(6, p=p)] = 1
            rows.append(pd.DataFrame({"day": dd, "race_id": f"{dd}-{k}", "won": w, "bsp": 1 / p, "bsp_p_norm": p,
                                      "x1": rng.normal(size=6), "x2": rng.normal(size=6)}))
    d = pd.concat(rows, ignore_index=True)
    P = rr.prepare(d, ["x1", "x2"])
    f = rr.fold(P, "2024-01-01", "2024-01-31", seeds=(1,))
    assert len(f["per_race"]) == 31 * 20 and len(f["runners"]) == 31 * 20 * 6
    assert f["full_rounds"] == [rr.full_rounds(f["best_iteration"][0])]
    assert f["early_stop_from"] > "2023-12-01" and np.isfinite(f["es_cut"])
    assert np.allclose(f["runners"].groupby("race_id").s_full.sum(), 0, atol=1e-9)
    assert set(f["per_race"].race_id) == set(d.race_id[d.day >= "2024-01-01"])

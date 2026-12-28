"""Hand-worked values for model/blocks/composite.py (toy numbers, mechanics only)."""
import numpy as np
import pandas as pd

from model.blocks import composite as cx


def test_the_decayed_sums_are_the_ones_worked_by_hand():
    key = np.array([5, 5, 5, 5, 7, 7]); day = np.array([10, 40, 70, 170, 10, 20])
    v = np.array([1.0, 3.0, np.nan, 2.0, 9.0, 9.0])
    S = cx._State(key, day)
    s, n = S.sums(S.H.per_block(v), 0.5, 100.0, S.at(key, day))
    w = lambda back_runs, days: 0.5 ** (back_runs - 1) * 2 ** (-days / 100)      # noqa: E731
    np.testing.assert_allclose(s[:4], [0, 1 * w(1, 30), 1 * w(2, 60) + 3 * w(1, 30), 1 * w(3, 160) + 3 * w(2, 130)])
    np.testing.assert_allclose(n[:4], [0, w(1, 30), w(2, 60) + w(1, 30), w(3, 160) + w(2, 130)])   # day 70: no reading
    s2, _ = S.sums(S.H.per_block(v), 0.5, 100.0, S.at(np.array([7]), np.array([120])))              # another key's view
    np.testing.assert_allclose(s2, 9 * w(1, 100) + 9 * w(2, 110))


def test_a_fold_is_weighted_by_earlier_folds_only(monkeypatch):
    monkeypatch.setattr(cx, "FOLD_DAYS", 10); monkeypatch.setattr(cx, "MIN_TRAIN", 20)
    monkeypatch.setattr(cx, "RIDGE", 1e-9)
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(30), 20); x = rng.normal(size=(600, 1)); pool = np.zeros(600, int)
    y = np.where(day < 10, 2.0, -5.0) * x[:, 0]
    out = cx._ridge_folds(x, y, day, pool)[:, 0]
    assert np.isnan(out[day < 10]).all()
    np.testing.assert_allclose(out[(day >= 10) & (day < 20)], 2.0 * x[(day >= 10) & (day < 20), 0])
    y2 = y.copy(); y2[day >= 20] = 99.0
    np.testing.assert_array_equal(out, cx._ridge_folds(x, y2, day, pool)[:, 0])


def _races(rows):
    d = pd.DataFrame(rows, columns=["race_date", "race", "horse_name", "trainer", "placing_numerical", "total_dst_bt",
                                    "bfsp", "track", "dist_furlongs", "going_description"])
    d["race_date"] = pd.to_datetime(d["race_date"]); d["raceid"] = d["race"]; d["race_time"] = "1.00"
    d["number_of_runners"] = d.groupby("raceid").horse_name.transform("size")
    d["race_type"], d["surface_type"], d["prize_money"] = "Flat", "Turf", 5000
    d["jockey_name"], d["pounds"], d["comptime_numeric"], d["days_since_lr"] = "j", 126, np.nan, np.nan
    return d


def test_few_runs_sit_near_the_prior_and_a_debutant_on_it():
    rows = []
    for k in range(12):                                           # A always wins, B always last, C once
        day = str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=7 * k))[:10]
        third = "C" if k == 11 else f"x{k}"
        rows += [(day, f"r{k}", "A", "t1", 1, "0", 2.0, "York", 6, "Good"),
                 (day, f"r{k}", third, "t2", 2, "2", 4.0, "York", 6, "Good"),
                 (day, f"r{k}", "B", "t3", 3, "9", 4.0, "York", 6, "Good")]
    rows += [("2025-04-10", "z", h, t, np.nan, "", np.nan, "York", 6, "Good")
             for h, t in (("A", "t1"), ("B", "t3"), ("C", "t2"), ("new", "t9"))]
    out = cx.build(_races(rows)).set_index("horse_name")
    z = out[out.raceid == "z"]
    assert z.cx_pos["A"] > z.cx_pos["C"] > z.cx_pos["B"]
    assert z.cx_n["A"] > 2 * z.cx_n["C"] > 0 and z.cx_n["new"] == 0
    assert np.isfinite(z.cx_pos["new"]) and z.cx_pos["B"] < z.cx_pos["new"] < z.cx_pos["A"]


def test_a_run_not_finished_is_a_bad_run_and_a_void_race_is_no_run():
    d = _races([("2025-01-01", "a", "P", "t", np.nan, "", 3.0, "York", 6, "Good"),
                ("2025-01-01", "a", "Q", "t", 1, "0", 3.0, "York", 6, "Good"),
                ("2025-01-01", "a", "R", "t", 2, "1", 3.0, "York", 6, "Good"),
                ("2025-01-02", "v", "P", "t", np.nan, "", 3.0, "York", 6, "Good"),
                ("2025-01-02", "v", "Q", "t", np.nan, "", 3.0, "York", 6, "Good")])
    race = pd.factorize(d.raceid)[0]
    r = cx.readings(d, race, np.zeros(5, bool), np.zeros(5, bool))
    assert r["pos"][0] == cx.NF_POS and r["lb"][0] == cx.NF_LB
    assert np.isnan(r["pos"][3:]).all() and np.isnan(r["lb"][3:]).all() and np.isfinite(r["mv"][3:]).all()

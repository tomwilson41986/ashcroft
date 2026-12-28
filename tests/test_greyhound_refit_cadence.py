"""research/greyhound/refit_cadence.py: a single fit against monthly refits, each race scored by both."""

import numpy as np
import pandas as pd

from research.greyhound import refit_cadence as rc


def test_the_months_stop_at_the_last_whole_month_registered():
    assert rc.months(2024)[0] == ("2024-01-01", "2024-01-31") and len(rc.months(2024)) == 12
    assert rc.months(2026)[-1] == ("2026-11-01", "2026-11-30") and len(rc.months(2026)) == 11
    assert rc.months(2027) == []


def _frame():
    days = pd.date_range("2023-06-01", "2024-03-31", freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame({"day": np.repeat(days, 2), "race_id": [f"r{i}" for i in range(2 * len(days))]})


def test_the_single_fit_reads_nothing_of_the_year_before_its_months_and_the_refit_reads_all_before_each():
    seen = []

    def fold(d, feats, lo, hi, seeds=None):
        fit = d[d.day < lo]
        seen.append((lo, hi, fit.day.max(), len(d)))
        te = d[(d.day >= lo) & (d.day <= hi)]
        loss = 1.0 if len(seen) == 1 else 0.9                # the refits are better by 0.1 a race
        return {"_per_race": pd.DataFrame({"day": te.day, "race_id": te.race_id, "ll_bsp": 1.05, "ll_model": loss})}

    d = _frame()
    r = rc.run_year(d, [], 2024, fold=fold)
    assert seen[0][:3] == ("2024-01-01", "2024-12-31", "2023-12-31")      # the single fit: before 2024 only
    assert all(s[2] < s[0] for s in seen[1:]) and len(seen) == 13           # each refit: everything before its month
    assert len(r) == 2 * 91 and set(r.month) == {"2024-01", "2024-02", "2024-03"}
    res = rc.read(r)
    assert np.isclose(res["refit_over_single"]["gain"], 0.1) and np.isclose(res["single_over_bsp"]["gain"], 0.05)


def test_the_collect_pools_the_years_and_reads_the_rule(tmp_path):
    rng = np.random.default_rng(0)
    for y in (2024, 2025):
        days = pd.date_range(f"{y}-01-01", f"{y}-02-28", freq="D").strftime("%Y-%m-%d")
        n = len(days) * 3
        r = pd.DataFrame({"race_id": [f"{y}-{i}" for i in range(n)], "day": np.repeat(days, 3),
                          "ll_bsp": 1.6 + rng.normal(0, 0.3, n)})
        r["ll_single"] = r.ll_bsp - 0.001 + rng.normal(0, 0.01, n)
        r["ll_monthly"] = r.ll_single - 0.004 + rng.normal(0, 0.01, n)
        r["month"] = r.day.str[:7]
        r.to_parquet(tmp_path / f"races_{y}.parquet", index=False)
    res = rc.collect(tmp_path)
    assert res["rule"]["passed"] and set(res["by_year"]) == {"2024", "2025"}
    assert [a["age_months"] for a in res["by_age"]] == [0, 1, 12, 13]
    assert "refit_beats_single: **passed**" in rc.markdown(res)
    assert rc.collect(tmp_path / "none")["note"].startswith("no data found")

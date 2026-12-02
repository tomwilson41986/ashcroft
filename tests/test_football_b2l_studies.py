"""The 30 Nov back-to-lay studies' small pieces, on synthetic frames (no figure here is a reported one)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.open_close import football_b2l_cadence as cad
from research.open_close import football_b2l_refine as ref
from research.open_close import football_b2l_teamnews as tn


def test_stakes_by_forecast_average_one_and_follow_the_margin():
    s = pd.DataFrame({"forecast": [0.06, 0.07, 0.10], "ret": [0.1, 0.1, 0.1], "ret_worse": [0.0, 0.0, 0.0]})
    w = ref.weighted(s, 0.05)
    assert np.isclose((w["ret"] / 0.1).mean(), 1.0) and (w["ret"].diff().dropna() > 0).all()


def test_finer_cadences_poll_more():
    n = {k: cad.polls_a_market(v) for k, v in cad.CADENCES.items()}
    assert n["current"] < n["ten_from_24h"] < n["five_from_12h"]


def test_team_columns_turn_with_the_event_and_the_surprise_waits_for_15_minutes():
    d = pd.DataFrame({"event_id": [1, 1, 2], "cp_min": [360, 15, 15]})
    link = pd.DataFrame({"event_id": [1, 2], "linked": [True, True], "apif_fixture_id": [10, 20],
                         "swapped": [False, True]})
    t = pd.DataFrame({"apif_fixture_id": [10, 20], **{c: [0.3, 0.3] for c in tn.TEAMNEWS}, "lu_gpm_surprise": [0.2, 0.2]})
    j = tn.join(d, link, t).sort_values(["event_id", "cp_min"])
    assert list(j["tn_gpm_exp_diff"]) == [0.3, 0.3, -0.3]
    assert np.isnan(j[(j["event_id"] == 1) & (j["cp_min"] == 360)]["lu_gpm_surprise"]).all()
    assert list(j[j["cp_min"] == 15]["lu_gpm_surprise"]) == [0.2, -0.2]


def test_market_activity_sums_the_runners_and_busy_uses_the_burn_in_only():
    from research.open_close import football_b2l_busy as busy
    months = ["2025-01", "2025-02", "2025-03", "2025-04"]
    rows = []
    for i, m in enumerate(months):
        for k in range(4):
            for sel, n in ((1, 10 * (k + 1)), (2, 5), (3, 5)):
                rows.append({"market_id": f"{m}-{k}", "cp_min": 360, "selection_id": sel, "month": m,
                             "n_ticks_before": n * (100 if i == 3 else 1)})
    d = pd.DataFrame(rows)
    act = busy.market_activity(d)
    assert act.iloc[0] == 20.0                                  # 10 + 5 + 5
    th = busy.thresholds(d, act, 0.5)
    assert th[360] == 35.0                                     # the first three months only; month four is ignored
    m = busy.busy_mask(d, act, th)
    assert m[d["month"] == "2025-04"].all()                    # the late, busier month is all busy

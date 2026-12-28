"""research/greyhound/lay_net_edge.py on hand-made frames (unit checks, not data): the cuts and scale read only past
months, the liability, the daily loss limit in time order, the drops and the verdict."""
import json

import numpy as np
import pandas as pd
import pytest

from research.greyhound import lay_net_edge as ne


def _frame(months, days=6, races=8, seed=0):
    """Toy races of six dogs, one an hour from 10:00, a winner in each."""
    rng = np.random.default_rng(seed)
    rows, times, rid = [], [], 0
    for m in months:
        for k in range(days):
            day = f"{m}-{k + 1:02d}"
            for j in range(races):
                rid += 1
                s = rng.normal(0, 0.06, 6)
                s -= s.mean()
                win = rng.integers(0, 6)
                times.append({"race_id": rid, "t": pd.Timestamp(f"{day} {10 + j}:00")})
                rows += [{"day": day, "race_id": rid, "won": float(i == win), "bsp": 6.0, "p": 1 / 6,
                          "s_current": s[i], "s_full": s[i], "month": m} for i in range(6)]
    return pd.DataFrame(rows), pd.DataFrame(times)


MON = ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"]


def test_cut_is_the_previous_months_and_needs_that_month():
    d = pd.DataFrame({"month": ["2024-01"] * 11 + ["2024-02"] * 2 + ["2024-04"] * 2,
                      "s_full": [*np.linspace(-1, 0, 11), 5, 5, 7, 7]})
    c = ne.previous_cuts(d, 0.10)
    assert c == {"2024-02": pytest.approx(-0.9)}                # January has none before it, April's March is not held


def test_liability_is_flat_or_the_edge_less_the_cost():
    jan = pd.DataFrame({"month": "2024-01", "s_full": np.linspace(-0.1, 0.0, 101)})      # cuts -0.09 and -0.07
    feb = pd.DataFrame({"month": "2024-02", "s_full": [-0.12, -0.08, -0.05]})
    u = ne.unit_liability(pd.concat([jan, feb], ignore_index=True)).tail(3)
    assert u.live.tolist() == [50.0, 0.0, 0.0]
    assert u.net_edge.tolist() == pytest.approx([0.10, 0.06, 0.0])
    tight = pd.DataFrame({"month": ["2024-01"] * 2 + ["2024-02"], "s_full": [0.0, 0.0, -0.01]})
    assert ne.unit_liability(tight).net_edge.iloc[-1] == 0.0    # under the cut, but the edge does not clear the cost


def test_scale_reads_only_the_months_before_it():
    r, t = _frame(MON)
    d, _ = ne.prepare(r, t)
    ks = ne.scales(ne.unit_liability(d), 0.02)
    assert list(ks) == ["2024-04", "2024-05"]                   # February and March are the first two past months
    assert ks["2024-04"]["to"] == "2024-03-06" and ks["2024-04"]["days"] == 12
    # April's results and residuals turned over: April's own scale and cut do not move, May's do
    e = d.copy()
    apr = e.month == "2024-04"
    e.loc[apr, "won"] = np.roll(e.loc[apr, "won"], 1)
    e.loc[apr, "s_full"] = e.loc[apr, "s_full"] * 2
    k2 = ne.scales(ne.unit_liability(e), 0.02)
    assert k2["2024-04"] == ks["2024-04"] and k2["2024-05"]["k"] != ks["2024-05"]["k"]
    assert ne.previous_cuts(e, 0.3)["2024-04"] == ne.previous_cuts(d, 0.3)["2024-04"]
    # by hand: the ratio of the two arms' daily SDs over February and March
    u = ne.unit_liability(d)
    x = u[u.month.isin(["2024-02", "2024-03"])]
    want = ne.day_net(x, x.live, 0.02).std(ddof=1) / ne.day_net(x, x.net_edge, 0.02).std(ddof=1)
    assert ks["2024-04"]["k"] == pytest.approx(want)


def test_loss_limit_in_time_order():
    m = 60.0
    # five lays of 40 against a limit of 100, races 5 minutes apart: two are open, the third waits for a settlement
    off = np.array([0, 5, 10, 60, 61]) * m
    laid, held = ne.limited_day(off, [1, 2, 3, 4, 5], [40.0] * 5, [10.0, 10.0, 10.0, -40.0, -40.0], 0.02, 100.0)
    # race 3 is tried at 0 with races 1 and 2 open (80 + 40 > 100), and again at race 1's settlement: its last moment
    # is 20 seconds before the off, and race 1 settles at 10 minutes, after it
    assert laid.tolist() == [True, True, False, True, True] and held.tolist() == [False, False, True, False, False]
    # an earlier settlement lets the held lay in
    laid, held = ne.limited_day(off, [1, 2, 3, 4, 5], [40.0] * 5, [10.0] * 5, 0.02, 100.0, settle=2 * m)
    assert laid.all() and held[2]


def test_loss_limit_never_reads_a_result_before_it_settles():
    off = np.array([0.0, 300.0, 3600.0, 7200.0])
    liab = [60.0, 40.0, 60.0, 60.0]
    lose = [-60.0, -40.0, 12.0, 12.0]
    a, _ = ne.limited_day(off, [1, 2, 3, 4], liab, lose, 0.02, 100.0)
    assert a.tolist() == [True, True, False, False]             # 100 lost: nothing more that day
    b, _ = ne.limited_day(off, [1, 2, 3, 4], liab, [-60.0, 8.0, 12.0, 12.0], 0.02, 100.0)
    assert b[:2].tolist() == a[:2].tolist()                     # race 2's result does not touch race 2's own lay
    assert b.tolist() == [True, True, False, False]             # -60 + 7.84 - 60 passes -100
    # a day can never lose more than the limit
    rng = np.random.default_rng(1)
    for _ in range(50):
        o = np.sort(rng.uniform(0, 3e4, 80))
        w = rng.uniform(5, 60, 80)
        g = np.where(rng.random(80) < 0.6, -w, w / 5)
        laid, _ = ne.limited_day(o, np.arange(80), w, g, 0.02, 200.0)
        assert g[laid].sum() >= -200.0 - 1e-9


def test_commission_is_on_the_races_net_gain():
    d = pd.DataFrame({"day": ["2024-04-01"] * 3, "race_id": [1, 1, 2], "off": [0.0, 0.0, 3600.0],
                      "won": [1.0, 0.0, 0.0], "bsp": [3.0, 2.0, 5.0]})
    b = ne.book(d, [50.0, 50.0, 40.0], 0.02)
    net = ne.net_by_day(b, ["2024-04-01", "2024-04-02"], 0.02)
    assert net.tolist() == pytest.approx([0.0 + 10.0 * 0.98, 0.0])     # race 1 nets to 0, race 2 gains 40 / 4


def test_prepare_drops_whole_races_and_says_why():
    r, t = _frame(["2024-01"], days=2, races=4)
    r.loc[0, "bsp"] = np.nan                                    # race 1
    r.loc[r.race_id == 2, "won"] = 0.0                          # race 2: no winner
    t = t[t.race_id != 3]                                       # race 3: no off
    t.loc[t.race_id == 4, "t"] += pd.Timedelta(days=1)          # race 4: another day's off
    d, rep = ne.prepare(pd.concat([r, r.iloc[[30]]]), t)
    assert sorted(d.race_id.unique()) == [5, 6, 7, 8]
    assert [v["races"] for v in rep["dropped"].values()] == [0, 1, 1, 1, 1]
    assert rep["duplicate_rows"] == 1 and rep["rows_out"] == 24 and rep["share_no_time"] == pytest.approx(2 / 6)
    assert d.off.is_monotonic_increasing


def test_missing_months_are_no_reading():
    r, t = _frame(MON)
    d, rep = ne.prepare(r, t)
    res = ne.study(d, rep, ne.previous_cuts(d, 0.1), 100, 0.02, draws=200)
    assert res["verdict"].startswith("no reading: months missing: 2024-06")
    assert res["cut_check"]["largest_difference"] == 0 and res["cut_check"]["picks_that_differ"] == 0
    assert "no reading" in ne.markdown(res)


@pytest.mark.parametrize("lose", [False, True])
def test_a_whole_run_and_its_command_line(tmp_path, lose):
    months = [str(m) for m in pd.period_range("2024-01", "2026-11", freq="M")]
    r, t = _frame(months, days=5, races=6)
    # the most negative dog wins (every lay of it loses), or never does
    low = r.groupby("race_id").s_full.rank(method="first")
    r["won"] = (low == (1 if lose else 6)).astype(float)
    art = tmp_path / "art"
    art.mkdir()
    r.to_parquet(art / "runners_x.parquet")
    (art / "cuts_x.json").write_text(json.dumps({"2023-12": {"warm_up": True, "current": -0.1},
                                                 "2024-02": {"full": -0.07}}))
    (art / "meta_x.json").write_text(json.dumps({"tag": ne.rr.TAG, "cache": "abc"}))
    t.to_parquet(tmp_path / "t.parquet")
    assert ne.main(["--recipe", str(art), "--times", str(tmp_path / "t.parquet"), "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "report.json").read_text())
    assert res["window"] == ["2024-04-01", "2026-11-05"] and res["data"]["rows_out"] == len(r)
    assert res["verdict"] == ("passed" if all(res["checks"].values()) else "failed")
    assert res["checks"]["jul_nov_2026_not_worse"] == (res["late"]["net_edge"]["sharpe"] >= res["late"]["live"]["sharpe"])
    if lose:
        assert res["verdict"] == "failed" and not res["checks"]["deflated_sharpe_at_least_0.95"]
    assert f"**Verdict: {res['verdict']}**" in (tmp_path / "o" / "report.md").read_text()


def test_the_off_times_come_from_the_runs_own_cache(tmp_path):
    from greyhound.fastloop import CACHE_PREFIX
    from sources.common import Store
    p = tmp_path / CACHE_PREFIX / "abc"
    p.mkdir(parents=True)
    pd.DataFrame({"race_id": [1, 1, 2], "t": pd.to_datetime(["2024-01-01 10:00"] * 2 + ["2024-01-01 10:15"]),
                  "x": 1}).to_parquet(p / "features.parquet")
    assert len(ne.cache_times(Store(root=tmp_path), ["abc"])) == 2
    with pytest.raises(SystemExit, match="no data found"):
        ne.cache_times(Store(root=tmp_path), ["other"])


def test_power_grows_with_the_days_and_the_effect():
    p = ne.forward_power(0.64, 0.074)
    assert [x["days"] for x in p] == [90, 180, 365, 730]
    assert all(a["power"] < b["power"] for a, b in zip(p, p[1:])) and all(x["power_at_half"] < x["power"] for x in p)

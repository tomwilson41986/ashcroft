"""research/greyhound/seq_residual.py on made-up runs (unit checks, not data) with a tiny network: it starts at the BSP,
finds a signal the price misses, later runs change no earlier row, a stopped build gives the same rows, and the merge
refuses files of another build."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research.greyhound import seq_backfill as sb
from research.greyhound import seq_residual as sr
from tests.test_greyhound_pit import synth

TINY = {"START": "2025-03-01", "STEP_MONTHS": 2, "FIT_FROM": "2025-01-01", "L": 4, "HIDDEN": 8, "EMB": 4, "BATCH": 64,
        "EPOCHS0": 2, "EPOCHS": 1, "MIN_FIT": 50, "MIN_VAL": 50, "MAP_MIN": 200, "THREADS": 1}
KEEP = "2025-03-10"


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(sb, "KEEP_FROM", KEEP)
    monkeypatch.setattr(sr, "MAX_NULL", 0.5)


def priced(runs):
    """A flat BSP, except in one race in ten: one runner there has none, so the race is not priced throughout."""
    r = runs.copy()
    p = 1 / r.groupby("race_id").dog_id.transform("size").astype(float)
    r["bsp_p_norm"] = p.where(r.race_id % 10 != 0)
    return r


@pytest.fixture(scope="module")
def runs():
    old = synth(days=60, seed=3)                          # the year before, for the price's maps
    old["race_date"] = (pd.to_datetime(old.race_date) - pd.Timedelta(days=61)).dt.strftime("%Y-%m-%d")
    old["t"] = old.t - pd.Timedelta(days=61)
    old["race_id"] -= 900
    return priced(pd.concat([old, synth(days=130, seed=21)], ignore_index=True))


@pytest.fixture(scope="module")
def whole(runs, tmp_path_factory):
    pytest.importorskip("torch")
    out = tmp_path_factory.mktemp("whole")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sb, "KEEP_FROM", KEEP)
        mp.setattr(sr, "MAX_NULL", 0.5)
        notes = sr.run(runs, 0, out, **TINY)
    return out, notes


def dated(out, runs, seed=0):
    return pd.read_parquet(out / f"columns_rn_seed{seed}.parquet").merge(runs[[*sr.KEY, "race_date"]], on=sr.KEY)


def test_the_file_and_its_nulls(whole, runs):
    out, notes = whole
    tab = pd.read_parquet(out / "columns_rn_seed0.parquet")
    assert list(tab.columns) == [*sr.KEY, *sr.RN] and (tab.dtypes[sr.RN] == np.float32).all()
    want = runs[(runs.race_date >= KEEP) & ~runs.is_trial]
    assert len(tab) == len(want) == notes["rows"] and not tab.duplicated(sr.KEY).any()
    assert (tab[sr.RN].isna().all(axis=1) == (tab.race_id % 10 == 0)).all() and tab[sr.RN].notna().any().all()
    assert tab.groupby("race_id").rn_win.sum(min_count=1).abs().max() < 1e-5
    assert set(notes["refits"]) == {"2025-03", "2025-05"} and notes["refits"]["2025-05"]["fit_to"] < "2025-04-01"
    assert notes["gain_over_bsp"] == {}                   # 2024 on is never read here


def test_it_starts_at_the_bsp(runs):
    torch = pytest.importorskip("torch")
    cfg = {**sr.CFG, **TINY}
    d = sr.Races(runs, cfg)
    net = sr.make_net(d, cfg).eval()
    races = torch.from_numpy(np.flatnonzero(d.fit_ok)[:50])
    q, m, *x = d.batch(races)
    assert float(net(m, *x).abs().max()) == 0
    assert float(sr.objective(net, d, races)[1]) == pytest.approx(np.log(6), abs=1e-5)


def test_it_finds_what_the_price_misses(runs, tmp_path):
    """The price is flat and the dogs' abilities are not: the past runs must say who wins."""
    pytest.importorskip("torch")
    sr.run(runs, 0, tmp_path, **{**TINY, "EPOCHS0": 15, "LR0": 5e-3, "PATIENCE0": 15, "DROP": 0.0})
    t = dated(tmp_path, runs).merge(runs[[*sr.KEY, "won", "position"]], on=sr.KEY).dropna()
    st = t.groupby("race_id")
    gain = (t.rn_win - np.log(np.exp(t.rn_win).groupby(t.race_id).transform("sum")) + np.log(6))[t.won == 1].mean()
    assert gain > 0.1
    assert t.rn_pos.corr(t.position) < -0.3 and st.ngroups > 200


@pytest.mark.parametrize("day", ["2025-04-30", "2025-05-05", "2025-04-08"])      # a refit span's end, inside
def test_cutting_the_later_runs_changes_no_earlier_row(whole, runs, tmp_path, day):
    sr.run(runs[runs.race_date <= day].reset_index(drop=True), 0, tmp_path, **TINY)
    r = sr.compare(dated(whole[0], runs), dated(tmp_path, runs), day)
    assert r["pass"] and r["rows"] > 500 and r["same_nulls"]


def test_later_results_rewritten_change_no_earlier_row_and_do_change_later_ones(whole, runs, tmp_path):
    r = runs.copy()
    late = r.race_date >= "2025-04-20"
    r.loc[late, "position"] = 7 - r.loc[late, "position"]
    r.loc[late, ["run_time", "adjusted_time", "sectional"]] += 0.4
    r.loc[late, "beaten_lengths"] = 2.0
    r["won"] = (r.position == 1).astype(float)
    sr.run(r, 0, tmp_path, **TINY)
    a, b = dated(whole[0], runs), dated(tmp_path, runs)
    on = a.race_date <= "2025-04-20"                      # the rewritten day's own rows too
    pd.testing.assert_frame_equal(a[on], b[on], check_exact=True)
    assert not np.array_equal(a[~on][sr.RN], b[~on][sr.RN], equal_nan=True)


def test_a_later_price_moves_only_its_own_day_on(whole, runs, tmp_path):
    r = runs.copy()
    late = (r.race_date >= "2025-04-20") & (r.trap == 1) & r.bsp_p_norm.notna()
    r.loc[late, "bsp_p_norm"] = 0.4
    r["bsp_p_norm"] = r.bsp_p_norm / r.groupby("race_id").bsp_p_norm.transform("sum")
    sr.run(r, 0, tmp_path, **TINY)
    a, b = dated(whole[0], runs), dated(tmp_path, runs)
    on = a.race_date < "2025-04-20"
    assert np.allclose(a[on][sr.RN], b[on][sr.RN], atol=1e-6, equal_nan=True)
    assert not np.array_equal(a[~on][sr.RN], b[~on][sr.RN], equal_nan=True)


def test_a_stopped_build_goes_on_to_the_same_rows(whole, runs, tmp_path, monkeypatch):
    class Clock(sb.Networks):
        def put(self, key, data):
            super().put(key, data)
            self.deadline = 0
    with monkeypatch.context() as mp:
        mp.setattr(sb, "Networks", Clock)
        with pytest.raises(sb.OutOfTime):
            sr.run(runs, 0, tmp_path, **TINY)
    assert len(list((tmp_path / "networks_rn_seed0").glob("*.pt"))) == 1
    notes = sr.run(runs, 0, tmp_path, **TINY)
    assert notes["networks"] == {"fitted": 1, "loaded": 1}
    pd.testing.assert_frame_equal(pd.read_parquet(whole[0] / "columns_rn_seed0.parquet"),
                                  pd.read_parquet(tmp_path / "columns_rn_seed0.parquet"), check_exact=True)
    with pytest.raises(SystemExit, match="other runs"):
        sr.run(runs.iloc[:-6], 0, tmp_path, **TINY)


def test_too_few_priced_races_are_refused(runs, tmp_path):
    pytest.importorskip("torch")
    r = runs.copy()
    r.loc[r.race_date.str[:7] == "2025-04", "bsp_p_norm"] = np.nan
    with pytest.raises(SystemExit, match="2025-05"):
        sr.run(r, 0, tmp_path, **TINY)


def files(folder, k, shift=0.0, **over):
    folder.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame({"race_id": [1, 1, 2], "dog_id": [5, 6, 5]})
    for c in sr.RN:
        t[c] = np.array([0.1, 0.3, np.nan], np.float32) + np.float32(shift)
    t = over.pop("tab", t)
    t.to_parquet(folder / f"columns_rn_seed{k}.parquet", index=False)
    n = {"seed": k, "settings": {"SEED": k, "L": 12}, "cut_check": None, **over}
    (folder / f"notes_rn_seed{k}.json").write_text(json.dumps(n))
    return t


def test_the_merge_averages_and_refuses_another_build(tmp_path):
    t = files(tmp_path / "a", 0)
    with pytest.raises(SystemExit, match="two or more"):
        sr.merge(tmp_path, tmp_path / "out")
    files(tmp_path / "b", 1, 0.2)
    sr.merge(tmp_path, tmp_path / "out")
    got = pd.read_parquet(tmp_path / "out" / "columns_rn.parquet")
    assert np.allclose(got.rn_win, [0.2, 0.4, np.nan], equal_nan=True) and got.rn_win.dtype == np.float32
    for bad, why in (({"settings": {"SEED": 1, "L": 8}}, "other runs"), ({"seed": 0}, "twice"), ({"cut_check": {"pass": False}}, "cut check"),
                     ({"tab": t.iloc[:2]}, "its rows"), ({"tab": t.fillna(1.0)}, "missing values")):
        files(tmp_path / "b", 1, **bad)
        with pytest.raises(SystemExit, match=why):
            sr.merge(tmp_path, tmp_path / "out")


def test_a_design_changes_only_what_it_may():
    assert sr.designs("HIDDEN=96,DROP=0.3,FIT_FROM=2016-01-01") == {"HIDDEN": 96, "DROP": 0.3, "FIT_FROM": "2016-01-01"}
    assert sr.designs("") == {}
    for bad in ("SLOTS=8", "WIDTH=3", "START=2019-01-01"):
        with pytest.raises(SystemExit):
            sr.designs(bad)


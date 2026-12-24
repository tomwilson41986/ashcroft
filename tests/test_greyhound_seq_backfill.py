"""research/greyhound/seq_backfill.py on made-up runs (the pit suite's synthetic card, unit checks, not data) with a
tiny network: later runs change no earlier row; a stopped build goes on to the same rows; greyhound/pit/seq.py is left
as it was; nothing is written to a store; the merge averages, and refuses files that are not the same build."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest

from research.greyhound import seq_backfill as sb
from tests.test_greyhound_pit import synth

TINY = {"START": "2025-03-01", "STEP_MONTHS": 2, "FIRST_MONTHS": 1, "MIN_FIT": 50, "HIDDEN": 8, "EMB": 4, "EPOCHS0": 2,
        "EPOCHS": 1, "BATCH": 64}
KEEP = "2025-03-10"


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(sb, "KEEP_FROM", KEEP)
    monkeypatch.setattr(sb, "MIN_VAL", 50)


@pytest.fixture(scope="module")
def runs():
    return synth(days=150, seed=21)                      # 1 Jan to 30 May 2025: refits on 1 March and 1 May


@pytest.fixture(scope="module")
def whole(runs, tmp_path_factory):
    pytest.importorskip("torch")
    out = tmp_path_factory.mktemp("whole")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sb, "KEEP_FROM", KEEP)
        mp.setattr(sb, "MIN_VAL", 50)
        notes = sb.run(runs, 0, out, **TINY)
    return out, notes


def dated(out, runs, seed=0):
    tab = pd.read_parquet(out / f"columns_seq_seed{seed}.parquet")
    return tab.merge(runs[[*sb.KEY, "race_date"]], on=sb.KEY)


def test_the_file_is_as_the_study_reads_it(whole, runs):
    out, notes = whole
    tab = pd.read_parquet(out / "columns_seq_seed0.parquet")
    assert list(tab.columns) == [*sb.KEY, *sb.SF]
    assert (tab.dtypes[sb.SF] == np.float32).all() and not tab.duplicated(sb.KEY).any()
    want = runs[(runs.race_date >= KEEP) & ~runs.is_trial]
    assert len(tab) == len(want) == notes["rows"]
    assert set(notes["refits"]) == {"2025-03", "2025-05"} and notes["minutes"] >= 0
    assert notes["null_share_by_year"]["2025"]["sf_lshare"] == 0


@pytest.mark.parametrize("day", ["2025-04-30", "2025-05-12", "2025-04-08"])    # a refit span's end, inside
def test_cutting_the_later_runs_changes_no_earlier_row(whole, runs, tmp_path, day):
    early = runs[runs.race_date <= day].reset_index(drop=True)
    sb.run(early, 0, tmp_path, **TINY)
    full, cut = dated(whole[0], runs), dated(tmp_path, runs)
    r = sb.compare(full, cut, day)
    assert r["pass"] and r["rows"] == len(cut) > 500 and r["same_nulls"]


def test_later_results_rewritten_change_no_earlier_row_and_do_change_later_ones(whole, runs, tmp_path):
    r = runs.copy()
    late = r.race_date >= "2025-05-10"
    r.loc[late, "position"] = 7 - r.loc[late, "position"]
    r.loc[late, ["run_time", "adjusted_time", "sectional"]] += 0.4
    r.loc[late, "comment"] = "SAw,Bmp1,Wide"
    r["won"] = (r.position == 1).astype(float)
    sb.run(r, 0, tmp_path, **TINY)
    a, b = dated(whole[0], runs), dated(tmp_path, runs)
    on = a.race_date <= "2025-05-10"                     # the rewritten day's own rows too
    pd.testing.assert_frame_equal(a[on], b[on], check_exact=True)
    assert not np.array_equal(a[~on][sb.SF], b[~on][sb.SF], equal_nan=True)


def test_the_built_in_cut_check_passes_and_a_leak_fails_it(whole, runs, tmp_path):
    notes = sb.run(runs, 0, tmp_path, check_cut="2025-05-12", **TINY)
    assert notes["cut_check"]["pass"]
    assert json.loads((tmp_path / "notes_seq_seed0.json").read_text())["cut_check"]["rows"] > 0
    full = dated(whole[0], runs)
    leaky = full.copy()
    leaky.loc[5, "sf_pos"] += 0.01
    assert not sb.compare(full, leaky, "2025-05-12")["pass"]
    assert not sb.compare(full, full.iloc[1:], "2025-05-12")["pass"]


def test_a_stopped_build_goes_on_to_the_same_rows(whole, runs, tmp_path, monkeypatch):
    class Clock(sb.Networks):
        def put(self, key, data):
            super().put(key, data)
            self.deadline = 0                            # the time is up once the first refit is saved
    monkeypatch.setattr(sb, "Networks", Clock)
    with pytest.raises(sb.OutOfTime):
        sb.run(runs, 0, tmp_path, **TINY)
    assert len(list((tmp_path / "networks_seed0").glob("*.pt"))) == 1
    assert not (tmp_path / "columns_seq_seed0.parquet").exists()
    monkeypatch.undo()
    monkeypatch.setattr(sb, "KEEP_FROM", KEEP)
    monkeypatch.setattr(sb, "MIN_VAL", 50)
    notes = sb.run(runs, 0, tmp_path, **TINY)
    assert notes["networks"] == {"fitted": 1, "loaded": 1}
    pd.testing.assert_frame_equal(pd.read_parquet(whole[0] / "columns_seq_seed0.parquet"),
                                  pd.read_parquet(tmp_path / "columns_seq_seed0.parquet"), check_exact=True)
    with pytest.raises(SystemExit, match="other runs"):  # other runs may not use these networks
        sb.run(runs.iloc[:-6], 0, tmp_path, **TINY)


def test_the_live_module_is_put_back_and_its_store_never_touched(whole, runs, tmp_path, monkeypatch):
    from greyhound.pit import seq
    from sources.common import Store
    was = {k: getattr(seq, k) for k in [*TINY, "SEEDS"]}

    def touched(*a, **k):
        raise AssertionError("the store was touched")
    for name in ("get", "put", "listing"):
        monkeypatch.setattr(Store, name, touched)
    sb.run(runs[runs.race_date <= "2025-04-10"].reset_index(drop=True), 1, tmp_path, **TINY)
    assert {k: getattr(seq, k) for k in was} == was
    with pytest.raises(RuntimeError), sb.patched(0, HIDDEN=3):
        assert seq.HIDDEN == 3 and seq.START == sb.SETTINGS["START"]
        raise RuntimeError
    assert {k: getattr(seq, k) for k in was} == was


def test_a_calendar_with_no_month_to_stop_on_is_refused_before_the_build(runs, tmp_path):
    pytest.importorskip("torch")
    gap = runs[runs.race_date.str[:7] != "2025-04"].reset_index(drop=True)
    t = time.time()
    with pytest.raises(SystemExit, match="2025-05"):
        sb.run(gap, 0, tmp_path, **TINY)
    assert time.time() - t < 5


def test_the_loader_reads_every_year_cuts_first_and_writes_nothing(tmp_path, monkeypatch):
    from greyhound.data import clean
    from sources.common import Store
    raw = synth(days=40, seed=3)
    raw = raw.drop(columns=["field", "grade", "grade_family", "grade_scale", "sp_p", "sp_p_norm", "won", "placed2"])
    root = Store(tmp_path)
    for y in range(sb.FIRST_YEAR, 2026):
        root.put_parquet(f"gbgb/runs_{y}.parquet", raw.assign(race_date=str(y) + raw.race_date.str[4:],
                                                              race_id=raw.race_id + 10_000 * y))
    store = sb.ReadOnlyStore(tmp_path)
    runs, notes = sb.load(store, "2025-01-20")
    assert runs.race_date.max() == "2025-01-20" and runs.race_date.min() == "2014-01-01"
    assert notes["rows_in"] == notes["rows_out"] + notes["dropped_by_clean"] + notes["duplicates_dropped"]
    y25 = raw.assign(race_id=raw.race_id + 10_000 * 2025)
    whole = clean(y25[y25.race_date <= "2025-01-20"])    # the text left out while loading changes nothing kept
    pd.testing.assert_frame_equal(runs[runs.race_date >= "2025"].reset_index(drop=True), whole[list(runs.columns)],
                                  check_dtype=False)
    with pytest.raises(PermissionError):
        store.put("x", b"")
    with pytest.raises(SystemExit, match="more than a week"):
        sb.load(store, "2025-06-30")


def test_the_columns_kept_give_the_network_what_the_whole_frame_did(whole, runs, tmp_path):
    sb.run(runs[sb.READ], 0, tmp_path, **TINY)
    pd.testing.assert_frame_equal(pd.read_parquet(whole[0] / "columns_seq_seed0.parquet"),
                                  pd.read_parquet(tmp_path / "columns_seq_seed0.parquet"), check_exact=True)


def _seed_file(folder, seed, add=0.0, rows=6, **notes):
    folder.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame({"race_id": np.arange(rows) // 3, "dog_id": np.arange(rows)})
    for c in sb.SF:
        tab[c] = np.float32(np.arange(rows) + add)
    tab.loc[0, "sf_vs_last"] = np.nan
    tab.to_parquet(folder / f"columns_seq_seed{seed}.parquet", index=False)
    n = {"seed": seed, "settings": {"runs": "a", "SEEDS": [seed]}, "cut_check": None, **notes}
    (folder / f"notes_seq_seed{seed}.json").write_text(json.dumps(n))
    return tab


def test_the_merge_averages_the_seeds(tmp_path):
    _seed_file(tmp_path / "a", 0)
    _seed_file(tmp_path / "b", 1, add=1.0)
    assert sb.main(["--merge", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    got = pd.read_parquet(tmp_path / "out" / "columns_sf.parquet")
    assert list(got.columns) == [*sb.KEY, *sb.SF] and (got.dtypes[sb.SF] == np.float32).all()
    assert np.allclose(got.sf_pos, np.arange(6) + 0.5) and got.sf_vs_last.isna().sum() == 1
    assert json.loads((tmp_path / "out" / "notes_sf.json").read_text())["seeds"] == [0, 1]


@pytest.mark.parametrize("bad", [{"rows": 5}, {"settings": {"runs": "b"}}, {"cut_check": {"pass": False}}, {"seed": 7}])
def test_the_merge_refuses_files_of_another_build(tmp_path, bad):
    _seed_file(tmp_path / "a", 0)
    _seed_file(tmp_path / "b", 1, rows=bad.pop("rows", 6))
    n = tmp_path / "b" / "notes_seq_seed1.json"
    n.write_text(json.dumps({**json.loads(n.read_text()), **bad}))
    with pytest.raises(SystemExit):
        sb.merge(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_merge_refuses_one_seed_twice_and_a_seed_alone(tmp_path):
    _seed_file(tmp_path / "a", 0)
    with pytest.raises(SystemExit, match="two or more"):
        sb.merge(tmp_path, tmp_path / "out")
    _seed_file(tmp_path / "b", 0)
    with pytest.raises(SystemExit, match="twice"):
        sb.merge(tmp_path, tmp_path / "out")

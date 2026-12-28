"""The sum by cell (research/lab/cells.py), the trees' start and the last ridge. Every frame here is MADE UP: it checks code, never horses."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from research.lab import cells, core, linear as ln, race_trees as rt
from tests.test_lab import folder, lab  # noqa: F401 - the fixtures

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["Chase", "Handicap", "Handicap Nursery", "Hurdle", "Non-Handicap", "Nursery"]


@pytest.fixture
def full(folder, lab, monkeypatch, tmp_path):  # noqa: F811
    """The made-up lab with a race type and the runs held, and a price whose sum differs by cell."""
    r = np.random.default_rng(2)
    kind, runs = r.integers(-1, len(LEVELS), lab.R)[lab.race], np.where(r.random(lab.n) < .1, np.nan, r.integers(0, 12, lab.n))
    X = np.vstack([np.load(folder[0] / "X.npy")[:, :lab.n], r.normal(size=(4, lab.n)), kind, runs]).astype(np.float32)
    info = json.loads((folder[0] / "names.json").read_text())
    info["names"] += ["c0", "c1", "c2", "c3", "race_type_cat", "mr_n"]
    info["groups"] |= {c: "engine" for c in info["names"][3:]}
    info["cats"]["race_type_cat"] = LEVELS
    np.save(tmp_path / "X.npy", X)
    lab.meta.to_parquet(tmp_path / "meta.parquet")
    (tmp_path / "names.json").write_text(json.dumps(info))
    out = core.Lab(tmp_path)
    c = cells.cells(out)
    out.y = out.race_softmax(0.4 * X[0] + np.where(c % 5 > 1, .5, -.5) * X[3] + r.normal(0, .3, out.n))
    out.meta["bfsp"] = np.exp(-out.y)
    return out


def test_a_cell_is_the_code_a_handicap_and_the_runs_held(full):
    c, kind, runs = cells.cells(full), full.col("race_type_cat").astype(int), np.nan_to_num(full.col("mr_n"))
    assert set(np.flatnonzero([(cells.handicap(full)[kind == k]).any() for k in range(len(LEVELS))])) == {1, 2, 5} and not cells.handicap(full)[kind == -1].any()
    assert np.array_equal(c // 10, full.meta["code"].map({k: i for i, k in enumerate(cells.CODES)}))
    assert np.array_equal(c % 5, np.select([runs == 0, runs == 1, runs <= 3, runs <= 7], [0, 1, 2, 3], 4))
    full.info["cats"].pop("race_type_cat")
    with pytest.raises(ValueError, match="no data found"):
        cells.handicap(full)


def test_the_cross_fit_is_the_ridge_without_the_block_and_its_neighbours():
    r = np.random.default_rng(0)
    n, p = 4000, 5
    Z, cell, block = r.normal(size=(n, p)).astype(np.float32), r.integers(0, 3, n), np.r_[np.repeat(np.arange(7), 500), np.full(500, -1)]
    y = Z[:, 0] * np.array([1, 2, 3])[cell] + r.normal(0, .5, n)
    own = {}
    u, v = cells.cross(Z, y, cell, block, 1e-3, 50.0, own=own)
    X = Z.astype(float)
    for t, off in ((3, (2, 3, 4)), (0, (0, 1)), (-1, ())):
        k = (block >= 0) & ~np.isin(block, off)
        b0 = np.linalg.solve(X[k].T @ X[k] + 1e-3 * k.sum() * np.eye(p), X[k].T @ y[k])
        assert np.allclose(u[block == t], X[block == t] @ b0, atol=1e-5)
        for g in range(3):
            q, i = k & (cell == g), (block == t) & (cell == g)
            b = np.linalg.solve(X[q].T @ X[q] + 50 * np.eye(p), X[q].T @ y[q] + 50 * b0)
            assert np.allclose(v[i], X[i] @ b, atol=1e-5)
            if t == -1:
                assert own[g][0] == q.sum() and own[g][1] == pytest.approx(np.trace(np.linalg.solve(X[q].T @ X[q] + 50 * np.eye(p), X[q].T @ X[q])))
    # a row's own price, its neighbours' and the scored rows' never reach its score
    moved = np.where(np.isin(block, (2, 3, 4, -1)), 99.0, y)
    assert np.array_equal(cells.cross(Z, moved, cell, block, 1e-3, 50.0)[1][block == 3], v[block == 3])
    assert np.array_equal(cells.cross(Z, y, cell, block, 1e-3, np.inf)[1], u)


def test_blocks_gap_and_wrong_horses():
    day = np.sort(np.random.default_rng(1).integers(0, 300, 5000))
    b = cells.blocks(day)
    assert set(b) == set(range(10)) and (np.diff(b) >= 0).all() and np.bincount(b).min() > 400 and all(len(set(b[day == d])) == 1 for d in set(day))
    race = np.array([5, 5, 5, 7, 9, 9])
    assert np.allclose(cells.best_rival(np.array([1., 3, 2, 4, 0, 0]), race), [-2, 1, -1, np.nan, 0, 0], equal_nan=True)
    race = np.repeat(np.arange(50), 8)
    i = cells.wrong_horses(race)
    assert np.array_equal(race[i], race) and np.array_equal(np.sort(i), np.arange(400)) and (i != np.arange(400)).mean() > .7


def test_the_sum_reaches_the_trees_and_no_scored_price_reaches_the_sum(full, monkeypatch, capsys):
    # the made-up year is short: its last two folds stand for fold 0, which has the settings chosen, and fold 1
    monkeypatch.setattr(full, "folds", lambda two=full.folds()[3:]: [(i, tr, te) for i, (_, tr, te) in enumerate(two)])
    k, tr, te = full.folds()[1]
    rows = np.r_[tr, te]
    got = cells.sum_columns(full, k, rows, len(tr))
    text = capsys.readouterr().out
    assert set(got) == {"start", "sum", "sum_share", "sum_gap"} and all(len(v) == len(rows) for v in got.values()) and "chosen once" in text and "by rows" in text
    race, ly = full.race[rows], np.asarray(full.y)[rows]
    e = ln.error(got["start"], race, ly)
    pooled = ln.error(full.col("a")[rows].astype(float) * .4, race, ly)
    assert e[len(tr):].mean() < pooled[len(tr):].mean() and abs(e[:len(tr)].mean() / e[len(tr):].mean() - 1) < .1
    keep, full.y = full.y, np.where(np.arange(full.n) >= te.min(), -9.0 - np.arange(full.n) % 5, full.y)
    assert np.array_equal(cells.sum_columns(full, k, rows, len(tr))["start"], got["start"])       # the settings are held, the scored prices unread
    full.y = keep
    # the whole arm: a job of its own for the fold, with other prices on the scored rows, forecasts the same to the bit
    go = lambda fs: rt.fit(full, "t", extra=cells.sum_columns, folds=fs, params=dict(num_leaves=7, min_child_samples=20), rounds=20, report=False)[-1][1]  # noqa: E731
    both = go((0, 1))
    del full.cell_settings
    full.y = np.where(np.arange(full.n) >= te.min(), -9.0 - np.arange(full.n) % 5, full.y)
    assert np.array_equal(go((1,)), both)


def test_the_trees_begin_from_the_start(lab):  # noqa: F811
    """A start that is the answer leaves the trees nothing: their forecast is it; without trees worth growing a start is only added back."""
    p = dict(num_leaves=7, min_child_samples=20)
    exact = lambda lab, k, rows, n: {"start": np.asarray(lab.y)[rows]}  # noqa: E731
    for kl in (10.0, None):
        (te, u), = rt.fit(lab, "t", kl=kl, folds=(1,), params=p, rounds=40, extra=exact, report=False)
        assert ln.error(u, lab.race[te], np.asarray(lab.y)[te]).mean() < 1e-3
    half = lambda lab, k, rows, n: {"start": .5 * np.asarray(lab.y)[rows], "x": np.zeros(len(rows))}  # noqa: E731
    (te, a), = rt.fit(lab, "t", folds=(1,), params=p, rounds=40, extra=half, report=False)
    (_, b), = rt.fit(lab, "t", folds=(1,), params=p, rounds=40, report=False)
    ly = np.asarray(lab.y)[te]
    assert ln.error(a, lab.race[te], ly).mean() < ln.error(b, lab.race[te], ly).mean()


def test_a_start_by_hand_is_the_boosters_own_start(lab, monkeypatch):  # noqa: F811
    """With half the rows a tree and the race loss, the same trees as LightGBM grows from its own init_score, to the bit."""
    import lightgbm as lgb
    p, ly = dict(num_leaves=7, min_child_samples=20), np.asarray(lab.y)
    s = .5 * ly + np.random.default_rng(4).normal(0, .1, lab.n)
    (te, a), = rt.fit(lab, "t", folds=(1,), params=p, rounds=40, extra=lambda lab, k, rows, n: {"start": s[rows]}, report=False)
    tr = lab.folds()[1][1]
    real = lgb.Dataset
    monkeypatch.setattr(lgb, "Dataset", lambda X, **kw: real(X, init_score=s[tr], **kw))
    (_, b), = rt.fit(lab, "t", folds=(1,), params=p, rounds=40, report=False)
    assert len(np.unique(a - s[te])) > 10 and np.array_equal(a, s[te] + b)


def test_the_last_ridge_reads_earlier_folds_only(full, monkeypatch):
    monkeypatch.setattr(core, "main", lambda fn: None)
    spec = importlib.util.spec_from_file_location("last_ridge", next((ROOT / "research/lab").glob("*/last_ridge.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(ln, "HOLD", 0)                                              # the made-up lab has under six months before its folds
    r = np.random.default_rng(3)
    # a price of ours that misses the cell's own sum
    price = np.where(full.fold >= 0, full.race_softmax(0.4 * full.col("a") + r.normal(0, .05, full.n)), np.nan)
    monkeypatch.setattr(full, "base", lambda n: price.copy())
    got = mod.run(full, "cx2")
    assert got["last_ridge"]["less"]["error"][0] < -.02 and got["last_ridge"]["less"]["error"][2] < 0 and abs(got["placebo"]["less"]["error"][0]) < .01
    import pandas as pd
    first = pd.read_csv(core.out_dir() / "last_ridge.csv")
    full.y = np.where(full.fold == 3, full.y[::-1], full.y)                        # other results in fold 3 reach fold 4 only
    mod.run(full, "cx2")
    again = pd.read_csv(core.out_dir() / "last_ridge.csv")
    k = first["race_date"] < full.meta["race_date"][full.fold == 4].min()
    assert k.any() and np.allclose(first["predicted_bfsp"][k], again["predicted_bfsp"][k]) and not np.allclose(first["predicted_bfsp"], again["predicted_bfsp"])
    both = mod.given(full, "pool")
    assert np.array_equal(np.isfinite(both), full.fold >= 0) and np.allclose(np.bincount(full.race, np.nan_to_num(np.exp(both)), full.R)[full.race[full.fold >= 0]], 1)
    first.to_csv(core.out_dir() / "p.csv", index=False)
    held = mod.given(full, str(core.out_dir() / "p.csv"))                          # a price file: its rows and no others
    assert np.array_equal(np.isfinite(held), full.fold > 0)


def test_birth_columns_are_for_horses_with_few_runs(full):
    full.meta["horse_name"] = np.where(np.arange(full.n) % 3 == 0, "Autocrat (IRE)", np.where(np.arange(full.n) % 3 == 1, "Rose", "X (NZ)"))
    b = cells.birth(full)
    assert [cells.COUNTRY[i] for i in b[:3]] == ["IRE", "GB", "other"]
    rows = np.arange(full.n)
    x = cells.birth_columns(full, rows, rows)
    assert x.shape[1] == 3 * full.meta["code"].nunique() and np.allclose((x ** 2).mean(0), 1, atol=.35)
    many = np.bincount(full.race, np.nan_to_num(full.col("mr_n")) <= 2, full.R) == 0
    assert np.abs(x[many[full.race]]).max() == 0

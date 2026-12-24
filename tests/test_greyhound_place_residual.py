"""research/greyhound/place_residual.py, unit checks on small hand-made or simulated frames (no real race, no result):
the chances that sum to two, the place likelihood's gradient, the start at the place SP, the stop rule, what is dropped,
nothing on or after a fold in anything fitted, the rule, the reading end to end."""

import json

import numpy as np
import pandas as pd
import pytest

from research.greyhound import place_residual as pr
from research.greyhound import residual_batch as rb
from research.greyhound import sp_offset as so

SMALL = dict(so.PARAMS, min_child_samples=50, learning_rate=0.1, num_threads=1)
N = 6


def _frame(races: int = 2400, seed: int = 0, gain: float = 0.7) -> pd.DataFrame:
    """Simulated: the pair placed is drawn from true chances the place SP misses by ``gain`` x, a feature the card
    knows; the win price is right, so the win residual has nothing to say about it."""
    rng = np.random.default_rng(seed)
    n = races * N
    starts, sizes = np.arange(0, n, N), np.full(races, N)
    ability, x = rng.normal(0, 0.5, n), rng.normal(0, 1, n)
    q_sp = pr.to_two(ability, starts, sizes)[0]
    q = pr.to_two(ability + gain * x, starts, sizes)[0].reshape(races, N)
    u = rng.random(races)[:, None]                     # systematic draw: two of the race, each with its own chance
    c = np.concatenate([np.zeros((races, 1)), q.cumsum(1)], 1)
    placed = (np.floor(c[:, 1:] - u) > np.floor(c[:, :-1] - u)).astype(float)
    pos = np.where(placed > 0, 1.0, 3.0) + placed * (placed.cumsum(1) == 2) + (1 - placed) * ((1 - placed).cumsum(1) - 1)
    p = np.exp(ability).reshape(races, N)
    p = (p / p.sum(1, keepdims=True)).ravel()
    days = pd.date_range("2022-01-01", "2025-12-30", periods=races).strftime("%Y-%m-%d").to_numpy().repeat(N)
    return pd.DataFrame({"race_id": np.repeat(np.arange(races), N), "dog_id": np.arange(n), "day": days,
                         "trap": np.tile(np.arange(1, N + 1), races), "won": (pos == 1).astype(float).ravel(),
                         "position": pos.ravel(), "bsp_p_norm": p, "bsp": 1 / p,
                         "place_bsp": 1 / np.clip(q_sp, 0.02, 0.98), "placed": placed.ravel(), "two": True,
                         "x": x, "noise": rng.normal(0, 1, n)})


# --------------------------------------------------------------------------------------------------------------------
# The likelihood
# --------------------------------------------------------------------------------------------------------------------

def test_the_chances_sum_to_two_even_in_lopsided_races():
    z = np.array([9.0, -4.0, -5.0, -6.0, 0.0, 0.0, 0.0, 30.0, -30.0, 0.0, 1.0])
    starts, sizes = np.array([0, 4, 7]), np.array([4, 3, 4])
    q, c = pr.to_two(z, starts, sizes)
    assert np.allclose(np.add.reduceat(q, starts), 2.0) and ((q > 0) & (q <= 1)).all()
    assert q[4:7] == pytest.approx([2 / 3] * 3)
    again, _ = pr.to_two(z, starts, sizes, c + 3.0)                      # any warm start gives the same chances
    assert np.allclose(q, again)
    with pytest.raises(ValueError):
        pr.to_two(np.zeros(2), np.array([0]), np.array([2]))


def test_a_race_already_at_two_is_left_alone_while_others_move(monkeypatch):
    n = 50_000
    z = np.random.default_rng(0).normal(0, 2, n * N)
    calls, orig = [], pr._sigmoid
    monkeypatch.setattr(pr, "_sigmoid", lambda x: calls.append(1) or orig(x))
    q, _ = pr.to_two(z, np.arange(0, n * N, N), np.full(n, N))
    assert np.allclose(np.add.reduceat(q, np.arange(0, n * N, N)), 2.0, atol=1e-9) and len(calls) < 15


def test_with_no_residual_the_model_is_the_place_sp():
    starts, sizes = np.array([0]), np.array([4])
    q = np.array([0.8, 0.6, 0.4, 0.2])
    assert pr.to_two(pr.place_base(1 / q, starts, sizes), starts, sizes)[0] == pytest.approx(q)


def test_the_gradient_is_the_place_loss_derivative():
    rng = np.random.default_rng(3)
    race = np.repeat(np.arange(30), 6)
    y = np.concatenate([rng.permutation([1, 1, 0, 0, 0, 0]) for _ in range(30)]).astype(float)
    z = rng.normal(0, 1, len(race))
    starts, sizes = pr._group(race)
    loss = lambda v: pr.place_loss(pr.to_two(v, starts, sizes)[0], y, starts).sum()
    fobj, feval = pr.place_objective(race, y)
    grad, hess = fobj(z, None)
    eps, num = 1e-5, np.empty_like(z)
    for i in range(len(z)):
        d = np.zeros_like(z)
        d[i] = eps
        num[i] = (loss(z + d) - loss(z - d)) / (2 * eps)
    assert np.allclose(grad, num, atol=1e-6) and (hess > 0).all()
    assert feval(z, None) == ("place_logloss", pytest.approx(loss(z) / 30), False)
    shifted, _ = fobj(z + np.repeat(rng.normal(0, 2, 30), 6), None)      # a constant a race changes nothing
    assert np.allclose(grad, shifted)
    with pytest.raises(ValueError):
        pr.place_objective(race, np.where(np.arange(len(y)) == np.flatnonzero(y)[0], 0.0, y))


def test_the_slope_is_the_minimum_and_is_found_again():
    d = _frame(4000, gain=0.7)
    starts, sizes = pr._group(d.race_id)
    b = pr.place_base(d.place_bsp, starts, sizes)
    a = pr.fit_slope(b, d.x, d.placed, starts, sizes)
    loss = lambda v: pr.place_loss(pr.to_two(b + v * d.x.to_numpy(), starts, sizes)[0], d.placed, starts).mean()
    assert a == pytest.approx(0.7, abs=0.08) and loss(a) < min(loss(a - 0.02), loss(a + 0.02))
    assert pr.fit_slope(b, np.zeros(len(d)), d.placed, starts, sizes) == 0.0


def test_the_discount_at_one_is_harville():
    p = np.random.default_rng(0).dirichlet(np.ones(6), 20)
    starts, sizes = np.arange(0, 120, 6), np.full(20, 6)
    assert np.allclose(pr.discount_top2(p.ravel(), 1.0, starts, sizes), rb.harville_top2(p.ravel(), np.repeat(np.arange(20), 6)))
    q = pr.discount_top2(p.ravel(), 0.6, starts, sizes)
    assert np.allclose(np.add.reduceat(q, starts), 2.0)


def test_the_concordance_counts_the_pairs_ordered_rightly():
    starts, sizes = np.array([0, 3]), np.array([3, 3])
    c = pr.concordance(np.array([0.9, 0.7, 0.4, 0.5, 0.5, 0.9]), [1, 2, 3, 1, 2, np.nan], starts, sizes)
    assert c.tolist() == [1.0, 0.5]
    assert pr.concordance(np.array([0.4, 0.7, 0.9]), [1, 2, 3], np.array([0]), np.array([3])).tolist() == [0.0]


def test_the_finish_is_the_engines_normalised_position_centred_on_its_race():
    r = pd.DataFrame({"race_id": [1, 1, 1, 1, 2, 2, 2], "position": [2, 1, 4, 3, 1, 2, np.nan]})
    f = pr._finish(r)
    n = 4
    assert f[:4] == pytest.approx([(n + 1 - 2 * p) / (3 * np.sqrt((n + 1) / (3 * (n - 1))) * (n - 1)) for p in (2, 1, 4, 3)])
    assert np.isnan(f[4:]).all()


# --------------------------------------------------------------------------------------------------------------------
# What is kept, and the stop rule
# --------------------------------------------------------------------------------------------------------------------

def test_the_join_keeps_whole_two_place_markets_only():
    m = _frame(5).drop(columns=["place_bsp", "placed", "two"])
    m = m.assign(race_date=m.day, race_time=[f"18:{i:02d}" for i in m.race_id], track="Romford")
    f = _frame(5)
    pl = m[["race_date", "race_time", "track", "trap"]].assign(market="place", bsp=f.place_bsp, win_lose=f.placed)
    pl.loc[0, "bsp"] = np.nan                                            # race 0: a runner with no place SP
    pl.loc[pl.index[f.race_id == 1][f.placed[f.race_id == 1] == 0][0], "win_lose"] = 1.0      # race 1 paid three
    pl = pl[~((m.race_id == 2) & (m.trap == 6))]                         # race 2: a runner not in the file
    prices = pd.concat([pl, pl[-6:], m.assign(market="win", win_lose=m.won)[list(pl.columns)]], ignore_index=True)
    out, notes = pr.attach_place(m, prices)
    assert out.groupby("race_id").two.all().tolist() == [False, False, False, True, True] and len(out) == len(m)
    assert notes["place_price_duplicate_keys"] == 6 and notes["placed_agrees_with_first_two_home"] == 1.0
    y = pr.count_years(out)
    assert sum(r["races"] for r in y) == 5 and sum(r["two_place"] for r in y) == 2
    assert sum(r["whole_place_market"] for r in y) == 3


def test_the_stop_rule_counts_races_before_the_fold(monkeypatch):
    m = _frame(2400)
    folds = (("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"))
    monkeypatch.setattr(pr, "MIN_FIT_RACES", 1000)
    monkeypatch.setattr(pr, "MIN_ES_RACES", 100)
    monkeypatch.setattr(pr, "MIN_TEST_RACES", 100)
    c = pr.count_folds(m, folds)
    assert [f["enough"] for f in c] == [True, True] and pr.enough({"folds": c})
    assert c[0]["fit_races"] + c[0]["es_races"] == m[m.day < "2024-01-01"].race_id.nunique()
    late = m.assign(two=m.day >= "2023-06-01")                           # a place market from June 2023 only
    c = pr.count_folds(late, folds)
    assert [f["enough"] for f in c] == [False, False] and not pr.enough({"folds": c})


def test_what_is_registered():
    assert (pr.MIN_FIT_RACES, pr.MIN_ES_RACES, pr.MIN_TEST_RACES, pr.MIN_FOLDS) == (50_000, 5_000, 5_000, 2)
    assert pr.FOLDS == rb.FOLDS and pr.SEEDS == tuple(range(1, 21))
    base = {"value": 0.001}
    v = lambda lo: pr.verdict({"paired": {"place_logloss:place_less_win_slope": {**base, "90%": [lo, 1.0]}}})["passed"]
    assert v(1e-6) and not v(0.0) and not v(-1e-6) and not v(None)


# --------------------------------------------------------------------------------------------------------------------
# A fold: walk-forward, and both residuals
# --------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted():
    d = _frame()
    A = d[["x", "noise"]].to_numpy(np.float32)
    parts = [pr.run_fold(A, d, lo, hi, (1, 2), SMALL, placebo_seeds=1 if lo[:4] == "2024" else 0)
             for lo, hi in (("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"))]
    return d, A, pd.concat([p[0] for p in parts], ignore_index=True), [p[1] for p in parts]


def test_the_win_residual_is_the_batchs_current_arm(fitted):
    d, A, r, notes = fitted
    ref, n = rb.run_fold(A, d, "2024-01-01", "2024-12-31", "win", (1, 2), SMALL)
    mine = r[(r.fold == "2024-01-01") & (r.part == "test")]
    assert np.allclose(mine.s_win.to_numpy(), ref.s.to_numpy(), atol=1e-9)
    assert notes[0]["win"]["rounds_by_seed"] == n["rounds_by_seed"] and notes[0]["es_from"] == n["es_from"]


def test_nothing_on_or_after_the_fold_moves_its_scores(fitted):
    d, A, r, _ = fitted
    late = d.day.to_numpy() >= "2024-01-01"
    d2, rng = d.copy(), np.random.default_rng(5)
    for c in ("placed", "won"):                                          # the outcomes from the fold on, scrambled
        v = d2[c].to_numpy(float).copy().reshape(-1, N)
        k = late.reshape(-1, N)[:, 0]
        v[k] = rng.permuted(v[k], axis=1)
        d2[c] = v.ravel()
    A2 = A.copy()
    A2[d.day.to_numpy() > "2024-12-31"] = 99.0                           # and the features after it
    r2, _ = pr.run_fold(A2, d2, "2024-01-01", "2024-12-31", (1, 2), SMALL, placebo_seeds=1)
    a = r[r.fold == "2024-01-01"].reset_index(drop=True)
    for c in ("s_win", "s_place", "s_dealt"):
        assert np.array_equal(a[c].to_numpy(), r2[c].to_numpy())


def test_only_two_place_races_train_the_place_residual(fitted):
    d, A, r, _ = fitted
    d2 = d.assign(two=d.race_id % 5 != 0)
    broken = d2.assign(placed=d2.placed.where(d2.two), place_bsp=d2.place_bsp.where(d2.two))
    a, na = pr.run_fold(A, d2, "2024-01-01", "2024-12-31", (1,), SMALL)
    b, _ = pr.run_fold(A, broken, "2024-01-01", "2024-12-31", (1,), SMALL)
    assert np.array_equal(a.s_place, b.s_place) and set(a.race_id) == set(a.race_id[a.race_id % 5 != 0])
    assert na["place"]["fit_rows"] < na["win"]["fit_rows"]


def test_calibration_is_before_the_fold_and_each_race_once(fitted):
    r = fitted[2]
    c1, c2 = pr.calibration_rows(r, "2024-01-01"), pr.calibration_rows(r, "2025-01-01")
    assert set(c1.part) == {"es"} and c1.day.max() < "2024-01-01"
    assert c2.day.max() < "2025-01-01" and len(c2) > len(c1)
    assert set(c2.fold) == {"2024-01-01"} and not c2.duplicated(["race_id", "dog_id"]).any()
    with pytest.raises(ValueError):
        pr.calibration_rows(r.assign(day="2026-01-01"), "2025-01-01")
    es = r[(r.fold == "2024-01-01") & (r.part == "es")]
    with pytest.raises(ValueError):
        pr.calibration_rows(pd.concat([r, es.assign(part="test")]), "2025-01-01")


def test_the_reading_finds_a_place_edge_the_win_residual_lacks(fitted):
    r = fitted[2]
    res = pr.assemble(r, 0.02, 1000, n_boot=500)
    p = res["pooled"]["paired"]
    assert res["status"] == "passed" and p["place_logloss:place_less_win_slope"]["90%"][0] > 0
    assert p["concordance:place_over_sp"]["value"] > 0 and p["finish_mse:place_over_sp"]["value"] > 0
    first = res["by_fold"]["2024-01-01"]["paired"]["place_logloss:place_over_sp"]["value"]
    assert abs(res["placebo"]["value"]) < 0.1 * first                    # features dealt within the race: next to nothing
    assert set(res["by_fold"]) == {"2024-01-01", "2025-01-01"} and res["pooled"]["races"] == (r.part == "test").sum() / N
    same = pr.assemble(r, 0.02, 1000, n_boot=500)
    assert same["pooled"] == res["pooled"]
    none = pr.assemble(r.assign(s_place=0.0, s_dealt=np.nan), 0.02, 1000, n_boot=500)      # no residual: not a pass
    assert none["pooled"]["paired"]["place_logloss:place_over_sp"]["value"] == 0.0 and none["placebo"] is None


# --------------------------------------------------------------------------------------------------------------------
# The files: the reading refuses what is not whole, and says "not enough data"
# --------------------------------------------------------------------------------------------------------------------

def _data(ok) -> dict:
    return {"cache": {"hash": "unit"}, "features": 2, "rows_in": 10, "races_in": 2, "dropped_after_the_last_fold_rows": 0, "dropped_not_wholly_win_priced_rows": 0,
            "dropped_twin_touched_rows": 0, "dropped_no_whole_place_market_rows": 0, "dropped_not_two_places_paid_rows": 0,
            "rows_out": 10, "races_out": 2, "date_min": "a", "date_max": "b", "duplicate_race_dog_rows": 0,
            "place_price_duplicate_keys": 0, "place_price_rows_no_trap": 0, "nulls_rows_out": {},
            "placed_agrees_with_first_two_home": 1.0, "years": [],
            "folds": [{"test": list(f), "es_from": "", "fit_races": 0, "es_races": 0, "test_races": 0, "enough": e}
                      for f, e in zip(pr.FOLDS, ok)]}


def _files(folder, ok, runners=None):
    for f, e in zip(pr.FOLDS, ok):
        go = e and sum(ok) >= 2
        for h, seeds in pr.HALVES.items():
            (folder / f"notes_{f[0]}_{h}.json").write_text(json.dumps(
                {"fold": f, "half": h, "data": _data(ok), "enough": go, "seeds": list(seeds)}))
            if go and runners is not None:
                r = runners[runners.fold == f[0]]
                r = r.assign(s_dealt=r.s_dealt if h == 1 else np.nan, s_place=r.s_place * (1.5 if h == 1 else 0.5))
                r.to_parquet(folder / f"runners_{f[0]}_{h}.parquet", index=False)


def test_two_halves_are_the_mean_of_their_seeds(fitted):
    d, A, _, _ = fitted
    one = lambda sds: pr.run_fold(A, d, "2024-01-01", "2024-12-31", sds, SMALL)[0]
    a, b, both = one((1,)), one((2,)), one((1, 2))
    j = pr.join_halves(a, b)
    assert np.allclose(j.s_win, both.s_win, atol=1e-12) and np.allclose(j.s_place, both.s_place, atol=1e-12)
    assert sorted(pr.HALVES[1] + pr.HALVES[2]) == list(range(1, 21))
    with pytest.raises(SystemExit):
        pr.join_halves(a, b.assign(placed=1 - b.placed))


def test_the_read_says_not_enough_data(tmp_path):
    _files(tmp_path, (False, True, False, False))
    pr.read(tmp_path, tmp_path / "out", n_boot=50)
    res = json.loads((tmp_path / "out/report.json").read_text())
    assert res["status"] == "not enough data" and "pooled" not in res
    assert "**not enough data.**" in (tmp_path / "out/report.md").read_text()


def test_the_read_end_to_end_and_its_refusals(tmp_path, fitted):
    _files(tmp_path, (True, True, False, False), fitted[2])
    pr.read(tmp_path, tmp_path / "out", n_boot=200)
    md = (tmp_path / "out/report.md").read_text()
    assert "**passed.**" in md and "Placebo" in md and "\u2014" not in md
    res = json.loads((tmp_path / "out/report.json").read_text())             # 1.5 x and 0.5 x: their mean is the fit
    assert res["pooled"]["paired"] == pr.assemble(fitted[2], res["commission"], 1000, n_boot=200)["pooled"]["paired"]
    (tmp_path / "runners_2025-01-01_2.parquet").unlink()
    with pytest.raises(SystemExit):
        pr.read(tmp_path, tmp_path / "out", n_boot=50)
    (tmp_path / "notes_2026-06-01_1.json").unlink()
    with pytest.raises(SystemExit):
        pr.read(tmp_path, tmp_path / "out", n_boot=50)


class _Store:
    def __init__(self, prices):
        self.prices = prices

    def listing(self, prefix):
        return {f"greyhound_prices/prices_{y}.parquet": 1 for y in self.prices}

    def get_parquet(self, key):
        return self.prices[int(key[-12:-8])]


def test_the_load_reports_every_row_in_and_out(monkeypatch):
    from greyhound import fastloop as fl
    from research.greyhound import twin_check
    f = _frame(60)
    df = f.drop(columns=["place_bsp", "placed", "two"]).assign(
        t=pd.to_datetime(f.day), race_date=f.day, race_time=[f"{12 + i // 60}:{i % 60:02d}" for i in f.race_id],
        track="Romford")
    df.loc[df.race_id == 7, "bsp_p_norm"] = np.nan
    pl = df[["race_date", "race_time", "track", "trap"]].assign(country="GB", market="place", bsp=f.place_bsp, win_lose=f.placed)
    pl = pl[df.race_id != 9]
    late = df[df.race_id == 0].assign(race_id=999, day="2026-10-01", t=pd.Timestamp("2026-10-01"))
    df = pd.concat([df, late], ignore_index=True)                        # after the last fold: not read
    prices = {int(y): g for y, g in pl.groupby(pl.race_date.str[:4])}
    meta = {"hash": "unit", "last_day": "2025-12-30", "features": {"base": ["x", "noise"]}, "card_unsafe": [],
            "card_unsafe_prefixes": ["zz_"]}
    monkeypatch.setattr("sources.common.Store", lambda *a, **k: _Store(prices))
    monkeypatch.setattr(fl, "load_cache", lambda store: (df, meta))
    monkeypatch.setattr(twin_check, "flags", lambda d: pd.DataFrame({"touched": (d.race_id == 8).to_numpy()}))
    A, m, n = pr.load()
    assert A.shape == (58 * N, 2) and len(m) == 58 * N and m.two.sum() == 57 * N
    drops = [n[k] for k in ("dropped_after_the_last_fold_rows", "dropped_not_wholly_win_priced_rows", "dropped_twin_touched_rows",
                            "dropped_no_whole_place_market_rows", "dropped_not_two_places_paid_rows")]
    assert drops == [N, N, N, N, 0] and n["rows_in"] - sum(drops) == n["rows_out"] == 57 * N
    json.dumps(n)

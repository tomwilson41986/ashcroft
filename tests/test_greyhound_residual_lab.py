"""The residual lab's own arithmetic, on made-up races (no racing data)."""
import numpy as np
import pandas as pd
import pytest

from research.greyhound import residual_lab as rl


def races(n=1200, seed=0, days=300):
    rng = np.random.default_rng(seed)
    f = 6
    x = rng.normal(size=(n, f))
    q = rng.normal(scale=0.7, size=(n, f))
    z = q + 0.5 * x
    order = np.argsort(-(z + rng.gumbel(size=(n, f))), axis=1)
    pos = np.argsort(order, axis=1) + 1
    p = np.exp(q) / np.exp(q).sum(1, keepdims=True)
    day = pd.date_range("2023-01-01", periods=days).strftime("%Y-%m-%d").to_numpy()[np.arange(n) * days // n]
    m = pd.DataFrame({"race_id": np.repeat(np.arange(n), f), "dog_id": np.tile(np.arange(f), n),
                      "day": np.repeat(day, f), "won": (pos.ravel() == 1).astype(float), "position": pos.ravel().astype(float),
                      "bsp": 1 / p.ravel(), "bsp_p_norm": p.ravel()})
    A = np.column_stack([x.ravel(), rng.normal(size=n * f), rng.normal(size=n * f)]).astype(np.float32)
    return A, m


def test_the_holdout_is_refused():
    with pytest.raises(SystemExit):
        rl.check_fold("2026-06-01", "2026-12-06", False)
    with pytest.raises(SystemExit):
        rl.check_fold("2026-01-01", "2026-06-01", False)
    rl.check_fold("2026-01-01", "2026-05-31", False)
    rl.check_fold("2026-06-01", "2026-12-06", True)


def test_arms_merge_and_refuse_a_clash():
    k = rl.parse_arm("pit+hl730+ff03")
    assert k["pit"] and k["weight"] == 730 and k["params"] == {"feature_fraction": 0.3}
    with pytest.raises(SystemExit):
        rl.parse_arm("l7+l31")
    with pytest.raises(SystemExit):
        rl.parse_arm("nosuch")


def test_the_objective_matches_a_numerical_gradient():
    A, m = races(6)
    race = m.race_id.to_numpy()
    st, n = rl.groups(race)
    base = np.log(m.bsp_p_norm.to_numpy())
    won, pos = m.won.to_numpy(), m.position.to_numpy()
    lams = [1.0, 0.7, 0.5]

    def loss(s):
        out = rl.win_nll(s, won, st, n).sum()
        for (live, y), lam, w in list(zip(rl.stages(pos, st, n), lams, rl.STAGE_W))[1:]:
            q = rl._masked_softmax(s + (lam - 1) * base, live, st, n)
            out -= w * np.log(q[y > 0]).sum()
        return out
    s = base + 0.3 * A[:, 0]
    g, h = rl.objective("order", base, won, pos, race, None, lams)(s, None)
    num = np.array([(loss(s + 1e-5 * e) - loss(s - 1e-5 * e)) / 2e-5 for e in np.eye(len(s))])
    assert np.allclose(g, num, atol=1e-5) and (h > 0).all()


def test_the_win_objective_is_the_live_recipes():
    from greyhound.model import race_objective
    A, m = races(50)
    race, won = m.race_id.to_numpy(), m.won.to_numpy()
    base = np.log(m.bsp_p_norm.to_numpy())
    a = rl.objective("win", base, won, m.position, race)(base, None)
    b = race_objective(race, won)[0](base, None)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_stages_skip_a_race_with_a_dead_heat():
    pos = np.array([1, 2, 3, 4, 1, 2, 2, 4], float)
    st, n = np.array([0, 4]), np.array([4, 4])
    s = rl.stages(pos, st, n)
    assert s[1][0].tolist() == [False, True, True, True] + [False] * 4
    assert s[0][0].all() and s[2][0].tolist() == [False, False, True, True] + [False] * 4


def test_the_finish_is_centred_and_blank_when_a_place_is_missing():
    st, n = np.array([0, 3]), np.array([3, 3])
    y = rl.finish([1, 2, 3, 1, np.nan, 2], st, n)
    assert np.allclose(y[:3], [0.5, 0, -0.5]) and np.isnan(y[3:]).all()


def test_relative_columns_leave_the_runner_out():
    X = np.array([[1.0], [3.0], [5.0], [2.0], [np.nan]], np.float32)
    r = rl.rel_columns(X, np.array([0, 0, 0, 1, 1]))
    assert r[:3, 0].tolist() == [-3, 0, 3] and r[:3, 1].tolist() == [-4, -2, 2]
    assert np.isnan(r[3:]).all()


@pytest.mark.parametrize("arm", ["cur", "hl365+ff03", "order", "nfp", "ridge", "top40", "rel", "full"])
def test_every_kind_of_arm_finds_a_planted_signal(arm, monkeypatch):
    monkeypatch.setitem(rl.so.PARAMS, "min_child_samples", 50)
    monkeypatch.setitem(rl.so.PARAMS, "feature_fraction", 1.0)
    A, m = races(3000)
    rows, s, notes = rl.run_arm(arm, A, ["x", "n1", "n2"], m, "2023-09-01", "2023-10-27", (1, 2))
    te = m.day.to_numpy()[rows] >= "2023-09-01"
    assert te.any() and (~te).any()
    assert np.corrcoef(s[te], A[rows][te, 0])[0, 1] > 0.6
    st, n = rl.groups(m.race_id.to_numpy()[rows])
    assert np.allclose(np.add.reduceat(s, st), 0, atol=1e-6)


def test_the_reading_finds_the_signal_and_not_the_noise(tmp_path):
    A, m = races(4000, days=400)
    d = m.assign(fold=np.where(m.race_id < 2000, "2023-05-01", "2023-11-01"))
    d["part"] = np.where((d.race_id % 2000) < 600, "es", "test")
    d["s:cur"] = 0.0
    d["s:order"] = 0.5 * rl.centre(A[:, 0], *rl.groups(d.race_id.to_numpy()))
    d["s:nfp"] = 0.01 * d["s:order"]
    d["s:l7"] = 0.5 * rl.centre(A[:, 1], *rl.groups(d.race_id.to_numpy()))
    d.to_parquet(tmp_path / "runners_x.parquet", index=False)
    for f, x in d.groupby("fold"):
        x.to_parquet(tmp_path / f"runners_{f}.parquet", index=False)
    (tmp_path / "runners_x.parquet").unlink()
    res = rl.reading(rl.read_files(tmp_path), n_boot=300)["arms"]
    assert res["order"]["forward"] and res["order"]["finish_gain_e6"] > 0
    assert res["cur&nfp"]["forward"] and not res["l7"]["forward"]

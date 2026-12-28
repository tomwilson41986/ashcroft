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


@pytest.mark.parametrize("arm", ["cur", "hl365+ff03", "order", "nfp", "ridge", "top40", "rel", "full", "ens", "gam", "fam", "aa", "ens7+full", "ridge+full", "net", "net+full", "netx+full"])
def test_every_kind_of_arm_finds_a_planted_signal(arm, monkeypatch):
    monkeypatch.setitem(rl.so.PARAMS, "min_child_samples", 50)
    monkeypatch.setitem(rl.so.PARAMS, "feature_fraction", 1.0)
    if "net" in arm:
        pytest.importorskip("torch")
        monkeypatch.setitem(rl.NET, "lr", 3e-3)
    A, m = races(3000)
    rows, s, notes = rl.run_arm(arm, A, ["x", "n1", "n2"], m, "2023-09-01", "2023-10-27", (1, 2), None, ["a", "a", "b"])
    te = m.day.to_numpy()[rows] >= "2023-09-01"
    assert te.any() and (~te).any()
    assert np.corrcoef(s[te], A[rows][te, 0])[0, 1] > 0.6
    st, n = rl.groups(m.race_id.to_numpy()[rows])
    assert np.allclose(np.add.reduceat(s, st), 0, atol=1e-6)


def test_the_reading_finds_the_signal_and_not_the_noise(tmp_path, monkeypatch):
    A, m = races(4000, days=400)
    d = m.assign(fold=np.where(m.race_id < 2000, "2024-01-01", "2025-01-01"))
    d["part"] = np.where((d.race_id % 2000) < 600, "es", "test")
    d["s:cur"] = 0.0
    d["s:order"] = 0.5 * rl.centre(A[:, 0], *rl.groups(d.race_id.to_numpy()))
    d["s:nfp"] = 0.01 * d["s:order"]
    d["s:l7"] = 0.5 * rl.centre(A[:, 1], *rl.groups(d.race_id.to_numpy()))
    d.to_parquet(tmp_path / "runners_x.parquet", index=False)
    for f, x in d.groupby("fold"):
        x.to_parquet(tmp_path / f"runners_{f}.parquet", index=False)
    (tmp_path / "runners_x.parquet").unlink()
    monkeypatch.setattr(rl, "SCREEN_FOLDS", (("2024-01-01", ""), ("2025-01-01", "")))
    res = rl.reading(rl.read_files(tmp_path), "cur&(order*l7)", n_boot=300)["arms"]
    assert res["cur&(order*l7)"]["forward"]
    # a stack can be the base too, once it is named; one that is not named is no reading
    res = rl.reading(rl.read_files(tmp_path), "cur&(order*l7)", against="cur&(order*l7)", n_boot=300)["arms"]
    assert res["cur&(order*l7)"]["gain"] == 0 and res["cur"]["gain"] < 0
    with pytest.raises(SystemExit):
        rl.reading(rl.read_files(tmp_path), "", against="cur&(order*l7)", n_boot=300)
    # the lays of a residual that knows something beat those of one that does not; "(order)" is order with a slope
    laid = rl.reading(rl.read_files(tmp_path), "(order)", n_boot=300, lays=True)
    lay = {k: v["lays"] for k, v in laid["arms"].items()}
    assert lay["order"]["roi_%"] > lay["l7"]["roi_%"] and lay["(order)"] == lay["order"]
    assert "Win lays" in rl.markdown(laid)
    assert res["order"]["forward"] and res["order"]["finish_gain_e6"] > 0
    assert res["cur&nfp"]["forward"] and not res["l7"]["forward"]


def test_constraints_hold_in_every_tree(monkeypatch):
    monkeypatch.setitem(rl.so.PARAMS, "min_child_samples", 50)
    import lightgbm as lgb
    A, m = races(2000)
    k = rl.parse_arm("gam")
    k["params"]["interaction_constraints"] = rl.constraint("gam", ["x", "n1", "n2"], None)
    race = m.race_id.to_numpy()
    base, won, pos = np.log(m.bsp_p_norm.to_numpy()), m.won.to_numpy(), m.position.to_numpy()
    b = rl.fit_trees(A, base, won, pos, race, None, A, base, won, pos, race, dict(k, rounds=30), (1,))[0]
    t = b.trees_to_dataframe().dropna(subset=["split_feature"])
    assert isinstance(b, lgb.Booster) and (t.groupby("tree_index").split_feature.nunique() == 1).all()
    assert rl.constraint("fam", ["trap", "a1", "b1", "a2"], ["c", "a", "b", "a"]) == [[0, 1, 3], [0, 2], [0]]


def test_columns_by_source_and_the_ridge_refusals():
    src = ["engine", "engine", "pit", "fp", "rr"]
    assert rl.own_columns(rl.parse_arm("cur"), src).tolist() == [0, 1]
    assert rl.own_columns(rl.parse_arm("pit+rr"), src).tolist() == [0, 1, 2, 4]
    assert rl.own_columns(rl.parse_arm("fp+rr"), src).tolist() == [0, 1, 3, 4]
    for bad in ("net+order", "net+l7", "ridge+ff03", "ens+nfp", "gam+rel"):
        with pytest.raises(SystemExit):
            rl.parse_arm(bad)


def test_a_block_is_joined_by_race_and_dog():
    d = pd.DataFrame({"race_id": [1, 1, 2], "dog_id": [5, 6, 5]})
    t = pd.DataFrame({"race_id": [2, 1], "dog_id": [5, 6], "fp_a": [3.0, 2.0]})
    cols, share = rl.attach_block(d, t, "fp")
    assert cols == ["fp_a"] and np.isnan(d.fp_a[0]) and d.fp_a.tolist()[1:] == [2.0, 3.0]
    with pytest.raises(SystemExit):
        rl.attach_block(d, pd.concat([t, t]), "fp")


def test_a_lost_fold_is_named_and_never_goes_forward():
    A, m = races(2000, days=400)
    d = m.assign(fold="2024-01-01", part=np.where(m.race_id < 600, "es", "test"))
    d["s:cur"] = 0.0
    d["s:l7"] = 0.5 * rl.centre(A[:, 0], *rl.groups(d.race_id.to_numpy()))
    d["s:l31"] = np.nan
    res = rl.reading(d, n_boot=200)
    assert res["arms_missing_folds"] == {"l31": ["2024-01-01"]} and not res["arms"]["l7"]["forward"]
    with pytest.raises(SystemExit):
        rl.reading(d, "cur&l31", n_boot=200)


def test_a_small_scale_slope_is_found():
    A, m = races(4000)
    st, n = rl.groups(m.race_id.to_numpy())
    x = rl.centre(A[:, 0], st, n)
    base, won = np.log(m.bsp_p_norm.to_numpy()), m.won.to_numpy()
    b = rl.fit_slopes(np.column_stack([x]), base, won, st, n)[0]
    assert abs(rl.fit_slopes(np.column_stack([x * 0.002]), base, won, st, n)[0] * 0.002 - b) < 1e-4


def test_a_made_residual_is_read_as_it_stands():
    A, m = races(600)
    A = A.copy()
    A[5, 0] = np.nan
    rows, s, _ = rl.run_arm("rnraw", A, ["rn_win", "n1", "n2"], m, "2023-09-01", "2023-10-27", (1,))
    want = rl.centre(np.nan_to_num(A[rows, 0].astype(float)), *rl.groups(m.race_id.to_numpy()[rows]))
    assert np.allclose(s, want)
    with pytest.raises(SystemExit):
        rl.parse_arm("rnraw+full")

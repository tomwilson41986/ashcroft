"""research/greyhound/residual_batch.py on toy data: the top-2 loss and its gradient, Harville's first two, the paired
read and its rule, the current arm as sp_offset's fold, the point-in-time join."""

import numpy as np
import pandas as pd
import pytest

from research.greyhound import residual_batch as rb
from research.greyhound import sp_offset as so

SMALL = dict(so.PARAMS, min_child_samples=50, learning_rate=0.1)


def _races(n_races: int, size: int, seed: int):
    rng = np.random.default_rng(seed)
    race = np.repeat(np.arange(n_races), size)
    won = np.zeros(n_races * size)
    second = np.zeros(n_races * size)
    for r in range(n_races):
        a, b = rng.choice(size, 2, replace=False)
        won[r * size + a] = 1.0
        second[r * size + b] = 1.0
    return race, won, second, rng


# --------------------------------------------------------------------------------------------------------------------
# The top-2 likelihood
# --------------------------------------------------------------------------------------------------------------------

def test_the_top2_loss_is_the_winner_then_the_second_among_the_rest():
    race = np.zeros(3, int)
    won, second = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    z = np.log([0.5, 0.3, 0.2])
    # -log 0.5 - log(0.3 / 0.5)
    assert rb.top2_race_nll(z, race, won, second, 1.0)[0] == pytest.approx(-np.log(0.5) - np.log(0.6))
    # w2 0: the winner's loss alone, as sp_offset.race_ll
    assert rb.top2_race_nll(z, race, won, second, 0.0)[0] == pytest.approx(so.race_ll(z, won, race)[1][0])
    # no winner: nothing
    assert rb.top2_race_nll(z, race, np.zeros(3), second, 1.0)[0] == 0.0


@pytest.mark.parametrize("w2", [1.0, 0.5])
def test_the_top2_gradient_is_the_loss_derivative(w2):
    race, won, second, rng = _races(40, 6, 3)
    z = rng.normal(0, 1, len(race))
    fobj, feval = rb.top2_objective(race, won, second, w2)
    grad, hess = fobj(z, None)
    eps = 1e-6
    num = np.empty_like(z)
    for i in range(len(z)):
        up, dn = z.copy(), z.copy()
        up[i] += eps
        dn[i] -= eps
        num[i] = (rb.top2_race_nll(up, race, won, second, w2).sum()
                  - rb.top2_race_nll(dn, race, won, second, w2).sum()) / (2 * eps)
    assert np.allclose(grad, num, atol=1e-5)
    assert (hess > 0).all()
    name, value, higher = feval(z, None)
    assert name == "top2_nll" and not higher
    assert value == pytest.approx(rb.top2_race_nll(z, race, won, second, w2).mean())
    # a race's gradient sums to zero in each stage (a constant added to a race changes nothing)
    assert np.allclose(np.add.reduceat(grad, np.arange(0, len(z), 6)), 0, atol=1e-9)


def test_the_second_is_fastloops_pl2_target():
    assert list(rb.second_of([1, 2, 3, np.nan, 2])) == [0, 1, 0, 0, 1]


# --------------------------------------------------------------------------------------------------------------------
# Harville's first two and the race scores
# --------------------------------------------------------------------------------------------------------------------

def test_harville_two_place():
    q = rb.harville_top2([0.5, 0.3, 0.2], [0, 0, 0])
    assert q[0] == pytest.approx(0.5 + 0.3 * 0.5 / 0.7 + 0.2 * 0.5 / 0.8)
    assert q.sum() == pytest.approx(2.0)
    assert rb.harville_top2([1 / 3] * 3, [0] * 3) == pytest.approx([2 / 3] * 3)
    assert rb.harville_top2([0.6, 0.4], [0, 0]) == pytest.approx([1.0, 1.0])
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(6), 50).ravel()
    q = rb.harville_top2(p, np.repeat(np.arange(50), 6))
    assert np.allclose(np.add.reduceat(q, np.arange(0, 300, 6)), 2.0) and (q >= p).all()


def _arm_runners(z_shift=0.0):
    """Two six-runner races: the model's logit is the BSP's (plus ``z_shift`` on the first runner of each)."""
    p = np.array([0.4, 0.2, 0.15, 0.1, 0.1, 0.05] * 2)
    z = np.log(p) + np.tile([z_shift, 0, 0, 0, 0, 0], 2)
    return pd.DataFrame({"race_id": np.repeat(["a", "b"], 6), "dog_id": np.arange(12), "day": np.repeat(["d1", "d2"], 6),
                         "fold": "f", "won": [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], "bsp_p_norm": p, "bsp": 1 / p,
                         "z": z, "placed": [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0], "place_bsp": 1.5,
                         "two_place": [True] * 6 + [False] * 6})


def test_the_race_scores_are_nothing_where_the_model_is_the_bsp():
    t = rb.race_scores(_arm_runners(0.0))
    assert t.win_gain.tolist() == pytest.approx([0.0, 0.0])
    assert t.place_gain.iloc[0] == pytest.approx(0.0) and np.isnan(t.place_gain.iloc[1])
    moved = rb.race_scores(_arm_runners(0.5))
    assert moved.win_gain.iloc[0] > 0 and moved.win_gain.iloc[1] < 0      # race a's winner was raised, b's lowered


def test_the_place_flag_needs_a_whole_market_paying_two():
    r = pd.DataFrame({"race_id": list("aaabbbccc"), "placed": [1, 1, 0, 1, 1, 1, 1, np.nan, 0],
                      "place_bsp": [1.2, 1.5, 3.0, 1.2, 1.5, 3.0, 1.2, 1.5, 3.0]})
    assert rb.place_flags(r).two_place.tolist() == [True] * 3 + [False] * 6


# --------------------------------------------------------------------------------------------------------------------
# The paired read
# --------------------------------------------------------------------------------------------------------------------

def _race_table(rng, days, shift):
    n = len(days)
    g = rng.normal(0.001, 0.02, n)
    pg = rng.normal(0.002, 0.03, n)
    two = rng.random(n) < 0.6
    return pd.DataFrame({"race_id": np.arange(n), "day": days, "fold": "f", "two": two, "win_gain": g + shift[0],
                         "place_gain": np.where(two, pg + shift[1], np.nan)})


def _picks(rng, days, k):
    d = rng.choice(days, k)
    bsp = rng.uniform(2, 10, k)
    return pd.DataFrame({"day": d, "won": (rng.random(k) < 1 / bsp).astype(float), "bsp": bsp,
                         "placed": (rng.random(k) < 0.3).astype(float), "place_bsp": rng.uniform(1.5, 4, k),
                         "two_place": rng.random(k) < 0.6})


def test_the_paired_read_is_the_arms_difference_on_shared_draws():
    rng = np.random.default_rng(1)
    days = np.repeat([f"2024-01-{i:02d}" for i in range(1, 29)], 40)
    cur = _race_table(rng, days, (0.0, 0.0))
    arm = cur.assign(win_gain=cur.win_gain + 0.0004, place_gain=cur.place_gain - 0.0002)
    pk = _picks(rng, days, 600)
    r = rb.paired_reading({"current": cur, "top2": arm}, {"current": pk, "top2": pk}, n_boot=2000)
    lw = r["arms"]["top2"]["win_gain"]["less_current"]
    lp = r["arms"]["top2"]["place_gain"]["less_current"]
    # a constant shift on every race: the difference is that shift on every draw
    assert lw["value"] == pytest.approx(0.0004) and lw["90%"] == pytest.approx([0.0004, 0.0004])
    assert lp["value"] == pytest.approx(-0.0002) and lp["90%"] == pytest.approx([-0.0002, -0.0002])
    # the same picks: A/E no different
    assert r["arms"]["top2"]["ae_win"]["less_current"]["value"] == pytest.approx(0.0)
    assert r["races"] == len(cur) and r["days"] == 28
    v = rb.verdict(r["arms"]["top2"])
    assert v["win_not_worse"] and not v["place_better"] and not v["keep"]
    # the interval contains the value, and the draws are fixed by the seed
    a = r["arms"]["current"]["win_gain"]
    assert a["90%"][0] < a["value"] < a["90%"][1]
    again = rb.paired_reading({"current": cur, "top2": arm}, {"current": pk, "top2": pk}, n_boot=2000)
    assert again["arms"]["current"]["win_gain"]["90%"] == a["90%"]
    with pytest.raises(ValueError):
        rb.paired_reading({"current": cur, "top2": arm.iloc[1:]}, {"current": pk, "top2": pk}, n_boot=10)


def test_the_rule_reads_the_win_tolerance_and_the_place_lower_bound():
    arm = lambda w, p: {"win_gain": {"less_current": {"90%": [w, 1.0]}}, "place_gain": {"less_current": {"90%": [p, 1.0]}}}
    assert rb.verdict(arm(-0.00004, 0.00001))["keep"]
    assert not rb.verdict(arm(-0.00006, 0.00001))["keep"]               # win worse than the tolerance
    assert not rb.verdict(arm(0.001, 0.0))["keep"]                      # place lower bound not above zero
    assert not rb.verdict(arm(None, 0.1))["keep"]
    assert rb.WIN_TOL == -0.00005


def test_the_day_bootstrap_resamples_days_with_one_seed():
    num = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    den = np.ones((3, 2))
    d1, d2 = rb.day_bootstrap(num, den, 500, 0), rb.day_bootstrap(num, den, 500, 0)
    assert np.array_equal(d1, d2) and d1.shape == (500, 2)
    assert np.allclose(d1[:, 1] - d1[:, 0], 1.0)                        # paired columns move together
    assert d1[:, 0].min() >= 1.0 and d1[:, 0].max() <= 5.0


# --------------------------------------------------------------------------------------------------------------------
# The fold: current is sp_offset's, top2 runs on the same rows
# --------------------------------------------------------------------------------------------------------------------

def _frame(races: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = races * 6
    race = np.repeat(np.arange(races), 6)
    ability, x = rng.normal(0, 0.6, n), rng.normal(0, 1, n)
    soft = lambda z: (lambda e: e / np.add.reduceat(e, np.arange(0, n, 6)).repeat(6))(np.exp(z))
    p_true, q = soft(ability + 0.5 * x), soft(ability)
    order = np.empty(n)
    for r in range(races):                                              # a Plackett-Luce draw of the first two
        pr = p_true[r * 6:(r + 1) * 6]
        a = rng.choice(6, p=pr)
        rest = pr.copy()
        rest[a] = 0
        b = rng.choice(6, p=rest / rest.sum())
        pos = np.full(6, 4.0)
        pos[a], pos[b] = 1, 2
        order[r * 6:(r + 1) * 6] = pos
    days = pd.date_range("2022-01-01", "2024-12-30", periods=races).strftime("%Y-%m-%d").to_numpy().repeat(6)
    return pd.DataFrame({"race_id": race, "dog_id": np.arange(n), "day": days, "won": (order == 1).astype(float),
                         "position": order, "bsp_p_norm": q, "bsp": 1.0 / q, "x": x, "noise": rng.normal(0, 1, n)})


def test_the_current_arm_is_sp_offsets_fold(monkeypatch):
    d = _frame()
    monkeypatch.setattr(so, "PARAMS", SMALL)
    ref = so.run_fold(d, ["x", "noise"], "2024-01-01", "2024-12-31", seeds=(1, 2))
    A = d[["x", "noise"]].to_numpy(np.float32)
    r, notes = rb.run_fold(A, d, "2024-01-01", "2024-12-31", "win", (1, 2), SMALL)
    assert np.allclose(r.s.to_numpy(), ref["_runners"].s.to_numpy(), atol=1e-9)
    for k, v in notes["cuts"].items():
        assert v == pytest.approx(ref["cuts"][k])
    assert notes["rounds_by_seed"] == ref["rounds_by_seed"]
    t = rb.race_scores(r.assign(placed=np.nan, two_place=False))
    assert t.win_gain.mean() == pytest.approx(ref["gain"], abs=1e-6)


def test_the_top2_arm_fits_the_same_rows_and_learns_the_signal(monkeypatch):
    d = _frame()
    A = d[["x", "noise"]].to_numpy(np.float32)
    cur, _ = rb.run_fold(A, d, "2024-01-01", "2024-12-31", "win", (1,), SMALL)
    top, notes = rb.run_fold(A, d, "2024-01-01", "2024-12-31", "top2", (1,), SMALL)
    assert cur[["race_id", "dog_id"]].equals(top[["race_id", "dog_id"]]) and np.isfinite(top.z).all()
    assert set(notes["cuts"]) == {"lay_bottom10", "lay_bottom5", "lay_bottom2"} and notes["objective"] == "top2"
    # x raises the true chance: both arms gain over the BSP on the winner
    assert rb.race_scores(top.assign(placed=np.nan, two_place=False)).win_gain.mean() > 0.005
    # and the place loss under Harville is below the BSP's when the place is drawn from the same chances
    placed = (top.position <= 2).astype(float)
    t = rb.race_scores(top.assign(placed=placed, two_place=True))
    assert t.place_gain.mean() > 0


def test_rows_out_of_race_order_are_refused():
    d = _frame(races=200)
    d.loc[d.index[-6:], "race_id"] = 0                                  # race 0's rows again at the end
    with pytest.raises(ValueError):
        rb.run_fold(d[["x"]].to_numpy(np.float32), d, "2024-01-01", "2024-12-31", "win", (1,), SMALL)


def test_the_reading_end_to_end_on_a_toy_fold(monkeypatch):
    d = _frame(races=1500)
    d = d.assign(race_date=d.day, race_time=(d.race_id % 50).map(lambda i: f"{18 + i // 12:02d}:{(i % 12) * 5:02d}"),
                 track="Romford", trap=d.groupby("race_id").cumcount() + 1)
    A = d[["x", "noise"]].to_numpy(np.float32)
    runners, cuts = {}, {}
    for arm, obj in (("current", "win"), ("top2", "top2")):
        r, notes = rb.run_fold(A, d, "2024-01-01", "2024-12-31", obj, (1,), SMALL)
        runners[arm], cuts[arm] = r, {"2024-01-01": notes["cuts"]}
    t = runners["current"]
    # the place market: every runner priced, the first two paid (one race left with a runner unpriced)
    prices = pd.concat([t.assign(market="win", country="GB", win_lose=t.won),
                        t.assign(market="place", country="GB", bsp=1.0 + 1.0 / np.clip(2 * t.bsp_p_norm, 0.05, 0.95),
                                 win_lose=(t.position <= 2).astype(float))], ignore_index=True)
    first = t.race_id.iloc[0]
    prices.loc[(prices.market == "place") & (prices.race_id == first) & (prices.trap == 1), "bsp"] = np.nan
    res = rb.assemble(runners, cuts, prices[["market", "country", "race_date", "race_time", "track", "trap", "bsp",
                                             "win_lose"]], 0.02, 1000, n_boot=500)
    assert res["coverage"]["races"] == t.race_id.nunique()
    assert res["coverage"]["two_place_races"] == t.race_id.nunique() - 1
    assert set(res["verdicts"]) == {"top2"} and set(res["lays"]) == {"current", "top2"}
    assert res["lays"]["current"]["win"]["bets"] > 0 and res["lays"]["current"]["place"]["bets"] > 0
    assert res["pooled"]["arms"]["top2"]["place_gain"]["less_current"]["90%"][0] is not None
    assert "2024-01-01" in res["by_fold"] and rb.markdown(res).startswith("## The residual batch")
    with pytest.raises(ValueError):
        rb.assemble({"current": t, "top2": runners["top2"].iloc[6:]}, cuts, prices, 0.02, 1000, n_boot=10)


# --------------------------------------------------------------------------------------------------------------------
# The point-in-time tables
# --------------------------------------------------------------------------------------------------------------------

def test_the_pit_join_keeps_the_frame_and_drops_what_the_card_cannot_know():
    from greyhound import pit
    d = pd.DataFrame({"race_id": [1, 1, 2], "dog_id": [10, 11, 10], "tr_cost5": [9.0, 9.0, 9.0]})
    life = pd.DataFrame({"race_id": [1, 1, 2, 2], "dog_id": [10, 11, 10, 10], **{c: [1.0, 2.0, 3.0, 3.0]
                         for c in pit.module("life").COLUMNS}})
    trouble = pd.DataFrame({"race_id": [1, 2], "dog_id": [10, 10], **{c: [5.0, 6.0] for c in pit.module("trouble").COLUMNS}})
    cols, notes = rb.attach_pit(d, ("life", "trouble"), {"card_unsafe_prefixes": []},
                                load=lambda t: {"life": life, "trouble": trouble}[t])
    assert len(d) == 3 and "lf_wt_vs_mean" not in cols and "lf_wt_change" not in cols and "lf_age_days" in cols
    assert "lf_wt_vs_mean" in notes["card_unsafe_left_out"]
    assert notes["collisions"] == ["tr_cost5"] and d.tr_cost5.tolist() == [9.0, 9.0, 9.0]   # never overwritten
    assert d.lf_age_days.tolist() == [1.0, 2.0, 3.0] and d.lf_age_days.dtype == np.float32
    assert d.tr_last_cost.tolist()[:1] == [5.0] and np.isnan(d.tr_last_cost.iloc[1])
    assert notes["tables"]["trouble"]["rows_matched"] == pytest.approx(2 / 3, abs=1e-4)


def test_the_batch_registers_what_it_builds():
    from greyhound import pit
    nightly = [t for t in pit.TABLES if t not in pit.ON_DEMAND]
    assert len(nightly) == 39 and set(rb.PIT_TABLES) == set(nightly) - {"ids", "weather"} and "irish" in rb.PIT_TABLES
    assert rb.ARMS == ("current", "top2", "pit") and "trainer_day" in rb.DROPPED
    assert rb.FOLDS[:3] == tuple(tuple(f) for f in so.FOLDS) and rb.FOLDS[3] == ("2026-06-01", "2026-09-30")
    assert rb.SEEDS == tuple(range(1, 21)) and rb.N_BOOT == 10_000 and rb.BOOT_SEED == 0

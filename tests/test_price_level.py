"""The price level (model/price_level.py) and its opt-in serving step (predict_bfsp_today.with_price_level).

Mechanics only, on small made-up frames: no model, no database. The frames are toy inputs for the code's arithmetic,
never figures presented as real."""

import json

import numpy as np
import pandas as pd
import pytest

from model import price_level as pl
from predict_bfsp_today import OUTPUT_COLS, update_for_non_runners, with_price_level


def _toy(n=4000, a=0.08, b=0.05, seed=0):
    """Served prices and BSPs whose log ratio has median a + b (log pred - centre), by construction."""
    rng = np.random.default_rng(seed)
    pred = np.exp(rng.uniform(np.log(1.5), np.log(80), n))
    x = np.log(pred)
    noise = rng.laplace(0.0, 0.3, n)                       # median 0
    bsp = np.exp(x + a + b * (x - pl.CENTRE) + noise)
    return pred, bsp


def test_const_fit_is_the_median_log_ratio():
    pred, bsp = _toy(b=0.0)
    cal = pl.fit(pred, bsp, mode="const")
    assert cal["b"] == 0.0
    ok = bsp > 1.0                                         # a BSP at or under 1 is not a price: not fitted on
    assert cal["n"] == int(ok.sum()) < len(bsp)
    assert cal["a"] == pytest.approx(float(np.median(np.log(bsp[ok] / pred[ok]))))
    assert cal["mae_after"] <= cal["mae_before"]


def test_linear_fit_recovers_level_and_slope():
    pred, bsp = _toy(a=0.08, b=0.05)
    cal = pl.fit(pred, bsp, mode="linear")
    assert cal["a"] == pytest.approx(0.08, abs=0.02)
    assert cal["b"] == pytest.approx(0.05, abs=0.02)
    assert cal["mae_after"] < cal["mae_before"]


def test_the_lad_line_is_the_least_absolute_deviation():
    pred, bsp = _toy(a=0.1, b=-0.04, seed=3)
    cal = pl.fit(pred, bsp, mode="linear")
    x, y = np.log(pred), np.log(bsp / pred)

    def loss(a, b):
        return np.mean(np.abs(y - a - b * (x - pl.CENTRE)))
    best = loss(cal["a"], cal["b"])
    for da, db in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
        assert best <= loss(cal["a"] + da, cal["b"] + db) + 1e-9


def test_apply_keeps_the_order_and_floors_at_betfair_s_shortest_price():
    cal = {"mode": "linear", "a": -0.5, "b": 0.3, "centre": pl.CENTRE}
    p = np.array([1.02, 1.5, 3.0, 10.0, 50.0, 300.0])
    lv = pl.apply(p, cal)
    assert (lv >= pl.MIN_PRICE).all()
    assert (np.diff(lv) >= 0).all()
    assert np.isnan(pl.apply(np.array([1.0, np.nan]), cal)).all()


def test_const_level_leaves_the_race_normalised_probabilities_unchanged():
    cal = {"mode": "const", "a": 0.09, "b": 0.0, "centre": pl.CENTRE}
    p = np.array([2.0, 4.0, 5.0, 20.0])
    lv = pl.apply(p, cal)
    q0, q1 = (1 / p) / (1 / p).sum(), (1 / lv) / (1 / lv).sum()
    assert np.allclose(q0, q1)
    assert np.allclose(lv / p, np.exp(0.09))


def test_walk_forward_fits_on_earlier_folds_only_and_skips_the_first():
    pred, bsp = _toy(n=6000)
    df = pd.DataFrame({"predicted_bfsp": pred, "bfsp": bsp, "fold_idx": np.repeat([0, 1, 2], 2000)})
    lv, coef = pl.walk_forward(df, mode="const")
    assert lv[df["fold_idx"] == 0].isna().all() and lv[df["fold_idx"] > 0].notna().all()
    assert not coef.loc[coef["fold"] == 0, "fitted"].item()
    # fold 2's fit reads folds 0-1 only: wreck fold 2's BSPs and the fit is unchanged
    df2 = df.copy()
    df2.loc[df2["fold_idx"] == 2, "bfsp"] *= 5.0
    _, coef2 = pl.walk_forward(df2, mode="const")
    assert coef2.loc[coef2["fold"] == 2, "a"].item() == pytest.approx(coef.loc[coef["fold"] == 2, "a"].item())
    assert coef.loc[coef["fold"] == 2, "fit_folds"].item() == "0-1"


def test_too_few_rows_is_no_data():
    with pytest.raises(ValueError, match="no data found"):
        pl.fit([2.0, 3.0], [2.2, 3.1])


def test_save_and_load_round_trip(tmp_path):
    pred, bsp = _toy()
    cal = pl.fit(pred, bsp)
    pl.save(cal, tmp_path / "lv.json", source="toy")
    back = pl.load(tmp_path / "lv.json")
    assert back["a"] == pytest.approx(cal["a"]) and back["source"] == "toy"
    (tmp_path / "bad.json").write_text(json.dumps({"mode": "linear", "a": 0.1, "b": 0.9}))
    with pytest.raises(ValueError):
        pl.load(tmp_path / "bad.json")


def _preds():
    rows = []
    for track, prices in (("Down Royal", [2.5, 4.0, 5.0, 20.0]), ("Wolverhampton", [3.0, 3.0, 6.0])):
        p = 1.0 / np.array(prices)
        p = p / p.sum()
        for i, q in enumerate(p):
            rows.append({"race_date": "2026-09-28", "race_time": "1:24" if track == "Down Royal" else "6:30",
                         "track": track, "horse_name": f"{track[:3]} {i}", "number_of_runners": len(prices),
                         "predicted_bfsp": 1.0 / q, "predicted_win_prob_norm": q})
    return pd.DataFrame(rows)


def _level_file(tmp_path):
    f = tmp_path / "level.json"
    pl.save({"mode": "linear", "a": 0.08, "b": 0.03, "centre": pl.CENTRE}, f)
    return str(f)


def test_serving_is_off_by_default():
    d = _preds()
    pd.testing.assert_frame_equal(with_price_level(d, None), d)
    assert "predicted_bfsp_level" in OUTPUT_COLS     # written only when present


def test_serving_adds_a_column_and_leaves_predicted_bfsp_alone(tmp_path):
    d = _preds()
    out = with_price_level(d, _level_file(tmp_path))
    assert np.allclose(out["predicted_bfsp"], d["predicted_bfsp"])
    assert np.allclose(out["predicted_win_prob_norm"], d["predicted_win_prob_norm"])
    assert (out["predicted_bfsp_level"] > out["predicted_bfsp"]).all()
    assert "predicted_bfsp_raw" not in out.columns


def test_replace_writes_the_level_into_predicted_bfsp_and_keeps_the_raw(tmp_path):
    d = _preds()
    out = with_price_level(d, _level_file(tmp_path), replace=True)
    assert np.allclose(out["predicted_bfsp_raw"], d["predicted_bfsp"])
    assert np.allclose(out["predicted_bfsp"], out["predicted_bfsp_level"])
    assert np.allclose(out["predicted_win_prob_norm"], d["predicted_win_prob_norm"])


def test_non_runners_re_level_the_re_normalised_race(tmp_path):
    lf = _level_file(tmp_path)
    d = with_price_level(_preds(), lf)
    base = tmp_path / "pred.csv"
    d.to_csv(base, index=False)
    card = d.loc[d["horse_name"] != "Dow 0", ["race_time", "track", "horse_name"]]
    update_for_non_runners(str(base), str(tmp_path / "now.csv"), card, lf)
    now = pd.read_csv(tmp_path / "now.csv")
    assert len(now) == len(d) - 1
    cal = pl.load(lf)
    assert np.allclose(now["predicted_bfsp_level"], pl.apply(now["predicted_bfsp"], cal))
    # without a level file now, the stale level column is not written
    update_for_non_runners(str(base), str(tmp_path / "now2.csv"), card)
    assert "predicted_bfsp_level" not in pd.read_csv(tmp_path / "now2.csv").columns

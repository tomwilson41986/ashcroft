"""model/residual_member.py on toy frames (made up, for the code only)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from model import residual_member as rm

FEATURES = ["f_mark", "f_days", "f_thin", "race_type_cat"]
TYPES = ["Handicap", "Maiden Hurdle", "Novices Chase"]


def toy(days=60, races=6, field=9, seed=0):
    """Prices with a miss the features explain: f_mark by its rank in the race, f_days beyond 60."""
    g, rows = np.random.default_rng(seed), []
    for d in range(days):
        for r in range(races):
            n = int(g.integers(5, field + 1))
            q = g.dirichlet(np.ones(n) * 3) * 0.98 + 0.02 / n
            mark, dy = g.normal(size=n), g.integers(5, 200, n).astype(float)
            miss = 0.25 * (mark - mark.mean()) - 0.3 * (dy > 60)
            for k in range(n):
                p = 1 / q[k]
                rows.append((str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=d))[:10], f"T{r}|{r}.30.", f"T{r}", f"{r}.30.", f"Horse {d}_{r}_{k}", TYPES[r % 3],
                             mark[k], dy[k], np.nan if g.random() < .3 else g.normal(), p, max(1.02, p * np.exp(miss[k] + g.normal(0, .1)))))
    return pd.DataFrame(rows, columns=["date", "race", "track", "race_time", "horse", "race_type", "f_mark", "f_days", "f_thin", "price", "bsp"]).assign(race_type_cat=-9)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    x = toy()
    booster, meta = rm.fit(x[x.date < "2025-02-25"], FEATURES, trees=200, num_threads=1, tag="toy")
    return x, booster, meta, rm.save(booster, meta, tmp_path_factory.mktemp("m"))


@pytest.fixture()
def card(made):
    """The day as predict_bfsp_today holds it after the miss memory (in shadow)."""
    x = made[0]
    t = x[x.date == x.date.max()].reset_index(drop=True)
    c = t.drop(columns=["date", "race", "bsp", "price", "horse"]).assign(race_date=pd.to_datetime(t.date), horse_name=t.horse, jockey_name="A Rider",
                                                                      predicted_bfsp=t.price * 1.0, predicted_bfsp_memory=t.price)
    c["predicted_bfsp_memory"] *= np.exp(np.random.default_rng(1).normal(0, .1, len(c)))
    c["predicted_bfsp_memory"] *= (1 / c.predicted_bfsp_memory).groupby(c.track).transform("sum")
    c["predicted_win_prob_norm"] = 1 / c.predicted_bfsp
    return c.sample(frac=1, random_state=3)


def served_memory(c):
    return c.assign(predicted_bfsp_pre_memory=c.predicted_bfsp, predicted_bfsp=c.predicted_bfsp_memory, predicted_win_prob_norm=1 / c.predicted_bfsp_memory)


def book(c, col):
    return (1 / c[col]).groupby(c.track).sum()


def test_off_unless_named(card, monkeypatch):
    monkeypatch.delenv(rm.FILE_ENV, raising=False)
    assert rm.maybe_apply(card) is card


def test_it_learns_the_miss(made):
    x, booster, meta, _ = made
    t = x[x.date >= "2025-02-25"]
    t = t.assign(race=t.date + t.race)
    a = rm.apply(t, booster, meta)
    err = lambda p: np.abs(np.log(p / t.bsp)).mean()  # noqa: E731
    assert err(a.price_res) < 0.9 * err(t.price) and a.res_known.all()


def test_shadow_changes_no_served_price_and_keeps_the_book(card, made, monkeypatch):
    monkeypatch.setenv(rm.FILE_ENV, made[3])
    monkeypatch.delenv(rm.REPLACE_ENV, raising=False)
    out = rm.maybe_apply(card)
    pd.testing.assert_frame_equal(out[card.columns], card)
    assert list(out.columns) == [*card.columns, "predicted_bfsp_residual"]
    np.testing.assert_allclose(book(out, "predicted_bfsp_residual"), 1.0, rtol=1e-9)
    assert (np.log(out.predicted_bfsp_residual / out.predicted_bfsp_memory).abs() > 1e-3).any()


def test_replace_keeps_the_price_before_it(card, made, monkeypatch):
    monkeypatch.setenv(rm.FILE_ENV, made[3])
    monkeypatch.setenv(rm.REPLACE_ENV, "yes")
    c = served_memory(card)
    out = rm.maybe_apply(c)
    np.testing.assert_allclose(out.predicted_bfsp_pre_residual, c.predicted_bfsp)
    np.testing.assert_allclose(out.predicted_bfsp, out.predicted_bfsp_residual)
    np.testing.assert_allclose(out.predicted_bfsp_pre_memory, card.predicted_bfsp)          # what the misses are measured against
    np.testing.assert_allclose(out.predicted_win_prob_norm * out.predicted_bfsp, 1.0)


def test_replace_needs_the_memory_served(card, made):
    out = rm.maybe_apply(card, made[3], replace=True)                # the memory is in shadow: so is the member
    np.testing.assert_allclose(out.predicted_bfsp, card.predicted_bfsp)
    assert "predicted_bfsp_residual" in out and "predicted_bfsp_pre_residual" not in out


def test_no_memory_no_member(card, made):
    c = card.drop(columns="predicted_bfsp_memory")
    assert rm.maybe_apply(c, made[3]) is c


def test_order_of_rows_and_of_columns(card, made):
    a, b = (rm.maybe_apply(c, made[3]) for c in (card, card.sort_values("horse_name")[card.columns[::-1]]))
    np.testing.assert_allclose(a.predicted_bfsp_residual, b.predicted_bfsp_residual.reindex(a.index), rtol=1e-12)
    assert list(a.index) == list(card.index)


def test_a_runner_lacking_features_keeps_its_price(card, made):
    k, tr = card.index[4], card.track[card.index[4]]
    out = rm.maybe_apply(card.assign(f_mark=card.f_mark.where(card.index != k)), made[3])
    assert out.predicted_bfsp_residual[k] == pytest.approx(card.predicted_bfsp_memory[k], rel=1e-12)
    rest = (card.track == tr) & (card.index != k)
    assert (np.log(out.predicted_bfsp_residual[rest] / card.predicted_bfsp_memory[rest]).abs() > 1e-6).any()
    np.testing.assert_allclose(book(out, "predicted_bfsp_residual"), 1.0, rtol=1e-9)
    base = rm.maybe_apply(card, made[3])
    np.testing.assert_array_equal(out.predicted_bfsp_residual[card.track != tr], base.predicted_bfsp_residual[card.track != tr])


def test_an_input_training_also_lacked_is_read_as_missing(card, made):
    assert "f_thin" not in made[2]["never_missing"] and card.f_thin.isna().any()
    x = card.assign(race=card.track, price=card.predicted_bfsp_memory)
    assert rm.apply(x, made[1], made[2]).res_known.all()


@pytest.mark.parametrize("how", ["price", "twice", "blank", "alone"])
def test_a_race_not_whole_keeps_its_prices(card, made, how):
    k, tr = card.index[0], card.track[card.index[0]]
    c = card.copy()
    if how == "price":
        c.loc[k, "predicted_bfsp_memory"] = np.nan
    elif how == "twice":
        c.loc[c.index[c.track == tr][1], "horse_name"] = c.horse_name[k]
    elif how == "blank":
        c.loc[k, "horse_name"] = None
    else:
        c = c[(c.track != tr) | (c.index == k)]
    out = rm.maybe_apply(c, made[3])
    here = c.track == tr
    np.testing.assert_array_equal(out.predicted_bfsp_residual[here], c.predicted_bfsp_memory[here])
    assert (np.log(out.predicted_bfsp_residual[~here] / c.predicted_bfsp_memory[~here]).abs() > 1e-6).any()


def test_any_failure_changes_nothing(card, made, tmp_path):
    x, booster, meta, path = made
    c = served_memory(card)
    assert rm.maybe_apply(c, str(tmp_path / "none.json"), replace=True) is c
    (tmp_path / "bad.json").write_text("{not json")
    assert rm.maybe_apply(c, str(tmp_path / "bad.json"), replace=True) is c
    cut = rm.save(booster, meta, tmp_path / "cut")                    # a model text cut short
    txt = tmp_path / "cut" / "residual_member.txt"
    txt.write_text(txt.read_text()[:-200])
    assert rm.maybe_apply(c, cut, replace=True) is c
    other = rm.save(booster, {**meta, "features": meta["features"][::-1]}, tmp_path / "order")       # inputs in another order
    assert rm.maybe_apply(c, other, replace=True) is c
    less = c.drop(columns="f_mark")                                                                   # an input not built
    assert rm.maybe_apply(less, path, replace=True) is less
    big = pd.concat([c.assign(track=c.track + str(i)) for i in range(3)], ignore_index=True)
    assert len(big) >= rm.CARD_MIN and rm.maybe_apply(big.assign(f_mark=np.nan), path, replace=True).predicted_bfsp.equals(big.predicted_bfsp)
    less = c.drop(columns="race_time")
    assert rm.maybe_apply(less, path, replace=True) is less


def test_float32_in_the_fit_float64_on_the_card(card, made):
    """The fit's matrix is float32; a value a hair from a split must fall on the same side when the card brings float64."""
    x, booster, meta, _ = made
    c = card.assign(race=card.track, price=card.predicted_bfsp_memory)
    cuts = sorted({n["threshold"] for t in booster.dump_model()["tree_info"] for n in _nodes(t["tree_structure"]) if n.get("split_feature") == len(rm.SHAPE)})
    c["f_mark"] = np.resize(np.nextafter(np.asarray(cuts), np.inf), len(c))                 # just above, in float64 only
    a, b = rm.apply(c, booster, meta), rm.apply(c.assign(f_mark=c.f_mark.astype(np.float32)), booster, meta)
    np.testing.assert_array_equal(a.price_res, b.price_res)
    assert rm.matrix(c, meta["features"], meta["levels"]).dtype == np.float64


def _nodes(n):
    if "split_index" in n:
        yield n
        yield from _nodes(n["left_child"])
        yield from _nodes(n["right_child"])


def test_a_category_is_coded_by_the_members_own_levels(card, made):
    a = rm.maybe_apply(card, made[3])
    b = rm.maybe_apply(card.assign(race_type_cat=card.race_type_cat + 5), made[3])            # a retrain that moved the codes
    np.testing.assert_array_equal(a.predicted_bfsp_residual, b.predicted_bfsp_residual)
    tr = card.track.iloc[0]
    new = rm.maybe_apply(card.assign(race_type=card.race_type.where(card.track != tr, "Match")), made[3])      # a type never fitted
    np.testing.assert_allclose(new.predicted_bfsp_residual[card.track == tr], card.predicted_bfsp_memory[card.track == tr], rtol=1e-12)


def test_a_file_read_back_gives_the_same_prices(card, made):
    x = card.assign(race=card.track, price=card.predicted_bfsp_memory)
    b, m = rm.load(made[3])
    np.testing.assert_array_equal(rm.apply(x, b, m).price_res, rm.apply(x, made[1], made[2]).price_res)


def test_the_fit_chooses_its_trees_on_the_later_rows_and_refuses_none(made):
    x = made[0]
    _, m = rm.fit(x, FEATURES, choose_from="2025-02-15", num_threads=1)
    assert m["trees"] > 0 and m["chosen_on"]["error"] < m["chosen_on"]["error_no_trees"] and m["date_to"] == x.date.max()
    g = np.random.default_rng(5)
    noise = x.assign(**{c: g.normal(size=len(x)) for c in FEATURES[:3]}, bsp=np.maximum(1.02, x.price * np.exp(g.normal(0, .3, len(x)))))
    with pytest.raises(ValueError):
        for s in range(20):                                          # pure noise: some draw chooses no trees and says so
            rm.fit(noise.assign(bsp=noise.price * np.exp(np.random.default_rng(s).normal(0, .3, len(noise)))).assign(bsp=lambda d: d.bsp.clip(lower=1.02)),
                   FEATURES, choose_from="2025-02-15", num_threads=1)


def test_features_built_another_way_are_refused(card, made, monkeypatch):
    monkeypatch.setenv("ASHCROFT_FEATURE_FIXES", "" if made[2]["feature_fixes"] else "1130")
    assert rm.maybe_apply(card, made[3]) is card


# ---- the hook (predict_bfsp_today, schemas)

def _now(c):
    c = c.reset_index(drop=True).assign(race_date="2025-03-01")
    k = c.index[0]
    return c, c.track[k], c.horse_name[k], c.drop(index=k)[["race_date", "race_time", "track", "horse_name", "jockey_name"]]


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("aw", [False, True])
def test_a_non_runner_update_is_still_consistent(card, made, replace, aw):
    from predict_bfsp_today import without_non_runners
    out = rm.maybe_apply(served_memory(card), made[3], replace=replace)
    if aw:                                                           # what model/aw_member.maybe_apply writes
        f = np.where(out.track.isin(["T0", "T1"]), 1.07, 1.0)
        out = out.assign(predicted_bfsp_pre_aw=out.predicted_bfsp, aw_factor=f, predicted_bfsp=out.predicted_bfsp * f)
    c, tr, _, left = _now(out)
    new, nr, _ = without_non_runners(c, left)
    assert len(nr) == 1 and len(new) == len(c) - 1
    m = new.merge(c, on=["track", "horse_name"], suffixes=("", "_was"))
    for col in [x for x in ("predicted_bfsp_residual", "predicted_bfsp_pre_residual", "predicted_bfsp_memory", "predicted_bfsp_pre_memory") if x in new]:
        np.testing.assert_allclose((1 / new[col]).groupby(new.track).sum(), 1.0, rtol=1e-9)
        same = m.track != tr
        np.testing.assert_array_equal(m.loc[same, col], m.loc[same, col + "_was"])
        ratio = (m[col] / m[col + "_was"])[~same]                      # one factor a race: the order and the gaps stand
        np.testing.assert_allclose(ratio, ratio.iloc[0], rtol=1e-9)
    if replace:
        np.testing.assert_allclose(new.predicted_bfsp_pre_aw if aw else new.predicted_bfsp, new.predicted_bfsp_residual, rtol=1e-9)
    if aw:
        np.testing.assert_allclose(new.predicted_bfsp, new.predicted_bfsp_pre_aw * new.aw_factor)


def test_the_columns_reach_the_files():
    from predict_bfsp_today import OUTPUT_COLS
    from ultra_betting.data.schemas import Prediction
    cols = {"predicted_bfsp_residual", "predicted_bfsp_pre_residual"}
    assert cols <= set(OUTPUT_COLS) and cols <= set(Prediction.model_fields)
    p = Prediction(date="2025-03-01", venue="T0", race_time="1.30.", runner_name="A", predicted_bfsp=4.0, predicted_win_prob=0.25)
    assert p.predicted_bfsp_residual is None and p.predicted_bfsp_pre_residual is None


def test_the_member_sits_between_the_memory_and_the_all_weather():
    import inspect

    import predict_bfsp_today as pt
    s = inspect.getsource(pt.prepare_and_predict)
    a, b, c = (s.index(x) for x in ("miss_memory.maybe_apply(", "residual_member.maybe_apply(", "aw_member.maybe_apply("))
    assert a < b < c


def test_the_misses_are_still_measured_before_every_layer(card, made):
    """model/miss_memory.live_history reads the first of PRICE_COLS a day's file has: with both served, the price before the memory."""
    from model import miss_memory as mm
    out = rm.maybe_apply(served_memory(card), made[3], replace=True)
    out = out.assign(predicted_bfsp_pre_aw=out.predicted_bfsp)
    first = next(c for c in mm.PRICE_COLS if c in out.columns)
    np.testing.assert_allclose(out[first], card.predicted_bfsp)


def test_the_shipped_file_if_any_loads():
    f = "data/models/residual_member/residual_member_meta.json"
    if os.path.exists(f):
        b, m = rm.load(f)
        assert set(m["features"]) <= set(json.load(open("data/models/bfsp_model_meta.json"))["feature_cols"])


def test_the_live_path_from_end_to_end(monkeypatch, tmp_path):
    """prepare_and_predict on a made-up history: the features the member reads are on the card's frame when it is called."""
    import predict_bfsp_today as pt
    from model import miss_memory
    from tests.test_feature_blocks import _history
    hist = _history(n_days=30)
    day = hist.race_date.max()
    feats = ["LR_ORR2", "RPS", "weight_vs_avg", "race_type_cat"]
    g = np.random.default_rng(2)

    def prices(model, df, cols, **kw):
        q = pd.Series(np.random.default_rng(4).dirichlet(np.ones(len(df)) * 3) + 1e-3, index=df.index)
        q = q / q.groupby(df["raceid"]).transform("sum")
        return df.assign(predicted_bfsp=1 / q, predicted_win_prob_norm=q)
    monkeypatch.setattr(pt, "predict_prices", prices)
    for v in (rm.FILE_ENV, rm.REPLACE_ENV, miss_memory.FILE_ENV, "AW_MEMBER_FILE"):
        monkeypatch.delenv(v, raising=False)
    run = lambda: pt.prepare_and_predict(hist[hist.race_date < day].copy(), hist[hist.race_date == day].copy(), None, feats, day.date())  # noqa: E731
    off = run()
    assert "predicted_bfsp_residual" not in off
    f = pd.DataFrame({c: g.choice(off[c].to_numpy(), 4000) for c in feats if c != "race_type_cat"})
    f = f.assign(date=np.repeat(pd.date_range("2024-01-01", periods=50).astype(str), 80), race=np.arange(4000) // 8, horse=np.arange(4000),
                 race_type=g.choice(off.race_type.unique(), 4000), price=g.uniform(2, 30, 4000))
    f["bsp"] = np.maximum(1.02, f.price * np.exp(0.05 * f.weight_vs_avg + g.normal(0, .1, 4000)))
    path = rm.save(*rm.fit(f, feats, trees=60, num_threads=1), tmp_path)
    monkeypatch.setenv(rm.FILE_ENV, path)
    pd.testing.assert_frame_equal(run(), off)                                  # no memory on the card: nothing changes
    monkeypatch.setattr(miss_memory, "maybe_apply", lambda d, **kw: d.assign(predicted_bfsp_memory=d.predicted_bfsp))
    shadow = run()
    np.testing.assert_array_equal(shadow.predicted_bfsp, off.predicted_bfsp)
    assert (np.log(shadow.predicted_bfsp_residual / off.predicted_bfsp).abs() > 1e-3).any()
    monkeypatch.setattr(miss_memory, "maybe_apply", lambda d, **kw: d.assign(predicted_bfsp_memory=d.predicted_bfsp, predicted_bfsp_pre_memory=d.predicted_bfsp))
    monkeypatch.setenv(rm.REPLACE_ENV, "yes")
    on = run()
    np.testing.assert_array_equal(on.predicted_bfsp, shadow.predicted_bfsp_residual)
    np.testing.assert_allclose(on.groupby("raceid").predicted_win_prob_norm.sum(), 1.0)

"""model/seq_layer.py on toy frames (made up, for the code only)."""
import numpy as np
import pandas as pd
import pytest

from model import miss_memory as mm
from model import seq_layer as sl

COEF = {"own": 0.8, "riv": 0.6, "jky": 0.5}


def toy(days=120, seed=0):
    g, rows = np.random.default_rng(seed), []
    kinds = [("Handicap", "", "flat"), ("Maiden Hurdle", "Hurdle", "hurdle"), ("Handicap Chase", "Chase", "chase")]
    for k in range(days):
        for r in range(3):
            for i, h in enumerate(g.choice(70, 8, replace=False)):
                p = float(np.exp(g.uniform(1, 4)))
                rows.append((str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=k))[:10], f"T{r}|{k % 9}.{r}0.", f"Horse {'abcdefghijk'[h % 11]}{h} (IRE)", f"T{r}", kinds[r][1],
                             kinds[r][2], 8.0 + r + k % 3, p, "Rider " + "abcdefghi"[h % 9], "Yard " + "abcdefg"[h % 7], kinds[r][0], ["Good", "Soft", "Heavy"][k % 3],
                             [4.0, np.nan][h % 2], p * float(np.exp(g.normal(0.3 * (h % 3 - 1), .3))), [i + 1.0, np.nan][int(h % 13 == 0)], g.normal(0, 6)))
    x = pd.DataFrame(rows, columns=sl.PAST)
    return x.drop_duplicates(["date", "horse"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def x():
    return toy()


@pytest.fixture(scope="module")
def H(x):
    return sl.History(x, COEF)


def before(x, day, lag):
    return x[pd.to_datetime(x.date) <= pd.Timestamp(day) - pd.Timedelta(days=lag)]


def test_a_card_reads_what_a_backtest_reads_and_nothing_later(x, H):
    """Every column of a day is the same from the whole record as from the runs to d - 2 alone, whatever happened since."""
    X = sl.columns(x, H)
    assert list(X.columns) == sl.NAMES and len(sl.NAMES) == 16 + 1 + 5 * 19 and X.index.equals(x.index)
    for day in ("2025-02-10", "2025-04-20"):
        t = x[x.date == day]
        one = sl.columns(t[sl.NEED], sl.History(before(x, day, 2), COEF))
        np.testing.assert_allclose(one, X.loc[t.index], atol=2e-6, equal_nan=True)
        spoilt = x.assign(bsp=np.where(pd.to_datetime(x.date) > pd.Timestamp(day) - pd.Timedelta(days=2), 50.0 + np.arange(len(x)), x.bsp))
        np.testing.assert_allclose(sl.columns(t, sl.History(spoilt, COEF)), one, atol=2e-6, equal_nan=True)


def test_the_memory_is_the_served_one_given_the_runs_to_two_days_before(x, H):
    X = sl.columns(x, H)
    for lag, day in ((2, "2025-03-15"), (2, "2025-04-29"), (1, "2025-04-29")):
        t = x[x.date == day]
        got = mm.apply(t[mm.NEED], before(x, day, lag)[mm.NEED + ["bsp"]], COEF)["mem_shift"]
        ours = X.loc[t.index, "mem"] if lag == 2 else sl.columns(t, H, lag=1)["mem"]
        assert got.abs().max() > 0.01
        np.testing.assert_allclose(ours, -got, atol=1e-6)


def test_the_run_columns_by_hand(x, H):
    X, days = sl.columns(x, H), pd.to_datetime(x.date)
    c = lambda s, r: s - s.groupby([x.date, x.race]).transform("mean") if r else s  # noqa: E731
    miss = c(np.log(x.price / x.bsp), True)
    q = (1 / x.bsp) / (1 / x.bsp).groupby([x.date, x.race]).transform("sum")
    for i in (2000, len(x) - 3):
        day, h = days[i], x.horse[i]
        runs = x.index[(x.horse == h) & (days <= day - pd.Timedelta(days=2))][::-1]
        for t, j in enumerate(runs[:5]):
            f = X.loc[i]
            assert f[f"r{t + 1}_miss"] == pytest.approx(miss[j], abs=1e-5)
            assert f[f"r{t + 1}_y"] == pytest.approx(c(np.log(q), True)[j], abs=1e-5)
            assert f[f"r{t + 1}_ago"] == pytest.approx(np.log1p((day - days[j]).days) / 3 - 1, abs=1e-5)
            assert f[f"r{t + 1}_dtrip"] == pytest.approx(np.log(x.dist[j] / x.dist[i]), abs=1e-5)
            rivals = x.horse[(x.date == x.date[j]) & (x.race == x.race[j]) & (x.horse != h)]
            later = x.horse.isin(rivals) & (days > days[j]) & (days <= day - pd.Timedelta(days=2))
            w = np.exp(-(day - days[later]).dt.days / 120.0)
            assert f[f"r{t + 1}_riv"] == pytest.approx(4 * (w * miss[later].clip(-3, 3)).sum() / (w.sum() + 3), abs=1e-5)
            assert f[f"r{t + 1}_rivn"] == pytest.approx(np.log1p(w.sum()) / 2, abs=1e-5)


def test_a_hole_blanks_our_misses_and_no_result(x, H):
    """A dealt hole reads as a history whose prices are missing on those days (the run columns to the last digit)."""
    day = "2025-04-25"
    t, d = x[x.date == day], pd.to_datetime(x.date)
    ago = (pd.Timestamp(day) - d).dt.days
    real = sl.columns(t, sl.History(x.assign(price=x.price.where(~((ago > 10) & (ago <= 60)))), COEF))
    made = sl.columns(t, H, hole=(10, 50))
    runs = [c for c in sl.NAMES if c != "mem"]
    np.testing.assert_allclose(made[runs], real[runs], atol=2e-6, equal_nan=True)
    assert made["r1_y"].equals(sl.columns(t, H)["r1_y"]) and made["r3_miss"].isna().any()
    np.testing.assert_allclose(made["mem"], real["mem"], atol=0.03)                    # the earlier races' own corrections keep their full record
    none = sl.columns(t, H, hole=(np.full(len(t), -1), 50))
    pd.testing.assert_frame_equal(none, sl.columns(t, H))
    e, m = sl.dealt(x)
    assert m == 187 and (pd.Series(e).groupby([x.date, x.race]).nunique() == 1).all() and 0.35 < (e < 0).mean() < 0.65


def test_new_horses_missing_facts_and_an_empty_record_never_fail(x, H):
    t = x[x.date == x.date.max()][sl.NEED].reset_index(drop=True)
    t.loc[0, "horse"], t.loc[1, "dist"], t.loc[2, "jockey"], t.loc[3, "going"] = "Never Seen (GB)", np.nan, None, None
    X = sl.columns(t, H)
    assert X.iloc[0][[c for c in X if c.startswith("r1_")]].isna().all() and X.iloc[0]["none"] == 1 and np.isfinite(X["mem"]).all()
    E = sl.columns(t, sl.History(x.iloc[:0], COEF))
    assert E[[c for c in E if c[0] == "r" and c[1].isdigit()]].isna().all().all() and (E["mem"] == 0).all()
    U = sl.columns(t, sl.History(x.assign(price=np.nan), COEF))                        # results, and never a price of ours
    assert U["r1_miss"].isna().all() and U["r1_y"].notna().any() and (U["mem"] == 0).all()


def fake(names, seed=0):
    g, h = np.random.default_rng(seed), 48
    w = lambda a, b: g.normal(0, .3, (a, b))  # noqa: E731
    lay = {"i.0": (h, names[0]), "i.2": (h, h), "c.0": (h, names[1]), "q": (32, h), "k": (32, h), "v": (48, h), "m.0": (h, h + 48), "o.0": (h, 2 * h), "o.2": (1, h)}
    return {"nul": g.normal(0, 1, (1, 1, h)), **{f"{k}.weight": w(*s) for k, s in lay.items()}, **{f"{k}.bias": g.normal(0, .1, s[0]) for k, s in lay.items()}}


def test_apply_keeps_the_book_the_order_and_a_race_without_a_price(x, H, tmp_path):
    m = sl.fit(x, H, net=False, control=True, seeds=(1,))
    assert m["control"][0].num_feature() == len(sl.CONTROL) and m["trees"][0].num_feature() == len(sl.NAMES)
    T = sl.tokens(x.iloc[:5], H)
    m["nets"] = [fake((T["x"].shape[2], T["c"].shape[1]))]
    t = x[x.date == x.date.max()][sl.NEED].sample(frac=1, random_state=3)
    a = sl.apply(t, H, m)
    book = lambda c: (1 / a[c]).groupby(a.race).sum()  # noqa: E731
    np.testing.assert_allclose(book("price"), book("price_seq"), rtol=1e-9)
    assert a.index.equals(t.index) and a["seq_shift"].abs().max() > 0
    sl.save(m, tmp_path)
    np.testing.assert_allclose(sl.apply(t.iloc[::-1], H, sl.load(tmp_path))["price_seq"].loc[t.index], a["price_seq"], rtol=1e-6)
    gone = t.assign(price=t.price.where(t.index != t.index[0]))
    b, race = sl.apply(gone, H, m), t.race.iloc[0]
    pd.testing.assert_series_equal(b.loc[b.race == race, "price_seq"], gone.loc[gone.race == race, "price"], check_names=False)
    np.testing.assert_allclose(b.loc[b.race != race, "price_seq"], a.loc[a.race != race, "price_seq"])


def test_numpy_net_is_the_torch_net(x, H):
    torch = pytest.importorskip("torch")
    s = x.sort_values(["date", "race"], kind="stable")
    T = sl.tokens(s, H)
    y = sl.log_share(s["bsp"], T["g"])
    keep = pd.to_datetime(s.date).ge("2025-02-01").to_numpy()
    W = sl.fit_net(T, y, keep, seed=1, epochs=2, batch=32)
    net = sl.torch_net(T["x"].shape[2], T["c"].shape[1])
    net.load_state_dict({k: torch.from_numpy(v) for k, v in W.items()})
    net.eval()
    with torch.no_grad():
        want = net(*(torch.from_numpy(T[k]) for k in "xvc"), torch.from_numpy(T["g"]), int(T["g"].max()) + 1).numpy()
    got = sl.forward(W, T)
    assert np.abs(want).max() > 1e-3
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_the_control_has_the_layers_two_learners_and_no_runs(x, H):
    pytest.importorskip("torch")
    m = sl.fit(x, H, control=True, seeds=(1,))
    assert len(m["nets"]) == len(m["control_nets"]) == 1 and m["control_nets"][0]["c.0.weight"].shape[1] == len(sl.CONTROL)
    s = x.sort_values(["date", "race"], kind="stable")
    X, T = sl.columns(s, H), sl.tokens(s, H)
    b = sl.bare(T, X["mem"])
    assert not b["v"].any() and not b["x"].any() and np.array_equal(b["c"][:, :-1], T["c"])
    np.testing.assert_allclose(b["c"][:, -1], X["mem"])
    assert np.abs(sl.forward(m["control_nets"][0], b)).max() > 1e-3


def test_facts_from_the_results_table():
    d = pd.DataFrame({"race_date": "2026-03-01", "race_time": "1.00.", "track": "Kempton", "horse_name": ["A (IRE)", "B", "C"], "jockey_name": "J Smith", "trainer": "T",
                      "race_type": "Handicap", "race_code": "All Weather", "race_name": "A Handicap", "surface_type": "", "going_description": "Standard", "dist_furlongs": 8.0,
                      "race_class": ["Class 5"] * 3, "placing_numerical": [1, 2, 3], "total_dst_bt": ["", "2", "5"], "number_of_runners": 3, "bfsp": [2.0, 4.0, 6.0]})
    f = sl.facts(d, [2.5, 3.0, 7.0], d["bfsp"])
    assert set(sl.PAST) <= set(f.columns) and (f.cls == 5).all() and (f.code == "aw").all() and f.lbsc.is_monotonic_decreasing
    q = sl._Rows(f)
    assert (q.hcap == 1).all() and (q.disc == 1).all() and (sl._Rows(f.assign(kind="Non-Handicap")).hcap == 0).all()

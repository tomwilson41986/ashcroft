"""research/greyhound/pit_confirm.py on small hand-made frames (unit checks, no real race): the store guard, the rows and
the data report, the matrix and its placebo, the fit against the batch's own, the discount, the slopes, the rule, and
build to reading end to end on a local store."""

import json

import numpy as np
import pandas as pd
import pytest

from research.greyhound import pit_confirm as pc
from research.greyhound import residual_batch as rb
from research.greyhound import sp_offset as so
from sources.common import Store

SMALL = dict(so.PARAMS, min_child_samples=50, learning_rate=0.1, num_threads=1)


@pytest.fixture(autouse=True)
def _short_fits(monkeypatch):
    monkeypatch.setattr(so, "fit", lambda *a, params=None, _fit=so.fit: _fit(*a, params=params, rounds=60, early=15))


def _frame(races: int = 2400, seed: int = 0, lo: str = "2024-01-01", hi: str = "2026-12-23") -> pd.DataFrame:
    """Unit-check races: six runners, the winner drawn from the BSP's chance moved by ``x`` and by ``pit``."""
    rng = np.random.default_rng(seed)
    n = races * 6
    x, pit, ability = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 0.6, n)
    at = np.arange(0, n, 6)
    soft = lambda z: (lambda e: e / np.add.reduceat(e, at).repeat(6))(np.exp(z))
    q, p = soft(ability), soft(ability + 0.3 * x + 0.6 * pit)
    pos = np.empty(n)
    for r in range(races):                                              # a Plackett-Luce order
        order = np.argsort(-(np.log(p[r * 6:r * 6 + 6]) + rng.gumbel(size=6)))
        pos[r * 6 + order] = np.arange(1, 7)
    t = pd.date_range(f"{lo} 18:00", f"{hi} 21:00", periods=races).floor("min")
    return pd.DataFrame({"race_id": np.repeat(np.arange(races), 6), "dog_id": np.arange(n), "t": t.repeat(6),
                         "day": t.strftime("%Y-%m-%d").to_numpy().repeat(6),
                         "race_date": t.strftime("%Y-%m-%d").to_numpy().repeat(6),
                         "race_time": t.strftime("%H:%M").to_numpy().repeat(6), "track": "Romford",
                         "trap": np.tile(np.arange(1, 7), races), "won": (pos == 1).astype(float), "position": pos,
                         "bsp": (1 / q).astype(np.float32), "bsp_p_norm": q.astype(np.float32),
                         "x": x.astype(np.float32), "noise": rng.normal(0, 1, n).astype(np.float32),
                         "pit": pit.astype(np.float32), "lbsc": 3.5 - pos, "nfpz": 3.5 - pos})


def _prices(d: pd.DataFrame) -> pd.DataFrame:
    k = d[["race_date", "race_time", "track", "trap"]]
    return pd.concat([k.assign(market="win", country="GB", bsp=d.bsp, win_lose=d.won),
                      k.assign(market="place", country="GB", bsp=1 / np.clip(2 * d.bsp_p_norm, 0.05, 0.95),
                               win_lose=(d.position <= 2).astype(float))], ignore_index=True)


# --------------------------------------------------------------------------------------------------------------------
# The registration and the store
# --------------------------------------------------------------------------------------------------------------------

def test_the_registration_is_fixed():
    assert pc.ARMS == ("current", "pit24", "pit37", "placebo") and pc.PRIMARY == "pit24"
    assert (pc.TEST_FROM, pc.TEST_TO, pc.LATE_FROM) == ("2026-10-01", "2026-12-23", "2026-11-12")
    assert pc.SEEDS == tuple(range(1, 21)) and rb.N_BOOT == 10_000
    assert len(pc.arm_tables("pit24")) == 24 and set(pc.arm_tables("pit24")) == set(pc.pit24())
    assert set(pc.arm_tables("pit24")) < set(pc.arm_tables("pit37")) and len(pc.arm_tables("pit37")) == 37
    assert pc.arm_tables("placebo") == pc.arm_tables("pit24") and pc.arm_tables("current") == ()


def test_nothing_is_written_outside_the_runs_own_prefix(tmp_path):
    st = pc.OnlyUnder(Store(root=tmp_path), pc.run_prefix("7"))
    st.put(f"{pc.PREFIX}/7/a.json", b"1")
    for k in ("greyhound/pit2/form.parquet", "greyhound/feature_cache/h/features.parquet", f"{pc.PREFIX}/8/a.json",
              f"{pc.PREFIX}/7x/a", f"{pc.PREFIX}/7/../../../pit2/x", "greyhound/sp_offset/meta.json"):
        with pytest.raises(PermissionError):
            st.put(k, b"1")
    for bad in ("", "a/b", "..", "a b", "$(x)"):
        with pytest.raises(SystemExit):
            pc.run_prefix(bad)


# --------------------------------------------------------------------------------------------------------------------
# The rows
# --------------------------------------------------------------------------------------------------------------------

def test_the_rows_kept_and_the_reasons_dropped():
    d = _frame(races=400, lo="2026-09-01", hi="2026-12-25").assign(days_since=7.0)
    d["bsp_p_norm"] = d.bsp_p_norm.where(d.race_id != 5)                # one race unpriced
    d.loc[d.race_id == 9, "days_since"] = 0.0                            # one race touched by a short gap
    out, rep = pc.study_frame(d)
    dr = rep["dropped"]
    assert dr["race_not_wholly_priced"] == 6 and dr["race_touched_by_a_twin_or_short_gap"] == 6
    assert dr["after_the_last_day"] == int((d.day > "2026-12-23").sum()) > 0
    assert rep["rows_out"] == len(out) == rep["rows_in"] - sum(dr.values())
    assert out.day.max() <= "2026-12-23" and not {5, 9} & set(out.race_id) and rep["duplicates_race_dog"] == 0
    assert len(rep["test_days"]) + len(rep["test_days_without_a_race"]) == 84
    # a dog twice in one race: the whole race out, and counted
    two, rep2 = pc.study_frame(pd.concat([d.iloc[:1], d], ignore_index=True))
    assert 0 not in set(two.race_id) and rep2["dropped"]["race_with_a_dog_twice"] == 7
    assert rep2["rows_out"] == len(two) == rep2["rows_in"] - sum(rep2["dropped"].values()) == len(out) - 6


def test_the_outcomes_are_parity_s():
    from greyhound.parity import per_run
    rng = np.random.default_rng(0)
    pos = np.array([1, 2, 3, 4, 1, 2, 3, np.nan])
    f = pd.DataFrame({"race_id": [1] * 4 + [2] * 4, "dog_id": range(8), "field": 4, "position": pos, "won": pos == 1,
                      "lbw": [0, 1.5, 2.0, 9.0, 0, 3.0, 3.5, np.nan], "sectional": rng.normal(4, 0.1, 8)})
    import greyhound.pit.core as core
    old = core.per_run_figures
    core.per_run_figures = lambda r: r
    try:
        o = pc.outcomes(f)
    finally:
        core.per_run_figures = old
    g = f.assign(sp_p_norm=0.25, sp_p=0.25, bsp_p_norm=0.25, gsr=1.0, esr=1.0, gsr_ewm=1.0, track="a", distance_m=400,
                 race_date="2026-10-01", t=pd.Timestamp("2026-10-01"), market_pos=1)
    try:
        m = per_run(g)
    except (KeyError, AttributeError) as e:                             # parity reads more of the frame than this one holds
        pytest.skip(f"parity.per_run: {e}")
    assert np.allclose(o.lbsc, m.lbsc, equal_nan=True) and np.allclose(o.nfpz, m.nfpz, equal_nan=True)


def test_a_table_of_other_code_or_short_of_the_last_day_is_a_fault(tmp_path):
    from greyhound import fastloop as fl
    from greyhound import pit
    st = Store(root=tmp_path)
    good = {"engine": fl.code_hash(), "hash": pit.code_hash("form"), "to": "2026-12-23"}
    put = lambda m: st.put(f"{pit.STORE_PREFIX}/form.meta.json", json.dumps(m).encode())
    assert "no stored table" in pc.table_faults(st, ("form",))[0][0]
    put(good)
    assert pc.table_faults(st, ("form",))[0] == []
    for bad in ({"engine": "x"}, {"hash": "x"}, {"to": "2026-12-22"}):
        put({**good, **bad})
        assert len(pc.table_faults(st, ("form",))[0]) == 1


# --------------------------------------------------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------------------------------------------------

def test_the_fit_is_the_batchs_and_its_parts_make_the_whole():
    d = _frame()
    A = np.ascontiguousarray(d[["x", "noise"]].to_numpy(np.float32))
    ref, notes = rb.run_fold(A, d, pc.TEST_FROM, pc.TEST_TO, "win", (1, 2), SMALL)
    te, es, g, n = pc.fit_seeds(A, d, (1, 2), params=SMALL)
    assert n["rounds_by_seed"] == notes["rounds_by_seed"] and n["es_from"] == notes["es_from"]
    assert n["fit_rows"] == notes["fit_rows"] and n["fit_to"] < pc.TEST_FROM and g.shape == (2, 2)
    f = te[["f_1", "f_2"]].mean(axis=1).to_numpy()
    assert np.allclose(pc.centre(f, te.race_id), ref.s, atol=1e-9)
    cut = np.quantile(pc.centre(es[["f_1", "f_2"]].mean(axis=1), es.race_id), 0.1)
    assert cut == pytest.approx(notes["cuts"]["lay_bottom10"])
    one, _, _, _ = pc.fit_seeds(A, d, (2,), params=SMALL)               # a seed in a job of its own: the same fit
    assert np.array_equal(one.f_2, te.f_2)
    # nothing of the test days reaches the fit: their results and inputs changed, the early-stop scores do not move
    d2, A2 = d.copy(), A.copy()
    late = (d.day >= pc.TEST_FROM).to_numpy()
    d2.loc[late, "won"] = d2.won[late].to_numpy()[::-1]
    A2[late] = -A2[late]
    _, es2, g2, _ = pc.fit_seeds(A2, d2, (1, 2), params=SMALL)
    assert es2.equals(es) and np.array_equal(g, g2)
    with pytest.raises(ValueError):
        pc.fit_seeds(A, d.iloc[::-1], (1,), params=SMALL)


def test_the_placebo_deals_whole_rows_within_the_race(tmp_path, monkeypatch):
    d = _frame(races=50)
    st = pc.OnlyUnder(Store(root=tmp_path), pc.run_prefix("t"))
    monkeypatch.setattr(pc, "arm_tables", lambda a: () if a == "current" else ("form", "trials"))
    st.put_parquet(f"{st.prefix}base.parquet", d[["x"]])
    st.put_parquet(f"{st.prefix}pit_form.parquet", d[["pit"]])
    st.put_parquet(f"{st.prefix}pit_trials.parquet", d[["pit", "noise"]].rename(columns={"pit": "pit_b"}))
    meta = {"base_columns": ["x"], "pit_columns": {"form": ["pit"], "trials": ["pit_b", "noise"]}}
    real, names, src = pc.matrix(st, meta, "pit24", d)
    deal, _, _ = pc.matrix(st, meta, "placebo", d)
    assert names == ["x", "pit", "pit_b", "noise"] and src == ["engine", "form", "trials", "trials"]
    assert np.array_equal(real, d[["x", "pit", "pit", "noise"]].to_numpy(np.float32))
    assert np.array_equal(deal[:, 0], real[:, 0]) and np.array_equal(deal[:, 1], deal[:, 2])      # one deal for all
    assert not np.array_equal(deal[:, 1], real[:, 1])
    a, b = real[:, [1, 3]].reshape(50, 6, 2), deal[:, [1, 3]].reshape(50, 6, 2)
    assert all(sorted(map(tuple, a[i])) == sorted(map(tuple, b[i])) for i in range(50))          # its own race's rows


def test_a_table_column_is_left_out_when_it_clashes_or_failed_the_check(tmp_path, monkeypatch):
    from greyhound import pit
    d = _frame(races=4)
    a, b, c = list(pit.module("form").COLUMNS)[:3]
    tab = d[pc.KEY].assign(**{a: d.pit, b: d.noise, c: d.x}).iloc[::-1]
    monkeypatch.setattr(pc, "DROP_COLUMNS", (b,))
    st = pc.OnlyUnder(Store(root=tmp_path), pc.run_prefix("t"))
    t = pc.write_tables(st, d, [a], {"card_unsafe_prefixes": []}, None, ("form",), load=lambda name: tab)
    assert t["columns"] == {"form": [c]} and t["notes"]["collisions"] == [a]
    assert t["notes"]["failed_the_point_in_time_check"] == [b]
    assert t["notes"]["tables"]["form"]["runners_with_a_value"] == {"before": 1.0, "test": 1.0}
    assert np.array_equal(st.get_parquet(f"{st.prefix}pit_form.parquet")[c], d.x)      # in the rows' order


def test_the_seeds_are_parsed_strictly():
    assert pc.parse_seeds("11-20") == tuple(range(11, 21))
    for bad in ("", "1", "0-3", "5-4", "1-21", "1-2;ls"):
        with pytest.raises(SystemExit):
            pc.parse_seeds(bad)


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def test_the_discount_is_harville_at_one_and_sums_to_two():
    p = np.r_[np.random.default_rng(0).dirichlet(np.ones(6), 40).ravel(), [0.5, 0.3, 0.2]]
    race = np.r_[np.repeat(np.arange(40), 6), [99] * 3]
    assert np.allclose(pc.discounted_top2(p, race, 1.0), rb.harville_top2(p, race), atol=1e-9)
    q = pc.discounted_top2(p, race, 0.8)
    assert np.allclose(pd.Series(q).groupby(race).sum(), 2.0)
    w = np.array([0.5, 0.3, 0.2]) ** 0.8
    assert q[-3] == pytest.approx(0.5 + 0.3 * w[0] / (w[0] + w[2]) + 0.2 * w[0] / (w[0] + w[1]))


def test_the_discount_finds_the_exponent_the_second_was_drawn_with():
    rng = np.random.default_rng(3)
    n, lam = 20000, 0.75
    p = rng.dirichlet(np.ones(6) * 3, n)
    first = np.argmax(np.log(p) + rng.gumbel(size=p.shape), axis=1)
    u = lam * np.log(p) + rng.gumbel(size=p.shape)
    u[np.arange(n), first] = -np.inf
    placed = np.zeros_like(p)
    placed[np.arange(n), first] = placed[np.arange(n), u.argmax(axis=1)] = 1
    r = pd.DataFrame({"race_id": np.repeat(np.arange(n), 6), "day": "2025-01-01", "bsp_p_norm": p.ravel(),
                      "placed": placed.ravel(), "two_place": True})
    d = pc.fit_discount(r)
    assert d["lam"] == pytest.approx(lam, abs=0.04) and d["loss"] < d["loss_harville"] and not d["at_the_edge"]


def _tables(shift: dict) -> dict:
    d = _frame(races=600, lo="2026-10-01").assign(placed=lambda x: (x.position <= 2).astype(float), two_place=True)
    sl = {"lbsc": {"slope": 1.0}, "nfpz": {"slope": 1.0}}
    base = np.log(d.bsp_p_norm.to_numpy(float))
    return {"bsp": pc.race_table(d, base, 0.9, sl),
            **{a: pc.race_table(d, base + k * d.pit.to_numpy(float), 0.9, sl) for a, k in shift.items()}}


def test_the_reading_pairs_the_arms_and_the_windows():
    t = _tables({"current": 0.0, "pit24": 0.5, "pit37": 0.5, "placebo": 0.0})
    w = pc.reading(t, pc.TEST_FROM, pc.TEST_TO, 500)
    assert w["races"] == 600 and w["arms"]["current"]["win"]["over_bsp"]["gain"] == 0
    for s in pc.STATS:                                                   # the true signal helps on every outcome
        assert w["arms"]["pit24"][s]["less_current"]["90%"][0] > 0
        assert w["arms"]["placebo"][s]["less_current"] == {"gain": 0.0, "races": 600, "90%": [0.0, 0.0]}
    assert w["arms"]["pit24"]["win"]["less_current"]["gain"] == pytest.approx(
        (t["current"].win - t["pit24"].win).mean(), abs=1e-6)
    a, b = (pc.reading(t, *pc.WINDOWS[k], 50) for k in ("to_11_nov", "from_12_nov"))
    assert a["races"] + b["races"] == 600 and b["from"] >= "2026-11-12" and a["to"] <= "2026-11-11"
    with pytest.raises(ValueError):
        pc.reading({**t, "pit24": t["pit24"].iloc[1:]}, pc.TEST_FROM, pc.TEST_TO, 10)


def test_the_rule():
    w = lambda p, q: {"arms": {"pit24": {"win": {"less_current": {"90%": [p, 1.0]}}},
                               "placebo": {"win": {"less_current": {"90%": [q, 1.0]}}}}}
    assert pc.verdict(w(0.0001, -0.0002))["passed"] and pc.verdict(w(0.0001, 0.0))["passed"]
    assert not pc.verdict(w(0.0, -0.0002))["passed"]
    assert not pc.verdict(w(0.0001, 0.00001))["passed"]                  # the placebo gains: no pass
    assert not pc.verdict(w(None, None))["passed"]


def test_an_unknown_outcome_leaves_its_runner_out_not_its_race():
    d = _frame(races=2, lo="2026-10-01").assign(placed=np.nan, two_place=False)
    d.loc[0, "lbsc"] = np.nan
    d.loc[6:10, "lbsc"] = np.nan                                         # one known runner says nothing
    t = pc.race_table(d, np.log(d.bsp_p_norm), 1.0, {"lbsc": {"slope": 1.0}, "nfpz": {"slope": 1.0}})
    assert np.isfinite(t.lbsc.iloc[0]) and np.isnan(t.lbsc.iloc[1]) and t.place.isna().all() and t.win.notna().all()


def test_the_importance_is_summed_by_table():
    i = pd.DataFrame({"g_1": [1.0, 3.0, 0.0], "g_2": [3.0, 1.0, 0.0], "feature": list("abc"),
                      "table": ["engine", "form", "form"]})
    t = pc.by_table(i).set_index("table")
    assert t.share.tolist() == [0.5, 0.5] and t.features.form == 2 and t.used.form == 1


def test_build_to_reading_on_a_local_store(tmp_path, monkeypatch, capsys):
    """Unit check of the whole path on hand-made races: the builder and the price files stood in for."""
    from greyhound import fastloop as fl
    from greyhound import model, pit, track
    d = _frame()
    st = Store(root=tmp_path / "s")
    prices = _prices(d)
    st.put_parquet("greyhound_prices/prices_2026.parquet", prices)
    st.put("greyhound/feature_cache/keep.json", b"untouched")
    tables = ("form", "trials")
    for t in tables:
        c = [k for k in pit.module(t).COLUMNS][0]
        st.put_parquet(f"{pit.STORE_PREFIX}/{t}.parquet", d[pc.KEY].assign(**{c: d.pit if t == "form" else d.noise}))
        st.put(f"{pit.STORE_PREFIX}/{t}.meta.json", json.dumps(
            {"engine": fl.code_hash(), "hash": pit.code_hash(t), "to": "2026-12-23"}).encode())
    held = {k: st.get(k) for k in st.listing("")}

    def build_cache(store, last):
        assert str(last) == pc.TEST_TO
        h = fl.code_hash()
        store.put_parquet(f"{fl.CACHE_PREFIX}/{h}/features.parquet", d.drop(columns=["day", "lbsc", "nfpz", "pit"]))
        meta = {"hash": h, "last_day": str(last), "features": {"base": ["x"]}, "card_unsafe": [], "card_unsafe_prefixes": []}
        store.put(f"{fl.CACHE_PREFIX}/{h}/meta.json", json.dumps(meta).encode())
        return meta
    monkeypatch.setattr(fl, "build_cache", build_cache)
    monkeypatch.setattr(track, "runs_through", lambda *a, **k: d)
    monkeypatch.setattr(pc, "outcomes", lambda r: r[pc.KEY + ["lbsc", "nfpz"]])
    monkeypatch.setattr(rb, "PIT_TABLES", tables)
    monkeypatch.setattr(pc, "pit24", lambda: ("form",))
    for f in (pc.table_faults, pc.write_tables):
        monkeypatch.setattr(f, "__defaults__", tuple(tables if v == PIT37 else v for v in f.__defaults__))
    monkeypatch.setattr(model, "load_prices", lambda s, y: s.get_parquet("greyhound_prices/prices_2026.parquet"))
    monkeypatch.setattr("research.greyhound.sp_lay_review.load_prices", lambda s, y: prices)
    monkeypatch.setattr(so, "PARAMS", SMALL)
    monkeypatch.setattr(pc, "SEEDS", (1, 2))
    monkeypatch.setattr(pc.read_dir, "__defaults__", ((1, 2),))
    monkeypatch.setattr(pc.assemble, "__defaults__", (200, (1, 2)))
    root = ["--store", str(tmp_path / "s"), "--run", "r1"]
    assert pc.main(["--build", *root, "--out", str(tmp_path / "data")]) == 0
    # nothing the store held moved, and everything new is under the run's prefix
    assert all(st.get(k) == v for k, v in held.items())
    assert all(k in held or k.startswith(f"{pc.PREFIX}/r1/") for k in st.listing(""))
    meta = json.loads(st.get(f"{pc.PREFIX}/r1/meta.json"))
    assert meta["base_columns"] == ["x"] and {t: len(c) for t, c in meta["pit_columns"].items()} == {"form": 1, "trials": 1}
    assert not {"won", "position", "lbsc", "nfpz", "bsp"} & set(sum(meta["pit_columns"].values(), meta["base_columns"]))
    arms = tmp_path / "arms"
    for a in pc.ARMS:
        for s in (("1-1", "2-2") if a == "pit24" else ("1-2",)):         # parts in jobs of their own
            assert pc.main(["--fit", "--arm", a, "--seeds", s, *root, "--out", str(arms / f"{a}{s}")]) == 0
    assert pc.main(["--read", str(arms), *root, "--out", str(tmp_path / "out")]) == 0
    res = json.loads((tmp_path / "out" / "report.json").read_text())
    n = d[d.day >= pc.TEST_FROM].race_id.nunique()
    assert res["windows"]["whole"]["races"] == n == res["two_place_test_races"]
    assert res["verdict"]["pit24_above_zero"]                             # the column that moves the winner is found
    assert res["windows"]["whole"]["arms"]["placebo"]["win"]["less_current"]["gain"] < 0.01
    assert res["discount"]["to"] < pc.TEST_FROM and all(x["to"] < pc.TEST_FROM for x in res["slopes"].values())
    assert {x["table"] for x in res["importance_by_table"]["pit24"]} == {"engine", "form"}
    text = (tmp_path / "out" / "report.md").read_text()
    assert "PASSED" in text or "FAILED" in text
    assert "\u2014" not in text and (tmp_path / "out" / "importance_by_feature.csv").exists()
    (arms / "pit241-1" / "notes_pit24_1-1.json").unlink()                 # a missing part is no reading
    with pytest.raises(SystemExit, match="holds seeds"):
        pc.main(["--read", str(arms), *root, "--out", str(tmp_path / "out2")])


PIT37 = rb.PIT_TABLES


def test_the_build_waits_for_the_last_days_prices(tmp_path, monkeypatch):
    from greyhound import model
    d = _frame(races=100, hi="2026-12-22")
    monkeypatch.setattr(pc, "table_faults", lambda s: ([], {}))
    monkeypatch.setattr(model, "load_prices", lambda s, y: _prices(d))
    with pytest.raises(SystemExit, match="no reading yet"):
        pc.build(Store(root=tmp_path), "r")
    assert not Store(root=tmp_path).listing("")

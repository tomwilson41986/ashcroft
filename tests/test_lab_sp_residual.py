"""What the SP gets wrong (research/lab/*/sp_residual_1225.py): the prices joined to the right runners, fits that see nothing of the months and the year after them, bets settled as
the harness settles them, and a verdict that says what the four parts hold. Every frame here is MADE UP: it checks code, never horses."""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_strat100_a_market import toy  # noqa: E402

from research.lab import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(num_leaves=4, min_child_samples=40, learning_rate=0.1, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=31, verbose=-1,
             metric="None", deterministic=True, force_col_wise=True, num_threads=1)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A lab folder and its database: a results table and Betfair's prices from tests/test_strat100_a_market.py's toy, the holdout's days in the tables and not in the lab."""
    d = tmp_path_factory.mktemp("spres")
    rr, bp = toy(seed=4)
    with sqlite3.connect(d / "x.db") as c:
        rr.to_sql("race_results", c, index=False)
        bp.to_sql("betfair_prices", c, index=False)
    f = rr[(rr["race_date"] >= core.TRAIN_FROM) & (rr["race_date"] < core.HOLDOUT)]
    f = f.sort_values(["race_date", "race_time", "track"], kind="stable").reset_index(drop=True)
    m = f[core.KEY].astype(str)
    m["race"] = pd.factorize(m["race_date"] + "|" + m["race_time"] + "|" + m["track"])[0].astype(np.int64)
    m["n"] = np.bincount(m["race"])[m["race"]]
    m["bfsp"], m["placing"], m["won"] = f["bfsp"], f["placing_numerical"], (f["placing_numerical"] == 1).astype(float)
    m["nfp"] = 1 - (m["placing"] - 1) / (m["n"] - 1)
    m["lbsc"], m["fold"] = 10 * (m["nfp"] - .5), -1
    m.loc[::17, "lbsc"] = np.nan
    r, n = np.random.default_rng(2), len(m)
    hint = m["won"] + .5 * (m["placing"] <= 3) + r.normal(0, 1.5, n)                    # what no market of the toy knows
    X = np.stack([hint, *r.normal(size=(12, n)), np.where(r.random(n) < .2, np.nan, -np.log(m["bfsp"]) + r.normal(0, .5, n))]).astype(np.float32)
    m.to_parquet(d / "meta.parquet")
    np.save(d / "X.npy", X)
    names = ["hint", *(f"noise{i}" for i in range(12)), "near_sp"]
    (d / "names.json").write_text(json.dumps({"names": names, "groups": {c: "engine" for c in names}, "cats": {}, "folds": []}))
    return d


@pytest.fixture
def sp(made, monkeypatch, tmp_path):
    file = next(f for k in ("exp", "next", "done") if (f := ROOT / f"research/lab/{k}/sp_residual_1225.py").exists())
    s = importlib.util.spec_from_file_location("sp_residual_1225", file)
    x = importlib.util.module_from_spec(s)
    s.loader.exec_module(x)
    monkeypatch.setenv("LAB_DIR", str(made))
    monkeypatch.setenv("LAB_DB", str(made / "x.db"))
    monkeypatch.setenv("LAB_OUT", str(tmp_path / "out"))
    for k in ("LAB_LIVE", "LAB_FOLD", "GITHUB_RUN_ID", "GITHUB_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(x, "PARAMS", SMALL)
    monkeypatch.setattr(x, "SEEDS", range(1, 4))
    monkeypatch.setattr(x, "ROUNDS", 40)
    return x


def test_the_prices_are_the_runners_own(sp, made):
    lab = core.Lab()
    d = sp.prices(lab)
    with sqlite3.connect(made / "x.db") as c:
        rr, bp = pd.read_sql("select * from race_results", c), pd.read_sql("select * from betfair_prices", c)
    assert len(d) == lab.n and d["win"].mean() > .6 and d["place"].mean() > .5 and (d["win"] | ~d["place"]).all()
    # by hand: the runner's id, the win row that carries it, the place row of the same course, off and horse
    ids = rr.assign(k=rr[core.KEY].astype(str).agg("|".join, axis=1)).set_index("k")["id"]
    w = bp[(bp["market_type"] == "win") & bp["race_results_id"].notna()].set_index("race_results_id")
    p = bp[bp["market_type"] == "place"].set_index(["menu_hint", "event_dt", "selection_id"])
    for i in np.flatnonzero(d["place"])[::97]:
        a = w.loc[ids["|".join(lab.meta.iloc[i][core.KEY])]]
        b = p.loc[(a["menu_hint"], a["event_dt"], a["selection_id"])]
        assert (d["bsp"][i], d["won"][i], d["p_bsp"][i], d["placed"][i]) == (a["bsp"], a["win_lose"], b["bsp"], b["win_lose"])
    x = d[d["win"]]
    assert np.allclose(x.groupby("race")["won"].sum(), 1) and (x.groupby("race").size() == lab.meta["n"][x.index].groupby(x["race"]).first()).all()
    z = d[d["place"]].groupby("race").agg(placed=("placed", "sum"), k=("k", "first"))
    assert (z["placed"] == z["k"]).all() and z["k"].between(2, 4).all()


def test_a_start_is_the_market_and_a_likelihood_the_results(sp):
    d = sp.prices(core.Lab())
    for kind, total in (("win", 1.0), ("place", None)):
        t = sp.Market(kind, d, np.flatnonzero(d[kind])[:4000][:-40])
        r = pd.Series(t.race)
        q = (1 / t.sp) / (1 / pd.Series(t.sp)).groupby(r).transform("sum") * (1 if total else d["k"].iloc[t.rows].to_numpy())
        assert np.allclose(t.q, np.clip(q, 1e-4, .995) if kind == "place" else q)
        ll = pd.Series(t.y * np.log(t.q) + (0 if total else (1 - t.y) * np.log(1 - t.q))).groupby(r).sum()
        assert np.allclose(t.likelihood(t.base), ll)
        # the gradient the trees are given is the likelihood's own slope
        g, h, at = t.chance(t.base) - t.y, 1e-5, 7
        up = t.base.copy()
        up[at] += h
        assert (t.likelihood(up).sum() - t.likelihood(t.base).sum()) / h == pytest.approx(-g[at], abs=1e-4)


def test_the_whole_path_finds_a_hint_and_reads_it(sp, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sp, "LEAK", 1e9)
    sp.run()
    said = capsys.readouterr().out
    o = sp.gather(tmp_path / "out")
    assert sorted(o["year"].unique()) == [2023, 2024, 2025, 2026] and o["race_date"].max() < core.HOLDOUT and "FAILED" not in said and "!! 20" not in said
    # one rule by hand, from the prices and the cut that was printed
    out = sp.reading(o.copy())
    assert len(out) == 8 and {"win, lay the bottom 10%", "place, back the top 5%"} <= set(out)
    g = o[o["kind"] == "likelihood"].groupby("market")[["num", "den"]].sum()
    assert (g["num"] / g["den"] > .01).all()                                               # the hint is worth hundredths of a nat a race
    r = o[(o["kind"] == "rule")].groupby(["market", "name"])[["num", "den", "bets"]].sum()
    assert (r.loc[("win", "back the top 10%")]["num"] > 0) and (r.loc[("place", "lay the bottom 10%")]["num"] > 0) and np.allclose(r["num"].notna(), 1)
    e = o[o["kind"] == "every"].groupby(["market", "name"])[["num", "den", "bets"]].sum()
    assert np.allclose(e["den"], e["bets"])                                                # GBP1 at risk a bet
    assert "THE LEDGER HOLDS NO REGISTRATION" in said or sp.counted()[1]
    # three parts are not a reading, and a day of the holdout is an error
    assert set(sp.reading(o[o["year"] != 2024].copy()).values()) == {"NOT READ: not all four years"}
    with pytest.raises(sp.sc.HoldoutError):
        sp.reading(pd.concat([o, o.tail(1).assign(race_date="2026-04-01")]))


def test_bets_are_settled_as_written(sp):
    lab = core.Lab()
    d = sp.prices(lab)
    o = sp.one(lab, d, "win", 2023, 1e12)
    day, x = d["race_date"], d[d["win"] & d["race_date"].str[:4].eq("2023") & d["bsp"].between(1.5, 50)]
    lay = np.where(x["won"] > 0, -1.0, 1 / (x["bsp"] - 1))
    back = np.where(x["won"] > 0, x["bsp"] - 1, -1.0)
    for name, pnl in (("lay every runner", lay), ("back every runner", back)):
        assert name in sp.EVERY
        g = pd.Series(pnl, index=x.index).groupby(x["race"]).sum()
        net = g - .02 * g.clip(lower=0)
        want = net.groupby(day[x.index].groupby(x["race"]).first()).sum()
        got = o[(o["kind"] == "every") & (o["name"] == name)].set_index("race_date")["num"]
        assert np.allclose(got[want.index], want) and np.allclose(got.drop(want.index), 0)


def test_who_is_paid_by_hand(sp):
    """k is the book's, a dead heat for the last place is shared, few home stay in, and a result that fits neither is not settled."""
    n = np.array([8, 8, 6, 8, 8, 8])
    race, k = np.repeat(np.arange(6), n), np.array([3, 3, 2, 3, 3, 3])
    price = np.repeat(n / (k * 1.02), n)
    home = {0: [1, 2, 3, 4, 5, 6, 7, 8], 1: [1, 2, 3, 3, 5, 6, 7, 8], 2: [1] + [np.nan] * 5, 3: [1, 2, 2, 2, 5, 6, 7, 8], 4: [1, 2, 3, 4, 5, 6, 7, 8], 5: [1, 2, np.nan, 3, 4, 5, 6, 7]}
    placing = np.concatenate([home[i] for i in range(6)]).astype(float)
    won = np.concatenate([[1, 1, 1] + [0] * 5, [1, 1, 1, 1] + [0] * 4, [1] + [0] * 5, [1, 1, 1, 1] + [0] * 4, [1, 1] + [0] * 6, [1, 1, 1, 1] + [0] * 4]).astype(float)
    got, share, ok = sp.paid(race, 6, price, won, placing)
    assert [got[race == i][0] for i in range(6)] == [3, 3, 2, 3, 3, 3]
    assert [bool(ok[race == i].all()) for i in range(6)] == [True, True, True, True, False, False]
    assert share[race == 0][:4].tolist() == [1, 1, 1, 0] and share[race == 1][:5].tolist() == [1, 1, .5, .5, 0]
    assert share[race == 2].sum() == 1 and np.allclose(share[race == 3][:5], [1, 2 / 3, 2 / 3, 2 / 3, 0])


def test_dead_heats_and_few_home_are_settled_from_the_tables(sp, made, tmp_path, monkeypatch):
    lab = core.Lab()
    d = sp.prices(lab)
    three = d["race"][d["place"] & d["k"].eq(3) & d["race_date"].str[:4].eq("2023")].unique()[:2]
    heat, few = (np.flatnonzero(d["race"] == r) for r in three)
    pos = lab.meta["placing"].to_numpy(float).copy()
    fourth, late = heat[pos[heat] == 4], few[pos[few] >= 3]
    pos[fourth], pos[late] = 3, np.nan
    with sqlite3.connect(made / "x.db") as c, sqlite3.connect(tmp_path / "y.db") as new:
        rr, bp = pd.read_sql("select * from race_results", c), pd.read_sql("select * from betfair_prices", c)
        ids = rr.assign(key=rr[core.KEY].astype(str).agg("|".join, axis=1)).set_index("key")["id"]
        for rows, to in ((fourth, 1.0), (late, 0.0)):
            for i in rows:
                w = bp[bp["race_results_id"].eq(ids["|".join(lab.meta.iloc[i][core.KEY])]) & bp["market_type"].eq("win")].iloc[0]
                at = bp["market_type"].eq("place") & bp["menu_hint"].eq(w["menu_hint"]) & bp["event_dt"].eq(w["event_dt"]) & bp["selection_id"].eq(w["selection_id"])
                assert at.sum() == 1
                bp.loc[at, "win_lose"] = to
        rr.to_sql("race_results", new, index=False)
        bp.to_sql("betfair_prices", new, index=False)
    monkeypatch.setenv("LAB_DB", str(tmp_path / "y.db"))
    lab.meta["placing"] = pos
    x = sp.prices(lab)
    assert x["place"].equals(d["place"]) and x["k"].equals(d["k"])                         # both races stay in, on the same terms
    assert np.allclose(np.sort(x["placed"].to_numpy()[heat])[::-1][:5], [1, 1, .5, .5, 0]) and x["placed"].to_numpy()[few].sum() == 2
    # and the money: every runner backed to be placed, a dead heat pays half the stake at the full price
    o = sp.one(lab, x, "place", 2023, 1e12)
    y = x[x["place"] & x["race_date"].str[:4].eq("2023") & x["p_bsp"].between(1.5, 50)]
    g = (y["placed"] * (y["p_bsp"] - 1) - (1 - y["placed"])).groupby(y["race"]).sum()
    got = o[(o["kind"] == "every") & (o["name"] == "back every runner")]["num"].sum()
    assert got == pytest.approx((g - .02 * g.clip(lower=0)).sum())


def test_following_a_biased_sp_is_not_knowing_the_result(sp, capsys):
    """Favourites a little better than their SP: a feature that only follows the price is honest and stays; one that knows the winner goes; one between is named."""
    r, R, n = np.random.default_rng(3), 30000, 8
    b = r.normal(0, 1, (R, n))
    q = np.exp(b) / np.exp(b).sum(1, keepdims=True)
    won = np.zeros((R, n))
    won[np.arange(R), np.argmax(1.08 * np.log(q) + r.gumbel(size=(R, n)), 1)] = 1
    d = pd.DataFrame({"race_date": "2022-01-01", "race": np.repeat(np.arange(R), n), "bsp": 1 / q.ravel(), "won": won.ravel(), "vol": 1.0})
    t = sp.Market("win", d, np.arange(R * n))
    noise = r.normal(size=(R * n, 4))
    X = np.column_stack([np.log(q.ravel()) + .3 * noise[:, 0], noise[:, 1], won.ravel() + 2.5 * noise[:, 2], won.ravel() + 25 * noise[:, 3]]).astype(np.float32, order="F")
    e, c = t.y - t.q, t.by.less_mean(X[:, 0].astype(float))
    g = np.add.reduceat(c * e, t.by.st)
    assert g.sum() / np.sqrt((g ** 2).sum()) > sp.LEAK                                     # read against the plain SP it would have been blanked
    assert sp.screen(X, ["follows", "nothing", "knows", "hints"], t) == [2]
    said = capsys.readouterr().out
    assert "!! LOOK" in said and "hints" in said.split("!! LOOK")[1].split("\n")[0] and "follows" not in said.split("!! LOOK")[1].split("\n")[0]


def test_a_market_that_fails_leaves_the_other_on_the_disk(sp, monkeypatch, tmp_path):
    was, there, file = sp.one, [], tmp_path / "out" / "sp_residual_1225_y3.csv"
    monkeypatch.setenv("LAB_FOLD", "y3")
    monkeypatch.setattr(sp, "LEAK", 1e9)

    def dies(lab, d, kind, *a):
        if kind == "place":
            there.append(file.exists())                                                    # while the second market is still running
            raise MemoryError("made up")
        return was(lab, d, kind, *a)
    monkeypatch.setattr(sp, "one", dies)
    with pytest.raises(SystemExit):
        sp.run()
    o = pd.read_csv(file)
    assert there == [True] and set(o["market"]) == {"win"} and set(o["year"]) == {2023}


def test_a_verdict_by_hand(sp, monkeypatch):
    """A rule that wins every year passes; with a seed short it is not read; with two losing years it fails whatever it makes."""
    days, r = pd.date_range("2023-01-01", "2026-03-27").strftime("%Y-%m-%d"), np.random.default_rng(1)
    pnl = 1.0 + r.normal(0, 1, len(days))
    o = pd.DataFrame({"race_date": days, "num": pnl, "den": 20.0, "bets": 20, "won": 2.0, "expected": 3.0, "sp": 200.0, "kind": "rule", "market": "win", "name": "lay the bottom 10%",
                      "year": [int(x[:4]) for x in days], "seeds": len(sp.SEEDS), "trees": 10})
    rule = "win, lay the bottom 10%"
    assert sp.reading(o.copy()) == {rule: "PASS"}
    assert sp.reading(o.assign(seeds=np.where(o["year"] == 2024, 2, o["seeds"])))[rule].startswith("NOT READ")
    bad = o.assign(num=np.where(o["year"].isin([2024, 2025]), -.01, 3 * o["num"]))
    assert sp.reading(bad)[rule].startswith("FAIL") and "years" in sp.reading(bad)[rule]
    assert sp.reading(o.assign(num=o["num"] - 1))[rule].startswith("FAIL")


def test_what_comes_after_cannot_move_a_fit(sp, monkeypatch):
    """Other results, prices and features from the first of the scored year on: the trees, their number and the cuts are the same."""
    lab, seen = core.Lab(), []
    d, was = sp.prices(lab), sp.grow

    def look(*a):
        b, n = was(*a)
        seen.append(([x.model_to_string() for x in b], n))
        return b, n
    monkeypatch.setattr(sp, "grow", look)
    sp.one(lab, d, "place", 2025, 1e12)
    r, late = np.random.default_rng(0), (d["race_date"] >= "2025-01-01").to_numpy()
    x = d.copy()
    x.loc[late, "p_bsp"] = r.uniform(1.6, 40, late.sum())
    x.loc[late, "placed"] = r.integers(0, 2, late.sum()).astype(float)
    lab._x = np.where(np.r_[late], r.normal(size=(len(lab.names), lab.n)), np.asarray(lab._x)).astype(np.float32)
    sp.one(lab, x, "place", 2025, 1e12)
    assert seen[0] == seen[1]


def test_a_column_that_knows_the_result_is_blanked(sp, capsys):
    lab = core.Lab()
    d = sp.prices(lab)
    lab._x = np.array(lab._x)
    lab._x[3] = d["won"].fillna(0) + np.random.default_rng(0).normal(0, .8, lab.n)
    sp.one(lab, d, "win", 2024, 1e12)
    said = capsys.readouterr().out
    assert "BLANKED" in said and "noise2 z" in said.split("BLANKED")[1].split("\n")[0] and "noise2" not in said.split("first features:")[1].split("\n")[0].split("0.000")[0]
    # and a name of the race's own result stops the run
    sp.known_later(core.Lab())
    lab.names = [*lab.names, "bfsp"]
    with pytest.raises(ValueError):
        sp.known_later(lab)


def test_the_parts_come_from_a_runs_artifacts(sp, monkeypatch):
    import io
    import zipfile

    from research.strat100 import data_a
    asked = []

    def zips(run, prefix, cache):
        asked.append((run, prefix))
        out = []
        for p in ("y4", "y3"):
            f = io.BytesIO()
            with zipfile.ZipFile(f, "w") as z:
                z.writestr(f"lab/sp_residual_1225_{p}.csv", f"race_date,year\n{sp.YEARS[p]}-02-03,{sp.YEARS[p]}\n")
                z.writestr(f"sp_residual_1225_{p}.txt", "said")
            out.append((prefix + p, zipfile.ZipFile(f)))
        return out
    monkeypatch.setattr(data_a, "_artifact_zips", zips)
    assert sp.gather("51694504194")["year"].tolist() == [2023, 2024] and asked == [(51694504194, "lab-sp_residual_1225_")]


def test_the_clock_and_the_last_part(sp, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LAB_FOLD", "y6")
    monkeypatch.setattr(sp, "MINUTES", 0.0)
    sp.run()
    said = capsys.readouterr().out
    assert "NOT THE RULE: the clock left 1 of 3 seeds" in said and "By hand, once they are" in said
    here = pd.read_csv(tmp_path / "out" / "sp_residual_1225_y6.csv")
    assert set(here["year"]) == {2026} and set(here["seeds"]) == {1}
    # the others arrive with the run's artifacts: the reading is made there
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setattr(sp, "gather", lambda s: pd.concat([here.assign(year=y, race_date=here["race_date"].str.replace("2026", str(y))) for y in (2023, 2024, 2025)]))
    sp.together("y6")
    said = capsys.readouterr().out
    assert "THE READING" in said and "NOT ALL FOUR" not in said and said.count("PASS") + said.count("FAIL") >= 8

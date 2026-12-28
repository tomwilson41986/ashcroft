"""The plain sum on the live record (research/lab/next/leftover_export.py, research/queries/pending/leftover_live_1224.py): fitted by leftover's own rule on days
before the holdout, no live result in reach, frozen as text that makes its own numbers, and put on the served price by the curve it was fitted with.
Every frame here is MADE UP: it checks code, never horses."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_lab_candidate import made  # noqa: E402,F401 - the made-up lab, an engine column and one a new block

from research.lab import build, core, leftover as lo, pool, stage2 as s2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, *where):
    f = next(f for w in where if (f := ROOT / w / f"{name}.py").exists())
    s = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ex():
    return load("leftover_export", "research/lab/next", "research/lab/exp", "research/lab/done")


@pytest.fixture(scope="module")
def q():
    return load("leftover_live_1224", "research/queries/pending", "research/queries", "research/queries/done")


@pytest.fixture
def env(made, monkeypatch, tmp_path):  # noqa: F811
    from desk import trials
    for k, v in {"LAB_BASE_DIR": made / "oos", "LAB_OUT": tmp_path / "lab", "LAB_DIR": tmp_path / "m", "LAB_LIVE": "1"}.items():
        monkeypatch.setenv(k, str(v))
    (tmp_path / "m").mkdir()
    r, info = np.random.default_rng(8), json.loads((made / "names.json").read_text())
    X = np.load(made / "X.npy")                                                  # a level and a hole beside the made-up lab's ten columns
    X[3][r.random(X.shape[1]) < .1] = np.nan
    np.save(tmp_path / "m/X.npy", np.vstack([X, r.integers(-1, 3, X.shape[1])]).astype(np.float32))
    (tmp_path / "m/names.json").write_text(json.dumps({**info, "names": info["names"] + ["sex_cat"], "groups": info["groups"] | {"sex_cat": "engine"}, "cats": {"sex_cat": ["c", "f", "g"]}}))
    (tmp_path / "m/meta.parquet").symlink_to(made / "meta.parquet")
    monkeypatch.setattr(core.Lab, "people", lambda self, db=None: pd.DataFrame({"jockey": self.meta["horse_name"].str[-1].map(lambda c: "rider" + chr(97 + int(c)))}))
    monkeypatch.setattr(s2, "earlier", lambda lab, *a, **k: lab.race_softmax(np.where(lab.meta["race_date"].between("2023-10-01", "2024-12-27"),
                                                                                      -np.log(lab.meta["bfsp"]) + np.random.default_rng(1).normal(0, .4, lab.n), np.nan)))
    monkeypatch.setattr(trials, "LEDGER", tmp_path / "ledger.jsonl")
    trials.LEDGER.write_text(json.dumps({"kind": "preregistration", "tag": "leftover-live-1224", "primary": "all_old", "sets": ["all_old", "newer_old"]}) + "\n")
    return tmp_path


def test_the_export_from_end_to_end(env, ex, capsys, monkeypatch):
    seen, fit = [], lo.fit
    monkeypatch.setattr(lo, "fit", lambda *a: seen.append((a, fit(*a))) or seen[-1][1])
    ex.run()
    text = capsys.readouterr().out
    held, got = json.loads((env / "lab/leftover_live.json").read_text()), pd.read_csv(env / "lab/leftover_live.csv", dtype={"race_time": str})
    lab = core.Lab(live=True)
    live = np.flatnonzero(lab.fold == -2)
    assert list(got) == core.KEY + ["all_old", "placebo", "newer_old"] and len(got) == len(live) and got["race_date"].between("2026-10-01", "2026-12-21").all()
    assert sorted(p.name for p in (env / "lab").iterdir()) == ["leftover_form_all_old.txt", "leftover_form_newer_old.txt", "leftover_live.csv", "leftover_live.json"]
    # taught by leftover's rule: the last fold's walk is the same fit on the rows before it
    (R, base, C, Z, tr), (bend, w, lam, _) = seen[0]
    assert len(tr) == held["rows"]["teach"] and held["rows"]["last"] < core.HOLDOUT and np.isnan(R.ly[len(tr):]).all() and held["sets"]["all_old"]["penalty"] == lam
    cut = tr[R.label[tr] < 4]
    monkeypatch.setattr(lo, "FEW", 100)
    k = lo.Rows(core.Lab(live=False), R.rows[tr], R.label[tr])
    p = -np.log(lab.meta["bfsp"].to_numpy()[k.rows]) + np.random.default_rng(3).normal(0, .3, len(tr))
    K, c0 = k.curve(pool.soft(p, k.s)), pool.centre(pool.soft(p, k.s), k.s)
    assert np.array_equal(lo.walk(k, p, np.ones(len(k.groups), bool))[2], fit(k, c0, K, k.Z, cut)[1])
    assert np.array_equal(k.Z, R.Z[tr])
    # the numbers are the weights' on each runner's own row, less the race's mean, and the text alone makes them again
    x = pool.centre(R.Z[len(tr):].astype(float) @ w, pool.starts(R.race[len(tr):]))
    assert np.allclose(got["all_old"], x, atol=1e-4) and x.std() > .01
    f = pd.read_csv(env / "lab/leftover_form_all_old.txt", sep="\t", keep_default_na=False, na_values={"low": [""], "high": [""]})
    assert np.allclose(lo.number(lab, live, f), x, atol=1e-4) and {c: v for c, v in zip(f["column"], f["level"]) if "=" in c or ":" in c} == {
        "sex_cat=-1": "none known", "sex_cat=0": "c", "sex_cat=1": "f", "sex_cat=2": "g", "missing:closed_form": ""}
    assert set(pd.read_csv(env / "lab/leftover_form_newer_old.txt", sep="\t")["block"]) <= set(build.NEWER)
    key = [got["race_date"] + got["track"] + got["race_time"]]
    assert (got.groupby(key)["placebo"].apply(sorted) == got.groupby(key)["all_old"].apply(sorted)).all() and not np.allclose(got["placebo"], got["all_old"])
    # other results on the live days move nothing
    m, was = pd.read_parquet(env / "m/meta.parquet"), (env / "lab/leftover_live.csv").read_text()
    (env / "m/meta.parquet").unlink()
    m.assign(bfsp=np.where(m["fold"] == -2, m["bfsp"].to_numpy()[::-1], m["bfsp"])).to_parquet(env / "m/meta.parquet")
    ex.run()
    assert (env / "lab/leftover_live.csv").read_text() == was
    # and no live feature is in a winsor point, a spread or a weight
    form, X = (env / "lab/leftover_form_all_old.txt").read_text(), np.load(env / "m/X.npy")
    X[:-1, m["fold"].to_numpy() == -2] *= 7
    np.save(env / "m/X.npy", X)
    ex.run()
    again = json.loads((env / "lab/leftover_live.json").read_text())
    assert (env / "lab/leftover_form_all_old.txt").read_text() == form and again["curve"] == held["curve"] and (env / "lab/leftover_live.csv").read_text() != was
    assert np.allclose(held["curve"]["weights"], bend) and "error" not in text.split("the curve:")[1] and "correlations on the live rows" in text


def test_the_live_days_stay_shut(env, ex, monkeypatch):
    from desk import trials
    line = json.loads(trials.LEDGER.read_text())
    monkeypatch.setattr(core, "open_lab", lambda: pytest.fail("opened"))
    for lines, why in (([], "not registered"), ([line, {**line, "kind": "result"}], "read already"), ([{**line, "primary": "newer_old"}], "registered with")):
        trials.LEDGER.write_text("".join(json.dumps(x) + "\n" for x in lines))
        with pytest.raises(PermissionError, match=why):
            ex.run()


def test_the_numbers_go_on_a_price_as_they_were_fitted(env, ex, q, monkeypatch):
    """On development rows: part 2's curve and sum are leftover's own arithmetic, whatever the price's book; a runner without a number keeps the curve's price."""
    seen, fit = [], lo.fit
    monkeypatch.setattr(lo, "fit", lambda *a: seen.append((a, fit(*a))) or seen[-1][1])
    ex.run()
    (R, base, C, Z, tr), (bend, w, _, _) = seen[0]
    J, m = json.loads((env / "lab/leftover_live.json").read_text()), core.Lab(live=False).meta.iloc[R.rows[tr]].reset_index(drop=True)
    at = np.flatnonzero(m["race"] == m.groupby("race_date")["race"].transform("min"))                    # a race a day: no name twice
    x, s = lo.dot(Z, tr, w)[at], pool.starts(R.race[tr][at])
    d = pd.DataFrame({"day": m["race_date"], "market": m["race"].astype(str), "k": m["horse_name"].map(q.mm.horse_key), "bsp": m["bfsp"]}).iloc[at].reset_index(drop=True)
    d["p_mem"] = np.exp(-pool.soft(base[at], s)) * np.random.default_rng(2).uniform(2, 3, R.race.max() + 1)[R.race[tr][at]]             # any book
    N = m.iloc[at][core.KEY].assign(all_old=x, newer_old=0.0, placebo=x[::-1])
    got = q.with_sums(d.copy(), J, N)
    c = base[at] + C[at] @ bend
    soft = lambda v: pool.soft(-np.log(got[v].to_numpy()), s)  # noqa: E731
    assert np.allclose(soft("p_curve"), pool.soft(c, s), atol=1e-9) and np.allclose(soft("p_all_old"), pool.soft(c + x, s), atol=1e-9)
    assert np.allclose(got["p_newer_old"], got["p_curve"]) and np.allclose((1 / got["p_all_old"]).groupby(d["market"]).sum(), (1 / d["p_mem"]).groupby(d["market"]).sum())
    out = np.arange(len(d)) % 23 == 0
    part = q.with_sums(d.copy(), J, N[~out])
    assert np.array_equal(part.loc[out, "p_all_old"], got.loc[out, "p_curve"]) and (part["has"].to_numpy() == ~out).all()
    a, b = (np.log(z["p_all_old"] / z["p_curve"]) for z in (part, got))                                   # and its rivals stand to each other as they did
    i = np.setdiff1d(np.arange(1, len(d)), np.r_[np.flatnonzero(out), np.flatnonzero(out) + 1, s])
    assert np.allclose((a - a.shift())[i], (b - b.shift())[i])
    # a horse declared in a second race the same day: the number of the race it ran in says nothing in the other
    two = pd.concat([d, d.iloc[[0]].assign(market=d["market"].iloc[-1], day=d["day"].iloc[-1], k="ranelsewhere", bsp=np.nan)], ignore_index=True)
    more = q.with_sums(two.copy(), J, pd.concat([N, N.iloc[[0]].assign(race_date=d["day"].iloc[-1], horse_name="Ran Elsewhere", race_time="9:99", all_old=3.0)], ignore_index=True))
    assert not more["has"].iloc[-1] and more["p_all_old"].iloc[-1] == more["p_curve"].iloc[-1] and (more.loc[more["market"] == d["market"].iloc[-1], "field"] == q.FIELD[1]).all()
    assert np.allclose(more["p_all_old"].iloc[:len(d) - 30], got["p_all_old"].iloc[:len(d) - 30]) and (more["field"].iloc[:len(d) - 30] == q.FIELD[0]).all()
    # the level of a race's numbers is nothing: centred over the runners that ran or over the morning's field, the price is the same
    assert np.allclose(q.with_sums(d.copy(), J, N.assign(all_old=x + (R.race[tr][at] % 7) / 5)[~out])["p_all_old"], part["p_all_old"])
    with pytest.raises(SystemExit, match="do not join"):
        q.with_sums(d.copy(), J, N.iloc[:len(N) // 2])


def test_the_price_reading_is_the_earlier_queries_arithmetic(q, capsys):
    r, rows = np.random.default_rng(6), []
    for k, day in enumerate(pd.date_range("2026-10-29", "2026-12-21").strftime("%Y-%m-%d").repeat(3)):
        n = int(r.integers(4, 9))
        b = 1 / r.dirichlet(np.ones(n) * 2)
        rows += [(day, f"1.{k}", i, b[i], "WINNER" if i == 0 else "LOSER", i + 1.0, b[i] * np.exp(r.normal(0, .3)), b[i] * np.exp(r.normal(0, .2)), "flat", i > 0) for i in range(n)]
    d = pd.DataFrame(rows, columns=["day", "market", "sel", "bsp", "result", "placing", "p_mem", "p_x", "code", "has"]).assign(p=lambda t: t["p_mem"], p_curve=lambda t: t["p_mem"], p_placebo=lambda t: t["p_mem"],
                                                                                                                                            field=q.FIELD[0])
    ok = q.the_price(d, {"served": "p", "memory": "p_mem", "curve": "p_curve", "sum_x": "p_x", "placebo": "p_placebo"}, ["sum_x"])
    text = capsys.readouterr().out
    e = q.mas.ratio(np.abs(np.log(d["p_x"] / d["bsp"])) - np.abs(np.log(d["p_mem"] / d["bsp"])), np.ones(len(d)), d["day"])
    assert ok == {"sum_x": True} and f"sum_x less memory: error {q.iv(e)};" in text and "memory less served: error +0.0000 (+0.0000 to +0.0000)" in text
    # a curve that does all the work is not the sum's pass
    assert q.the_price(d.assign(p_curve=d["p_x"]), {"served": "p", "memory": "p_mem", "curve": "p_curve", "sum_x": "p_x", "placebo": "p_placebo"}, ["sum_x"]) == {"sum_x": False}


def test_a_day_through_the_traders_session(q, monkeypatch):
    from research.strat100 import data_b as B
    from tests.test_strat100_b_live import REPLAY_DAYS, World, written_early
    world, day = World(), REPLAY_DAYS[1]
    raw = B.type_raw(pd.DataFrame(world.raw[day]).assign(market_id=lambda d: d["market_id"].astype(str)))
    monkeypatch.setattr(q.mas, "load", lambda d: (world.toy_day(d), B.removals_of(raw), written_early(f"p/{d}")))
    monkeypatch.setattr(q, "DRAWS", 300)
    new = q.mas.prices(day)[1].assign(p_mem=lambda d: d["p"], p_x=lambda d: d["p"] * np.where(d["sel"] % 10 == 1, .7, 1.05))
    _, reads, bets, err = q.day_job((day, new, {"served": "p", "memory": "p_mem", "sum_x": "p_x"}))
    assert not err and set(bets["id"]) == {"served", "memory", "sum_x"} and len(reads) and np.array_equal(reads["served"], reads["memory"]) and (reads["sum_x"] != reads["memory"]).all()
    of = lambda a: bets.loc[bets["id"] == a, ["selection", "stake", "entry_price"]].reset_index(drop=True)  # noqa: E731
    assert of("served").equals(of("memory")) and not of("sum_x").equals(of("memory")) and q.ac.ReplayExchange is not q.mas.LevelExchange


def test_both_parts_ask_for_the_same_test(ex, q):
    assert ex.TAG == q.TAG and ex.PRIMARY in ex.SETS and q.LAST == core.LAST and q.mas.COEF == json.loads((ROOT / "data/models/miss_memory.json").read_text())["coef"]

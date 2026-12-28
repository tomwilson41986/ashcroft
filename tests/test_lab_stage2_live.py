"""stage2_live, the market blend on every feature replayed on the recorded books: the fit is stage2.walk's, the features' part is read as it was fitted, and
the lab's workflow gives the recorded books only to a file that asks, and the live days are read once. Every frame here is MADE UP: it checks code, never horses."""
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from model import race_book as rb
from research.lab import stage2 as s2

ROOT = Path(__file__).resolve().parents[1]
FILE = next((ROOT / "research/lab").glob("*/stage2_live.py"))


@pytest.fixture(scope="module")
def live():
    mp, m = pytest.MonkeyPatch(), types.ModuleType("stage2_live")
    m.__file__ = str(FILE)
    mp.setitem(sys.modules, "stage2_live", m)
    exec(compile(FILE.read_text(), str(FILE), "exec"), m.__dict__)
    yield m
    mp.undo()


def races(n=1800, seed=4):
    """Whole races over seven months: a morning price, ours, a BSP that follows both and the first of five features."""
    r = np.random.default_rng(seed)
    out = []
    for k, d in enumerate(sorted(r.choice(pd.date_range("2025-08-01", "2026-02-27").strftime("%Y-%m-%d"), n))):
        m = int(r.integers(4, 9))
        a, x = r.normal(0, 1, m), r.normal(size=(m, 5))
        out += [(d, k, *(np.exp(-v) for v in (a[i] + r.normal(0, .2), a[i] + r.normal(0, .3), a[i] + .3 * x[i, 0])), *x[i]) for i in range(m)]
    w = pd.DataFrame(out, columns=["race_date", "race", "morningwap", "gate", "bsp", *"abcde"])
    for c in ("morningwap", "gate", "bsp"):
        w[c] = np.maximum(1.01, w[c] * (1 / w[c]).groupby(w["race"]).transform("sum"))
    return w.assign(month=w["race_date"].str[:7]), w[list("abcde")].to_numpy(np.float32)


def test_the_fit_is_the_walks_own_for_the_next_month(live, monkeypatch):
    monkeypatch.setattr(s2, "WARM", 100)
    monkeypatch.setitem(s2.PARAMS, "min_data_in_leaf", 40)
    w, X = races()
    S, last = s2.shape(w, "gate"), (w["month"] == "2026-02").to_numpy()
    b = live.fit(w[~last].reset_index(drop=True), X[~last], {"learning_rate": 0.06}, 60, 20)
    for k, M, few in (("S", S, 0.5), ("A", np.column_stack([S, X]), 0.1)):
        _, f, _, _ = s2.walk(w, "gate", M, k, {"learning_rate": 0.06, "feature_fraction": few}, 60, 20, "2026-02")
        assert np.array_equal(f[last], b[k].predict(M[last], raw_score=True) if b[k] else np.zeros(last.sum())), k
    assert b["A"] is not None and np.abs(f[last]).max() > 0


def test_one_race_reads_the_shape_the_fit_had(live):
    r = np.random.default_rng(3)
    for n in (2, 5, 14):
        now, ours = np.round(1 + r.exponential(8, n), 1) + .1, 1.1 + r.exponential(8, n)
        now[-1] = now[0]                                             # two prices alike, as a book has them
        want = s2.shape(pd.DataFrame({"race": 0, "morningwap": now, "gate": ours}), "gate")
        assert np.allclose(live.one(now, ours), want, rtol=1e-6, equal_nan=True) and want.shape[1] == len(live.SHAPE)


@pytest.fixture
def trees(live, tmp_path):
    """A set of trees that backs a high first feature, another on the shape; saved as text."""
    w, X = races(700)
    S = s2.shape(w, "gate")
    y = X[:, 0] * .8 + S[:, 2]
    p, path = dict(num_leaves=7, min_data_in_leaf=20, verbosity=-1, num_threads=1, learning_rate=.2), {}
    for k, M, t in (("A", np.column_stack([S, X]), y), ("S", S, S[:, 2])):
        path[k] = str(tmp_path / f"{k}.txt")
        lgb.train(p, lgb.Dataset(M, label=t), 40).save_model(path[k])
    return path


def test_a_runner_without_features_is_read_not_refused(live, trees, monkeypatch):
    monkeypatch.setattr(live, "CUR", {"facts": {1: np.array([2, 0, 0, 0, 0], np.float32), 2: np.zeros(5, np.float32)}, "level": False, **{k: lgb.Booster(model_file=p) for k, p in trees.items()}})
    monkeypatch.setitem(live.sf.CUR, "sel", [1, 2, 3])
    now, ours = np.array([3.0, 4.0, 2.6]), np.array([3.2, 3.6, 2.7])
    v = live.g(now, ours)
    S = live.one(now, ours)
    x = np.column_stack([S, np.array([[2, 0, 0, 0, 0], np.zeros(5), np.full(5, np.nan)], np.float32)])
    assert np.array_equal(v, live.CUR["A"].predict(x, raw_score=True) - live.CUR["S"].predict(S, raw_score=True)) and v[0] > v[1] + .5
    live.CUR["level"] = True
    q0, u = (1 / now) / (1 / now).sum(), live.g(now, ours)
    q = live.sf.renorm(np.log(q0) + u)
    assert np.array_equal(u[:2], v[:2]) and np.isclose(q[2], q0[2])        # its own share stays where the market has it
    live.CUR["facts"] = {}
    assert np.array_equal(live.g(now, ours), np.zeros(3))


def test_a_day_through_the_traders_session(live, trees, monkeypatch):
    from research.strat100 import data_b as B
    from tests.test_strat100_b_live import REPLAY_DAYS, World, written_early
    world, day = World(), REPLAY_DAYS[1]
    raw = B.type_raw(pd.DataFrame(world.raw[day]).assign(market_id=lambda d: d["market_id"].astype(str)))
    load = lambda d: (world.toy_day(d), B.removals_of(raw), written_early(f"p/{d}"))  # noqa: E731
    monkeypatch.setattr(live.ss, "load", load)
    monkeypatch.setattr(live, "DRAWS", 300)
    new = live.ss.prices(day)[1].assign(p_mem=lambda d: d["p"] * 1.02, at=lambda d: np.where(d["sel"] % 10 == 5, -1, 0))
    ladder = ["stake", "entry_price", "selection", "edge"]
    X = np.zeros((len(new), 5), np.float32)
    X[:, 0] = np.where(new["sel"] % 10 == 1, 2.0, -1.0)                      # the second runner of each race is the one the features like
    d, rows, bets, err = live.day_job((day, new, X, trees))
    assert not err and d == day and set(bets["id"]) - {"layer_placebo"} == {"served_all", "layer_all", "layer"}      # dealt, they back nothing on this day
    assert [r[2] for r in rows].count("08:00") == 2 and all(r[4] == 1 for r in rows) and np.isfinite([r[8:] for r in rows]).all()
    liked = lambda a: (lambda b: b.loc[b["selection"].astype(int) % 10 == 1, "stake"].sum() / b["stake"].sum())(bets[bets["id"] == a])  # noqa: E731
    assert liked("layer_all") > liked("layer") and liked("served_all") > liked("layer")
    # the layer is the trader's own rule on the memory's price, and everything patched is put back
    assert rb.race_expected_clv is live.ss.ORIG and live.ac.ReplayExchange is not live.ss.LevelExchange
    D, rem, written = load(day)
    D.preds["predicted_bfsp"] = D.preds["selection_id"].astype(int).map(new.set_index("sel")["p_mem"])
    monkeypatch.setattr(live.ac, "ReplayExchange", live.ss.LevelExchange)
    own = B.replay_day(D, {"layer": {}}, 300, removals=rem, t_start=written)
    b = bets[bets["id"] == "layer"]
    assert len(own) and b[ladder].reset_index(drop=True).equals(own[ladder])
    # and g is all that layer_all adds: with no runner's features known it is the layer, bet for bet; a row of NaN is not (the forecast's layer_nan)
    _, rows, bets, _ = live.day_job((day, new.assign(at=-1), X, trees))
    for a in ("layer_all", "layer_placebo"):
        assert bets.loc[bets["id"] == a, ladder].reset_index(drop=True).equals(own[ladder]), a
    r = pd.DataFrame(rows).iloc[:, 8:].to_numpy()                            # served, served_all, layer, layer_all, layer_placebo, layer_nan
    assert np.allclose(r[:, [1, 3, 4]], r[:, [0, 2, 2]], atol=1e-12) and np.abs(r[:, 5] - r[:, 2]).min() > 1e-6


def test_a_join_that_fails_stops_before_a_day_is_read(live):
    n = 40
    m = pd.DataFrame({"race_date": "2026-11-03", "horse_name": [f"Horse {chr(97 + i // 20)}{chr(97 + i % 20)}" for i in range(n)], "bfsp": np.linspace(2, 40, n)})
    lab = types.SimpleNamespace(meta=m, race=np.arange(n) // 10, live_rows=lambda: (np.array([], int), np.arange(n)))
    d = pd.DataFrame({"day": m["race_date"], "market": (np.arange(n) // 10).astype(str), "k": m["horse_name"].map(live.ss.mm.horse_key), "bsp": m["bfsp"]})
    assert np.array_equal(live.live_rows(lab, d.iloc[::-1].reset_index(drop=True)), np.arange(n)[::-1])
    for bad in (d.assign(k=d["k"].where(np.arange(n) > 4, "nobody")), d.assign(bsp=d["bsp"] * 1.1)):
        with pytest.raises(ValueError, match="do not join"):
            live.live_rows(lab, bad)


def test_a_rider_changed_since_the_morning_is_found(live, monkeypatch):
    d = pd.DataFrame({"day": ["2026-11-03"] * 4 + ["2026-11-04"], "k": list("abcde")})
    monkeypatch.setattr(live.ss, "results", lambda a, b: pd.DataFrame({"day": ["2026-11-03"] * 3 + ["2026-11-04"], "k": list("abce"), "jockey_name": ["A Rider(5)", "B Rider", "C Rider", "E Rider"]}))
    monkeypatch.setattr(live.data_b, "_ls", lambda p: [f"{p}1200.csv", f"{p}0300.csv"] if "11-03" in p else [])
    card = {"0300": ["A Rider (5)", "Z Rider", "C Rider", "D Rider"], "1200": ["A Rider", "B Rider", "C Rider", "D Rider"]}
    monkeypatch.setattr(live.data_b, "_csv", lambda k, **_: pd.DataFrame({"horse_name": list("ABCD"), "jockey_name": card[k[-8:-4]]}))
    assert live.riders_kept(d).tolist() == [True, False, True, False, False]           # b's rider changed, d did not run, e's day has no card


def test_only_a_file_that_asks_gets_the_recorded_books(tmp_path):
    import yaml
    y = yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text())
    code = re.search(r"<<'PY'[^\n]*\n(.*?)\nPY", next(s for s in y["jobs"]["matrix"]["steps"] if s.get("id") == "exps")["run"], re.S)[1]
    (tmp_path / "research/lab/exp").mkdir(parents=True)
    for n, t in (("plain", '"""x needs: books"""\nx = "# needs: books"\n'), ("folds", "# folds: 0 1\n# needs: books\n"), ("asks", FILE.read_text())):
        (tmp_path / f"research/lab/exp/{n}.py").write_text(t)
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True, env={"PATH": os.environ["PATH"]}).stdout
    assert {j["name"]: j.get("books") for j in json.loads(out.splitlines()[0].removeprefix("exps="))} == {"plain": None, "folds_f0": True, "folds_f1": True, "asks": True}
    assert all(f"\n# {x}\n" in FILE.read_text() for x in ("needs: db", "needs: books", "live: yes"))
    steps = y["jobs"]["experiment"]["steps"]
    env = next(s for s in steps if s.get("name", "").startswith("Run "))["env"]
    assert all(env[k].startswith("${{ matrix.exp.books && ") and env[k].endswith(" || '' }}") for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "PRED_BUCKET", "PRED_REGION"))
    for s in steps:
        for k, v in (s.get("env") or {}).items():
            if "secrets." in v and k != "GITHUB_TOKEN":
                assert "fetch-db" in s.get("uses", "") or v.startswith("${{ matrix.exp.books && secrets."), (s.get("name"), k)


def test_the_live_days_are_read_once_and_only_when_registered(live, tmp_path, monkeypatch):
    f = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(live.sf.trials, "LEDGER", f)
    line = lambda kind, tag=live.LEDGER_TAG: json.dumps({"when": "2026-12-24T22:45Z", "kind": kind, "tag": tag, "sport": "horse_racing", "n_rules": 2}) + "\n"  # noqa: E731
    f.write_text(line("preregistration", "another"))
    with pytest.raises(SystemExit, match="not registered"):
        live.registered()
    f.write_text(line("preregistration"))
    live.registered()
    f.write_text(line("preregistration") + line("result"))
    with pytest.raises(SystemExit, match="read already"):
        live.registered()


def test_a_spawned_worker_does_not_start_the_experiment_again(tmp_path):
    """The days run in spawned processes, which import the file they were started from: only the first may run it."""
    f = tmp_path / "stage2_live.py"
    s = FILE.read_text().replace("core.main(run)", "core.main(small)").replace('if __name__ ==', """def small():
    x = pd.DataFrame({"day": ["2026-12-20", "2026-12-21"], "market": "1.1", "sel": 1, "at": 0, "p": 2.0, "p_mem": 2.0})
    print(replay(x, np.zeros((2, 5), np.float32), {}, list(x["day"])))


if __name__ ==""")
    f.write_text(s)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")} | {"PYTHONPATH": str(ROOT), "AWS_EC2_METADATA_DISABLED": "true", "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
                                                                              "AWS_CONFIG_FILE": "/dev/null", "OMP_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-W", "ignore", str(f)], cwd=ROOT, capture_output=True, text=True, env=env, timeout=110)
    assert r.returncode == 0 and r.stdout.count("no data found") == 2 and r.stdout.count("peak memory") == 1, r.stdout[-2000:] + r.stderr[-1000:]

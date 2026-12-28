"""The candidate (research/lab/candidate.py) and its three files: a job a fold in the workflow, a fit that sees nothing of the days it prices, weights that new days
cannot move, and live days that stay shut until the file is frozen and registered. Every frame here is MADE UP: it checks code, never horses."""
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_lab import ROOT, made_up  # noqa: E402

from research.lab import build, candidate as cand, core, pool, race_trees as rt  # noqa: E402

SMALL = dict(rate=0.2, rounds=25, bins=31, params={"num_leaves": 7, "min_child_samples": 20})
#: the tests' own candidate: the one in the repository is the night's to change
C0 = {"tag": "lab-t", "frozen": False, "pool": "pos", "layer": "memory", "last": None, "runs": [],
      "members": [{"name": "main", "prices": "final_long", "twin": "fxhm_stn", **SMALL}, {"name": "rx", "loss": "ce", "kl": 1.0, "out": list(build.NEWER), "prices": "fxhm_rx16_stn", "twin": "fxhm_rx16_stn", **SMALL}],
      "half_years": {"control": {"loss": "hub", "prices": "tree_hub", **SMALL}, "winner": {"prices": "tree_race", **SMALL}, "ce": {"loss": "ce", "prices": "race_ce", **SMALL}}}


def where(name):
    """An experiment's file, waiting, running or done."""
    return next(f for d in ("next", "exp", "done") if (f := ROOT / f"research/lab/{d}/{name}.py").exists())


def exp(name):
    s = importlib.util.spec_from_file_location(name, where(name))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A lab of ten made-up features, one a new block and one the engine's, with a candidate whose fold prices lie as fetch_lab.sh leaves them."""
    d = tmp_path_factory.mktemp("cand")
    f = made_up(3600, seed=11, first="2022-01-01")
    f["race_date"] = f["race_date"].dt.strftime("%Y-%m-%d")
    r, x = np.random.default_rng(5), f[core.KEY].assign(id=np.arange(len(f)))
    b = pd.DataFrame({"race_results_id": x["id"], "market_type": "win", "morningwap": np.maximum(1.03, f["bfsp"] * np.exp(r.normal(0, .2, len(f)))), "morning_vol": 500.0, "bsp": f["bfsp"]})
    with sqlite3.connect(d / "x.db") as c:
        x.to_sql("race_results", c, index=False)
        b.to_sql("betfair_prices", c, index=False)
    meta, plan = build.make_meta(f, build.lab_rows(f), str(d / "x.db"))
    meta.to_parquet(d / "meta.parquet")
    lb, n = np.log(meta["bfsp"].to_numpy()), len(meta)
    names = {"a": "engine", **{f"x_{g}": g for g in build.NEWER}}
    np.save(d / "X.npy", np.stack([-lb + r.normal(0, .8, n) for _ in names]).astype(np.float32))
    (d / "names.json").write_text(json.dumps({"names": list(names), "groups": names, "cats": {}, "folds": plan}))
    m = meta[meta["fold"] >= 0]
    price = lambda i, sd: np.maximum(1.01, m["bfsp"] * np.exp(np.random.default_rng(i).normal(0, sd, len(m))))  # noqa: E731
    (d / "oos").mkdir()
    for i, t in enumerate(("gate_fxhm", "cx2", "fxhm_stn", "fxhm_rx16_stn")):
        m[core.KEY].assign(predicted_bfsp=price(i, .4), won=m["won"]).to_csv(d / "oos" / f"oos_{t}.csv", index=False)
    for i, (t, sd) in enumerate((("final_long", .3), ("tree_hub", .4), ("tree_race", .3), ("tree_race_lin", 9.), ("race_ce", .4))):
        for k in range(5) if t == "final_long" else [None]:
            art = d / "got" / (f"lab-{t}" + ("" if k is None else f"_f{k}")) / "lab"
            art.mkdir(parents=True)
            o = m[core.KEY].assign(predicted_bfsp=price(10 + i, sd))
            o[m["fold"].eq(k) if k is not None else slice(None)].to_csv(art / f"{t}{'' if k is None else f'_f{k}'}.csv", index=False)
    return d


@pytest.fixture
def env(made, monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_BASE_DIR", str(made / "oos"))
    monkeypatch.setenv("LAB_PRICES", str(made / "got"))
    monkeypatch.setenv("LAB_OUT", str(tmp_path / "lab"))
    monkeypatch.setenv("LAB_DIR", str(made))
    for k in ("LAB_LIVE", "LAB_FOLD", "GITHUB_RUN_ID"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / "candidate.json"
    f.write_text(json.dumps(C0))
    monkeypatch.setattr(cand, "FILE", f)
    monkeypatch.setattr(cand, "LEDGER", tmp_path / "ledger.jsonl")
    cand.LEDGER.write_text("")
    return tmp_path


def test_a_fit_sees_its_own_columns_and_no_result_of_the_days_it_prices(env, monkeypatch):
    lab = core.Lab()
    k, tr, te = lab.folds()[2]
    seen = []
    monkeypatch.setitem(cand.EXTRAS, "spy", "spy:columns")
    monkeypatch.setitem(sys.modules, "spy", type(sys)("spy"))
    sys.modules["spy"].columns = lambda v, k, rows, n: seen.append((list(v.names), np.isfinite(v.y[rows[:n]]).all(), np.isnan(v.y[rows[n:]]).all())) or {"z": np.zeros(len(rows))}
    m = cand.twin({**cand.load()["members"][0], "extras": ["spy"]})
    u = cand.fit_member(lab, m, tr, te, "x", blind=True)
    assert seen == [(["a"], True, True)] and np.isfinite(lab.y).all() and len(lab.names) == 10
    y = lab.y.copy()
    lab.y = np.where(np.isin(np.arange(lab.n), tr), lab.y, -3.0)              # any other result than a training one is changed: no price moves
    assert np.array_equal(u, cand.fit_member(lab, m, tr, te, "x"))
    lab.y = y
    one = rt.fit(lab, "t", folds=(k,), groups_out=build.NEWER, params={**SMALL["params"], "seed": 42}, rate=.2, rounds=25, bins=31, report=False)[0][1]
    assert np.allclose(u, core.Lab.race_softmax(lab, one, te))                # it is race_trees.fit, not a second recipe
    with pytest.raises(ValueError, match="30 at least"):
        cand.fit_member(lab, m, np.r_[tr, te[:5]], te[5:], "x")


def test_a_clock_cuts_a_fit_and_says_so(env, monkeypatch, capsys):
    lab = core.Lab()
    k, tr, te = lab.folds()[0]
    monkeypatch.setattr(rt.ln, "T0", rt.time.time() - 60 * cand.STOP)
    u = cand.fit_member(lab, {**cand.load()["members"][0], "rounds": 5000}, tr, te, k)
    text = capsys.readouterr().out
    assert np.isfinite(u).all() and "s a round: 5,000 rounds at rate 0.200" in text and "NOT THE RULE: the clock stopped the fit at 1 of 5,000" in text


def test_the_repositorys_candidate_loads():
    c, x = cand.load(), exp("live_once")
    B = x.boosters(c)
    jobs = x.deal(B)
    assert c["tag"].startswith("lab-") and (not c["frozen"] or set(c["numbers"]) == {"candidate", "twin"}) and sorted(sum(jobs.values(), [])) == sorted(B) and jobs["a"]
    assert set(c["half_years"]) == {"control", "winner", "ce"} and all(set(m["out"]) <= set(build.BLOCKS) | {"engine"} for m in B.values())


def test_the_twin_and_the_shared_member(env):
    S = cand.sides(cand.load())
    assert [m["name"] for m in S["candidate"]] == ["main", "rx"] and [m["name"] for m in S["twin"]] == ["twin_main", "rx"]
    assert set(build.NEWER) <= set(S["twin"][0]["out"]) and S["twin"][0]["rounds"] == S["candidate"][0]["rounds"]


def test_new_days_move_no_weight(env):
    c = cand.load()
    lab = core.Lab(live=True)
    new, U = lab.fold == -2, {}
    for m in c["members"]:
        U[m["name"]] = np.where(new, lab.y + np.random.default_rng(3).normal(0, .3, lab.n), np.nan)
    rows, fold, g = cand.on_new(lab, c, c["members"], new, U)
    lab.meta["bfsp"] = np.where(new, lab.meta["bfsp"].to_numpy()[::-1], lab.meta["bfsp"])          # other results on the new days
    lab.y = core.Lab.race_softmax(lab, -np.log(lab.meta["bfsp"].to_numpy()))
    _, _, h = cand.on_new(lab, c, c["members"], new, U)
    n = fold == cand.NEW
    assert n.any() and np.array_equal(g["w"]["pool"][5], h["w"]["pool"][5]) and np.array_equal(g["w"]["curve"][5], h["w"]["curve"][5])
    assert np.array_equal(g["raw"], h["raw"]) and np.array_equal(g["layered"][~n], h["layered"][~n]) and not np.array_equal(g["layered"][n], h["layered"][n])
    assert (g["w"]["pool"][5] >= 0).all()


def test_the_live_days_stay_shut_until_frozen_and_registered(env, capsys):
    lab = core.Lab()
    with pytest.raises(PermissionError, match="not frozen"):
        cand.frozen()
    line = json.loads(cand.freeze(lab))
    num = json.loads(cand.FILE.read_text())["numbers"]
    assert cand.load()["coef"].keys() >= {"own", "riv"} and len(num["candidate"]["pool"]) == 6 and len(num["twin"]["curve"]) == 3 and num["twin"]["from"] == ["fxhm_stn", "fxhm_rx16_stn"] and num["candidate"]["last"] < core.HOLDOUT
    with pytest.raises(PermissionError, match="no registration"):
        cand.frozen()
    reg = {"when": "2026-12-25T04:00Z", "kind": "preregistration", "tag": "lab-t", "question": "q", "design": "d"}
    put = lambda *ls: cand.LEDGER.write_text("".join(json.dumps(x) + "\n" for x in ls))  # noqa: E731
    put(reg)
    with pytest.raises(PermissionError, match="not there"):
        cand.frozen()
    put(reg, line)
    assert cand.frozen()["frozen"] is True
    from desk import trials
    assert trials.check(cand.LEDGER.read_text(), "") == []
    put(reg, line, {**reg, "kind": "result"})
    with pytest.raises(PermissionError, match="once"):
        cand.frozen()
    put(reg, line)
    cand.FILE.write_text(cand.FILE.read_text().replace('"lag"', "") + " ")          # one character is another candidate
    with pytest.raises(PermissionError, match="stay shut"):
        exp("live_once").run()


def test_live_once_reads_the_frozen_candidate(env, capsys, monkeypatch):
    x = exp("live_once")
    cand.LEDGER.write_text(json.dumps({"kind": "preregistration", "tag": "lab-t"}) + "\n" + cand.freeze(core.Lab()) + "\n")
    with pytest.raises(PermissionError, match="LAB_LIVE"):
        x.run()
    monkeypatch.setenv("LAB_LIVE", "1")
    capsys.readouterr()
    x.run()
    text = capsys.readouterr().out
    fits, reading = text.split("live_once_c.csv")
    assert "error by rounds" in fits and not re.search(r"error by rounds: 0:0", fits) and "0:nan" in fits           # a fit prints no error of those days
    out = json.loads((env / "lab" / "live_once.json").read_text())
    assert out["runners"] == int((core.Lab().fold == -2).sum()) and "READING" in reading and set(out["money"]) == {"candidate", "twin", "less"}, text[-3000:]
    differ = [float(v) for v in re.findall(r"differ by (\S+) at most", reading)]
    assert len(differ) == 6 and max(differ[:4]) < 1e-6 < max(differ[4:]) and set(out["less"]) == {"twin", "twin at the candidate's"}
    monkeypatch.setattr(cand.rt.ln, "T0", cand.time.time() - 60 * cand.STOP)                           # a booster the clock cuts is not read on those days
    (env / "lab" / "live_once.json").unlink()
    with pytest.raises(TimeoutError, match="whole"):
        x.run()
    assert not (env / "lab" / "live_once.json").exists()


def test_the_longest_job_reads():
    x, m = exp("live_once"), {"seeds": [42], "params": {}}
    assert x.deal({"a": {**m, "rounds": 10}, "b": {**m, "rounds": 90}, "c": {**m, "rounds": 20}, "d": {**m, "rounds": 15}}) == {"a": ["b"], "b": ["d", "a"], "c": ["c"]}


def test_folds_2024_and_the_pool_read(env, capsys):
    exp("folds_2024").run(core.Lab())
    text = capsys.readouterr().out
    assert text.count("of the gain on the folds") + text.count("no gain on the folds") == 3 and "July to December 2024" in text
    o = pd.read_csv(env / "lab" / "folds_2024_h1.csv")
    assert list(o.columns) == core.KEY + ["control", "winner", "ce"] and o["race_date"].between("2024-01-01", "2024-06-30").all()
    assert "2023-11-30" >= max(re.findall(r"to (2023-\d\d-\d\d), prices 2024", text))
    got = cand.pooled(core.Lab(), cand.load())
    assert "candidate less equal weights" in capsys.readouterr().out and len(got["rows"]) == int((core.Lab().fold >= 0).sum())
    d = cand.duel(core.Lab(), cand.load(), "final_long", "tree_hub")
    assert cand.passes(d) and not cand.passes({**d, "ce": (1, .5, 2)}) and not cand.passes({**d, "error": (-.0006, -.0007, -.0005)})
    # tree_race_lin's file is not tree_race's
    assert np.nanmean(np.abs(cand.price(core.Lab(), "tree_race") - core.Lab().y)) < .4


def test_the_pool_run_writes_the_frozen_file_and_the_ledgers_line(env, capsys, monkeypatch):
    monkeypatch.chdir(env)
    lab, told = core.Lab(), []
    monkeypatch.setattr(lab, "report", lambda tag, u, **k: told.append(tag))
    exp("cand_pool").run(lab)
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert told == ["final_long"] and line["candidate_sha256"] == cand.sha("out/candidate.json") and cand.load("out/candidate.json")["frozen"] and not cand.load()["frozen"]


def test_a_job_a_fold(tmp_path):
    """The workflow's own list step and run step on made-up experiments."""
    import yaml
    steps = {s.get("id") or s["name"].split()[0]: s for j in yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text())["jobs"].values() for s in j["steps"] if "run" in s}
    e = tmp_path / "research/lab/exp"
    e.mkdir(parents=True)
    say = "import os\nprint('RAN', os.environ.get('LAB_FOLD'), os.environ.get('LAB_LIVE'))\n"
    (e / "one.py").write_text('"""x"""\n' + say)
    (e / "two.py").write_text('"""x"""\n# parts: h1 h2\n# live: yes\n' + say)
    (e / "bad.py").write_text('"""x"""\n# parts: h1 $(id)\n' + say)
    (e / "tri.py").write_text('"""x"""\n# folds: 0 3\n' + say)
    (tmp_path / "o").write_text("")
    sh = lambda s, **k: subprocess.run(["bash", "-c", s], cwd=tmp_path, capture_output=True, text=True, timeout=60, env={**os.environ, "GITHUB_OUTPUT": str(tmp_path / "o"), **k})  # noqa: E731
    sh(steps["exps"]["run"])
    exps, coll = (x.split("=", 1)[1] for x in (tmp_path / "o").read_text().splitlines())
    jobs = {j["name"]: j for j in json.loads(exps)}
    assert {n: j["fold"] for n, j in jobs.items()} == {"bad": "", "one": "", "tri_f0": "0", "tri_f3": "3", "two_h1": "h1", "two_h2": "h2"} and coll == "true"
    (e / "tri.py").unlink()
    (tmp_path / "o").write_text("")
    sh(steps["exps"]["run"])
    assert "collect=false" in (tmp_path / "o").read_text()                     # parts are not folds: nothing to put together
    run = steps["Run"]["run"].replace("sleep 300", "sleep 1")
    for name, want in (("one", "RAN  \n"), ("tri_f3", None), ("two_h2", "RAN h2 1\n")):
        j = jobs[name]
        r = sh(run, TAG=j["tag"], NAME=name, LAB_FOLD=j["fold"], LAB_LIVE="")
        assert (r.returncode == 0) == (want is not None) and (want is None or (tmp_path / f"out/{name}.txt").read_text() == want)


def test_the_files_name_their_folds():
    for n, line in (("final_long", "# folds: 0 1 2 3 4"), ("folds_2024", "# parts: h1 h2"), ("live_once", "# parts: a b c")):
        assert f"\n{line}\n" in where(n).read_text()
    # the days that are read once are opened by these files, each for its own registered question: live_once, which asks for the frozen candidate first,
    # live_prices, live_prices_plain and live_prices_sum, which take their results away before they fit and read nothing, candidate_replay and blend_replay (the candidate and the blends on the recorded books), cand_card (the card against the table on five days
    # already read), cand_fit (the boosters kept for days to come, which scores nothing), card_names (a lost race name on five such days), and
    # stage2_live (the market blend on the recorded books, tests/test_lab_stage2_live.py) and leftover_export (the sum on what our price leaves,
    # tests/test_lab_leftover_live.py), which ask for their lines in the ledger, as place_lays_attack_1225 (the place lays on days they have not seen,
    # tests/test_lab_place_lays_attack.py) does before its one part that opens them
    opened = sorted(f.name for f in (ROOT / "research/lab").glob("*/*.py") if re.search(r"^# *live: *yes *$", f.read_text(), re.M))
    assert opened == ["blend_replay.py", "cand_card.py", "cand_fit.py", "candidate_replay.py", "card_names.py", "leftover_export.py", "live_once.py", "live_prices.py", "live_prices_plain.py", "live_prices_sum.py",
                      "place_lays_attack_1225.py", "stage2_live.py"]


def test_a_prices_file_is_its_jobs_own_and_the_last_run_of_a_job_counts(env, monkeypatch):
    import io
    import zipfile

    from research.strat100 import data_a as da

    def art(**f):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n, v in f.items():
                z.writestr(f"lab/{n}.csv", f"race_date,track,race_time,horse_name,predicted_bfsp\n2024-01-01,a,1.00,h,{v}\n")
        return zipfile.ZipFile(io.BytesIO(b.getvalue()))
    monkeypatch.delenv("LAB_PRICES")
    # GitHub lists the newest first; a second file of the experiment (its blend) is not its price
    monkeypatch.setattr(da, "_artifact_zips", lambda run, prefix, cache: [("lab-t_a", art(t_a=3.0, t_a_l1=9.0)), ("lab-t_a", art()), ("lab-t_lin", art(t_lin=8.0)), ("lab-t", art(t=2.0, t_x=9.0))])
    got = cand.files("t", [1])
    assert {n: [float(f["predicted_bfsp"].iloc[0]) for f in fs] for n, fs in got.items()} == {"lab-t_a": [3.0], "lab-t": [2.0]}


def test_the_twins_layers_are_not_shown_the_new_blocks(env, monkeypatch):
    lab, seen = core.Lab(), []
    monkeypatch.setitem(sys.modules, "spy", type(sys)("spy"))
    sys.modules["spy"].last = lambda v, rows, u, learn, score_: seen.append(tuple(v.names)) or u[score_]
    cand.FILE.write_text(json.dumps({**C0, "last": "spy:last"}))
    cand.freeze(lab)
    assert set(seen) == {tuple(lab.names), ("a",)}

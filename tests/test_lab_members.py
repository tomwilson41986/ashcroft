"""The lab's heavy member fits (research/lab/members.py), a fold a job, and the reading of the fold files. Every frame here is MADE UP: it checks
code, never horses."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.bfsp_model import RaceIndex, race_xent_objective
from research.lab import collect, core, members
from tests.test_lab import ROOT, folder  # noqa: F401 - the made-up lab folder

SMALL = {"num_leaves": 7, "min_child_samples": 20}


@pytest.fixture(scope="module")
def typed(folder, tmp_path_factory):                                          # noqa: F811
    """The made-up lab with the race type's code beside its three features."""
    d, to = folder[0], tmp_path_factory.mktemp("typed")
    meta, info, x = pd.read_parquet(d / "meta.parquet"), json.loads((d / "names.json").read_text()), np.load(d / "X.npy")
    levels = ["Handicap", "Handicap Hurdle", "Hurdle", "Non-Handicap"]
    kind = np.where(meta["code"] == "hurdle", 1 + meta["race"] % 2, 3 * (meta["race"] % 2))
    np.save(to / "X.npy", np.vstack([x, kind[None]]).astype(np.float32))
    meta.to_parquet(to / "meta.parquet")
    info["names"].append("race_type_cat")
    info["groups"]["race_type_cat"], info["cats"]["race_type_cat"] = "class_move", levels
    (to / "names.json").write_text(json.dumps(info))
    return to, np.isin(kind, (0, 1)), d / "oos"


@pytest.fixture
def lab(typed, monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_BASE_DIR", str(typed[2]))
    monkeypatch.setenv("LAB_OUT", str(tmp_path / "lab"))
    for v in ("LAB_LIVE", "LAB_FOLD", "LAB_MINUTES"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(members, "PARAMS", {**members.PARAMS, **SMALL})
    monkeypatch.setattr(members, "EVERY", 20)
    monkeypatch.setattr(members, "T0", members.time.time())
    return core.Lab(typed[0])


def races(seed=1, sizes=(3, 6, 1, 4)):
    r = np.random.default_rng(seed)
    race = np.repeat(np.arange(len(sizes)) * 3 % 7, sizes)
    return race, np.concatenate([np.log(r.dirichlet(np.ones(n))) for n in sizes]), r.normal(size=len(race))


def test_the_objectives_have_the_gradients_they_say():
    race, y, f = races()
    by, e = members.ByRace(race), np.eye(len(race)) * 1e-5
    value = lambda x: .5 * sum(((x - y)[race == g] - (x - y)[race == g].mean()) @ ((x - y)[race == g] - (x - y)[race == g].mean()) for g in np.unique(race))  # noqa: E731
    g, h = members.race_rel(y, by)(f)
    assert np.allclose(g, [(value(f + d) - value(f - d)) / 2e-5 for d in e], atol=1e-7) and (h == 1).all()
    assert np.allclose(members.race_rel(y, by)(f + np.repeat([5., -2, 1, 9], by.size))[0], g)         # a race's level is free
    curve = [(value(f + 100 * d) - 2 * value(f) + value(f - 100 * d)) / 1e-6 for d in e]
    assert np.allclose(curve, 1 - 1 / np.repeat(by.size, by.size), atol=1e-6)                         # so 1 bounds it
    p = np.exp(y)
    ce = lambda s: -sum(p[race == g] @ (-s[race == g] - np.log(np.exp(-s[race == g]).sum())) for g in np.unique(race))  # noqa: E731
    g, h = members.race_xent(p, by)(f)
    assert np.allclose(g, [(ce(f + d) - ce(f - d)) / 2e-5 for d in e], atol=1e-7) and (h > 0).all()

    class Ds:                                                                 # the served objective itself, on the same rows
        race_index, get_label, get_weight = RaceIndex(race), staticmethod(lambda: p), staticmethod(lambda: None)
    g2, h2 = race_xent_objective(f, Ds)
    assert np.allclose(g, g2, atol=1e-14) and np.allclose(h, h2, atol=1e-14)
    with pytest.raises(ValueError):
        members.ByRace(np.array([1, 2, 1]))


def test_the_settings_are_the_served_recipes_halved():
    served = {v["name"]: v["args"].split() for v in json.loads((ROOT / "research/next/iter139.json").read_text())["variants"]}
    from model.bfsp_model import DEFAULT_PARAMS, build_target, invert_target, parse_param_overrides
    for kind, name in (("logit", "all_stn"), ("rx", "all_rx16_stn")):
        a = served[name]
        p = {**DEFAULT_PARAMS, **parse_param_overrides([a[i + 1] for i, x in enumerate(a) if x == "--param"]), "learning_rate": 2 * float(a[a.index("--learning-rate") + 1])}
        assert {**p, "objective": 0} == {**members.PARAMS, "objective": 0} and members.ROUNDS[kind] * 2 == int(a[a.index("--num-boost-round") + 1])
    race, y, f = races()
    d = pd.DataFrame({"raceid": race, "bfsp": np.exp(-y) * 1.02})
    for kind, target in (("logit", "logit_norm_prob"), ("rx", "race_xent")):
        label, _, back = members.recipe(kind, y, members.ByRace(race))
        assert np.allclose(label, build_target(d, target))
        price = invert_target(f, d, target)
        assert np.allclose(np.diff(back(f) + np.log(price)), 0)               # the served price up to a constant


def test_a_member_never_sees_the_scored_rows(lab, monkeypatch):
    k, tr, te = lab.folds()[2]
    seen, sets = [], []
    monkeypatch.setattr(lab, "X", lambda rows, names=None, fold=None, X=lab.X: seen.append(np.asarray(rows)) or X(rows, names, fold))
    monkeypatch.setattr(members.lgb, "Dataset", lambda x, D=members.lgb.Dataset, **a: sets.append((len(x), np.asarray(a["label"]))) or D(x, **a))
    far = members.time.time() + 600
    out = {m: members.fit(lab, m, tr, te, lab.names, k, 40, far) for m in ("logit", "rel", "rx")}
    assert np.array_equal(seen[0], tr) and np.array_equal(seen[1], te) and lab.meta["race_date"].iloc[tr].max() < lab.meta["race_date"].iloc[te].min()
    assert all(n == len(tr) == len(y) for n, y in sets)
    lb = np.log(lab.meta["bfsp"].to_numpy()[te])
    for m, u in out.items():
        assert np.isfinite(u).all() and np.abs(u + lb).mean() < np.abs(lab.race_softmax(np.zeros(len(te)), te) + lb).mean(), m
    # other prices on the scored rows and after them, and other features there: the same booster, so the same price from the same features
    y0 = lab.y
    lab.y = np.where(np.arange(lab.n) >= te.min(), np.roll(lab.y, 3), lab.y)
    assert np.array_equal(members.fit(lab, "rel", tr, te, lab.names, k, 40, far), out["rel"])
    lab.y = y0
    with pytest.raises(ValueError):
        members.fit(lab, "rel", np.r_[tr, te[:5]], te, lab.names, k, 40, far)


def test_the_error_printed_and_the_clock(lab, capsys):
    k, tr, te = lab.folds()[0]
    u = members.fit(lab, "logit", tr, te, lab.names, k, 40, members.time.time() + 600)
    text = capsys.readouterr().out
    said = re.findall(r"(\d+) rounds, .* error ([\d.]+)", text)
    assert [int(i) for i, _ in said] == [20, 40] and float(said[-1][1]) == pytest.approx(np.abs(u + np.log(lab.meta["bfsp"].to_numpy()[te])).mean(), abs=1e-5)
    import lightgbm as lgb                                                    # the sum of the parts is the booster's own forecast
    label, obj, back = members.recipe("logit", lab.y[tr], members.ByRace(lab.race[tr]))
    b = lgb.train({**members.PARAMS, "objective": obj, "metric": "None"}, lgb.Dataset(lab.X(tr, fold=k), label=label), 40)
    assert np.allclose(lab.race_softmax(back(b.predict(lab.X(te, fold=k))), te), u)
    short = members.fit(lab, "logit", tr, te, lab.names, k, 40, 0.0)
    assert "NOT THE RULE: stopped by the clock at 1 of 40" in capsys.readouterr().out and np.isfinite(short).all()


def test_specialists_price_their_own_races(lab, typed, monkeypatch):
    h = members.handicap(lab)
    assert np.array_equal(h, typed[1][:lab.n]) and 0 < h.mean() < 1
    calls, one = [], members.fit
    monkeypatch.setattr(members, "fit", lambda lab, kind, tr, te, *a: calls.append((tr, te)) or one(lab, kind, tr, te, *a))
    monkeypatch.setattr(lab, "report", lambda *a, **k: None)
    monkeypatch.setenv("LAB_FOLD", "3")
    u = members.run(lab, "own", "rel", split=True, rounds=20)
    _, tr, te = lab.folds()[3]
    (a, b), (c, d) = calls
    assert h[a].all() and h[b].all() and not h[c].any() and not h[d].any()
    assert np.array_equal(np.sort(np.r_[a, c]), tr) and np.array_equal(np.sort(np.r_[b, d]), te)
    assert np.array_equal(np.flatnonzero(np.isfinite(u)), te) and np.allclose(np.bincount(lab.race[te], np.exp(u[te]))[np.unique(lab.race[te])], 1)
    assert len(pd.read_csv(core.out_dir() / "own_f3.csv")) == len(te)


def run_file(tag, typed, out, fold, **env):
    """An experiment file as the workflow runs it, on the made-up lab, its rounds cut."""
    code = ("import runpy, sys\nfrom research.lab import members as m\nm.PARAMS.update(num_leaves=7, min_child_samples=20)\nm.ROUNDS.update(logit=30, rel=30, rx=30)\n"
            f"sys.argv = ['{tag}']\nrunpy.run_path('research/lab/next/{tag}.py' if __import__('os').path.exists('research/lab/next/{tag}.py') else 'research/lab/exp/{tag}.py', run_name='__main__')")
    e = {**os.environ, "LAB_DIR": str(typed[0]), "LAB_BASE_DIR": str(typed[2]), "LAB_OUT": str(out), "LAB_FOLD": fold, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", **env}
    return subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, env=e, capture_output=True, text=True, timeout=300)


def test_every_member_file_runs_a_fold_through_core_main_and_the_folds_are_read_together(typed, lab, tmp_path, capsys, monkeypatch):
    out = tmp_path / "folds"
    jobs = [("mem_rel", "3"), ("mem_rel", "4"), ("mem_logit", "3"), ("mem_logit", "4"), ("mem_logit_nocm", "4"), ("mem_rx", "4"), ("mem_own", "4")]
    for tag, k in jobs:
        r = run_file(tag, typed, out, k)
        assert r.returncode == 0 and "peak memory" in r.stdout and f"=== {tag}_f{k}:" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]
        got = pd.read_csv(out / f"{tag}_f{k}.csv", dtype={"race_time": str})
        assert list(got.columns) == core.KEY + ["predicted_bfsp"] and len(got) == (lab.fold == int(k)).sum()
    assert "3 features" in run_file("mem_logit_nocm", typed, tmp_path / "x", "4").stdout              # race_type_cat stands in for the block here
    monkeypatch.setenv("LAB_DIR", str(typed[0]))
    collect.main(["--dir", str(out)])
    text = capsys.readouterr().out
    assert "mem_rel: no file for folds [0, 1, 2]" in text and "less mem_logit " in text and "Side by side" in text
    both = pd.read_csv(core.out_dir() / "mem_rel.csv", dtype={"race_time": str})
    assert len(both) == np.isin(lab.fold, (3, 4)).sum()
    a, b = (pd.concat([pd.read_csv(out / f"mem_rel_f{k}.csv", dtype={"race_time": str}) for k in (3, 4)]), both)
    m = a.merge(b, on=core.KEY, validate="one_to_one")
    assert len(m) == len(both) and np.allclose(m["predicted_bfsp_x"], m["predicted_bfsp_y"])
    # a file of another fold is refused
    (tmp_path / "bad").mkdir()
    (out / "mem_rel_f3.csv").rename(tmp_path / "bad" / "mem_rel_f2.csv")
    with pytest.raises(SystemExit, match="not read: mem_rel"):
        collect.main(["--dir", str(tmp_path / "bad")])
    assert "another fold's" in capsys.readouterr().out


def test_a_failed_fold_or_tag_costs_the_others_nothing(lab, typed, tmp_path, monkeypatch, capsys):
    """The control lacks fold 3 and another tag's file is broken: mem_rel keeps its five folds, in the report and in its file."""
    rng, d = np.random.default_rng(3), tmp_path / "f"
    (d / "lab").mkdir(parents=True)
    for t, gone in (("mem_rel", ()), ("mem_logit", (3,)), ("mem_rx", ())):
        u = lab.race_softmax(lab.y + rng.normal(0, .3, lab.n))
        for k in (k for k in range(5) if k not in gone):
            at = np.flatnonzero(lab.fold == k)
            o = lab.meta.iloc[at][core.KEY].assign(predicted_bfsp=np.exp(-u[at]))
            (o.assign(horse_name="nobody") if (t, k) == ("mem_rx", 1) else o).to_csv(d / "lab" / f"{t}_f{k}.csv", index=False)
    (d / "mem_rel_f2.txt").write_text("fold 2\n   NOT THE RULE: stopped by the clock at 9 of 40 rounds\n")
    monkeypatch.setenv("LAB_DIR", str(typed[0]))
    with pytest.raises(SystemExit, match="not read: mem_rx"):
        collect.main(["--dir", str(d)])
    text, n = capsys.readouterr().out, int((lab.fold >= 0).sum())
    assert "mem_rel less mem_logit, both with the memory and curve matched" in text and "mem_rel_f2.txt: NOT THE RULE" in text and f"\nmem_rel: {n:,} runners" in text and f"mem_rel_by_mem_logit: {n - (lab.fold == 3).sum():,} runners" in text
    assert len(pd.read_csv(core.out_dir() / "mem_rel.csv")) == n and len(pd.read_csv(core.out_dir() / "mem_logit.csv")) == n - (lab.fold == 3).sum()


def test_a_fold_run_again_is_read_from_its_last_artifact(monkeypatch):
    import io
    import zipfile
    from research.strat100 import data_a

    def z(p):
        with zipfile.ZipFile(b := io.BytesIO(), "w") as f:
            f.writestr("lab/m_f1.csv", f"race_date,track,race_time,horse_name,predicted_bfsp\n2025-04-01,A,1,h,{p}\n")
            f.writestr("m_f1.txt", "said")
        return zipfile.ZipFile(b)
    monkeypatch.setattr(data_a, "_artifact_zips", lambda run, prefix, cache: [("lab-m_f1", z(5)), ("lab-m_f1", z(9))])     # the newest first, as GitHub lists them
    assert collect.files(run=1)["m"][1]["predicted_bfsp"].tolist() == [5]


def test_the_folds_are_read_without_the_matrix_as_with_it(typed, lab, tmp_path, monkeypatch):
    """The public files alone: the same error, cross-entropy, skill, concordance and blends; no money."""
    m = lab.meta[lab.fold >= 0]
    kind = m["code"].map({"flat": "Handicap", "aw": "Handicap", "hurdle": "Hurdle", "chase": "Chase", "nhflat": "NH Flat"})
    (tmp_path / "oos").mkdir()
    for b in ("gate_fxhm", "cx2"):
        o = pd.read_csv(typed[2] / f"oos_{b}.csv", dtype={"race_time": str}).merge(m[core.KEY + ["bfsp", "placing", "dist", "fold"]].assign(
            race_type=kind, surface_type=np.where(m["code"] == "aw", "AW", "Turf")), on=core.KEY, validate="one_to_one")
        o.rename(columns={"placing": "placing_numerical", "dist": "dist_furlongs", "fold": "fold_idx"}).to_csv(tmp_path / "oos" / f"oos_{b}.csv", index=False)
    monkeypatch.setenv("LAB_BASE_DIR", str(tmp_path / "oos"))
    pub = collect.PublicLab()
    assert pub.n == len(m) and np.array_equal(np.bincount(pub.fold), np.bincount(m["fold"]))
    u = np.nan_to_num(lab.col("b"), nan=-3.0)[lab.fold >= 0]
    want = lab.report("w", np.where(lab.fold >= 0, np.nan_to_num(lab.col("b"), nan=-3.0), np.nan))
    parts = {k: m[core.KEY].assign(predicted_bfsp=np.exp(-lab.race_softmax(u, np.flatnonzero(lab.fold >= 0))))[(m["fold"] == k).to_numpy()] for k in range(5)}
    got = pub.report("w", collect.join(pub, "w", parts))
    for s in ("error", "ce", "brier_skill", "concordance"):
        assert got["level"]["w"][s] == pytest.approx(want["level"]["w"][s], rel=1e-9)
        assert got["paired"]["cx2"][s][0] == pytest.approx(want["paired"]["cx2"][s][0], abs=1e-9)
        assert got["memory"]["level"]["w"][s] == pytest.approx(want["memory"]["level"]["w"][s], rel=1e-9)
    assert got["blend"]["cx2"]["weights"] == want["blend"]["cx2"]["weights"] and "money" not in {k for k, v in got.items() if v} | set()


def listing(folder: Path) -> dict:
    import yaml
    steps = yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text())["jobs"]["matrix"]["steps"]
    code = next(s["run"] for s in steps if s.get("id") == "exps").split("<<'PY'")[1].split("\n", 1)[1].rsplit("PY", 1)[0]
    r = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True, check=True)
    return {k: json.loads(v) for k, v in (x.split("=", 1) for x in r.stdout.splitlines())}


def test_a_line_of_folds_is_a_job_a_fold(tmp_path):
    import yaml
    d = tmp_path / "research/lab/exp"
    d.mkdir(parents=True)
    assert listing(tmp_path) == {"exps": [], "collect": False}
    (d / "one.py").write_text('"""one: no folds: 0 1 here."""\n')
    assert listing(tmp_path) == {"exps": [{"tag": "one", "fold": "", "name": "one"}], "collect": False}
    (d / "two.py").write_text((ROOT / "research/lab/next/mem_rel.py").read_text() if (ROOT / "research/lab/next/mem_rel.py").exists() else "# folds: 0 1 2 3 4\n")
    (d / "bad-name.py").write_text("# folds: 0 1\n")
    (d / "comma.py").write_text("# folds: 0, 4\n")
    got = listing(tmp_path)
    assert got["collect"] is True and [j["name"] for j in got["exps"]] == ["comma_f0", "comma_f4", "one"] + [f"two_f{k}" for k in range(5)] and got["exps"][5] == {"tag": "two", "fold": "2", "name": "two_f2"}
    y = yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text())["jobs"]
    e = y["experiment"]
    assert e["strategy"]["matrix"] == {"exp": "${{ fromJSON(needs.matrix.outputs.exps) }}"} and e["strategy"]["max-parallel"] == 7
    assert next(s for s in e["steps"] if "LAB_FOLD" in s.get("env", {}))["env"]["LAB_FOLD"] == "${{ matrix.exp.fold }}"
    text = (ROOT / ".github/workflows/research-lab.yml").read_text()
    assert "matrix.tag" not in text and y["collect"]["needs"] == ["matrix", "experiment"]
    up = [s["with"]["name"] for s in e["steps"] if "upload-artifact" in s.get("uses", "")]
    assert up == ["lab-${{ matrix.exp.name }}"]                               # a name a fold: no two jobs upload the same


def test_the_member_files_ask_for_every_fold():
    f = [p for d in ("exp", "next", "done") for p in (ROOT / "research/lab" / d).glob("mem_*.py")]
    assert {p.stem for p in f} == {"mem_logit", "mem_logit_nocm", "mem_rel", "mem_rx", "mem_own"}
    assert all(re.search(r"^# folds: 0 1 2 3 4$", p.read_text(), re.M) and f'"{p.stem}"' in p.read_text() for p in f)

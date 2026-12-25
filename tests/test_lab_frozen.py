"""research/lab/frozen.py: a booster, the ridge and the sum by cell kept as text give the fit's own price again on a plain frame. Every frame here is MADE UP."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_lab_candidate import ROOT, made  # noqa: E402,F401

from research.lab import candidate as cand, cells, core, frozen, linear as ln, race_trees as rt  # noqa: E402

P = {"num_leaves": 7, "min_child_samples": 20}


@pytest.fixture
def lab(made, tmp_path, monkeypatch):  # noqa: F811
    """The tests' lab with what the cells read (runs held, the race type's words) and a feature with holes."""
    d = tmp_path / "lab_in"
    shutil.copytree(made, d)
    X, n = np.load(d / "X.npy"), json.loads((d / "names.json").read_text())
    r, m = np.random.default_rng(3), X.shape[1]
    X[1] = np.where(r.random(m) < .2, np.nan, X[1])
    race = pd.read_parquet(d / "meta.parquet")["race"].to_numpy()
    kind = r.integers(0, 3, race.max() + 1)[race].astype(np.float32)
    np.save(d / "X.npy", np.vstack([X, r.integers(0, 12, m).astype(np.float32), kind, r.integers(-1, 4, m).astype(np.float32)]))
    n["names"] += ["mr_n", "race_type_cat", "gear_cat"]
    n["groups"] |= {"mr_n": "engine", "race_type_cat": "engine", "gear_cat": "engine"}
    n["cats"] = {"race_type_cat": ["Handicap Hurdle", "Non-Handicap", "Nursery"], "gear_cat": ["", "b", "p", "t"]}
    (d / "names.json").write_text(json.dumps(n))
    monkeypatch.setenv("LAB_DIR", str(d))
    monkeypatch.setenv("LAB_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("LAB_LIVE", "1")
    return core.Lab()


@pytest.mark.parametrize("kind", [None, "ridge", "sum"])
def test_the_text_gives_the_fits_price_again(lab, tmp_path, kind):
    dev, live = lab.live_rows()
    held, tr, te = {}, dev, live[:400]
    te = te[np.isin(lab.race[te], np.unique(lab.race[te])[:-1])]
    how = {"ridge": rt.ridge_columns, "sum": cells.sum_columns}.get(kind)
    extra = how and (lambda *a: how(*a, keep=frozen.keeper(kind, held)))
    (_, u), = rt.fit(cand.view(lab, _folds=[(0, tr, te)]), "t", extra=extra, folds=(0,), params=P, rate=.2, rounds=25, bins=31, report=False, stretch=False,
                     keep=lambda k, b, c: held.update(b=b, columns=c))
    frozen.save(tmp_path / "f", "one", held["b"], held["columns"], kind, held.get("form"), rows=len(tr))
    m, of = frozen.load(tmp_path / "f", "one"), {g: lab.names_of(g) for g in lab.groups()}
    x = pd.DataFrame(lab.X(te), columns=lab.names)
    race, code, cats = lab.race[te], lab.meta["code"].to_numpy()[te], lab.info["cats"]
    want = ln.logshare(u, race)
    assert np.allclose(frozen.price(x, race, code, m, of, cats), want, atol=2e-6)
    o = np.random.default_rng(1).permutation(len(te))                     # a card's rows come in any order
    assert np.allclose(frozen.price(x.iloc[o].reset_index(drop=True), race[o], code[o], m, of, cats), want[o], atol=2e-6)
    if kind:                                                              # the sum matters to the price, and by group
        f = m["form"]
        assert len([c for c in f if c.startswith("weight_")]) == (3 if kind == "ridge" else 1 + len(np.unique(cells.cells(lab)[tr])))
        assert np.std(frozen.number(x, race, frozen.groups(kind, x, code, cats), f, of)) > 0
    with pytest.raises(KeyError):                                         # a feature the frame lacks is an error, never a guess
        frozen.price(x.drop(columns="a"), race, code, m, of, cats)
    if kind:
        with pytest.raises(ValueError, match="last columns"):
            frozen.price(x, race, code, {**m, "columns": m["columns"][:-1] + ["other"]}, of, cats)


@pytest.mark.parametrize("part", list("mcpqh"))
def test_the_job_keeps_each_of_the_four(lab, tmp_path, monkeypatch, capsys, part):
    f = next((ROOT / "research/lab").glob("*/cand_fit.py"))
    monkeypatch.setenv("CAND_FIT_ROUNDS", "15")
    monkeypatch.setenv("LAB_FOLD", part)
    monkeypatch.setattr(rt, "PARAMS", {**rt.PARAMS, **P})
    ns = {"__name__": "cand_fit"}
    exec(compile(f.read_text().replace("core.main(run)", ""), str(f), "exec"), ns)  # noqa: S102
    ns["PLAIN"].update(P)
    ns["run"](lab)
    out, names = capsys.readouterr().out, sorted(os.listdir(tmp_path / "out"))
    if part == "h":
        p = pd.read_csv(tmp_path / "out/cand_fit_h.csv")
        assert len(p) == (lab.fold == -2).sum() and (p["ce_plain"] > 1).all()
        return
    name = ns["WAYS"][part][0]
    assert f"frozen_{name}.txt" in names and "its price made again" in out and ("frozen_lab.json" in names) == (part == "m")
    assert frozen.load(tmp_path / "out", name)["rows"] == lab.n - (lab.race > lab.race.max() - 40).sum()

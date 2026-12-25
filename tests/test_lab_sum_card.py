"""The frozen sum on the morning's card (research/lab/done/sum_card.py): leftover.number()'s arithmetic on a plain frame, a category found by its text, the prices
moved as leftover_live_1224 moves them, and a verdict that says what it was told to. Every frame here is MADE UP: it checks code, never horses."""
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
from test_lab_candidate import made  # noqa: E402,F401
from test_lab_leftover_live import ROOT, env, load, q  # noqa: E402,F401 - a made-up lab with holes and a category; the query that read the live record

from research.lab import core, leftover as lo  # noqa: E402

FILE = next((ROOT / "research/lab").glob("*/sum_card.py"))


@pytest.fixture(scope="module")
def sc():
    return load("sum_card", FILE.parent.relative_to(ROOT))


def form(names):
    """A line of every kind: winsorised, a count of missing features, a category's levels under another vocabulary's codes, one level of none."""
    row = lambda c, block, level="", low="", high="", spread=1.0, weight=.1: (c, level, block, low, high, spread, weight)  # noqa: E731
    return pd.DataFrame([*(row(c, "engine", low=-4.0, high=-1.0, spread=.7, weight=.1 * (i + 1)) for i, c in enumerate(names)), row("missing:closed_form", "closed_form", spread=.3, weight=-.2),
                         row("sex_cat=0", "engine", "g", spread=.4), row("sex_cat=2", "engine", "c", spread=.4, weight=-.3), row("sex_cat=-1", "engine", "none known", spread=.4, weight=.2)],
                        columns=["column", "level", "block", "low", "high", "spread", "weight"])


def test_a_plain_frame_gives_the_labs_number(env, sc, monkeypatch, tmp_path):  # noqa: F811
    lab = core.Lab(live=False)
    form(lab.names[:-1]).to_csv(tmp_path / "leftover_form_all_old.txt", sep="\t", index=False)
    monkeypatch.setattr(sc, "LEFT", tmp_path)
    f = sc.the_form(lab)
    assert f["column"].tolist()[-3:] == ["sex_cat=2", "sex_cat=0", "sex_cat=-1"] and f["low"].isna().sum() == 4                          # by its text, not by its code
    rows = np.flatnonzero(lab.race > lab.race[-1] - 50)
    x = pd.DataFrame(lab.X(rows), columns=lab.names).sample(frac=1, random_state=1)
    W, num = sc.parts(x, lab.race[rows][x.index], f, {b: lab.names_of(b) for b in lab.groups()})
    assert np.allclose(num, lo.number(lab, rows, f)[x.index], atol=1e-12) and num.std() > .01 and W.shape == (len(rows), len(f)) and (np.abs(W).sum(0) > 0).all()
    lab.info["cats"]["sex_cat"] = ["c", "f"]
    with pytest.raises(ValueError):
        sc.the_form(lab)


def test_the_prices_are_moved_as_the_live_record_was(sc, q, monkeypatch, tmp_path, capsys):  # noqa: F811
    r, day, rows = np.random.default_rng(3), "2026-11-05", []
    for k in range(24):
        n = int(r.integers(5, 9))
        rows += [(f"T{k % 3}", f"{1 + k}.10.", f"H{chr(97 + k)}{chr(97 + i)} (IRE)", b) for i, b in enumerate(1 / r.dirichlet(np.ones(n) * 2))]
    t = pd.DataFrame(rows, columns=["track", "race_time", "horse_name", "bfsp"])
    monkeypatch.chdir(tmp_path)
    with sqlite3.connect(sc.DB) as c:
        t.assign(race_date=day).to_sql("race_results", c, index=False)
    N = t.assign(race_date=day, all_old=r.normal(0, .1, len(t)).round(5), placebo=0.0, newer_old=0.0).drop(columns="bfsp")
    N.to_csv("leftover_live.csv", index=False)
    monkeypatch.setenv("LEFTOVER_DIR", str(tmp_path))
    x = t.assign(race_time=t["race_time"].str.rstrip("."), served=t["bfsp"] * 1.1, memory=t["bfsp"] * np.exp(r.normal(0, .3, len(t))))          # the card writes the time its own way
    late = x.iloc[[0]].assign(horse_name="Withdrawn", memory=9.0)
    away = x.iloc[[-1]].assign(track="T0", race_time="1.10", memory=7.0)                          # declared in the first race too, ran in the last
    x = pd.concat([x, late, away], ignore_index=True).sort_values(["track", "race_time"], kind="stable").reset_index(drop=True)
    num = r.normal(0, .1, len(x))
    d = sc.the_prices(x, num, day, sc.the_table(day))
    assert "1 ran in another race" in capsys.readouterr().out and len(d) == len(t) + 2 and d["ran"].sum() == d["table"].notna().sum() == len(t)
    J = json.loads((sc.LEFT / "leftover_live.json").read_text())
    got = q.with_sums(pd.DataFrame({"day": day, "market": d["race"], "k": d["k"], "bsp": d["bsp"], "p_mem": d["memory"]}), J, N)
    assert np.allclose(got["p_curve"], d["curve"]) and np.allclose(got["p_all_old"], d["sum_table"]) and not np.allclose(d["curve"], d["memory"])
    assert np.array_equal(d.loc[~d["ran"], "sum_table"], d.loc[~d["ran"], "curve"])
    assert np.allclose(d["sum_card"], q.moved(d.assign(market=d["race"]), d["curve"].to_numpy(), -num)) and np.allclose((1 / d["sum_card"]).groupby(d["race"]).sum(), (1 / d["memory"]).groupby(d["race"]).sum())
    sc.the_prices(x.assign(horse_name=x["horse_name"] + " x"), num, day, sc.the_table(day))
    assert "!! 2026-11-05: THE TABLE'S NUMBERS DO NOT JOIN THE CARD" in capsys.readouterr().out
    pd.concat([N, N.iloc[[0]].assign(track="T9")]).assign(race_time="9.99.").to_csv("leftover_live.csv", index=False)                      # refused before anything is built
    with pytest.raises(SystemExit, match="do not join"):
        sc.the_table(day)


def test_what_the_card_leaves_empty_is_said_aloud(env, sc, capsys):  # noqa: F811
    lab = core.Lab(live=False)
    f, of, rows = form(lab.names[:-1]), {b: lab.names_of(b) for b in lab.groups()}, np.flatnonzero(lab.race > lab.race[-1] - 50)
    f = f[~f["column"].str.startswith("sex_cat")].reset_index(drop=True)
    f["block"] = [lab.group(c) if c in lab.names else g for c, g in zip(f["column"], f["block"])]
    x = pd.DataFrame(lab.X(rows), columns=lab.names)
    W = sc.parts(x, lab.race[rows], f, of)[0]
    usual, holes = np.sqrt(np.mean(W ** 2, 0)), x.isna().mean()
    assert not sc.silent(W, f, usual, x, holes, of, "card").any() and "!!" not in capsys.readouterr().out
    new = lab.names[1]
    b = lab.group(new)                                                    # a newer block: once missing for every runner, once a number that is the same in the whole race
    for v, words in ((np.nan, "100% EMPTY"), (-1.1, "0% EMPTY")):
        z = x.assign(**{new: np.float32(v)})
        dead, out = sc.silent(sc.parts(z, lab.race[rows], f, of)[0], f, usual, z, holes, of, "card"), capsys.readouterr().out
        assert dead[f["column"].tolist().index(new)] and f"!! card: BLOCK {b} (NEWER) IS 100% SILENT, {words}" in out and out.count("!!") == 1


def test_the_verdict(sc, tmp_path, capsys):
    r, out = np.random.default_rng(5), []
    for p, day in sc.DAYS.items():
        for k in range(36):
            n = int(r.integers(6, 10))
            b, miss = 1 / r.dirichlet(np.ones(n) * 2), r.normal(0, .3, n)
            m = b * np.exp(miss)
            out.append(pd.DataFrame({"part": p, "day": day, "track": f"T{k % 6}", "race_time": f"{k}.10.", "horse_name": [f"H{p}{k}x{i}" for i in range(n)], "served": m * 1.01, "memory": m,
                                     "bsp": np.where((np.arange(n) == 0) & (k % 4 == 0), np.nan, b), "table": .3 * miss, "curve": m}))
    d = pd.concat(out, ignore_index=True).assign(ran=lambda t: t["bsp"] > 1)

    def verdict(card, days=8):
        for p, g in d.assign(card=card, sum_card=d["memory"] * np.exp(-card), sum_table=d["memory"] * np.exp(-d["table"])).groupby("part"):
            f = tmp_path / f"lab-sum_card_{p}/lab/sum_card_{p}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.unlink(missing_ok=True)
            if list(sc.DAYS).index(p) < days:
                g.drop(columns="part").to_csv(f, index=False)
        return sc.read(tmp_path), capsys.readouterr().out
    (tmp_path / "lab-sum_card_a").mkdir()
    (tmp_path / "lab-sum_card_a/sum_card_a.txt").write_text("lab: x\n!! 2026-12-21 card: BLOCK gear IS 100% SILENT\n")
    got, text = verdict(d["table"] + r.normal(0, .005, len(d)))
    assert text.startswith("!! 2026-12-21 card: BLOCK gear IS") and "lab: x" not in text
    assert all(got.values()) and "PARITY HOLDS" in text and "72 runners where a price is missing" not in text and "no non-runner" in text and "one or more" in text
    got, text = verdict(r.permutation(d["table"].to_numpy()))
    assert not (got["a"] or got["b"] or got["c"]) and "DOES NOT HOLD" in text
    assert verdict(d["table"], days=5)[0] == {"a": True, "b": True, "c": True, "enough": False}
    was, d["table"] = d["table"], d["table"].where(d["day"] == d["day"][0])
    with pytest.raises(ValueError, match="do not join"):
        verdict(was)
    d["table"] = was
    d.loc[0, "memory"] = np.nan                                                   # a price missing takes its whole race out of every arm
    n = int(((d["day"] == d["day"][0]) & (d["race_time"] == d["race_time"][0]) & (d["track"] == d["track"][0])).sum())
    assert f"{n} runners where a price is missing" in verdict(d["table"])[1]


def test_a_job_a_day_and_the_labs_live_days_shut(sc, env, monkeypatch, tmp_path):  # noqa: F811
    import yaml
    y, text = yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text()), FILE.read_text()
    code = re.search(r"<<'PY'[^\n]*\n(.*?)\nPY", next(s for s in y["jobs"]["matrix"]["steps"] if s.get("id") == "exps")["run"], re.S)[1]
    (tmp_path / "research/lab/exp").mkdir(parents=True)
    (tmp_path / "research/lab/exp/sum_card.py").write_text(text)
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True, env={"PATH": os.environ["PATH"]}).stdout
    jobs = json.loads(out.splitlines()[0].removeprefix("exps="))
    assert {j["fold"]: j["name"] for j in jobs} == {p: f"sum_card_{p}" for p in sc.DAYS} and all(j["books"] for j in jobs)
    assert "\n# needs: db\n" in text and not re.search(r"^# *live:", text, re.M) and max(sc.DAYS.values()) <= core.LAST
    monkeypatch.setattr(core, "open_lab", lambda: pytest.fail("opened"))
    monkeypatch.setenv("LAB_FOLD", "a")
    with pytest.raises(PermissionError, match="not registered"):
        sc.run()
    monkeypatch.setenv("LAB_FOLD", "f")
    with pytest.raises(SystemExit, match="a part is one of"):
        sc.run()

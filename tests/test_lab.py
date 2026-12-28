"""The lab (research/lab): its rows and folds are the served recipe's, its report is the repository's own arithmetic, its workflow keeps the
matrix out of the public artifacts. Every frame here is MADE UP: it checks code, never horses."""
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.lab import core, score

ROOT = Path(__file__).resolve().parents[1]


def made_up(n_races=1500, seed=3, first="2022-06-01", last="2026-12-20"):
    """A made-up results frame, dates spread over the training years, the scored folds, the holdout and the live days."""
    r = np.random.default_rng(seed)
    days = pd.date_range(first, last)
    out, ability = [], r.normal(0, 1, 300)
    for k, d in enumerate(sorted(r.choice(len(days), n_races))):
        n = int(r.integers(4, 10))
        h = r.choice(300, n, replace=False)
        q = np.exp(ability[h] + r.normal(0, .4, n))
        q /= q.sum()
        pos = np.argsort(np.argsort(-(np.log(q) + r.gumbel(0, 1, n)))) + 1.0
        jumps = k % 3 == 0
        for i in range(n):
            out.append(dict(raceid=f"r{k}", race_date=days[d], race_time=f"{1 + k % 7}.{10 + k % 47}.", track=f"T{k % 5}", horse_name=f"H{h[i]}", bfsp=max(1.02, .98 / q[i]),
                            placing_numerical=np.nan if i == 0 and k % 11 == 0 else pos[i], race_type="Hurdle" if jumps else "Handicap", surface_type="AW" if k % 3 == 1 else "Turf",
                            dist_furlongs=16.0 if jumps else 7.0, number_of_runners=float(n), LB=(pos[i] - 1) * 1.5, total_dst_bt=str((pos[i] - 1) * 1.5), official_rating=70.0 + i, RSR=1.0,
                            headgear="b" if r.random() < .3 else "", horse_sex="g", trainer=f"Y{h[i] % 20}", jockey_name=f"J{h[i] % 15}", days_since_lr=20.0, going_description="Good",
                            comptime_numeric=95.0 if jumps else 86.0 + r.normal(), pounds=130.0, prize_money=4000.0, race_class="Class 4", race_name="Handicap", stall=float(i + 1), major="N"))
    return pd.DataFrame(out).sort_values(["race_date", "race_time"], kind="stable").reset_index(drop=True)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A lab folder written by hand from the made-up frame (build.py's own meta and fold plan), three features, one of them a category."""
    from research.lab import build
    f = made_up(2200, first="2024-06-01")                       # enough scored races for the closing model's 500
    f["race_date"] = f["race_date"].dt.strftime("%Y-%m-%d")
    d = tmp_path_factory.mktemp("lab")
    db = d / "x.db"
    import sqlite3
    r, x = np.random.default_rng(5), f[core.KEY].assign(id=np.arange(len(f)))
    b = pd.DataFrame({"race_results_id": x["id"], "market_type": "win", "morningwap": np.maximum(1.03, f["bfsp"] * np.exp(r.normal(0, .2, len(f)))), "morning_vol": 500.0, "bsp": f["bfsp"]})
    with sqlite3.connect(db) as c:
        x.to_sql("race_results", c, index=False)
        b.to_sql("betfair_prices", c, index=False)
    take = build.lab_rows(f)
    meta, plan = build.make_meta(f, take, str(db))
    meta.to_parquet(d / "meta.parquet")
    signal = -np.log(meta["bfsp"].to_numpy()) + r.normal(0, .5, len(meta))
    track = pd.factorize(meta["track"], sort=True)[0]
    np.save(d / "X.npy", np.stack([signal, np.where(r.random(len(meta)) < .1, np.nan, signal), track]).astype(np.float32))
    (d / "names.json").write_text(json.dumps({"names": ["a", "b", "track_cat"], "groups": {"a": "engine", "b": "composite", "track_cat": "engine"}, "cats": {"track_cat": []}, "folds": plan}))
    (d / "oos").mkdir()
    m = meta[meta["fold"] >= 0]
    for i, n in enumerate(("gate_fxhm", "cx2")):
        m[core.KEY].assign(predicted_bfsp=np.maximum(1.01, m["bfsp"] * np.exp(np.random.default_rng(i).normal(0, .4, len(m)))), won=m["won"]).to_csv(d / "oos" / f"oos_{n}.csv", index=False)
    return d, f, take


@pytest.fixture
def lab(folder, monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_BASE_DIR", str(folder[0] / "oos"))
    monkeypatch.setenv("LAB_OUT", str(tmp_path / "lab"))
    monkeypatch.delenv("LAB_LIVE", raising=False)
    return core.Lab(folder[0])


def test_folds_are_the_served_recipes(folder, lab):
    from evaluate_oos import evaluated_folds
    s = core.schedule()
    assert (s["eval_from"], s["eval_until"], s["fold_anchor"], s["train_from"], s["step_days"], s["val_window_days"]) == ("2024-10-01", "2026-03-28", "2021-01-01", "2021-01-01", 91, 91)
    _, f, take = folder
    at = np.full(len(f), -1)
    at[take] = np.arange(len(take))
    want = list(evaluated_folds(f["race_date"], **s))
    assert [p["val_start"] for p in lab.info["folds"]] == ["2024-12-28", "2025-03-29", "2025-06-28", "2025-09-27", "2025-12-27"]
    for (k, tr, te), (k2, _, _, tr2, te2) in zip(lab.folds(), want, strict=True):
        assert k == k2
        assert np.array_equal(tr, np.sort(at[np.flatnonzero(tr2)])) and np.array_equal(te, np.sort(at[np.flatnonzero(te2)]))
        assert lab.meta["race_date"].iloc[tr].max() < lab.meta["race_date"].iloc[te].min()


def test_the_holdout_is_absent_and_live_days_ask(folder, monkeypatch, lab):
    d = lab.meta["race_date"]
    assert d.max() < core.HOLDOUT and (lab.fold > -2).all() and len(lab.y) == lab.n == len(lab.col("a"))
    with pytest.raises(IndexError):
        lab.X([lab.n])
    with pytest.raises(PermissionError):
        lab.live_rows()
    monkeypatch.setenv("LAB_LIVE", "1")
    both = core.Lab(folder[0])
    dev, live = both.live_rows()
    assert len(dev) == lab.n and len(live) > 0 and both.meta["race_date"].iloc[live].min() >= core.LIVE_FROM
    assert not both.meta["race_date"].between(core.HOLDOUT, "2026-09-30").any() and both.meta["race_date"].max() <= core.LAST


def test_reading_and_race_arithmetic(lab):
    assert (np.diff(lab.race) >= 0).all() and lab.meta["race_date"].is_monotonic_increasing
    p = pd.Series(np.exp(lab.y)).groupby(lab.race).sum()
    assert np.allclose(p, 1)
    assert np.allclose(lab.y, lab.race_softmax(-np.log(lab.meta["bfsp"].to_numpy()) + 3))
    c = lab.centre(lab.col("b"))
    assert np.array_equal(np.isnan(c), np.isnan(lab.col("b"))) and np.nanmax(np.abs(pd.Series(c).groupby(lab.race).mean())) < 1e-6
    rows = np.array([5, 2, 9])
    assert np.array_equal(lab.X(rows, ["b", "a"]), np.stack([lab.col("b")[rows], lab.col("a")[rows]], 1), equal_nan=True)
    assert lab.names_of(groups_out=("composite",)) == ["a", "track_cat"] and lab.names_of("composite") == ["b"] and lab.group("b") == "composite"
    with pytest.raises(KeyError):
        lab.names_of(groups_out=("composit",))
    k, tr, te = lab.folds()[0]
    x = lab.col("track_cat")
    got = lab.X(te, ["track_cat"], fold=k)[:, 0]                        # the 1130 rule: the training rows' own levels
    levels = np.unique(x[tr])
    assert np.array_equal(got, [np.flatnonzero(levels == v)[0] if v in levels else -1 for v in x[te]])


def test_report_is_the_repositorys_arithmetic(lab, tmp_path):
    from model import miss_memory as mm
    from model import race_book as rb
    from model.diagnostics import concordance_index
    u = np.where(lab.fold >= 0, np.nan_to_num(lab.col("b"), nan=-3.0), np.nan)
    out = lab.report("t", u)
    m = lab.meta[lab.fold >= 0].reset_index(drop=True)
    base = lab.base("gate_fxhm")[lab.fold >= 0]
    p, g, lb = lab.race_softmax(u)[lab.fold >= 0], m["race"].to_numpy(), np.log(m["bfsp"].to_numpy())
    q = lab.y[lab.fold >= 0]
    lv = out["level"]["t"]
    assert out["runners"] == len(m) and lv["error"] == pytest.approx(np.abs(-p - lb).mean())
    assert lv["ce"] == pytest.approx(1e3 * (np.exp(q) * (q - p)).sum() / m["race"].nunique())
    assert lv["brier_skill"] == pytest.approx(1 - ((np.exp(p) - m["won"]) ** 2).sum() / ((np.exp(q) - m["won"]) ** 2).sum())
    assert lv["concordance"] == pytest.approx(concordance_index(p, m["placing"], g))
    d, lo, hi = out["paired"]["gate_fxhm"]["error"]
    assert d == pytest.approx(np.abs(-p - lb).mean() - np.abs(-base - lb).mean()) and lo < d < hi
    # the memory: model/miss_memory.backtest itself on each price
    coef = json.loads((ROOT / "data/models/miss_memory.json").read_text())["coef"]
    past = pd.DataFrame({"date": m["race_date"], "race": g, "horse": m["horse_name"], "track": m["track"], "race_type": m["code"].map(mm._CODE_TYPE).fillna(""), "code": m["code"],
                         "dist": m["dist"], "price": np.exp(-p), "jockey": "", "trainer": "", "bsp": m["bfsp"]})
    shift = mm.backtest(past, {t: coef[t] for t in ("own", "riv")}).reindex(m.index).fillna(0).to_numpy()
    new = -p + shift
    new += pd.Series(np.exp(-new)).groupby(g).transform("sum").map(np.log).to_numpy()
    assert out["memory"]["level"]["t"]["error"] == pytest.approx(np.abs(new - lb).mean(), rel=1e-9)
    # the money: race_book as scripts/clv_betfair.owner_staking uses it
    w = pd.DataFrame({"race_date": m["race_date"], "race": m["race_date"] + "|" + m["track"] + "|" + m["race_time"], "morningwap": m["wap"], "morning_vol": m["wap_vol"], "bsp": m["wap_bsp"],
                      "predicted_bfsp": np.exp(-p), "won": m["won"] > 0})
    w = rb.whole_races(w).sort_values(["race_date", "race", "predicted_bfsp"]).reset_index(drop=True)
    s = rb.expected_clv_walk_forward(w)
    b = rb.to_win_selection(s, bar=.03)
    assert b["bets"].sum() > 0 and out["money"]["t"]["bets"] == b["bets"].sum() and out["money"]["t"]["clv"] == pytest.approx(b["clv"].sum())
    assert out["money"]["t"]["less_gate_fxhm"]["a_day"][0] == pytest.approx((out["money"]["t"]["clv"] - out["money"]["gate_fxhm"]["clv"]) / s["race_date"].nunique())
    got = pd.read_csv(tmp_path / "lab" / "t.csv", dtype={"race_time": str})
    assert list(got.columns) == core.KEY + ["predicted_bfsp"] and len(got) == len(m) and np.allclose(got["predicted_bfsp"], np.exp(-p))


def test_blend_weights_read_only_earlier_folds(lab):
    rows = np.flatnonzero(lab.fold >= 0)
    R = score.Races(lab, rows)
    p, a = R.soft(lab.col("a")[rows].astype(float)), R.soft(lab.base("gate_fxhm")[rows])
    _, w = score.blend(R, p, a)
    assert w[0] == .5 and set(w) == {0, 1, 2, 3, 4}
    R.lb = np.where(R.fold >= 3, R.lb[::-1], R.lb)                       # other results from fold 3 on
    _, w2 = score.blend(R, p, a)
    assert [w[k] for k in (0, 1, 2, 3)] == [w2[k] for k in (0, 1, 2, 3)]


def test_a_failed_experiment_keeps_what_it_printed(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("from research.lab import core\ndef run():\n    print('first')\n    raise ValueError('then this')\ncore.main(run)\n")
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)
    assert r.returncode == 1 and "first" in r.stdout and "then this" in r.stdout and "peak memory" in r.stdout


BUILD = """
import os, sys, sqlite3; os.environ["ASHCROFT_FEATURE_FIXES"] = "1224"; sys.path[:0] = [sys.argv[1], sys.argv[1] + "/tests"]
import numpy as np, pandas as pd
from pathlib import Path
from model import blocks, feature_cache as fc
from research.lab import build as b, core
import test_lab
b.BLOCKS = ["time_figure", "market_rating", "connections_rating"]                   # the last reads the second's features
f = test_lab.made_up(700); f["horse_age"] = 4.0
with sqlite3.connect("x.db") as c: f[core.KEY].astype(str).to_sql("race_results", c, index=False)
path = b.engine_path("x.db", "cache"); path.parent.mkdir(); f["LR_ORR2"] = np.random.default_rng(0).normal(size=len(f)); fc._write_parquet(f, path)
b.build("x.db", "cache", Path("lab"), allow_missing=True)
lab = core.Lab("lab", live=True); whole, cols = blocks.attach(f.copy(), b.BLOCKS)
i = b.lab_rows(f.assign(race_date=f.race_date.dt.strftime("%Y-%m-%d")))
assert set(cols) < set(lab.names) and "LR_ORR2" in lab.names
for c in cols + ["LR_ORR2"]:
    assert np.array_equal(whole[c].to_numpy(np.float32)[i], lab.col(c), equal_nan=True), c
assert lab.group("mr_lshare") == "market_rating" and (lab.meta.horse_name.to_numpy() == f.horse_name.to_numpy()[i]).all()
print("SAME CELLS", lab._x.shape)
"""


def test_build_writes_what_the_blocks_make(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "LAB_LIVE")} | {"LAB_BASE_DIR": str(tmp_path), "ASHCROFT_FEATURE_FIXES": "1224"}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", BUILD, str(ROOT)], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=300)
    assert "SAME CELLS" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


def test_a_category_code_is_not_a_missing_feature():
    """The engine's matrix may hold the category's text and not its code: build.py makes the codes, so it must not refuse."""
    from research.lab import build
    assert build.lacking(["a", "track_cat", "b", "sex_cat"], {"a", "track"}, {"b"}) == ["sex_cat"]


def test_a_block_shut_out_of_the_ridge_has_no_weight(lab):
    from research.lab import linear as ln
    k, tr, te = lab.folds()[4]
    d = ln.frame(lab, tr, te)
    g = ln.gram(d)
    f = ln.shut(d, ("composite",))
    assert d.groups[d.cols.index("b")] == "composite" and f.max() > 1 and len(d.groups) == len(d.cols)
    ch = ln.select(d, g, f)
    B, _ = ln.final(d, g, ch, f)
    assert np.abs(B[:, f > 1]).max() < 1e-4 < np.abs(B[:, d.cols.index("a")]).max()
    # a test row's price moves nothing: the target of the scored rows and later is never read
    y0, lab.y = lab.y, np.where(np.arange(lab.n) >= te.min(), -9.0 - np.arange(lab.n) % 5, lab.y)
    d2 = ln.frame(lab, tr, te)
    B2, _ = ln.final(d2, ln.gram(d2), ln.select(d2, ln.gram(d2), f), f)
    lab.y = y0
    assert np.array_equal(B, B2)


def test_blocks_are_complete():
    from model import blocks
    from research.lab import build
    assert set(blocks.build_order(build.BLOCKS)) == set(build.BLOCKS) and len(set(build.BLOCKS)) == len(build.BLOCKS)
    assert all(getattr(blocks.load(b), "READS", None) for b in build.BLOCKS)
    assert len(build.SERVED) == 28 and "composite" in build.NEWER


def test_workflow_and_experiments():
    import yaml
    y = yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text())
    assert "concurrency" not in y and y["permissions"] == {"contents": "read", "actions": "read"} and y["env"]["LAB_DIR"] == ".lab_cache"
    e = y["jobs"]["experiment"]
    assert e["strategy"]["max-parallel"] <= 7 and e["strategy"]["fail-fast"] is False and "'[]'" in e["if"]
    up = [s["with"]["path"] for j in y["jobs"].values() for s in j["steps"] if "upload-artifact" in s.get("uses", "")]
    assert up and all(p.startswith("out/") for p in up)
    assert ".lab_cache/" in (ROOT / ".gitignore").read_text().split()
    waiting = list((ROOT / "research/lab/exp").glob("*.py"))
    for f in waiting + list((ROOT / "research/lab/next").glob("*.py")):
        s = f.read_text()
        assert s.lstrip("# \n").startswith(("\"\"\"", "pip:")) and "core.main(" in s, f"{f.name}: a docstring and core.main(run)"
    assert "live" in inspect.signature(core.Lab.__init__).parameters


def test_the_race_loss_has_the_gradient_it_says():
    from research.lab.race_trees import RaceLoss, RelLoss
    rng = np.random.default_rng(1)
    race = np.repeat([4, 9, 2], [3, 6, 4])
    ly = np.concatenate([np.log(rng.dirichlet(np.ones(n))) for n in (3, 6, 4)])
    for f in (RaceLoss(race, ly, 0.3, 10.0), RaceLoss(race, ly, 0.3, 0.0), RaceLoss(race, ly, 0.3, 10.0, 0.0), RelLoss(race, ly)):
        u = rng.normal(size=13)
        g, h = f(u)
        e = np.eye(13) * 1e-5
        assert np.allclose(g, [(f.value(u + x) - f.value(u - x)) / 2e-5 for x in e], atol=1e-5) and (h > 0).all()
        assert np.allclose(f(u + 3.7)[0], g)                      # a race's level is free
    with pytest.raises(ValueError):
        RaceLoss(np.array([1, 2, 1]), ly[:3])


def test_race_trees_fit_a_fold_on_training_rows_only(lab, monkeypatch):
    from research.lab import race_trees as rt
    seen = []
    monkeypatch.setattr(lab, "X", lambda rows, names=None, fold=None, X=lab.X: seen.append(np.asarray(rows)) or X(rows, names, fold))
    p = dict(num_leaves=7, min_child_samples=20)
    race = rt.fit(lab, "t", folds=(1,), params=p, rounds=60, extra=rt.ridge_columns, report=False)
    k, tr, te = lab.folds()[1]
    assert np.array_equal(race[0][0], te) and np.isfinite(race[0][1]).all() and not np.isin(seen[0], te).any() and seen[0].max() < te.min()
    hub = rt.fit(lab, "t", kl=None, folds=(1,), params=p, rounds=60, groups_out=("composite",) if "composite" in lab.groups() else (), report=False)
    assert np.isfinite(hub[0][1]).all()


def test_the_report_reads_prices_curve_matched(lab, capsys, monkeypatch):
    rng = np.random.default_rng(5)
    monkeypatch.setattr(lab, "base", lambda n, b=lab.base: b("cx2") * 0.9 if n == "fxhm_rx16_stn" else b(n))
    out = lab.report("m", np.where(lab.fold >= 0, lab.y + rng.normal(0, .3, lab.n), np.nan))
    text = capsys.readouterr().out
    assert "Curve matched" in text and "was not made" not in text, text[-3000:]
    m = out["matched"]
    assert set(m["paired"]) >= {"m less gate_fxhm", "pool (cx2, rx16, m) less pool (cx2, rx16)"} and m["level"]["m"]["curve"]["error"] < 1


def test_the_second_stage_reads_earlier_months_only(lab, monkeypatch, capsys):
    from research.lab import stage2 as s2
    monkeypatch.setattr(s2, "WARM", 100)
    monkeypatch.setattr(s2, "MAX_TREES", 50)
    P = {"gate": lab.base("gate_fxhm")}
    w = s2.frame(lab, P)
    assert len(w) and (w.groupby("race").size() >= 3).all()
    X = np.column_stack([s2.shape(w, "gate"), lab.X(w["at"].to_numpy())])
    small = {"min_data_in_leaf": 20, "feature_fraction": 0.5}
    u, f, book, _ = s2.walk(w, "gate", X, "A", small)
    m = sorted(w["month"][np.isfinite(u)].unique())
    cut = m[len(m) // 2]
    v = w.copy()
    late = (v["month"] > cut).to_numpy()
    v.loc[late, "bsp"] = np.random.default_rng(2).permutation(v.loc[late, "bsp"].to_numpy())      # later prices changed: nothing before moves
    u2, f2, _, _ = s2.walk(v, "gate", X, "A", small)
    now = np.isfinite(u) & ~late
    assert now.any() and np.array_equal(u[now], u2[now]) and np.array_equal(f[now], f2[now])
    from model import race_book as rb
    g = rb.race_codes(w["race"])
    w["q"] = rb.normalise_within(1 / w["bsp"].to_numpy(float), g)
    for a, z in (("L", u), ("A", u + f)):
        w["lq_" + a] = np.where(np.isfinite(z), rb.group_log_softmax(np.nan_to_num(z), g), np.nan)
        w["book_" + a], w["px_" + a] = book, w["gate"]
    s = w[np.isfinite(u)].reset_index(drop=True)
    r = s2.read(s, "A", "L")
    assert np.isfinite(r["ce"]).all() and "bets" in s2.money(s, "A")


def test_an_older_price_is_read_from_its_zip(lab, monkeypatch):
    import io
    import zipfile

    from research.lab import stage2 as s2
    from research.strat100 import data_a as da
    m = lab.meta[lab.meta["race_date"] < "2024-12-28"]
    o = m[core.KEY].assign(predicted_bfsp=np.exp(-lab.y[m.index]) * 1.1, won=0)
    o = o.drop(index=o.index[5])                                    # a runner without a price: its race is left out
    z = zipfile.ZipFile(io.BytesIO(), "w")
    z.writestr("out/oos_stack_b.csv", o.to_csv(index=False))
    monkeypatch.setattr(da, "_artifact_zips", lambda *a: [("research-iter124b-1", z)])
    u = s2.earlier(lab, 1, "research-iter124b", "oos_stack_b.csv")
    ok = np.isfinite(u)
    assert np.allclose(u[ok], lab.y[ok], atol=1e-6) and not ok[lab.race == lab.race[m.index[5]]].any() and ok.sum() == len(m) - (lab.race == lab.race[m.index[5]]).sum()


def test_the_plain_sum_learns_from_earlier_folds_only(lab, monkeypatch):
    from research.lab import leftover as lo, linear as ln
    monkeypatch.setattr(ln, "HOLD", 0)
    monkeypatch.setattr(lo, "FEW", 500)
    rows = np.flatnonzero(lab.fold >= 0)
    u, every = lab.base("cx2")[rows], None
    R = lo.Rows(lab, rows, lab.fold[rows])
    every = np.ones(len(R.groups), bool)
    c, v, w = lo.walk(R, u, every)
    late = R.label > 2
    R.y, R.ly = np.where(late, -R.y, R.y), np.where(late, np.random.default_rng(0).permutation(R.ly), R.ly)       # what comes later is changed
    c2, v2, _ = lo.walk(R, u, every)
    now = np.isfinite(v) & (R.label <= 3)
    assert now.any() and np.isnan(v[R.label == 0]).all() and np.array_equal(v[now & ~late], v2[now & ~late]) and np.array_equal(v[R.label == 3], v2[R.label == 3])
    assert len(w) == every.sum() and np.abs(v[now] - c[now]).max() > 0

"""The lab's second wave on our own misses (research/lab/misses.py, exp/tree_miss.py, next/seq_long.py): what is read, from which day, and that nothing
later than two days before a race moves its row. Every frame here is MADE UP: it checks code, never horses."""
import importlib.util
import io
import re
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from model import miss_memory as mm
from research.lab import core, misses
from tests.test_lab import folder, lab  # noqa: F401 - the made-up lab

ROOT = Path(__file__).resolve().parents[1]
FROM = "2024-08-01"                                             # the made-up history's first day


@pytest.fixture
def table(folder, monkeypatch, tmp_path):  # noqa: F811
    """A made-up results table (claims, points and a holdout in it), wf_history's file and tree_race's."""
    f = folder[1].copy()
    f["race_date"] = f["race_date"].astype(str).str[:10]
    h = f["horse_name"].str[1:].astype(int)
    letters = lambda x: x.map(lambda k: "".join(chr(97 + int(c)) for c in str(k)))  # noqa: E731
    f["jockey_name"] = "J. " + letters(h % 15) + np.where(np.arange(len(f)) % 4 == 0, " (5)", "")
    f["trainer"], f["stallion"] = "Mr " + letters(h % 20), "Sire " + letters(h % 40) + np.where(np.arange(len(f)) % 3 == 0, " (IRE)", "")
    f["race_code"], f["race_class"] = "", "Class 4"
    db = tmp_path / "horse_racing.db"
    with sqlite3.connect(db) as c:                              # some races list a horse that did not run: no BSP, not in the lab
        pd.concat([f, f.iloc[::50].assign(horse_name="H99999", bfsp=None)]).drop(columns=["raceid"]).to_sql("race_results", c, index=False)
    monkeypatch.setenv("LAB_DB", str(db))
    r = np.random.default_rng(11)
    f["predicted_bfsp"] = np.maximum(1.01, f["bfsp"] * np.exp(r.normal(0, .4, len(f)) + (h % 7 - 3) * .1))
    f.loc[f["race_date"] >= FROM, core.KEY + ["predicted_bfsp"]].assign(block="x").to_csv(tmp_path / "wf_history.csv", index=False)
    (tmp_path / "prices").mkdir()
    f.assign(predicted_bfsp=np.maximum(1.01, f["bfsp"] * np.exp(r.normal(0, .3, len(f)))))[core.KEY + ["predicted_bfsp"]].to_csv(tmp_path / "prices/tree_race.csv", index=False)
    monkeypatch.setenv("LAB_HISTORY_FILE", str(tmp_path / "wf_history.csv"))
    monkeypatch.setenv("LAB_EARLIER_DIR", str(tmp_path / "prices"))
    return f


def test_history_and_earlier_prices(table, lab, monkeypatch, capsys, tmp_path):  # noqa: F811
    d, u = lab.meta["race_date"], lab.history()
    assert np.array_equal(np.isfinite(u), (d >= FROM).to_numpy())
    want = pd.Series(table["predicted_bfsp"].to_numpy(), index=pd.MultiIndex.from_frame(table[core.KEY])).reindex(pd.MultiIndex.from_frame(lab.meta[core.KEY])).to_numpy()
    assert np.allclose(u, lab.race_softmax(np.where(d >= FROM, -np.log(want), np.nan)), equal_nan=True)
    e = lab.earlier(0, "tree_race")
    assert np.array_equal(np.isfinite(e), lab.fold >= 0) and " 0 of days not opened" not in capsys.readouterr().out          # the file held the holdout
    # from a run: the artifact of that very name, not one that begins with it
    from research.strat100 import data_a as da
    monkeypatch.delenv("LAB_EARLIER_DIR")
    monkeypatch.delenv("LAB_HISTORY_FILE")

    def zipped(name, file):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr(f"lab/{name}.csv", (tmp_path / file).read_text())
            z.writestr(f"{name}.txt", "lab: 9 runners (0.1s; matrix 0ther)\n[  2.0m] fold 0: 9 columns: 2,100 rounds at rate 0.086\n")
        return zipfile.ZipFile(b)
    monkeypatch.setattr(da, "_artifact_zips", lambda run, prefix, cache: [("lab-tree_race_lin", zipped("tree_race_lin", "wf_history.csv")), ("lab-tree_race", zipped("tree_race", "prices/tree_race.csv")),
                                                                          ("lab-wf_history", zipped("wf_history", "wf_history.csv"))])
    capsys.readouterr()
    lab.info["key"] = "th1s"
    assert np.array_equal(lab.earlier(5, "tree_race"), e, equal_nan=True)
    said = capsys.readouterr().out                                                     # what the control was fitted on, and for how long
    assert "WARNING: tree_race was fitted on matrix 0ther" in said and "2,100 rounds at rate 0.086" in said
    lab._bases.clear()
    monkeypatch.setattr(core, "HISTORY_RUN", 0)
    with pytest.raises(ValueError, match="no run named"):
        lab.history()
    monkeypatch.setattr(core, "HISTORY_RUN", 5)
    assert np.array_equal(lab.history(), u, equal_nan=True)
    with pytest.raises(da.NoData):
        lab.earlier(5, "tree_hub")


def test_people_are_keyed_as_the_memory_keys_them(table, folder, lab, monkeypatch):  # noqa: F811
    p = lab.people()
    at = table.drop_duplicates(core.KEY, keep="last").set_index(core.KEY).loc[list(map(tuple, lab.meta[core.KEY].to_numpy()))]
    assert list(p["jockey"]) == [mm.name_key(x) for x in at["jockey_name"]] and list(p["trainer"]) == [mm.name_key(x) for x in at["trainer"]]
    assert list(p["stallion"]) == [mm.horse_key(x) for x in at["stallion"]] and p["jockey"].nunique() <= 15 and p["stallion"].nunique() <= 40
    days = core._db_rows(["trainer"], FROM)["race_date"]
    assert days.min() >= FROM and days.max() < core.HOLDOUT
    monkeypatch.setenv("LAB_LIVE", "1")
    both = core.Lab(folder[0])
    assert both.people()["trainer"].ne("").all() and not core._db_rows([], "2021-01-01", True)["race_date"].between(core.HOLDOUT, "2026-09-30").any()
    monkeypatch.setattr(lab, "meta", lab.meta.assign(track="elsewhere"))
    with pytest.raises(ValueError, match="keys are not the matrix's"):
        lab.people()
    monkeypatch.setenv("LAB_DB", "nowhere.db")
    with pytest.raises(FileNotFoundError, match="needs: db"):
        lab.people()


def test_the_columns_are_the_memorys_terms(table, lab):  # noqa: F811
    m, people, r = lab.meta, lab.people(), np.random.default_rng(3)
    u = lab.race_softmax(lab.y + r.normal(0, .4, lab.n) + (m["horse_name"].str[1:].astype(int) % 7 - 3) * .1)
    C, C1 = (misses.columns(misses.memory(m, people, lag=k), u) for k in (2, 1))
    assert list(C) == misses.NAMES and all(len(c) == lab.n and c.dtype == np.float32 for c in C.values())
    coef = {"own": 0.8099451107914821, "riv": 0.7722498338740942, "jky": 0.766751139624226, "trn": 0.0}
    f = pd.DataFrame({"date": m["race_date"], "race": m["race"], "horse": m["horse_name"], "track": m["track"], "race_type": m["code"].map(mm._CODE_TYPE).fillna(""), "code": m["code"],
                      "dist": m["dist"], "price": np.exp(-u), "jockey": people["jockey"], "trainer": people["trainer"], "bsp": m["bfsp"]})
    day = pd.to_datetime(m["race_date"])
    for d in np.unique(m["race_date"])[[200, 300, 400]]:                         # at a lag of one day they are the served code's own numbers
        now, past = (m["race_date"] == d).to_numpy(), (m["race_date"] < d).to_numpy()
        for t, c in (("trn", "trainer"), ("sire", "stallion")):                 # the sire is read the trainer's way
            x = f.assign(trainer=people[c])
            got = mm.apply(x[now].drop(columns="bsp").assign(price=5.0), x[past], coef)
            assert np.allclose(got["mem_trn"], np.nan_to_num(C1[f"ms_{t}"][now]), atol=1e-5), (d, t)
            for q in ("own", "riv", "jky"):
                assert np.allclose(got[f"mem_{q}"], np.nan_to_num(C1[f"ms_{q}"][now]), atol=1e-5), (d, q)
        assert np.allclose(got["mem_shift"], lab.centre(np.nan_to_num(C1["ms_mem"]))[now], atol=1e-5)
    assert np.ptp(C["ms_mem"][np.isfinite(C["ms_mem"])]) > .1
    # by hand: the last three misses known, how many, how long ago
    miss = lab.centre(np.log(m["bfsp"].to_numpy()) + u)
    n = day.to_numpy().astype("datetime64[D]").astype(int)
    for i in np.random.default_rng(0).choice(lab.n, 40):
        j = np.flatnonzero((m["horse_name"] == m["horse_name"][i]).to_numpy() & (n <= n[i] - 2) & (n >= n[i] - mm.MAX_AGE) & np.isfinite(miss))
        j = j[np.argsort(-n[j], kind="stable")]
        assert C["ms_n"][i] == len(j) and (np.isnan(C["ms_days"][i]) if not len(j) else C["ms_days"][i] == n[i] - n[j[0]])
        if len(set(n[j])) == len(j):
            want = np.r_[miss[j[:3]], [np.nan] * 3][:3]
            assert np.allclose([C[f"ms_l{k}"][i] for k in (1, 2, 3)], want, atol=1e-6, equal_nan=True)


def test_nothing_later_than_two_days_before_moves_a_row(table, lab):  # noqa: F811
    m, people, u = lab.meta, lab.people(), lab.history()
    d = pd.to_datetime(m["race_date"])
    cut = d.iloc[lab.n // 2]
    late = (d >= cut - pd.Timedelta(days=1)).to_numpy()
    r = np.random.default_rng(1)
    A = misses.columns(misses.memory(m, people), u)
    B = misses.columns(misses.memory(m.assign(bfsp=np.where(late, 2 + 50 * r.random(lab.n), m["bfsp"])), people), np.where(late, lab.race_softmax(r.normal(size=lab.n)), u))
    sofar = (d <= cut).to_numpy()
    for n in misses.NAMES:
        assert np.allclose(A[n][sofar], B[n][sofar], atol=1e-5, equal_nan=True), n
    assert not np.allclose(A["ms_mem"][~sofar], B["ms_mem"][~sofar], atol=1e-2, equal_nan=True)
    # with the later days not there at all the same; and the test can fail: at a lag of one day the day before does move that day's rows
    D = misses.columns(misses.memory(m[sofar].copy(), people[sofar]), u[sofar])
    assert all(np.allclose(A[n][sofar], D[n], atol=1e-5, equal_nan=True) for n in misses.NAMES)
    A, B = (misses.columns(misses.memory(x, people, lag=1), u) for x in (m, m.assign(bfsp=np.where(late, 2 + 50 * r.random(lab.n), m["bfsp"]))))
    assert any(not np.allclose(A[n][sofar], B[n][sofar], atol=1e-3, equal_nan=True) for n in ("ms_jky", "ms_trn", "ms_sire"))


def test_the_refit_reads_earlier_folds_only(table, lab):  # noqa: F811
    M, u = misses.memory(lab.meta, lab.people()), lab.history()
    p, a = misses.refitted(M, u, lab.fold)
    late = lab.fold >= 3
    _, b = misses.refitted(M, np.where(late, lab.race_softmax(np.random.default_rng(2).normal(size=lab.n)), u), lab.fold)
    assert set(a) == {1, 2, 3, 4} and all(a[k] == pytest.approx(b[k], abs=1e-7) for k in (1, 2, 3)) and a[4] != pytest.approx(b[4], abs=1e-3)
    s = lab.fold >= 0
    assert np.isfinite(p[s]).all() and np.allclose(np.bincount(lab.race[s], np.exp(p[s]))[np.unique(lab.race[s])], 1)


def _load(f):
    s = importlib.util.spec_from_file_location(Path(f).stem, ROOT / "research/lab" / f)
    x = importlib.util.module_from_spec(s)
    s.loader.exec_module(x)
    return x


def test_tree_miss_from_end_to_end(table, lab, monkeypatch, capsys, tmp_path):  # noqa: F811
    from research.lab import race_trees as rt
    seen = {}
    monkeypatch.setattr(rt, "fit", lambda lab, tag, extra=None, fit=rt.fit, **kw: seen.update(extra(lab, 0, np.arange(7), 5)) or fit(lab, tag, extra=extra, **kw))
    here = sorted((ROOT / "research/lab").glob("*/tree_miss.py"))[0]
    out = _load(here).run(lab, params=dict(num_leaves=7, min_child_samples=20), rounds=30)
    text = capsys.readouterr().out
    assert list(seen) == misses.NAMES and all(len(c) == 7 for c in seen.values())
    assert "curve matched" in text and "tree_miss + memory refitted" in out["curve matched"] and "less" in out["outside"]["tree_miss"] and (tmp_path / "lab/tree_miss.csv").exists()


def test_seq_long_from_end_to_end(table, lab, monkeypatch, capsys):  # noqa: F811
    sl = pytest.importorskip("model.seq_layer")
    monkeypatch.setattr(sl, "ROUNDS", 10)
    monkeypatch.setattr(sl, "WARM", 20)
    x = _load(sorted((ROOT / "research/lab").glob("*/seq_long.py"))[0])
    monkeypatch.setattr(x, "SINCE", {"2023": "2024-10-15", "2021": FROM})
    monkeypatch.setattr(lab, "base", lambda n, b=lab.base: b("cx2") * 0.9 if n == "fxhm_rx16_stn" else b(n))
    out = x.run(lab)
    text = capsys.readouterr().out
    scored = re.findall(r"([\d,]+) of ([\d,]+) scored, our", text)
    assert len(scored) == 20 and all(a == b for a, b in scored), scored                                   # a non-runner loses no race
    assert "less" in out["half"]["curve matched"]["half + layer since 2021"], text[-3000:]


def test_an_experiment_that_needs_the_database_says_so():
    y = yaml.safe_load((ROOT / ".github/workflows/research-lab.yml").read_text())
    steps = y["jobs"]["experiment"]["steps"]
    get = [s for s in steps if s.get("uses", "").endswith("fetch-db")]
    assert len(get) == 1 and get[0]["if"] == "steps.needs.outputs.db == 'yes'" and get[0]["env"] == [s for s in y["jobs"]["matrix"]["steps"] if s.get("uses", "").endswith("fetch-db")][0]["env"]
    order = [s.get("name", "") for s in steps]
    assert order.index("Does it read the database?") < steps.index(get[0]) < next(i for i, n in enumerate(order) if n.startswith("Run "))
    for f in (ROOT / "research/lab").glob("*/*.py"):
        s = f.read_text()
        if ".people(" in s or ".results(" in s or "_db_rows(" in s:
            assert "\n# needs: db\n" in s, f"{f.name} reads the database and does not say so"

"""research/shadow/candidate.py: a morning priced from its card, end to end, on MADE-UP racing and small boosters: it checks code, never horses."""
import gzip
import io
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_seq_layer import toy  # noqa: E402

from model import seq_layer as sl  # noqa: E402
from research.lab import frozen, pool  # noqa: E402
from research.shadow import candidate as sc  # noqa: E402

NAMES, DAY = ["a", "b", "g_cat"], "2027-01-10"


def table(x) -> pd.DataFrame:
    """The toy's runs as race_results holds them."""
    return pd.DataFrame({"race_date": x.date, "track": x.race.str.split("|").str[0], "race_time": x.race.str.split("|").str[1], "horse_name": x.horse, "race_type": x.kind,
                         "race_code": "", "race_name": "", "surface_type": "Turf", "going_description": x.going, "dist_furlongs": x.dist, "race_class": "Class 4", "jockey_name": x.jockey,
                         "trainer": x.trainer, "placing_numerical": x.placing, "total_dst_bt": 1.0, "official_rating": 80.0, "number_of_runners": 8, "bfsp": x.bsp})


@pytest.fixture(scope="module")
def frozen_files(tmp_path_factory):
    """What setup() stores, small."""
    import lightgbm as lgb
    d, r = tmp_path_factory.mktemp("model"), np.random.default_rng(2)
    X = np.column_stack([r.normal(size=(4000, 2)), r.integers(0, 3, 4000)]).astype(np.float32)
    P = {"members": ["main", "ce"], "form": "pos", "weights": [.5, .5, .4, .5, .4, .6]}
    for i, m in enumerate(P["members"]):
        b = lgb.train(dict(objective="regression", verbose=-1, num_leaves=7, seed=i), lgb.Dataset(X, X[:, i] * .5 + r.normal(0, .2, 4000)), 20)
        frozen.save(d, m, b, NAMES)
    (d / "pool.json").write_text(json.dumps(P))
    (d / "frozen_lab.json").write_text(json.dumps({"names": NAMES, "groups": {n: "engine" for n in NAMES}, "cats": {"g_cat": ["", "x", "y"]}}))
    x = toy()
    C = sl.columns(x, sl.History(x))
    trees = [lgb.train(dict(objective="regression", verbose=-1, num_leaves=15, min_child_samples=20, seed=i), lgb.Dataset(C, C["mem"] + .2 * C["r1_miss"].fillna(0)), 30) for i in (1, 2)]
    sl.save({"trees": trees, "nets": [], "holes": False}, d)               # boosters that follow our own misses
    old = x.assign(date=(pd.to_datetime(x.date) + pd.Timedelta(days=640)).dt.strftime("%Y-%m-%d"))          # October 2026 to January 2027
    t = table(old)
    past = t.loc[t.race_date < sc.FIRST, sc.KEY].assign(price=old.price)
    (d / "past_prices.csv.gz").write_bytes(gzip.compress(past.to_csv(index=False).encode()))
    return {f"{sc.HOME}/model/{f.name}": f.read_bytes() for f in d.iterdir()}, t, old


@pytest.fixture
def world(frozen_files, tmp_path, monkeypatch):
    s3, t, old = dict(frozen_files[0]), frozen_files[1], frozen_files[2]
    monkeypatch.setattr(sc, "DB", str(tmp_path / "x.db"))
    monkeypatch.setattr(sc, "put", lambda k, raw: s3.__setitem__(f"{sc.HOME}/{k}", raw))
    monkeypatch.setattr(sc.data_b, "_get", s3.get)
    monkeypatch.setattr(sc.data_b, "_ls", lambda p: sorted(k for k in s3 if k.startswith(p)))
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    card = t[t.race_date == DAY].reset_index(drop=True)
    s3[f"racecards/{DAY}_0305.csv"] = card.to_csv(index=False).encode()
    s3[f"racecards/{DAY}_0905.csv"] = b"the second card is never read"
    for d in pd.date_range(sc.FIRST, "2027-01-09").strftime("%Y-%m-%d"):                   # the shadow's own mornings
        s3[f"{sc.HOME}/{d}.csv"] = t.loc[t.race_date == d, sc.KEY].assign(price=old.price).to_csv(index=False).encode()

    def child(cmd, **k):
        assert cmd[-3:-1] == ["--features", DAY] and k["env"]["ASHCROFT_FEATURE_FIXES"] == "1224" and "MISS_MEMORY_FILE" not in k["env"]
        x, r = pd.read_csv(f"{cmd[-1]}/card.csv", dtype={"race_time": str}), np.random.default_rng(5)
        f = pd.DataFrame({"f:a": r.normal(size=len(x)), "f:b": r.normal(size=len(x)), "f:g_cat": r.integers(0, 3, len(x))}).astype(np.float32)
        pd.concat([x[sc.KEY + [*sc.RACE, "jockey_name", "trainer"]].assign(code="flat"), f], axis=1).to_parquet(f"{cmd[-1]}/features.parquet")
        return SimpleNamespace(returncode=0, stdout="built", stderr="")
    monkeypatch.setattr(sc.subprocess, "run", child)
    monkeypatch.setenv("MISS_MEMORY_FILE", "x")

    def results(change=None):
        with sqlite3.connect(sc.DB) as c:
            (change(t.copy()) if change else t).to_sql("race_results", c, index=False, if_exists="replace")
    results()
    return SimpleNamespace(s3=s3, results=results, read=lambda: pd.read_csv(io.BytesIO(s3[f"{sc.HOME}/{DAY}.csv"]), dtype={"race_time": str}), card=card)


def test_a_morning_is_priced_once_and_whole(world, capsys):
    sc.morning(DAY, wait=0)
    d = world.read()
    assert len(d) == len(world.card) and (d[["main", "ce", "price", "price_layer"]] > 1).all().all() and d["card"].eq(f"{DAY}_0305.csv").all()
    g = d.groupby(["track", "race_time"])
    for c in ("main", "ce", "price", "price_layer"):
        assert np.allclose(g[c].agg(lambda p: (1 / p).sum()), 1, atol=1e-6)
    assert d["shift"].abs().max() > 1e-3
    out = capsys.readouterr().out
    assert "stored at" in out and "blind" not in out                       # a day of the test: nothing beside it
    was = world.s3[f"{sc.HOME}/{DAY}.csv"]
    sc.morning(DAY, wait=0)
    assert world.s3[f"{sc.HOME}/{DAY}.csv"] is was and "priced already" in capsys.readouterr().out


def test_nothing_after_two_days_before_moves_a_price(world):
    sc.morning(DAY, wait=0)
    was = world.read()
    late = lambda t: t.assign(bfsp=np.where(t.race_date >= "2027-01-09", 999.0, t.bfsp), placing_numerical=np.where(t.race_date >= "2027-01-09", 1, t.placing_numerical))  # noqa: E731
    world.results(late)
    world.s3[f"{sc.HOME}/2027-01-09.csv"] = b"race_date,track,race_time,horse_name,price\n2027-01-09,T0,1.00,Nobody,5\n"
    sc.morning(DAY, wait=0, again=True)
    pd.testing.assert_frame_equal(world.read().drop(columns="written"), was.drop(columns="written"))
    world.results(lambda t: t.assign(bfsp=np.where(t.race_date == "2027-01-08", 1.5 + np.arange(len(t)) % 50, t.bfsp)))        # two days before is read
    sc.morning(DAY, wait=0, again=True)
    assert np.abs(world.read()["shift"] - was["shift"]).max() > 1e-6


def test_the_layer_reads_the_shadows_own_prices(world, capsys):
    sc.morning(DAY, wait=0)
    was = world.read()
    del world.s3[f"{sc.HOME}/2027-01-02.csv"]
    sc.morning(DAY, wait=0, again=True)
    assert "no shadow price on 1 earlier days: 2027-01-02" in capsys.readouterr().out
    assert np.abs(world.read()["shift"] - was["shift"]).max() > 1e-6 and np.allclose(world.read()["price"], was["price"])


def test_no_card_and_a_failed_build_store_nothing(world, monkeypatch):
    with pytest.raises(SystemExit, match="no stored card"):
        sc.morning("2027-01-11", wait=0)
    monkeypatch.setattr(sc.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="KeyError: x"))
    with pytest.raises(SystemExit, match="the features failed"):
        sc.morning(DAY, wait=0)
    assert f"{sc.HOME}/{DAY}.csv" not in world.s3


def test_the_pool_takes_a_card_in_any_order():
    r = np.random.default_rng(0)
    L, race, P = r.normal(size=(40, 2)), np.repeat(["x", "y", "z", "w"], 10), {"form": "pos", "weights": [.5, .5, .4, .5, .4, .6]}
    want, o = sc.pooled(L, race, P), r.permutation(40)
    assert np.allclose(sc.pooled(L[o], race[o], P), want[o])
    p = pool.Pool("pos")
    p.w = np.array(P["weights"])
    k = np.argsort(race, kind="stable")
    assert np.allclose(want[k], p.predict(L[k], pool.starts(race[k])))


def test_setup_gathers_what_a_morning_needs(frozen_files, monkeypatch):
    """The lab's artifacts, made up: every file there, the blind days pooled and joined to the past, a locked day refused."""
    import zipfile
    files, t = {k.rsplit("/", 1)[1]: v for k, v in frozen_files[0].items()}, frozen_files[1]
    P = {"members": list(sc.BLIND), "form": "pos", "weights": [.25] * 12}

    def zipped(names):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n, raw in names.items():
                z.writestr(f"lab/{n}", raw)
        return zipfile.ZipFile(b)
    live = t[(t.race_date >= "2026-11-01") & (t.race_date < "2026-12-22")]
    old = lambda day: pd.DataFrame({"race_date": [day], "track": "T", "race_time": "1.00", "horse_name": "Old", "price": 4.0}).to_csv(index=False).encode()  # noqa: E731
    arts = {f"lab-cand_fit_{p}": zipped({f"frozen_{m}.txt": b"t", f"frozen_{m}.json": b"{}", **({f"frozen_{m}_{k}.csv": b"c"} if k else {}), **({"frozen_lab.json": b"{}"} if p == "m" else {})})
            for p, m, k in (("m", "main", "ridge"), ("c", "ce", ""), ("p", "main_plain", "sum"), ("q", "ce_plain", ""))}
    layer = {"pool.json": json.dumps(P), "layer.json": b"{}", "trees_0.txt": files["trees_0.txt"], "trees_1.txt": b"t", "net_0.json": b"{}", "net_1.json": b"{}"}
    arts["lab-cand_layer"] = zipped({**layer, "past_prices.csv": old("2026-03-01")})
    r = np.random.default_rng(1)
    for name, (f, _, col) in sc.BLIND.items():
        arts[f"lab-{f}"] = zipped({f"{f}.csv": live[sc.KEY].assign(**{col: np.exp(r.uniform(.5, 4, len(live)))}).to_csv(index=False)})
    s3 = {}
    monkeypatch.setattr(sc.data_a, "_artifact_zips", lambda run, name, c: [(name, arts[name])] if name in arts else [])
    monkeypatch.setattr(sc, "put", s3.__setitem__)
    sc.setup()
    past = pd.read_csv(io.BytesIO(gzip.decompress(s3["model/past_prices.csv.gz"])))
    assert len(past) == len(live) + 1 and np.allclose(past[past.race_date > "2026-10"].groupby(["race_date", "track", "race_time"])["price"].agg(lambda p: (1 / p).sum()), 1, atol=1e-6)
    arts["lab-cand_layer"] = zipped({**layer, "past_prices.csv": old("2026-05-01")})
    with pytest.raises(SystemExit, match="a locked day"):
        sc.setup()
    arts["lab-cand_layer"] = zipped({k: v for k, v in layer.items() if k != "trees_1.txt"} | {"past_prices.csv": old("2026-03-01")})
    with pytest.raises(SystemExit, match="trees_1.txt"):
        sc.setup()

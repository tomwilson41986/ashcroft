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
    (d / "memory.json").write_text(json.dumps({"own": .8, "riv": .6, "jky": .5}))
    past = t.loc[t.race_date <= "2026-12-21", sc.KEY].assign(price=old.price)
    (d / "past_prices.csv.gz").write_bytes(gzip.compress(past.to_csv(index=False).encode()))
    return {f"{sc.HOME}/model/{f.name}": f.read_bytes() for f in d.iterdir()}, t, old


@pytest.fixture
def world(frozen_files, tmp_path, monkeypatch):
    s3, t, old = dict(frozen_files[0]), frozen_files[1], frozen_files[2]
    monkeypatch.setattr(sc, "DB", str(tmp_path / "x.db"))

    def put(k, raw, once=False):
        if once and f"{sc.HOME}/{k}" in s3:
            return False
        s3[f"{sc.HOME}/{k}"] = raw
        return True
    monkeypatch.setattr(sc, "put", put)
    monkeypatch.setattr(sc.data_b, "_get", s3.get)
    monkeypatch.setattr(sc.data_b, "_ls", lambda p: sorted(k for k in s3 if k.startswith(p)))
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    card = t[t.race_date == DAY].reset_index(drop=True)
    s3[f"racecards/{DAY}_0305.csv"] = card.to_csv(index=False).encode()
    s3[f"racecards/{DAY}_0905.csv"] = b"the second card is never read"
    for d in pd.date_range("2026-12-22", "2027-01-09").strftime("%Y-%m-%d"):                   # the shadow's own mornings
        s3[f"{sc.HOME}/{d}.csv"] = t.loc[t.race_date == d, sc.KEY].assign(price=old.price).to_csv(index=False).encode()

    def child(cmd, **k):
        assert cmd[-3:-1] == ["--features", DAY] and k["env"]["ASHCROFT_FEATURE_FIXES"] == "1224" and "MISS_MEMORY_FILE" not in k["env"]
        x, r = pd.read_csv(f"{cmd[-1]}/card.csv", dtype={"race_time": str}), np.random.default_rng(5)
        f = pd.DataFrame({"f:a": r.normal(size=len(x)), "f:b": r.normal(size=len(x)), "f:g_cat": r.integers(0, 3, len(x))}).astype(np.float32)
        pd.concat([x[sc.KEY + [*sc.RACE, "jockey_name", "trainer"]].assign(code="flat"), f], axis=1).to_parquet(f"{cmd[-1]}/features.parquet")
        Path(cmd[-1], "said.json").write_text(json.dumps({"history_to": "2027-01-08", "empty_features": []}))
        return SimpleNamespace(returncode=0, stdout="built", stderr="")
    monkeypatch.setattr(sc.subprocess, "run", child)
    monkeypatch.setenv("MISS_MEMORY_FILE", "x")

    def results(change=None):
        with sqlite3.connect(sc.DB) as c:
            (change(t.copy()) if change else t).to_sql("race_results", c, index=False, if_exists="replace")
    results()
    def read(late=""):
        return pd.read_csv(io.BytesIO(s3[f"{sc.HOME}/{late}{DAY}.csv"]), dtype={"race_time": str})

    def again():
        """The same morning made afresh: a day of the test is never priced twice, so its file goes first."""
        s3.pop(f"{sc.HOME}/{DAY}.csv", None), s3.pop(f"{sc.HOME}/{DAY}.json", None)
        sc.morning(DAY, wait=0)
    return SimpleNamespace(s3=s3, results=results, read=read, card=card, again=again)


def test_a_morning_is_priced_once_and_whole(world, capsys):
    sc.morning(DAY, wait=0)
    d = world.read()
    assert len(d) == len(world.card) and (d[["main", "ce", "price", "price_layer"]] > 1).all().all() and d["card"].eq(f"{DAY}_0305.csv").all()
    g = d.groupby(["track", "race_time"])
    for c in ("main", "ce", "price", "price_layer"):
        assert np.allclose(g[c].agg(lambda p: (1 / p).sum()), 1, atol=1e-6)
    assert d["shift"].abs().max() > 1e-3
    out = capsys.readouterr().out
    assert "priced from" in out and "blind" not in out                       # a day of the test: nothing beside it
    was = world.s3[f"{sc.HOME}/{DAY}.csv"]
    sc.morning(DAY, wait=0)
    assert world.s3[f"{sc.HOME}/{DAY}.csv"] is was and "priced already" in capsys.readouterr().out


def test_a_day_of_the_test_is_written_once_whatever_the_listing_says(world, monkeypatch, capsys):
    sc.morning(DAY, wait=0)
    was, said = world.s3[f"{sc.HOME}/{DAY}.csv"], json.loads(world.s3[f"{sc.HOME}/{DAY}.json"])
    assert said["runners"] == len(world.card) and said["card"].endswith(f"{DAY}_0305.csv") and len(said["model_sha256"]) == 64 and not said["late"] and said["filled"] == {}
    assert said["racing_days_without_our_price"] == [] and said["history_to"] == "2027-01-08"
    with pytest.raises(SystemExit, match="priced once"):
        sc.morning(DAY, wait=0, again=True)
    monkeypatch.setattr(sc, "held", dict)                                  # the listing fails: the write itself refuses
    monkeypatch.setattr(sc, "ours", lambda day, past, h: (past, []))
    sc.morning(DAY, wait=0)
    assert world.s3[f"{sc.HOME}/{DAY}.csv"] is was and "and kept" in capsys.readouterr().out


def test_a_price_made_after_the_morning_lies_apart(world, monkeypatch):
    real = sc.datetime
    monkeypatch.setattr(sc, "datetime", SimpleNamespace(now=lambda tz=None: real(2027, 1, 10, 12, 0, tzinfo=tz)))
    sc.morning(DAY, wait=0)
    assert f"{sc.HOME}/{DAY}.csv" not in world.s3 and len(world.read("late/")) == len(world.card) and json.loads(world.s3[f"{sc.HOME}/late/{DAY}.json"])["late"]
    assert sc.held()[DAY] == f"{sc.HOME}/late/{DAY}.csv"                  # a later day's layer reads it


def test_nothing_after_two_days_before_moves_a_price(world):
    sc.morning(DAY, wait=0)
    was = world.read()
    late = lambda t: t.assign(bfsp=np.where(t.race_date >= "2027-01-09", 999.0, t.bfsp), placing_numerical=np.where(t.race_date >= "2027-01-09", 1, t.placing_numerical))  # noqa: E731
    world.results(late)
    world.s3[f"{sc.HOME}/2027-01-09.csv"] = b"race_date,track,race_time,horse_name,price\n2027-01-09,T0,1.00,Nobody,5\n"
    world.again()
    pd.testing.assert_frame_equal(world.read().drop(columns="written"), was.drop(columns="written"))
    world.results(lambda t: t.assign(bfsp=np.where(t.race_date == "2027-01-08", 1.5 + np.arange(len(t)) % 50, t.bfsp)))        # two days before is read
    world.again()
    assert np.abs(world.read()["shift"] - was["shift"]).max() > 1e-6


def test_the_layer_reads_the_shadows_own_prices(world, monkeypatch):
    sc.morning(DAY, wait=0)
    was = world.read()
    del world.s3[f"{sc.HOME}/2027-01-02.csv"]
    world.again()
    assert json.loads(world.s3[f"{sc.HOME}/{DAY}.json"])["racing_days_without_our_price"] == ["2027-01-02"]
    assert np.abs(world.read()["shift"] - was["shift"]).max() > 1e-6 and np.allclose(world.read()["price"], was["price"])
    get = sc.data_b._get
    monkeypatch.setattr(sc.data_b, "_get", lambda k: None if k.endswith("2027-01-03.csv") else get(k))                     # listed and not read: a fault, not a day without racing
    with pytest.raises(SystemExit, match="could not be read"):
        world.again()


def test_a_card_without_a_trip_is_not_priced_at_no_furlongs(world):
    """A feature no training runner was ever without takes its race's median, else the card's; one the trees saw missing is left."""
    import lightgbm as lgb
    r = np.random.default_rng(4)
    X = np.column_stack([r.uniform(5, 25, 3000), np.where(r.random(3000) < .3, np.nan, r.normal(size=3000))]).astype(np.float32)
    b = lgb.train(dict(objective="regression", verbose=-1, num_leaves=15), lgb.Dataset(X, X[:, 0] * .1 + np.nan_to_num(X[:, 1])), 30)
    m, of = {"booster": b, "columns": ["dist_furlongs", "x"], "kind": None, "form": None}, {"engine": ["dist_furlongs", "x"]}
    x = pd.DataFrame({"dist_furlongs": [20., 20, 20, 5, 5, 5, 8, 8], "x": r.normal(size=8)}).astype(np.float32)
    race, told = np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 2), {}
    want = frozen.price(x, race, ["flat"] * 8, m, of, {})
    y = x.assign(dist_furlongs=x["dist_furlongs"].where([True, False, True] + [True] * 5), x=x["x"].where([True] * 7 + [False]))
    got = frozen.price(y, race, ["flat"] * 8, m, of, {}, fill=sc.filled(told))
    assert np.allclose(got[:6], want[:6]) and told == {"dist_furlongs": 1} and not np.allclose(frozen.price(y, race, ["flat"] * 8, m, of, {})[:3], want[:3])
    assert not np.allclose(got[6:], want[6:])


def test_no_card_and_a_failed_build_store_nothing(world, monkeypatch):
    with pytest.raises(SystemExit, match="no stored card"):
        sc.morning("2027-01-11", wait=0)
    monkeypatch.setattr(sc.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="KeyError: x"))
    with pytest.raises(SystemExit, match="the features failed"):
        sc.morning(DAY, wait=0)
    assert f"{sc.HOME}/{DAY}.csv" not in world.s3
    del world.s3[f"{sc.HOME}/model/pool.json"]
    with pytest.raises(SystemExit, match="no frozen model"):
        sc.morning(DAY, wait=0)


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
    arts = {f"lab-cand_fit_{p}": zipped({f"frozen_{m}.txt": b"t", f"frozen_{m}.json": b'{"matrix": "k"}', **({f"frozen_{m}_{k}.csv": b"c"} if k else {}), **({"frozen_lab.json": b"{}"} if p == "m" else {})})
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
    assert set(json.loads(s3["model/memory.json"])) == {"own", "riv", "jky"}
    past = pd.read_csv(io.BytesIO(gzip.decompress(s3["model/past_prices.csv.gz"])))
    assert len(past) == len(live) + 1 and np.allclose(past[past.race_date > "2026-10"].groupby(["race_date", "track", "race_time"])["price"].agg(lambda p: (1 / p).sum()), 1, atol=1e-6)
    arts["lab-cand_layer"] = zipped({**layer, "past_prices.csv": old("2026-05-01")})
    with pytest.raises(SystemExit, match="a locked day"):
        sc.setup()
    arts["lab-cand_layer"] = zipped({k: v for k, v in layer.items() if k != "trees_1.txt"} | {"past_prices.csv": old("2026-03-01")})
    with pytest.raises(SystemExit, match="trees_1.txt"):
        sc.setup()


def test_it_can_touch_nothing_else():
    """No bookmaker's or feed's key, no served file, one place for a write, and GitHub's own machine."""
    root = Path(__file__).resolve().parents[1]
    code, flow = (root / "research/shadow/candidate.py").read_text(), (root / ".github/workflows/shadow-candidate.yml").read_text()
    assert code.count("put_object(") == 1 and 'Key=f"{HOME}/{key}"' in code and sc.HOME == "shadow/candidate_v2"
    assert "runs-on: ubuntu-latest" in flow and not any(w in flow + code for w in ("BETFAIR", "HRB_", "SMTP", "TRADING_LIVE", "predictions/"))

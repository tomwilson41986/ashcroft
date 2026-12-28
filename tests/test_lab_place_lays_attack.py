"""The attack on the place lays (research/lab/*/place_lays_attack_1225.py): days that are never opened stay shut, the morning's list leaves out what the day's late facts move, the
win market's place chance is the repository's own, bets settle by hand, and a verdict says what was registered. Every frame here is MADE UP: it checks code, never horses."""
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
from test_strat100_a_market import toy  # noqa: E402

from research.lab import core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(num_leaves=4, min_child_samples=40, learning_rate=0.1, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=31, verbose=-1,
             metric="None", deterministic=True, force_col_wise=True, num_threads=1)
NAMES = ["fw_nfp_l1", "cr_jk_s", "cr_jk_change", "number_of_runners", "going_numeric", "pounds_num", *(f"noise{i}" for i in range(6)), "near_sp"]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """A lab folder with live rows and its database: the toy market to 24 December 2026, the holdout and the days after the 21st in the tables and not in the lab. What no market of
    the toy knows is split between a feature of the horse's own form and one of its rider."""
    d = tmp_path_factory.mktemp("attack")
    rr, bp = toy(seed=4, until="2026-12-24")
    day = rr["race_date"]
    f = rr[((day >= core.TRAIN_FROM) & (day < core.HOLDOUT)) | day.between(core.LIVE_FROM, core.LAST)]
    f = f.sort_values(["race_date", "race_time", "track"], kind="stable").reset_index(drop=True)
    m = f[core.KEY].astype(str)
    m["race"] = pd.factorize(m["race_date"] + "|" + m["race_time"] + "|" + m["track"])[0].astype(np.int64)
    m["n"] = np.bincount(m["race"])[m["race"]]
    m["bfsp"], m["placing"], m["won"] = f["bfsp"], f["placing_numerical"], (f["placing_numerical"] == 1).astype(float)
    m["nfp"] = 1 - (m["placing"] - 1) / (m["n"] - 1)
    m["lbsc"], m["code"], m["fold"] = 10 * (m["nfp"] - .5), np.where(m["track"].eq("Ascot"), "flat", "aw"), np.where(m["race_date"] >= core.LIVE_FROM, -2, -1)
    r, n = np.random.default_rng(2), len(m)
    knows = lambda sd: (m["placing"] <= 3) + r.normal(0, sd, n)  # noqa: E731
    X = np.stack([knows(1.5), knows(1.5), r.choice([0, 1, np.nan], n), m["n"], r.normal(size=n), r.normal(size=n), *r.normal(size=(6, n)), -np.log(m["bfsp"]) + r.normal(0, .5, n)])
    m.to_parquet(d / "meta.parquet")
    np.save(d / "X.npy", X.astype(np.float32))
    (d / "names.json").write_text(json.dumps({"names": NAMES, "groups": {c: "engine" for c in NAMES}, "cats": {}, "folds": [], "key": "toy"}))
    p = bp[bp["market_type"].eq("place") & bp["race_date"].ge(core.LIVE_FROM)]
    w = bp[bp["market_type"].eq("win")].set_index(["menu_hint", "event_dt", "selection_id"])["race_results_id"]
    ids = [w.get(k) for k in zip(p["menu_hint"], p["event_dt"], p["selection_id"])]
    live = pd.DataFrame({"market_id": p["event_id"].astype(str), "selection_id": p["selection_id"], "race_date": p["race_date"], "market_type": "PLACE", "race_results_id": ids})
    marks = live[["market_id", "selection_id", "race_date"]].assign(mark="off_1", back1=p["bsp"].to_numpy(), lay1=p["bsp"].to_numpy() * 1.03, lay1_size=25.0)
    marks.loc[::5, "lay1"] = 900.0                                                          # an empty book: no offer
    with sqlite3.connect(d / "x.db") as c:
        for name, x in (("race_results", rr), ("betfair_prices", bp), ("betfair_live_markets", live), ("betfair_live_marks", marks)):
            x.to_sql(name, c, index=False)
    return d


def load():
    file = next(f for k in ("exp", "next", "done") if (f := ROOT / f"research/lab/{k}/place_lays_attack_1225.py").exists())
    s = importlib.util.spec_from_file_location("place_lays_attack_1225", file)
    x = importlib.util.module_from_spec(s)
    s.loader.exec_module(x)
    return x


@pytest.fixture
def pl(made, monkeypatch, tmp_path):
    x = load()
    for k, v in {"LAB_DIR": made, "LAB_DB": made / "x.db", "LAB_OUT": tmp_path / "out"}.items():
        monkeypatch.setenv(k, str(v))
    for k in ("LAB_FOLD", "GITHUB_RUN_ID", "GITHUB_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LAB_LIVE", "1")                                                    # as the workflow sets it for every part
    monkeypatch.setattr(x.sp, "PARAMS", SMALL)
    monkeypatch.setattr(x.sp, "SEEDS", range(1, 4))
    monkeypatch.setattr(x.sp, "LEAK", 1e9)
    monkeypatch.setattr(x, "ROUNDS", 40)
    monkeypatch.setattr(x, "MORE", (40, 80))
    monkeypatch.setattr(x.lo, "registered", lambda tag: None)
    return x


def test_the_whole_path_on_a_market_that_misses_something(pl, tmp_path, capsys):
    pl.run()
    said = capsys.readouterr().out
    o = pl.gather(tmp_path / "out")
    assert sorted(o["part"].unique()) == sorted(pl.PARTS) and "Traceback" not in said
    day = o["race_date"].dropna()
    assert not day.between(core.HOLDOUT, "2026-09-30").any() and day.max() <= core.LAST and o.loc[o["part"] != "n", "race_date"].dropna().max() < core.HOLDOUT
    assert o.loc[o["part"] == "n", "race_date"].dropna().min() >= core.LIVE_FROM and set(o["seeds"]) == {3}
    out = pl.reading(o.copy())
    assert set(out) == {"pass", "riders", "morning"} and out["morning"] == "CONFIRMED" and out["pass"] in ("CONFIRMED", "UNRESOLVED")
    text = capsys.readouterr().out
    for words in ("a card alone", "the riders out", "the trees started from both markets", "the win SP's view alone", "GBP1,000 or more matched", "places paid: 3", "the best lay price in the last book",
                  "80 trees a seed", "as registered, fresh days, GBP100", "a card alone, any SP to 50, four years, GBP10 ", "every runner laid at the SP, the four years", "the SP 5% longer", "with those whose SP came under 1.5"):
        assert words in text, words
    assert "nan" not in text.split("5. WHAT IT IS WORTH")[1]
    # the rider's half of the hint is worth something: without it the return falls, and it is the same rule on fewer features
    lay = o[(o["kind"] == "rule") & (o["name"] == pl.LAY) & (o["part"] != "n")].groupby("arm")[["num", "den"]].sum()
    r = lay["num"] / lay["den"]
    assert r["full"] > r["riders"] > 0 and r["full"] > r["morning"] > 0
    # a longer SP costs a layer; a size the horse's money does not hold is cut or dropped
    c = o[(o["kind"] == "price") & (o["part"] != "n")].groupby("name")[["num", "den"]].sum()
    c = c["num"] / c["den"]
    assert r["full"] > c["the SP 1% longer"] > c["the SP 5% longer"] > c["the SP 10% longer"]
    w = o[(o["kind"] == "worth") & (o["arm"] == "full")].groupby("name")[["num", "den", "asked", "bets"]].sum()
    assert (w["den"] <= w["asked"] + 1e-6).all() and w.loc["GBP100", "den"] / w.loc["GBP100", "asked"] < w.loc["GBP10", "den"] / w.loc["GBP10", "asked"]
    big = o[(o["kind"] == "worth") & (o["name"] == "GBP100")]
    assert (big["open30"] <= big["den"] + 1e-6).all() and (big["open30"] > 0).any()
    # the cells of one question are the whole
    full = o[(o["arm"] == "full") & (o["kind"] == "rule") & (o["name"] == pl.LAY) & (o["part"] != "n")]["bets"].sum()
    k = o[(o["kind"] == "cell") & (o["who"] == "picked") & (o["part"] != "n")].groupby("name")["bets"].sum()
    assert (k == full).all() and len(k) == 10
    # what the trees add to both markets is what the arm adds to the place SP less what the win SP's view does
    g = o[o["kind"].eq("likelihood")].groupby(["arm", "name"])["num"].sum()
    assert g["both markets", "over its own start"] == pytest.approx(g["both markets", "over the place SP"] - g["the win SP's view", "over the place SP"])
    # the last book: the same lays at two prices, none from a book with no offer
    b = o[(o["kind"] == "price") & (o["part"] == "n")].groupby("name")[["bets", "sp"]].sum()
    book, same = b.loc["the best lay price in the last book"], b.loc["the same lays at the SP"]
    lays = o[(o["arm"] == "full") & (o["kind"] == "rule") & (o["name"] == pl.LAY) & (o["part"] == "n")]["bets"].sum()
    assert 0 < book["bets"] == same["bets"] < lays and book["sp"] == pytest.approx(1.03 * same["sp"])


def test_a_description_that_fails_leaves_the_reading(pl, tmp_path, monkeypatch, capsys):
    """Part n with its cells broken and one arm broken: the main reading is saved and read, the other arm too, and the job ends in red."""
    monkeypatch.setenv("LAB_FOLD", "n")
    monkeypatch.setattr(pl, "beside", lambda *a: 1 / 0)
    was = pl.fit
    monkeypatch.setattr(pl, "fit", lambda lab, t, e, v, names, *a, **k: was(lab, t, e, v, names, *a, **k) if "pounds_num" not in names or "cr_jk_s" in names else 1 / 0)
    with pytest.raises(SystemExit, match="n, full.*n, riders"):
        pl.run()
    o, said = pd.read_csv(tmp_path / "out/place_lays_attack_1225_n.csv"), capsys.readouterr().out
    assert set(o["arm"]) == {"full", "morning"} and set(o.loc[o["kind"] == "rule", "name"]) == {pl.LAY, pl.LAY5, pl.BACK}
    assert "THE PASS, sp-residual-1225's place lays: " in said and "NOT READ" not in said.split("2. THE FOUR YEARS")[0] and said.count("Traceback") == 2


def test_the_registered_fit_is_repeated(pl, tmp_path, monkeypatch, capsys):
    """Part y4 makes the registered file's own bets and money on the place market of 2024."""
    lab = core.Lab(live=False)
    monkeypatch.setattr(pl.sp, "ROUNDS", 40)
    was = pl.sp.one(lab, pl.sp.prices(lab), "place", 2024, 1e12)
    was = was[(was["kind"] == "rule")].groupby("name")[["num", "den", "bets", "won", "expected"]].sum()
    monkeypatch.setitem(pl.FOUND, 2024, (int(was.loc[pl.LAY, "bets"]), round(100 * was.loc[pl.LAY, "num"] / was.loc[pl.LAY, "den"], 2)))
    monkeypatch.setenv("LAB_FOLD", "y4")
    pl.run()
    now = pd.read_csv(tmp_path / "out/place_lays_attack_1225_y4.csv")
    now = now[(now["arm"] == "full") & (now["kind"] == "rule")].groupby("name")[["num", "den", "bets", "won", "expected"]].sum()
    for rule in (pl.LAY, pl.LAY5, pl.BACK):
        assert np.allclose(now.loc[rule], was.loc[rule])
    assert "THE SAME" in capsys.readouterr().out


def test_no_window_opens_the_holdout(pl):
    for a, b in ((core.TRAIN_FROM, "2026-03-29"), ("2026-09-30", pl.AFTER), (core.LIVE_FROM, "2026-12-23"), ("2026-04-01", "2026-05-01")):
        with pytest.raises(pl.sc.HoldoutError):
            with pl.window(a, b):
                raise AssertionError("opened")
    was = pl.sp.TRAIN_FROM, pl.sp.HOLDOUT, pl.sc.HOLDOUT_FROM
    with pytest.raises(ZeroDivisionError):
        with pl.window(core.LIVE_FROM, pl.AFTER):
            1 / 0
    assert was == (pl.sp.TRAIN_FROM, pl.sp.HOLDOUT, pl.sc.HOLDOUT_FROM) == (core.TRAIN_FROM, core.HOLDOUT, core.HOLDOUT)
    with pytest.raises(pl.sc.HoldoutError):
        pl.reading(pd.DataFrame([{"race_date": "2026-05-01", "part": "n", "seeds": 3, "arm": "full", "kind": "rule", "name": pl.LAY}]))


def test_the_fresh_days_need_their_line_in_the_ledger(made, monkeypatch, tmp_path):
    x = load()
    led = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(x.trials, "LEDGER", led)
    monkeypatch.setenv("LAB_FOLD", "n")
    monkeypatch.setattr(core, "Lab", lambda **k: pytest.fail("opened"))
    line = {"when": "2026-12-25T23:00Z", "kind": "preregistration", "tag": x.TAG, "sport": "horse_racing", "n_rules": x.N_RULES, "question": "q", "design": "d"}
    for lines in ([], [line, {**line, "kind": "result"}]):
        led.write_text("\n".join(map(json.dumps, lines)))
        with pytest.raises(PermissionError):
            x.run()
    led.write_text(json.dumps(line))
    assert x.counted() == (x.N_RULES, True)
    x.lo.registered(x.TAG)


def test_the_fresh_prices_are_the_runners_own(pl, made):
    lab = core.Lab(live=True)
    new = np.flatnonzero((lab.meta["race_date"] >= core.LIVE_FROM).to_numpy())
    d = pl.priced(lab, new, core.LIVE_FROM, pl.AFTER)
    with sqlite3.connect(made / "x.db") as c:
        rr, bp = pd.read_sql("select * from race_results", c), pd.read_sql("select * from betfair_prices", c)
    ids = rr.assign(k=rr[core.KEY].astype(str).agg("|".join, axis=1)).set_index("k")["id"]
    w = bp[(bp["market_type"] == "win") & bp["race_results_id"].notna()].set_index("race_results_id")
    p = bp[bp["market_type"] == "place"].set_index(["menu_hint", "event_dt", "selection_id"])
    assert len(d) == len(new) and d["place"].mean() > .5 and np.array_equal(d["race"], lab.race[new])
    for i in np.flatnonzero(d["place"])[::41]:
        key = ids["|".join(lab.meta.iloc[new[i]][core.KEY])]
        a = w.loc[key]
        b = p.loc[(a["menu_hint"], a["event_dt"], a["selection_id"])]
        assert (d["id"][i], d["bsp"][i], d["p_bsp"][i], d["placed"][i], d["country"][i]) == (key, a["bsp"], b["bsp"], b["win_lose"], a["country"])
        assert d["wap"][i] == b["ppwap"] and d["off"][i] == pd.to_datetime(a["event_dt"], format="%d-%m-%Y %H:%M")


def test_the_win_markets_place_chance_is_the_repositorys(pl):
    from model.ordering import place_probabilities
    r, bsp, k, race, want, tol = np.random.default_rng(1), [], [], [], [], []
    for i, (n, places) in enumerate(((5, 2), (6, 2), (9, 3), (9, 3), (12, 3), (17, 4))):
        q = r.dirichlet(np.ones(n))
        g, d = pl.sc.ordering_exponents(n)
        want.append(place_probabilities(q, places, g, d, n_sims=200000, rng=np.random.default_rng(0)))
        bsp, k, race, tol = [*bsp, *(1 / q)], [*k, *[places] * n], [*race, *[i] * n], [*tol, *[1e-9 if places < 4 else .006] * n]
    got = pl.harville(np.array(bsp), np.array(k), np.array(race))
    want = np.clip(np.concatenate(want), 1e-4, .995)
    assert (np.abs(got - want) <= np.array(tol)).all()
    assert np.bincount(race, got)[-1] == pytest.approx(4, abs=.02)


def test_money_by_hand(pl):
    """Two lays in one race and one in another: GBP1 of liability each, 2% of a market's net win; then at a longer price; then in pounds, cut by the money matched."""
    d = pd.DataFrame({"race_date": ["2024-01-01"] * 5 + ["2024-01-02"] * 5, "race": [0] * 5 + [1] * 5, "p_bsp": [2.5, 3.0, 5.0, 2.0, 1.8] * 2, "placed": [1.0, 0, 0, 1, 0, 1, 1, 0, 0, 0], "k": 2.0,
                      "p_vol": [100.0, 5000, 900, 5000, 5000] + [5000.0] * 5})
    m = pl.sp.Market("place", d, np.arange(10))
    days, pick = np.array(["2024-01-01", "2024-01-02"]), np.isin(np.arange(10), [0, 1, 2, 5])
    z = pl.money(m, pick, "lay", days)
    assert np.allclose(z["num"], [-1 + 1 / 2 + 1 / 4, -1]) and np.allclose(z["den"], [3, 1]) and z["won"].tolist() == [1, 1]
    z = pl.money(m, np.isin(np.arange(10), [1, 2]), "lay", days, price=m.sp * 1.1)
    assert np.allclose(z["num"], [.98 * (1 / 2.3 + 1 / 4.5), 0])
    b = pl.money(m, pick, "back", days)
    assert np.allclose(b["num"], [1.5 - 2, 1.5 * .98])
    off = np.array(["2024-01-01T13:00"] * 5 + ["2024-01-02T13:00"] * 5, "datetime64[ns]")
    w = {x["name"].iloc[0]: x for x in pl.worth(m, pick, off, days)}
    assert np.allclose(w["GBP100"]["den"], [10 + 100 + 90, 100])                          # a tenth of GBP100 and of GBP900
    assert np.allclose(w["GBP100"]["num"], [-10 + 50 + 90 / 4 - .02 * (62.5), -100]) and np.allclose(w["GBP100"]["open30"], [200, 100]) and np.allclose(w["GBP100"]["asked"], [300, 100])
    assert np.allclose(w["GBP50, a fiftieth"]["den"], [50 + 18, 50])                         # a fiftieth: GBP2 is no order, GBP100 is cut to 50, GBP18 of GBP900
    short = pl.sp.Market("place", d.assign(p_bsp=1.5, p_vol=1000.0), np.arange(10))
    assert np.allclose(pl.worth(short, pick, off, days)[3]["den"], [150, 50])                                                          # at odds on, the backer's stake is the larger side


def test_the_start_from_both_markets_learns_on_the_fit_alone(pl):
    lab = core.Lab(live=False)
    d = pl.priced(lab, np.arange(lab.n), core.TRAIN_FROM, core.HOLDOUT)
    ok, day = np.flatnonzero(d["place"]), d["race_date"].to_numpy()
    h = np.full(lab.n, np.nan)
    h[ok] = pl.harville(d["bsp"].to_numpy(float)[ok], d["k"].to_numpy(float)[ok], d["race"].to_numpy()[ok])
    t, v = (pl.sp.Market("place", d, ok[(day[ok] >= a) & (day[ok] < b)]) for a, b in (("2021-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01")))
    T, V = pl.both_markets((t, v), d["k"].to_numpy(float), h)
    assert T.likelihood(T.base).sum() >= t.likelihood(t.base).sum() - 1e-6 and np.allclose(T.q, 1 / (1 + np.exp(-T.base)))
    v.y = np.zeros(len(v.y))                                                                 # the scored rows' results move nothing
    assert np.array_equal(pl.both_markets((t, v), d["k"].to_numpy(float), h)[1].base, V.base)


def frame(pl, years, edge, sd=1.0, arm="full", name=None, n=30, seed=0):
    out, r = [], np.random.default_rng(seed)
    for y in years:
        a, b = (core.LIVE_FROM, core.LAST) if y == 2099 else (f"{y}-01-01", f"{y}-12-31" if y < 2026 else "2026-03-27")
        days = pd.date_range(a, b).strftime("%Y-%m-%d")
        num = n * edge / 100 + r.normal(0, sd, len(days))
        out.append(pd.DataFrame({"race_date": days, "num": num, "den": float(n), "bets": n, "won": 5.0, "expected": 5.5, "fair": 5.4, "sp": 6.0 * n, "kind": "rule", "name": name or pl.LAY, "arm": arm,
                                 "part": "n" if y == 2099 else f"y{y - 2020}", "year": y, "seeds": len(pl.sp.SEEDS), "trees": 40}))
    return pd.concat(out)


def test_the_verdicts(pl):
    four = (2023, 2024, 2025, 2026)
    new = lambda e, sd=1.0: pd.concat([frame(pl, [2099], e, sd), frame(pl, [2099], e, sd, name=pl.LAY5), frame(pl, [2099], e, sd, name=pl.BACK)])  # noqa: E731
    old = lambda f, r, m: pd.concat([frame(pl, four, f), frame(pl, four, r, arm="riders", seed=1), frame(pl, four, m, arm="morning", seed=2)])  # noqa: E731
    assert pl.reading(new(3, .1))["pass"] == "CONFIRMED" and pl.reading(new(-1, .1))["pass"] == "KILLED" and pl.reading(new(.3, 1.5))["pass"] in ("UNRESOLVED", "KILLED")
    few = new(3, .1).assign(seeds=2)
    assert pl.reading(few)["pass"].startswith("NOT READ")
    late = lambda e: frame(pl, four, e, arm="morning", name=pl.UNDER, seed=3).assign(kind="price")  # noqa: E731
    out = pl.reading(pd.concat([old(3, 2.9, 2.5), late(1)]))
    assert out == {"riders": "THE RIDERS DO NOT CARRY IT ALONE", "morning": "CONFIRMED"}
    assert pl.reading(pd.concat([old(3, 2.9, 2.5), late(-1)]))["morning"] == "UNRESOLVED"        # the short prices an order cannot refuse take it all back
    out = pl.reading(old(3, .3, -.5))
    assert out == {"riders": "THE RIDERS CARRY IT", "morning": "KILLED"}
    assert pl.reading(pd.concat([frame(pl, four, 3), frame(pl, four, 3, arm="riders", seed=1), frame(pl, four, .4, arm="morning", seed=5)]))["morning"] in ("UNRESOLVED", "KILLED")
    assert pl.reading(old(3, 3, 3).query("year != 2024")) == {}
    assert pl.reading(pd.DataFrame()) == {}


def test_the_pounds_by_hand(pl):
    z = pd.DataFrame({"race_date": [f"2024-01-0{i}" for i in range(1, 7)], "num": [5.0, -3, -4, 2, -1, 6], "den": 100.0, "bets": 3, "asked": 200.0, "open30": [10.0, 60, 20, 5, 5, 5]})
    a, n, risk, placed, worst, fall, row, day, half = re.findall(r"[-+\d.,]+", pl.in_pounds(z))
    assert (float(a), float(n), float(placed), int(worst), int(fall), int(row), int(day), int(half)) == (.83, 3, .5, -4, 7, 2, 100, 60)


def test_the_mornings_list_leaves_out_what_the_days_late_facts_move(tmp_path):
    """All of the lab's features on a made-up history, then with the day's riders, claims, weights, going or one runner changed: whatever moves is in LATE, the riders' under the rider."""
    code = f'''
import sys, warnings, logging, json, re
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / "tests")!r}]
import numpy as np, pandas as pd
import test_feature_blocks as tb, predict_bfsp_today as pt
from model import blocks
from research.lab import build
for b in blocks.build_order(build.BLOCKS):
    for k, v in getattr(blocks.load(b), "TEST_REACH", {{}}).items():
        setattr(blocks.load(b), k, v)
Flat = type("Flat", (), {{"predict": lambda self, X, num_iteration=None: np.zeros(len(X))}})
names, D = build.wanted()[0], tb.FLIP_DAY
def day(what):
    h = tb._history(n_days=60, seed=11); h = h[h.race_date <= D].reset_index(drop=True)
    h["comptime_numeric"] = h["dist_furlongs"] * 12.2 + np.random.default_rng(3).normal(0, 1, len(h))
    h[["pounds", "jockeys_claim"]] = h[["pounds", "jockeys_claim"]].astype(float)
    on, r = (h.race_date == D).to_numpy(), np.random.default_rng(1)
    if what == "rider":
        h.loc[on, "jockey_name"] = ["j%d" % ((int(x[1:]) + 1 + r.integers(0, 13)) % 15) for x in h.loc[on, "jockey_name"]]
    if what == "weight":
        h.loc[on, "jockeys_claim"], h.loc[on, "pounds"] = r.choice([0., 3., 5., 7.], on.sum()), h.loc[on, "pounds"] + r.integers(1, 9, on.sum())
    if what == "going":
        h.loc[on, "going_description"] = h.loc[on, "going_description"].map({{"Good": "Heavy", "Soft": "Good to Firm", "Good to Firm": "Soft", "Heavy": "Good", "Standard": "Slow"}})
    if what == "field":
        h = h.drop(index=[i.index[k % len(i)] for k, (_, i) in enumerate(h[on].groupby(["track", "race_time"]))]).reset_index(drop=True)
        h.loc[h.race_date == D, "number_of_runners"] -= 1
    x = pt.prepare_and_predict(h, h.iloc[:0], Flat(), names, D.date(), {{}})
    return x.set_index("horse_name")[names].apply(pd.to_numeric, errors="coerce")
base, out = day("nothing"), {{}}
for w in ("rider", "weight", "going", "field"):
    x = day(w); i = x.index.intersection(base.index)
    out[w] = [c for c, m in zip(names, (~np.isclose(base.loc[i].to_numpy(float), x.loc[i].to_numpy(float), rtol=1e-6, atol=1e-9, equal_nan=True)).any(0)) if m]
print(json.dumps({{"names": names, "moved": out}}))
'''
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LAB_", "MISS_", "AW_", "RESIDUAL_"))} | {"ASHCROFT_FEATURE_FIXES": "1224", "CARD_AS_TABLE": "stall"}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    got, x = json.loads(r.stdout.strip().splitlines()[-1]), load()
    out = x.late(got["names"])
    gone = {c for v in out.values() for c in v}
    assert {k: len(v) for k, v in got["moved"].items()}["rider"] > 100 and len(got["moved"]["field"]) > 300
    assert not set(got["moved"]["rider"]) - set(out["the rider"])
    for k, v in got["moved"].items():
        assert not set(v) - gone, (k, sorted(set(v) - gone))
    assert 700 < len(set(got["names"]) - gone) < 950                                       # what a card alone knows is still most of the matrix
    assert {"cr_jk_delta_s", "cr_sum_s", "number_of_runners", "median_or_num", "going_numeric", "draw_nr_shift", "pounds_num", "rail_moved"} <= gone
    assert all(re.match("sc_", c) for c in out["the sectionals"]) and len(out["the sectionals"]) == 13
    assert not {"pl_tr_cycle_s", "ff_l5_n3_nfp", "cr_tr_s", "hm_lr_fav_rank", "preferred_going", "stall_num", "LR_RACE_NFP", "class_change", "or_num"} & gone


def test_a_job_a_part_and_the_file_says_what_it_needs():
    s = next((ROOT / "research/lab").glob("*/place_lays_attack_1225.py")).read_text()
    x = load()
    assert all(f"\n# {w}\n" in s for w in ("needs: db", "live: yes", "parts: " + " ".join(x.PARTS)))
    part = re.search(r'r"(\^# \*parts:.*?)", text', (ROOT / ".github/workflows/research-lab.yml").read_text())[1]
    assert re.search(part, s, re.M)[1].split() == x.PARTS
    assert "\u2014" not in s and "\u2013" not in s

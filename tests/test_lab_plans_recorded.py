"""The plans on the recorded books (research/lab/exp or done/plans_recorded.py): each arm is the trader's own session with one thing changed, the base is the replay it
follows bet for bet, the lay book is the desk's, a lost worker costs a day and not the part, and the six parts are read together only when whole. Every frame here is
MADE UP: it checks code, never horses."""
import importlib.util
import json
import sys
import zipfile
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_strategy_arms import A, B, C, D_, E, MID, day  # noqa: E402,F401  (the made-up day: A and D_ long in the market, B short)

PRICE = {(MID, A): 5.0, (MID, B): 4.0, (MID, C): 2.6, (MID, D_): 20.0, (MID, E): 8.0}                # the retrained price: C is a short horse to back


@pytest.fixture(scope="module")
def m():
    s = importlib.util.spec_from_file_location("plans_recorded", next((ROOT / "research/lab").glob("*/plans_recorded.py")))
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


@pytest.fixture
def made(m, day, monkeypatch):  # noqa: F811
    day.poll_times = {MID: [t for t, _ in day.polls[MID]]}
    for _, b in day.polls[MID][:-1]:
        b.runners[C].back = [(4.0, 200.0), (3.95, 400.0)]                                        # enough to see the cap
    written = pd.Timestamp("2026-11-02T04:10:00Z")
    monkeypatch.setattr(m.mas, "load", lambda d: (SimpleNamespace(**vars(day)), day.removed, written))
    monkeypatch.setattr(m, "DRAWS", 2000)
    return day, written


def test_each_arm_is_the_traders_session_with_one_thing_changed(m, made, monkeypatch):
    D, written = made
    seen, real = {}, m.money
    monkeypatch.setattr(m, "money", lambda b, *a: seen.setdefault(len(seen), b) is None or real(b, *a))
    before = m.ac.ReplayExchange, m.ac.UNIT.clv_bar
    d, rows, bands, note, said = m.day_job(("2026-11-02", PRICE))
    assert not note and [r["arm"] for r in rows] == list(m.ARMS) and all(r["error"] == "" for r in rows) and (m.ac.ReplayExchange, m.ac.UNIT.clv_bar) == before
    b = {a: seen[i].assign(sel=lambda x: x["selection"].astype(int)) for i, a in enumerate(m.ARMS)}
    got = {a: x.groupby(["side", "sel"])["stake"].sum().to_dict() for a, x in b.items()}
    top = {a: x[x["side"].eq("back")].groupby("sel")["entry_price"].max().to_dict() for a, x in b.items()}
    assert got["base"]["back", C] == pytest.approx(400 / 3, abs=.02) and got["win800"]["back", C] == 200.0 and got["win800_nocap"]["back", C] == pytest.approx(800 / 2.95, abs=.02)      # topped up at 3.95
    assert got["base"]["back", D_] == 15.0 and got["win800"]["back", D_] == pytest.approx(800 / 39, abs=.02)           # the GBP15 floor is not doubled
    edge = b["win_edge"][b["win_edge"]["sel"].eq(C)]["edge"].iloc[0]
    assert got["win_edge"]["back", C] == pytest.approx(min(200, min(max(400 * edge / .0605, 100), 1600) / 3), abs=.02) and top["win_edge"][C] <= 4.0
    assert all((b[a][b[a]["side"].eq("back")]["edge"] >= bar - 1e-9).all() for a, bar in (("base", .03), ("bar5", .05), ("bar8", .08), ("bar5_win800", .05)))
    # the base is data_b.replay_day's rule, bet for bet
    X = SimpleNamespace(**vars(D))
    X.preds = D.preds.assign(predicted_bfsp=[PRICE[MID, s] for s in D.preds["selection_id"]])
    monkeypatch.setattr(m.ac, "ReplayExchange", m.mas.LevelExchange)
    own = m.data_b.replay_day(X, {"base": {}}, 2000, removals=D.removed, t_start=written)
    keep = ["selection", "stake", "entry_price", "edge", "ts"]
    assert len(own) and own[keep].equals(b["base"][keep].reset_index(drop=True))
    # the lays are the desk's own session's, and the account of both holds the two
    reg = {s.id: s for s in m.registry.load()[0]}[m.LAYS]
    pol = {"algos": [m.LayBook(**reg.params)], "registry": [reg], "envelope": None, "_D": X}
    _, desk, _ = m.ac.run_session(X, m.DeskSession, m.ac.make_cfg(clv_draws=2000), pol, m.ac.session_start(X, "win"))
    f = desk.positions_frame(m.LAYS, "LAY")
    assert len(f) and got["lay3"] == {("lay", int(r.selection_id)): pytest.approx(r.matched) for r in f.itertuples()}
    assert got["backs_lay3"] == {k: pytest.approx(v) for k, v in {**got["base"], **got["lay3"]}.items()}
    r = {x["arm"]: x for x in rows}
    assert r["lay3"]["lay_risk"] == pytest.approx((f["matched"] * (f["avg_price"] - 1)).sum(), abs=.05) and r["lay3"]["peak"] == pytest.approx(r["lay3"]["lay_risk"], abs=.05)
    assert r["backs_lay3"]["pnl_backs"] == pytest.approx(r["base"]["pnl"]) and r["backs_lay3"]["pnl_lays"] == pytest.approx(r["lay3"]["pnl"])
    # held in full the base's bets are the result's: A won, the others lost
    x = b["base"]
    held = np.where(x["sel"].eq(A), x["stake"] * (x["entry_price"] - 1), -x["stake"]).sum()
    assert r["base"]["held100"] == pytest.approx(held * (.98 if held > 0 else 1), abs=.01) and sum(z[4] for z in bands if z[0] == "base") == pytest.approx(x["stake"].sum())


def test_the_account_runs_short_and_a_broken_arm_leaves_the_others(m, made, monkeypatch):
    monkeypatch.setattr(m.ac.run_session, "__defaults__", (None, 260.0, *m.ac.run_session.__defaults__[2:]))              # an account of GBP260
    monkeypatch.setitem(m.ARMS, "bar8", {"over": {"clv_bar": "high"}})
    _, rows, _, note, _ = m.day_job(("2026-11-02", PRICE))
    r = {x["arm"]: x for x in rows}
    assert "bar8 failed" in note and r["bar8"]["error"] and not any(x["error"] for a, x in r.items() if a != "bar8")
    assert r["backs_lay3"]["peak"] <= 260.01 and r["backs_lay3"]["short_backs"] + r["backs_lay3"]["held_backs"] + r["backs_lay3"]["short_lays"] > 0 and r["base"]["short_lays"] == 0


def test_a_dead_heat_pays_its_share_and_a_lay_is_closed_the_right_way_round(m, made):
    D, _ = made
    D.settled = {**D.settled, (MID, B): (2.5, "WINNER")}                                       # A and B dead-heat: half the stake wins, half loses
    _, rows, _, note, _ = m.day_job(("2026-11-02", PRICE))
    assert not note
    r = {x["arm"]: x for x in rows}
    x = {}
    keep = m.money
    try:
        m.money = lambda b, *a: x.setdefault(len(x), b) is None or keep(b, *a)
        m.day_job(("2026-11-02", PRICE))
    finally:
        m.money = keep
    base, lays = x[0], x[list(m.ARMS).index("lay3")]
    assert set(base.loc[base["selection"].eq(str(A)), "won"]) == {.5} and set(lays["won"]) == {.5}
    a = base["selection"].eq(str(A))
    held = np.where(a, .5 * base["stake"] * (base["entry_price"] - 1) - .5 * base["stake"], -base["stake"]).sum()
    assert r["base"]["held100"] == pytest.approx(held * (.98 if held > 0 else 1), abs=.01)
    # a lay of s at p, the SP at x: locked s (1 - p / x); as Betfair takes it, a back of s at the SP: s (x - p) if the horse wins, nothing if it loses; here it wins half
    s, p = lays["stake"], lays["entry_price"]
    assert (p < 2.5).all() and r["lay3"]["pnl"] == pytest.approx(.98 * (s * (1 - p / 2.5)).sum(), abs=.01) and r["lay3"]["pnl_order"] == pytest.approx(.98 * (.5 * s * (2.5 - p)).sum(), abs=.01)
    assert r["lay3"]["lay_risk"] == pytest.approx((s * (p - 1)).sum()) and 0 < r["lay3"]["pnl_2pct"] < r["lay3"]["pnl"]


class Pool:
    """An executor that runs in this process; `script` says what each day's nth call does."""
    script: dict = {}

    def __init__(self, **k):
        assert k["max_workers"] >= 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, job):
        f, do = Future(), self.script[job[0]].pop(0)
        f.set_exception(do) if isinstance(do, Exception) else f.set_result(do)
        return f


def test_a_lost_worker_costs_a_day_not_the_part(m, tmp_path, monkeypatch, capsys):
    days = list(pd.date_range(m.START, m.LAST).strftime("%Y-%m-%d"))
    d = pd.DataFrame({"day": days, "market": "1.10", "sel": 7, "p_cand": 3.0})
    was = pd.DataFrame({"cand": 100.0, "memory": 50.0}, index=days)
    monkeypatch.setattr(m.lo, "registered", lambda tag: None)
    monkeypatch.setattr(m, "earlier", lambda: (d, was))
    monkeypatch.setattr(m, "ProcessPoolExecutor", Pool)
    monkeypatch.setenv("LAB_FOLD", "b")
    monkeypatch.setenv("LAB_OUT", str(tmp_path))
    mine = days[1::6]

    def out(day, pnl=100.0, bad=()):
        rows = [{"day": day, "arm": a, "error": "ValueError: x" if a in bad else "", "pnl": pnl if a == "base" else 12345.67} for a in m.ARMS]
        return day, rows, [(a, "back", "4-8", 1, 10.0, 1.0) for a in m.ARMS if a not in bad], "", "books read"
    script = {x: [out(x)] for x in mine}
    script[mine[0]] = [RuntimeError("the pool broke"), out(mine[0])]
    script[mine[1]] = [out(mine[1], 105.0), out(mine[1])]                                      # a file S3 did not give: the base is off, then right
    script[mine[2]] = [out(mine[2], bad=("lay5",)), out(mine[2])]
    monkeypatch.setattr(Pool, "script", script)
    m.run()
    text, r = capsys.readouterr().out, pd.read_csv(tmp_path / "plans_daily_b.csv")
    assert not any(script.values()) and "once more, 3 days" in text and "12345" not in text
    assert sorted(r["day"].unique()) == mine and len(r) == 9 * len(m.ARMS) and r["error"].isna().all() and (r.loc[r["arm"].eq("base"), "pnl"] == 100).all() and (r["was"] == 100).all()
    assert pd.read_csv(tmp_path / "plans_bands_b.csv")["fills"].tolist() == [9] * len(m.ARMS)
    # a day lost for good: the part is red and names it, and the other eight days are on disk
    Pool.script = {x: [out(x)] for x in mine} | {mine[3]: [RuntimeError("lost")] * 3}
    with pytest.raises(SystemExit, match=mine[3]):
        m.run()
    assert pd.read_csv(tmp_path / "plans_daily_b.csv")["day"].nunique() == 8
    # an arm that fails on most days is the code's fault: the part is not run again for it
    Pool.script = {x: [out(x, bad=("lay5",))] for x in mine}
    m.run()
    assert "once more" not in capsys.readouterr().out.split("part b")[-1]


def test_the_newer_of_a_job_run_twice_is_read(m, tmp_path, monkeypatch):
    def z(when, x):
        f = tmp_path / f"{x}.zip"
        with zipfile.ZipFile(f, "w") as o:
            o.writestr(zipfile.ZipInfo("lab/plans_daily_a.csv", when), f"day,arm\n{x},base\n")
        return "lab-plans_recorded_a", zipfile.ZipFile(f)
    old, new = z((2026, 12, 25, 22, 0, 0), "old"), z((2026, 12, 25, 23, 0, 0), "new")
    for both in ([old, new], [new, old]):
        monkeypatch.setattr(m.data_a, "_artifact_zips", lambda *a, both=both: both)
        assert m.held_files(123, "lab-plans_recorded", "plans_daily", "a")["day"].tolist() == ["new"]


def test_the_six_parts_are_read_together_once_and_only_when_whole(m, tmp_path, monkeypatch, capsys):
    f = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(m.trials, "LEDGER", f)
    f.write_text(json.dumps({"kind": "preregistration", "tag": "another", "sport": "horse_racing", "n_rules": 5}) + "\n")
    with pytest.raises(PermissionError, match="not registered"):
        m.read(tmp_path)
    f.write_text(json.dumps({"kind": "preregistration", "tag": m.TAG, "sport": "horse_racing", "n_rules": 9}) + "\n")
    days, r = pd.date_range(m.START, m.LAST).strftime("%Y-%m-%d"), np.random.default_rng(1)
    zero, _ = m.money(pd.DataFrame(), "2026-11-02", m.HELD_SHARES)
    acc = dict.fromkeys(("peak", "short_backs", "held_backs", "short_lays", "collar", "at_day_limit", "at_lay_limit"), 0)
    base = r.normal(100, 50, 54)
    gain, less = {"base": 0, "win800": 60, "bar5": -20, "lay3": -60, "win_edge": 60}, {"bar5": 500.0}
    for i, k in enumerate(m.PARTS):
        rows = [{"day": x, "arm": a, "error": "", **zero, **acc, "stake": 1000.0, "back_stake": less.get(a, 1000.0), "pnl": (p := base[j] + gain.get(a, 5) + (r.normal(0, 8) if a != "base" else 0)),
                 "pnl_order": p if a != "win_edge" else base[j] + r.normal(0, 90), "was": base[j], "was_memory": 1.0}
                for j, x in enumerate(days) if j % 6 == i for a in m.ARMS]
        pd.DataFrame(rows).to_csv(tmp_path / f"plans_daily_{k}.csv", index=False)
        pd.DataFrame([("base", "back", "4-8", 3, 10.0, 1.0)], columns=["arm", "side", "band", "fills", "risk", "gbp"]).to_csv(tmp_path / f"plans_bands_{k}.csv", index=False)
    T, up, own = m.read(tmp_path)
    text = capsys.readouterr().out
    assert T["pnl"].shape == (54, 10) and "IT REPEATS" in text and "READING win800: PASS\n" in text and "READING bar5: FAIL, though a better pound" in text and "READING lay5: PASS\n" in text
    assert "READING win_edge: PASS ON THE LOCKED CLOSE ONLY: not a pass" in text                 # the order Betfair takes has to carry it too
    assert up["win800"][0][0] == pytest.approx(T["pnl"]["win800"].mean() - base.mean(), abs=.01)
    last = tmp_path / "plans_daily_g.csv"
    d = pd.read_csv(last)
    d.assign(error=np.where(d["arm"].eq("lay5") & d["day"].eq(d["day"].min()), "ValueError: x", ""), was=d["was"] + 3).to_csv(last, index=False)
    m.read(tmp_path)
    text = capsys.readouterr().out
    assert "READING lay5: NOT READ" in text and "DOES NOT REPEAT" in text and "READING win800: PASS - NOT AS REGISTERED" in text
    d[d["day"] > d["day"].min()].to_csv(last, index=False)
    with pytest.raises(SystemExit, match="53 of 54 days"):
        m.read(tmp_path)
    last.unlink()
    with pytest.raises(SystemExit, match="plans_daily_g.csv"):
        m.read(tmp_path)

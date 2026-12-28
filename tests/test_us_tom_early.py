"""us/tom_early.py: the Tom US Model bet at the last traded price before the off. Every market, runner, price,
age and result here is a FIXTURE written by hand or drawn from a seeded generator. None is a real race or price."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from us import benter, config, latebook, settle
from us import tom_early as te

ROOT = Path(__file__).resolve().parent.parent
OFF = "2025-06-15T22:00:00.000Z"                  # FIXTURE scheduled off


def _hrow(mid, sid, status, bsp, t60, t15, t1=None):
    return {"market_id": mid, "event_id": 1, "country": "US", "venue": "Fixture Park", "market_time": OFF,
            "market_name": "R1 6f Claim", "selection_id": sid, "runner_name": f"h{sid}", "runner_status": status,
            "won": {"WINNER": 1, "LOSER": 0}.get(status), "bsp": bsp, "ltp_first": None, "ltp_t_1440": None,
            "ltp_t_60": t60, "ltp_t_15": t15, "ltp_t_1": t1 if t1 is not None else t15, "ltp_close": t15}


def hist_fixture() -> pd.DataFrame:
    """FIXTURE BASIC rows. Market 1.1: three runners priced at both marks. 1.2: a dead heat (two winners). 1.3: a
    non-runner that traded at T-15 but not at T-60. 1.4: in the table but not in tom_oos."""
    return pd.DataFrame([
        _hrow("1.1", 11, "WINNER", 4.0, 6.0, 5.0), _hrow("1.1", 22, "LOSER", 3.0, 2.0, 2.5),
        _hrow("1.1", 33, "LOSER", 5.0, 5.2, 1001.0),
        _hrow("1.2", 11, "WINNER", 2.0, 3.0, 3.0), _hrow("1.2", 22, "WINNER", 2.0, 3.0, 3.0),
        _hrow("1.3", 11, "WINNER", 2.0, 3.0, 3.0), _hrow("1.3", 22, "LOSER", 2.0, 3.0, 3.0),
        _hrow("1.3", 33, "REMOVED", None, None, 8.0),
        _hrow("1.4", 11, "WINNER", 2.0, 3.0, 3.0),
    ])


def ages_fixture() -> pd.DataFrame:
    """FIXTURE bundle-pass ages: market 1.1 runner 22 is 5.01 minutes old at T-60, runner 33's age at T-15 is of a
    different price (so unknown)."""
    rows = []
    for mid, sid, s60, a60, s15, a15 in (("1.1", 11, 6.0, 1.0, 5.0, 5.0), ("1.1", 22, 2.0, 5.01, 2.5, 0.5),
                                         ("1.1", 33, 5.2, 2.0, 9.9, 0.5), ("1.2", 11, 3.0, 1.0, 3.0, 1.0),
                                         ("1.2", 22, 3.0, 1.0, 3.0, 1.0), ("1.3", 11, 3.0, 1.0, 3.0, 1.0),
                                         ("1.3", 22, 3.0, 1.0, 3.0, 1.0), ("1.4", 11, 3.0, 1.0, 3.0, 1.0)):
        row = {"market_id": mid, "selection_id": sid, "seen_t_60": s60, "age_t_60_min": a60,
               "seen_t_15": s15, "age_t_15_min": a15}
        for k in ("t_10", "t_8", "t_5", "t_2"):            # the bundle-only marks: the T-15 price, 1 minute old
            row[f"seen_{k}"], row[f"age_{k}_min"] = s15, 1.0
        rows.append(row)
    rows.append({"market_id": "1.3", "selection_id": 33, "seen_t_60": None, "age_t_60_min": None,
                 "seen_t_15": 8.0, "age_t_15_min": 1.0, "seen_t_10": 8.0, "age_t_10_min": 1.0, "seen_t_8": None,
                 "age_t_8_min": None, "seen_t_5": None, "age_t_5_min": None, "seen_t_2": None, "age_t_2_min": None})
    return pd.DataFrame(rows)


def oos_fixture() -> pd.DataFrame:
    """FIXTURE tom_oos rows: markets 1-3 scored, market 5 warm-up (not scored), market 6 dated after the tables."""
    rows = []
    def add(mid, sid, p, won, bsp, date="2025-06-15", scored=True):
        rows.append({"market_id": mid, "selection_id": sid, "meeting_date": date, "track": "Fixture Park",
                     "race_no": 1, "horse": f"h{sid}", "bsp": bsp, "won": won, "p_norm": 1 / bsp, "fold": 3,
                     "scored": scored, "p_m0": p, "p_ens": p, "p_tom_blind": p, "p_tom": p})
    add(1, 11, 0.25, 1, 4.0)        # forecast 4.0: T-60 6.0 > 4.4 back; T-15 5.0 > 4.4 back
    add(1, 22, 0.45, 0, 3.0)        # forecast 2.22: T-60 2.0 (stale), T-15 2.5 > 2.44 back at 10%
    add(1, 33, 0.30, 0, 5.0)        # forecast 3.33: T-60 5.2 back; T-15 1001 out of range
    add(2, 11, 0.5, 1, 2.0)
    add(2, 22, 0.5, 1, 2.0)
    add(3, 11, 0.3, 1, 2.0)         # forecast 3.33: 3.0 is neither above 3.67 nor below 3.0
    add(3, 22, 0.1, 0, 2.0)         # forecast 10: lay at 3.0 < 9
    add(5, 11, 0.5, 1, 2.0, scored=False)
    add(6, 11, 0.5, 1, 2.0, date="2026-11-01")
    return pd.DataFrame(rows)


def joined():
    h = latebook.us_rows(hist_fixture())
    rows, _ = latebook.build(h, None, None)
    rows, mrep, struck = te.attach_marks(rows, h, ages_fixture())
    j, rep = te.join(oos_fixture(), rows)
    rep["marks"] = mrep
    return j, rep, struck


def test_the_join_counts_every_row_out_with_its_reason():
    j, rep, _ = joined()
    assert rep["tom_oos_rows"] == 9 and rep["dropped_not_scored_warm_up_fold"] == 1
    assert rep["overlap"] == ["2025-06-15", "2025-06-15"] and rep["dropped_outside_overlap"] == 1
    assert rep["dropped_not_in_basic"] == 0
    assert rep["dropped_race_not_exactly_one_winner"] == {"rows": 2, "races": 1}
    assert rep["joined_rows"] == 5 and rep["joined_races"] == 2 and rep["rows_in_minus_out_equals_dropped"]
    assert rep["result_agrees"] == [7, 7] and rep["bsp_agrees_within_1pct"] == [7, 7]
    assert all(v == 0 for v in rep["nulls_in_key_fields"].values())
    assert np.allclose(j.set_index("selection_id").loc[11, "forecast_bsp"].to_numpy(), [4.0, 1 / 0.3])


def test_the_stale_and_out_of_range_prices_and_reduced_races_are_not_taken():
    j, _, struck = joined()
    # the non-runner of market 1.3 traded at T-15 (table) and T-10 (bundle), not later
    assert struck == {"t_60": set(), "t_30": set(), "t_15": {3}, "t_10": {3}, "t_8": set(), "t_5": set(), "t_2": set()}
    ok60, r60 = te.takeable(j, "t_60", struck["t_60"])
    ok15, r15 = te.takeable(j, "t_15", struck["t_15"])
    # T-60: runner 22 of market 1 is 5.01 min old; 5.0 exactly would be fresh
    assert r60["price_older_than_5_min_or_of_unknown_age"] == 1 and r60["takeable"] == 4
    # T-15: runner 33 at 1001 is out of range; market 3 had a non-runner trading at the mark
    assert r15["price_outside_1.01_1000"] == 1 and r15["race_with_a_non_runner_trading_at_the_mark"] == 2
    assert r15["takeable"] == 2
    j2 = j.copy()
    j2.loc[0, "age_t_60_min"] = np.nan                               # unknown age: not fresh
    assert te.takeable(j2, "t_60")[1]["price_older_than_5_min_or_of_unknown_age"] == 2
    j2.loc[1, ["ltp_t_60", "age_t_60_min"]] = [1.005, 0.1]
    assert te.takeable(j2, "t_60")[1]["price_outside_1.01_1000"] == 1
    assert te.FRESH_MIN == latebook.FRESH_MIN == 5.0


def test_the_rule_maths_backs_above_and_lays_below_the_forecast():
    j, _, struck = joined()
    ok, _ = te.takeable(j, "t_60", struck["t_60"])
    rules = {r["rule"]: r for r in te.RULES}
    b = te.select(j, ok, rules["t_60_back_t10"])
    assert sorted(zip(b["market_id"], b["selection_id"])) == [(1, 11), (1, 33)]
    assert np.allclose(b.set_index("selection_id")["clv"].to_numpy(), [6.0 / 4.0 - 1, 5.2 / 5.0 - 1])
    # runner 33: 5.2 against a forecast of 3.33 clears 30% too; runner 11: 6.0 > 1.3 x 4 = 5.2 as well
    assert len(te.select(j, ok, rules["t_60_back_t30"])) == 2
    lay = te.select(j, ok, rules["t_60_lay_t10"])
    assert list(zip(lay["market_id"], lay["selection_id"])) == [(3, 22)]
    assert np.isclose(lay["clv"].iloc[0], 1 - 3.0 / 2.0)              # laid at 3.0, BSP 2.0: the price shortened
    # the boundary is strict: a price of exactly (1 + t) x forecast is not bet
    j2 = j.copy()
    j2.loc[(j2["market_id"] == 1) & (j2["selection_id"] == 11), "ltp_t_60"] = 1.1 * 4.0
    assert (1, 11) not in set(zip(*te.select(j2, ok, rules["t_60_back_t10"])[["market_id", "selection_id"]].T.values))
    assert len(te.RULES) == 24 and te.SPEC["n_rules"] == 24
    assert not [r for r in te.RULES if r["side"] == "lay" and r["mark"] not in ("t_60", "t_15")]


def test_commission_is_on_the_market_net_at_the_rate_given():
    j, _, struck = joined()
    ok, _ = te.takeable(j, "t_60", struck["t_60"])
    b = te.select(j, ok, {"mark": "t_60", "threshold": 0.1, "side": "back"})
    m = te.measure(b, ledger=_ledger_path(), rate=config.COMMISSION_US)
    # market 1: 11 wins at 6.0 (+5), 33 loses (-1): net of the market +4, commission 2% of 4
    assert m["pnl_taken"]["gross"] == 4.0 and np.isclose(m["pnl_taken"]["commission"], 4.0 * config.COMMISSION_US)
    assert np.isclose(m["pnl_taken"]["net"], 4.0 * (1 - config.COMMISSION_US))
    assert np.isclose(m["pnl_taken"]["roi"], 4.0 * (1 - config.COMMISSION_US) / 2)
    # the trade: each pair locks price / BSP - 1 whatever the result; commission on the market's locked sum
    lock = (6.0 / 4.0 - 1) + (5.2 / 5.0 - 1)
    assert np.isclose(m["trade_take_early_hedge_at_bsp"]["net"], round(lock * (1 - config.COMMISSION_US), 2))
    lay = te.select(j, ok, {"mark": "t_60", "threshold": 0.1, "side": "lay"})
    ml = te.measure(lay, ledger=_ledger_path())                          # 1209's design: its frozen 5%
    assert np.isclose(ml["pnl_taken"]["net"], 1 - te.COMMISSION)           # the laid horse lost: +1, less 5%
    assert ml["pnl_taken"]["liability"] == 2.0
    # the trade on a lay that shortened loses 1 - 3/2 = -0.5, and a loss pays no commission
    assert np.isclose(ml["trade_take_early_hedge_at_bsp"]["net"], -0.5)
    s = settle.summary([{"market_id": 1, "side": "back", "price": 6.0, "stake": 1, "won": 1}])
    assert s["commission_rate"] == config.COMMISSION_US == te.COMMISSION2 == 0.02      # the confirmed rate
    assert "roi_at_rates_shown" not in m["pnl_taken"]                     # 1209's output is as it was


def test_holm_and_the_pass_rule():
    assert te.holm({"a": 0.001, "b": 0.03, "c": 0.5}, alpha=0.05) == {"a": True, "b": False, "c": False}
    assert te.holm({"a": 0.001, "b": 0.02}, alpha=0.05) == {"a": True, "b": True}
    assert te.HOLM_ALPHA == pytest.approx((1 - te.CI) / 2)
    base = {"bets": 50, "clv": {"ci90": [0.01, 0.02]}, "pnl_taken": {"roi_ci90": [0.01, 0.2]},
            "gate": {"passed": True}, "p_value": 0.001}
    v = te.verdicts({"r1": base, "r2": dict(base, gate={"passed": False}), "r3": {"bets": 0, "p_value": 1.0}})
    assert v["r1"]["verdict"].startswith("pass: a candidate for paper trading")
    assert v["r2"]["verdict"] == "fail" and v["r3"]["verdict"].startswith("fail")


def test_the_bundle_pass_gives_every_mark_its_price_and_age():
    """FIXTURE stream file (tests/test_us_latebook.py's): runner 11 trades 40 and 20 minutes out and 90 s out;
    runner 22 once, 16 minutes out."""
    from tests.test_us_latebook import stream_file
    rows = {r["selection_id"]: r for r in te.bundle_marks(("f.bz2", stream_file()))}
    a, b = rows[11], rows[22]
    assert [a[f"seen_{k}"] for k in te.MARKS] == [None, 4.0, 4.0, 4.0, 4.0, 4.0]    # the 90 s trade is after T-2
    assert a["age_t_10_min"] == 10.0 and a["age_t_2_min"] == 18.0
    assert b["seen_t_2"] == 9.0 and b["age_t_2_min"] == 14.0 and b["age_t_5_min"] == 11.0
    early = {r["selection_id"]: r for r in te.bundle_marks(("f.bz2", stream_file(in_play_sec_before_off=400.0)))}
    assert early[11]["seen_t_10"] == 4.0 and early[11]["seen_t_5"] is None     # in play 6 min 40 s early
    assert te.bundle_marks(("f.bz2", stream_file(country="GB"))) == []


def test_the_bundle_marks_are_aged_and_the_table_marks_must_agree():
    j, rep, struck = joined()
    m = rep["marks"]
    assert m["t_60"]["source"].startswith("parsed table") and m["t_2"]["source"] == "bundle pass"
    assert m["t_15"]["bundle_agrees"] < m["t_15"]["prices"]           # runner 33's 1001 is not the bundle's 9.9
    one = j[(j["market_id"] == 1) & (j["selection_id"] == 11)].iloc[0]
    assert one["ltp_t_2"] == 5.0 and one["age_t_2_min"] == 1.0
    ok, r = te.takeable(j, "t_2", struck["t_2"])
    assert r["takeable"] == 5                                         # every joined runner, none struck at T-2
    ok10, r10 = te.takeable(j, "t_10", struck["t_10"])
    assert r10["race_with_a_non_runner_trading_at_the_mark"] == 2


def test_the_top_rated_baseline_backs_one_runner_a_race_whatever_the_price():
    j, _, struck = joined()
    ok, _ = te.takeable(j, "t_2", struck["t_2"])
    b = te.top_rated(j, ok, "t_2")
    assert sorted(zip(b["market_id"], b["selection_id"])) == [(1, 22), (3, 11)]
    res = te.run(j, struck, ledger=_ledger_path())
    assert set(res["top_rated_descriptive"]) == set(te.MARKS)
    assert not any("top_rated" in k for k in res["verdicts"])         # not a rule: never in Holm
    seen = [x["mark"] for x in res["by_mark"]]
    assert list(dict.fromkeys(seen)) == list(te.MARKS)                 # one table, T-60 first, T-2 last
    assert len(res["by_mark"]) == len(te.RULES) + len(te.MARKS)


def test_the_live_bets_do_not_overlap_the_basic_dates():
    j, _, _ = joined()
    r = te.live_bets_check(j)
    assert r["bet_dates"][0] >= "2026-12-03" and r["overlap"].startswith("none")


def _ledger_path() -> Path:
    return ROOT / "reports" / "research_ledger.jsonl"


def _ledger(tmp_path, *lines) -> str:
    p = tmp_path / "ledger.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return str(p)


REG = {"kind": "preregistration", "tag": "us-tom-earlyprice-FIXTURE", "sport": "horse_racing", "n_rules": 24,
       "spec": json.loads(json.dumps(te.SPEC))}


def _store(tmp_path, n_days: int = 40) -> Path:
    """FIXTURE store from a seeded generator: tom_oos, one BASIC table and bsp_targets."""
    rng = np.random.default_rng(3)
    o, h, t = [], [], []
    for d in range(n_days):
        day = (pd.Timestamp("2025-03-01") + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for r in range(4):
            mid = 1000 + d * 10 + r
            p = rng.dirichlet(np.ones(6))
            win = rng.choice(6, p=p)
            bsp = np.round(1 / p * 1.02, 2)
            for i in range(6):
                sid = 100 + i
                won = int(i == win)
                o.append({"market_id": mid, "selection_id": sid, "meeting_date": day, "track": "Fixture Park",
                          "race_no": r, "horse": f"h{i}", "bsp": bsp[i], "won": won, "p_norm": p[i], "fold": 3,
                          "scored": True, "p_m0": p[i], "p_ens": p[i],
                          "p_tom_blind": float(np.clip(p[i] * rng.lognormal(0, 0.3), 1e-3, 0.99)), "p_tom": p[i]})
                h.append(_hrow(f"1.{mid}", sid, "WINNER" if won else "LOSER", bsp[i],
                               round(bsp[i] * rng.lognormal(0, 0.2), 2), round(bsp[i] * rng.lognormal(0, 0.1), 2)))
                h[-1]["market_time"] = f"{day}T22:00:00.000Z"
                t.append({"market_id": mid, "selection_id": sid, "pp_vol": float(rng.integers(10, 900))})
    store = tmp_path / "store"
    (store / "betfair_historic").mkdir(parents=True)
    (store / "us" / "tom_model" / "1209").mkdir(parents=True)
    pd.DataFrame(o).to_parquet(store / "us" / "tom_model" / "1209" / "tom_oos.parquet", index=False)
    pd.DataFrame(h).to_parquet(store / "betfair_historic" / "horse_racing_win_2025.parquet", index=False)
    pd.DataFrame(t).to_parquet(store / "us" / "bsp_targets.parquet", index=False)
    hd = pd.DataFrame(h)
    ages = pd.DataFrame({"market_id": hd["market_id"], "selection_id": hd["selection_id"],
                         "seen_t_60": hd["ltp_t_60"], "age_t_60_min": 1.0, "seen_t_15": hd["ltp_t_15"],
                         "age_t_15_min": 1.0})
    for k in ("t_10", "t_8", "t_5", "t_2"):
        ages[f"seen_{k}"], ages[f"age_{k}_min"] = hd["ltp_t_15"], 1.0
    ages.to_parquet(store / "ages_fixture.parquet", index=False)
    return store


def _fake_bundle(monkeypatch, store):
    """The bundle pass replaced by the FIXTURE ages (every price 1 minute old)."""
    monkeypatch.setattr(te, "stream_marks",
                        lambda path: (pd.read_parquet(store / "ages_fixture.parquet"), {"fixture": True}))


def test_the_read_guard_stops_before_anything_is_loaded(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr("sources.common.Store", lambda *a, **k: pytest.fail("the store was opened"))
    args = ["--read", "--tag", REG["tag"], "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit, match="not registered"):
        te.main(args + ["--ledger", _ledger(tmp_path, {"kind": "x", "tag": "y"})])
    with pytest.raises(SystemExit, match="read once"):
        te.main(args + ["--ledger", _ledger(tmp_path, REG, {"kind": "result", "tag": REG["tag"]})])
    loose = dict(REG, spec=dict(REG["spec"], fresh_min=15.0))
    with pytest.raises(SystemExit, match="spec is not the code's"):
        te.main(args + ["--ledger", _ledger(tmp_path, loose)])


@pytest.mark.parametrize("event,attempt,why", [("push", "1", "only from workflow_dispatch"),
                                               ("workflow_dispatch", "2", "not re-run")])
def test_on_actions_a_read_runs_only_from_a_first_dispatch(tmp_path, monkeypatch, event, attempt, why):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    store = _store(tmp_path, n_days=2)
    with pytest.raises(SystemExit, match=why):
        te.main(["--read", "--tag", REG["tag"], "--ledger", _ledger(tmp_path, REG), "--store-root", str(store),
                 "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "us_tom_early.json").exists()


def test_the_read_runs_end_to_end_on_a_local_store(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    store = _store(tmp_path)
    _fake_bundle(monkeypatch, store)
    led = _ledger(tmp_path, REG)
    assert te.main(["--read", "--tag", REG["tag"], "--ledger", led, "--store-root", str(store), "--bundle", "fixture.tar",
                    "--store-prefix", "us/tom_early/FIXTURE", "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "us_tom_early.json").read_text())
    assert (store / "us" / "tom_early" / "FIXTURE" / "us_tom_early.json").exists()
    j = r["sources"]["join"]
    assert j["joined_rows"] == 40 * 4 * 6 and j["rows_in_minus_out_equals_dropped"]
    assert set(r["read"]["rules"]) == {x["rule"] for x in te.RULES}
    one = r["read"]["rules"]["t_15_back_t10"]
    assert one["bets"] > 0 and "liquidity" in one and one["liquidity"]["share_of_bets_in_markets_pp_vol_under_2000"] is not None
    assert one["gate"]["n_trials"] >= 150 + 24              # the contest variants and this test's 24, at least
    assert set(r["read"]["verdicts"]) == set(r["read"]["rules"])
    assert "not proof" in r["caveat"] and (tmp_path / "o" / "us_tom_early.md").exists()
    assert r["read"]["rules"]["t_2_back_t10"]["bets"] > 0


def test_the_ledger_registers_this_spec_once():
    reg, results = benter.registration(te.TAG, _ledger_path())
    assert reg is not None and reg["sport"] == "horse_racing" and "not proof" in reg["design"]
    amend = [json.loads(x) for x in _ledger_path().read_text().splitlines()
             if te.TAG in x and json.loads(x).get("tag") == te.TAG
             and json.loads(x).get("kind") == "preregistration-amendment"]
    assert amend and amend[-1]["n_rules"] == len(te.RULES) == 24      # backs at 6 marks, lays at T-60 and T-15
    assert amend[-1]["spec"] == json.loads(json.dumps(te.SPEC))


def test_the_workflow_reads_only_on_a_first_dispatch_and_never_bets():
    text = (ROOT / ".github" / "workflows" / "us-tom-early.yml").read_text()
    wf = yaml.safe_load(text)
    on = wf[True] if True in wf else wf["on"]
    assert set(on) == {"workflow_dispatch"}
    assert wf["permissions"] == {"contents": "read"}
    step = next(s for s in wf["jobs"]["early"]["steps"] if s.get("name", "").startswith("The early read"))
    run = step["run"]
    assert '"$EVENT" != "workflow_dispatch"' in run and '"$ATTEMPT" != "1"' in run
    assert "FETCH_HEAD:reports/research_ledger.jsonl" in run and '--store-prefix "$PREFIX"' in run
    assert "us-tom-earlyprice-1209) PREFIX=us/tom_early/1209" in run
    assert "us-tom-earlyprice-2-1210) PREFIX=us/tom_early/1210" in run
    tag = on["workflow_dispatch"]["inputs"]["tag"]
    assert tag["type"] == "choice" and set(tag["options"]) == set(te.DESIGNS) and wf["env"]["TAG"] == "${{ inputs.tag }}"
    for banned in ("BETFAIR", "us.bettor", "us-stream", "auto_trade", "live-"):
        assert banned not in text


# ------------------------------------------------------------------ the follow-up: us-tom-earlyprice-2-1210

def test_the_follow_up_spec_is_24_backs_at_three_marks_at_the_confirmed_2pct():
    d = te.DESIGNS[te.TAG2]
    assert d["marks"] == ("t_60", "t_30", "t_15") and d["spec"] is te.SPEC2
    assert te.THRESHOLDS2 == (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00)
    assert len(te.RULES2) == 24 == te.SPEC2["n_rules"] and {r["side"] for r in te.RULES2} == {"back"}
    assert {(r["mark"], r["threshold"]) for r in te.RULES2} == {(m, t) for m in te.MARKS2 for t in te.THRESHOLDS2}
    assert len({r["rule"] for r in te.RULES2}) == 24 and "t_30_back_t05" in {r["rule"] for r in te.RULES2}
    assert te.COMMISSION2 == te.SPEC2["commission"] == config.COMMISSION_US == 0.02
    assert d["shown_rates"] == (0.02, 0.05)
    assert te.SPEC2["mark_sources"] == {"t_60": "parsed table", "t_30": "bundle pass", "t_15": "parsed table"}
    # stated plainly: the T-60 and T-15 backs at 10/20/30% were read at 5% in us-tom-earlyprice-1209
    assert te.ALREADY_READ2 == ["t_60_back_t10", "t_60_back_t20", "t_60_back_t30",
                                "t_15_back_t10", "t_15_back_t20", "t_15_back_t30"]
    for k in ("price_range", "fresh_min", "ci", "holm_alpha_one_sided", "bootstrap", "forecast", "liquidity_gbp"):
        assert te.SPEC2[k] == te.SPEC[k]                                  # the same takeable and pass rules


def test_the_earlier_tag_still_matches_its_frozen_5pct_spec():
    assert te.COMMISSION == config.COMMISSION_US_UNCONFIRMED == 0.05 and te.SPEC["commission"] == 0.05
    assert te.MARKS == ("t_60", "t_15", "t_10", "t_8", "t_5", "t_2") and te.SPEC["marks"] == list(te.MARKS)
    assert te.DESIGNS[te.TAG]["commission"] == 0.05 and te.DESIGNS[te.TAG]["shown_rates"] == ()
    lines = [json.loads(x) for x in _ledger_path().read_text().splitlines() if te.TAG in x]
    spec = [d for d in lines if d.get("tag") == te.TAG and d.get("kind") == "preregistration-amendment"][-1]["spec"]
    assert spec == json.loads(json.dumps(te.SPEC))
    res = [d for d in lines if d.get("tag") == te.TAG and d.get("kind") == "result"]
    assert res and res[0]["result"]["t_60_lay_t30"]["pnl_taken"]["commission_rate"] == te.COMMISSION


def test_the_t_30_mark_comes_from_the_bundle_pass():
    """FIXTURE stream file: runner 11 trades 40 minutes out at 5.0, so at T-30 its price is 5.0, 10 minutes old;
    runner 22's one trade is 16 minutes out, so it has no T-30 price."""
    from tests.test_us_latebook import stream_file
    rows = {r["selection_id"]: r for r in te.bundle_marks(("f.bz2", stream_file()))}
    assert rows[11]["seen_t_30"] == 5.0 and rows[11]["age_t_30_min"] == 10.0
    assert rows[22]["seen_t_30"] is None and rows[22]["age_t_30_min"] is None
    # attached as a bundle mark: price and age from the pass, never from a table column
    h = latebook.us_rows(hist_fixture())
    rows_b, _ = latebook.build(h, None, None)
    ages = ages_fixture()
    ages["seen_t_30"], ages["age_t_30_min"] = ages["seen_t_15"], 6.0          # FIXTURE: every T-30 price 6 min old
    r, rep, struck = te.attach_marks(rows_b, h, ages)
    assert rep["t_30"]["source"] == "bundle pass" and r["age_t_30_min"].dropna().eq(6.0).all()
    j, _ = te.join(oos_fixture(), r)
    ok, tr = te.takeable(j, "t_30", struck["t_30"])
    assert tr["takeable"] == 0 and tr["price_older_than_5_min_or_of_unknown_age"] == 5      # 6 min: stale
    assert struck["t_30"] == {3}                                      # market 1.3's non-runner traded at T-30
    # an ages table without T-30 (the earlier pass) gives no T-30 price, not an error
    r0, rep0, _ = te.attach_marks(rows_b, h, ages_fixture())
    assert rep0["t_30"]["prices"] == 0


REG2 = {"kind": "preregistration", "tag": te.TAG2, "sport": "horse_racing", "n_rules": 24,
        "spec": json.loads(json.dumps(te.SPEC2))}


def test_the_read_guard_for_the_follow_up_tag(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    reg, d = te.guard(te.TAG2, _ledger(tmp_path, REG2))
    assert d is te.DESIGNS[te.TAG2] and reg["spec"] == REG2["spec"]
    with pytest.raises(SystemExit, match="read once"):
        te.guard(te.TAG2, _ledger(tmp_path, REG2, {"kind": "result", "tag": te.TAG2}))
    with pytest.raises(SystemExit, match="spec is not the code's"):
        te.guard(te.TAG2, _ledger(tmp_path, dict(REG2, spec=dict(REG2["spec"], commission=0.05))))
    with pytest.raises(SystemExit, match="spec is not the code's"):         # 1209's spec under the new tag
        te.guard(te.TAG2, _ledger(tmp_path, dict(REG2, spec=json.loads(json.dumps(te.SPEC)))))
    with pytest.raises(SystemExit, match="not registered"):
        te.guard(te.TAG2, _ledger(tmp_path, {"kind": "x", "tag": "y"}))
    # the real ledger: both tags are registered and both are read (us-tom-earlyprice-2-1210's result line, run
    # 48534386307), so the guard refuses each a second read
    reg2, _ = benter.registration(te.TAG2, _ledger_path())
    assert reg2["n_rules"] == 24 and "not a fresh test" in reg2["design"].lower()
    for tag in (te.TAG, te.TAG2):
        with pytest.raises(SystemExit, match="read once"):
            te.guard(tag, _ledger_path())


def test_the_follow_up_read_runs_end_to_end_at_2pct_with_5pct_beside(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    store = _store(tmp_path)
    ages = pd.read_parquet(store / "ages_fixture.parquet")
    ages["seen_t_30"], ages["age_t_30_min"] = ages["seen_t_15"], 1.0
    ages.to_parquet(store / "ages_fixture.parquet", index=False)
    _fake_bundle(monkeypatch, store)
    assert te.main(["--read", "--tag", te.TAG2, "--ledger", _ledger(tmp_path, REG2), "--store-root", str(store),
                    "--bundle", "fixture.tar", "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "us_tom_early.json").read_text())
    assert r["tag"] == te.TAG2 and r["spec"]["commission"] == 0.02 and r["read"]["commission"] == 0.02
    assert set(r["read"]["rules"]) == {x["rule"] for x in te.RULES2} and len(r["read"]["verdicts"]) == 24
    assert set(r["read"]["takeable"]) == set(te.MARKS2) and set(r["read"]["top_rated_descriptive"]) == set(te.MARKS2)
    one = r["read"]["rules"]["t_30_back_t05"]
    assert one["bets"] > 0 and one["pnl_taken"]["commission_rate"] == 0.02
    shown = one["pnl_taken"]["roi_at_rates_shown"]
    assert set(shown) == {"0.02", "0.05"} and shown["0.02"] == one["pnl_taken"]["roi"] and shown["0.05"] <= shown["0.02"]
    assert {"by_year", "by_taken_price_band", "by_track", "liquidity"} <= set(one)
    assert one["gate"]["n_trials"] >= 150 + 24
    assert [x["mark"] for x in r["read"]["by_mark"]][0] == "t_60" and len(r["read"]["by_mark"]) == 24 + 3
    assert all("roi_at_rates_shown" in x for x in r["read"]["by_mark"])
    assert te.TAG2 in (tmp_path / "o" / "us_tom_early.md").read_text()

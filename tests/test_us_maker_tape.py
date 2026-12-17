"""us/maker_tape.py on a HAND-BUILT tape (a fixture written line by line here: no recorded data, no real price)."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from us import config, maker_tape as mt

ROOT = Path(__file__).resolve().parent.parent
OFF = datetime(2026, 12, 18, 20, 0, tzinfo=timezone.utc)
MARK = OFF - timedelta(minutes=5)
MID = "1.900"
DAY = "2026-12-18"


def _wrap(t, msg):
    return json.dumps({"rt": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "m": json.dumps(msg)})


def mcm(t, mc, **extra):
    return t, {"op": "mcm", "pt": int(t.timestamp() * 1000), "mc": mc, **extra}


def defn(status="OPEN", inplay=False, runners=None, mtype="WIN", off=OFF):
    return {"status": status, "inPlay": inplay, "marketType": mtype, "marketTime": off.isoformat().replace("+00:00", "Z"),
            "runners": runners or [{"id": i, "status": "ACTIVE"} for i in (1, 2, 3)]}


def image(t, mid=MID, mtype="WIN", off=OFF):
    """The book before the quote: runner 1 at 4.0 / 4.2 with GBP10 offered to lay at 4.2 and GBP6 already traded
    there; runner 2 last traded at 20 (outside the band); runner 3 at 2.9 / 3.1 with GBP4 at 3.1."""
    return mcm(t, [{"id": mid, "img": True, "marketDefinition": defn(mtype=mtype, off=off), "rc": [
        {"id": 1, "atb": [[4.0, 50]], "atl": [[4.2, 10], [4.4, 30]], "trd": [[4.2, 6]], "ltp": 4.1},
        {"id": 2, "atb": [[19, 5]], "atl": [[21, 5]], "ltp": 20},
        {"id": 3, "atb": [[2.9, 5]], "atl": [[3.1, 4]], "ltp": 3.0}]}])


def rc(t, sid, mid=MID, **k):
    return mcm(t, [{"id": mid, "rc": [{"id": sid, **k}]}])


def turn(t, **rc1):
    return mcm(t, [{"id": MID, "marketDefinition": defn(inplay=True), "rc": [{"id": 1, **rc1}] if rc1 else []}])


def closed(t, winner=3, bsp=None, removed=None):
    bsp = bsp or {1: 4.0, 2: 20.0, 3: 3.0}
    rs = [{"id": i, "status": "WINNER" if i == winner else "LOSER", "bsp": bsp[i]} for i in (1, 2, 3)]
    for i, when in (removed or {}).items():
        rs[i - 1] = {"id": i, "status": "REMOVED", "adjustmentFactor": 10.0,
                     "removalDate": when.isoformat().replace("+00:00", "Z")}
    return mcm(t, [{"id": MID, "marketDefinition": defn(status="CLOSED", inplay=True, runners=rs)}])


def tape(events, beat=5, skip=()):
    """The events as recorded lines with a heartbeat every ``beat`` seconds between them (the stream sends one every
    5 seconds; without them a quiet minute would read as a break). ``skip``: (from, to) spans with no heartbeat."""
    events = sorted(events, key=lambda e: e[0])
    out, t = [], events[0][0]
    out.append(_wrap(t - timedelta(seconds=1), {"op": "connection", "connectionId": "fixture"}))
    for et, msg in events:
        while t + timedelta(seconds=beat) < et:
            t += timedelta(seconds=beat)
            if not any(a <= t <= b for a, b in skip):
                out.append(_wrap(t, {"op": "mcm", "pt": int(t.timestamp() * 1000), "ct": "HEARTBEAT"}))
        out.append(_wrap(et, msg))
        t = et
    return [out]


def m(minutes, seconds=0):
    return OFF + timedelta(minutes=minutes, seconds=seconds)


BASE = [image(m(-10)),
        rc(m(-4), 1, trd=[[4.2, 26]]),              # GBP20 printed at 4.2 = GBP10 a side: under the queue of 11
        rc(m(-3), 1, trd=[[4.2, 30]]),              # GBP2 more a side: 1 clears the queue, 1 fills
        rc(m(-2), 1, trd=[[4.4, 100]], atl=[[4.2, 0]]),   # money traded beyond our price: never a fill
        rc(m(-2, 30), 3, trd=[[3.1, 10]]),          # runner 3: GBP5 a side against a queue of 4.4: 0.6 fills
        rc(m(-1), 1, trd=[[4.2, 34]]),              # GBP2 more a side: the second pound
        turn(m(3), trd=[[4.2, 500]]),               # the turn message's volume is not ours
        rc(m(3, 10), 3, trd=[[3.1, 900]]),          # in running: cancelled
        closed(m(10))]


def run(events, **k):
    q, rep = mt.simulate(tape(events, **k), day=DAY)
    return q.set_index("selection_id"), rep


def test_the_quote_joins_behind_the_queue_and_fills_only_on_money_traded_at_its_price():
    q, rep = run(BASE)
    assert list(q.index) == [1, 3] and rep["runners_not_quoted"]["out_of_band"] == 1
    a = q.loc[1]
    assert a.price == 4.2 and a.queue_shown == 10 and a.queue_ahead == pytest.approx(11.0)
    assert a.best_back == 4.0 and a.ref == 4.1 and a.ref_source == "ltp"
    assert a.matched == pytest.approx(2.0) and a.filled and a.end == "turn" and a.status == "ok"
    assert a.first_fill.startswith("2026-12-18T19:57:00") and a.last_fill.startswith("2026-12-18T19:59:00")
    assert a.quote_t.startswith("2026-12-18T19:55:00")


def test_a_part_trade_through_the_queue_is_a_part_fill_and_not_a_filled_quote():
    q, _ = run(BASE)
    b = q.loc[3]
    assert b.price == 3.1 and b.queue_ahead == pytest.approx(4.4)
    assert b.matched == pytest.approx(0.6) and not b.filled and b.end == "turn"
    out = mt.measure(q.reset_index())
    assert out["fill"] == {"filled_in_full": 1, "part_filled": 1, "share_filled_in_full": 0.5, "needed": 0.3,
                           "stake_quoted": 4.0, "stake_matched": 2.6}


def test_the_queue_alone_traded_is_no_fill():
    q, _ = run([image(m(-10)), rc(m(-4), 1, trd=[[4.2, 27.9]]), turn(m(3)), closed(m(10))])
    assert q.loc[1].matched == 0 and not q.loc[1].filled          # 10.95 a side against a queue of 11


def test_money_traded_beyond_the_price_never_fills():
    q, _ = run([image(m(-10)), rc(m(-4), 1, trd=[[4.4, 1000], [4.3, 1000]]), turn(m(3)), closed(m(10))])
    assert q.loc[1].matched == 0


def test_nothing_traded_before_or_at_the_join_is_credited():
    ev = [image(m(-10)), rc(m(-6), 1, trd=[[4.2, 500]]),          # before the quote
          rc(MARK, 1, trd=[[4.2, 900]]),                         # stamped at the quote itself
          turn(m(3)), closed(m(10))]
    q, _ = run(ev)
    assert q.loc[1].quote_t.startswith("2026-12-18T19:55:00") and q.loc[1].matched == 0


def test_cancelled_at_the_turn_and_on_a_suspension():
    q, _ = run([image(m(-10)), turn(m(3), trd=[[4.2, 500]]), rc(m(3, 5), 1, trd=[[4.2, 900]]), closed(m(10))])
    assert q.loc[1].matched == 0 and q.loc[1].end == "turn" and q.loc[1].end_t.startswith("2026-12-18T20:03:00")
    susp = mcm(m(-3), [{"id": MID, "marketDefinition": defn(status="SUSPENDED")}])
    back = mcm(m(-2), [{"id": MID, "marketDefinition": defn()}])
    q, _ = run([image(m(-10)), susp, back, rc(m(-1), 1, trd=[[4.2, 500]]), turn(m(3)), closed(m(10))])
    assert q.loc[1].matched == 0 and q.loc[1].end == "not_open"


def test_a_market_seen_late_or_not_open_at_the_mark_gets_no_quote():
    q, rep = mt.simulate(tape([image(m(-3)), turn(m(3)), closed(m(10))]), day=DAY)       # on the tape 2 minutes late
    assert q.empty and rep["markets_missed"]["late"] == 1
    susp = mcm(m(-6), [{"id": MID, "marketDefinition": defn(status="SUSPENDED")}])
    q, rep = mt.simulate(tape([image(m(-10)), susp, turn(m(3)), closed(m(10))]), day=DAY)
    assert q.empty and rep["markets_missed"]["not_open"] == 1
    q, rep = mt.simulate(tape([image(m(-10), mtype="PLACE"), rc(m(3), 1, ltp=4.0)]), day=DAY)   # a PLACE market: not ours
    assert q.empty and rep["win_markets"] == 0


def test_a_break_in_the_tape_stops_the_order_and_leaves_the_market_out():
    ev = [image(m(-10)), rc(m(-1), 1, trd=[[4.2, 500]]), turn(m(3)), closed(m(10))]
    q, rep = run(ev, skip=[(m(-3), m(-2))])                       # a minute with no line while the order rests
    assert q.loc[1].status == "tape_break" and q.loc[1].matched == 0 and rep["breaks"] >= 1
    assert mt.measure(q.reset_index())["evaluable_quotes"] == 0
    q, rep = mt.simulate(tape(ev, skip=[(m(-5, -30), m(-4))]), day=DAY)     # the break lies over the mark
    assert q.empty and rep["markets_missed"]["tape_break_at_mark"] + rep["markets_missed"]["late"] == 1


def test_a_runner_removed_after_the_quote_voids_the_market_and_before_it_does_not():
    q, _ = run([image(m(-10)), rc(m(-1), 1, trd=[[4.2, 500]]), turn(m(3)), closed(m(10), removed={2: m(-2)})])
    assert set(q.status) == {"void_removal"}
    q, _ = run([image(m(-10)), rc(m(-1), 1, trd=[[4.2, 500]]), turn(m(3)), closed(m(10), removed={2: m(-30)})])
    assert set(q.status) == {"ok"}


def test_the_reference_price_is_the_near_projection_where_the_tape_has_one():
    ev = [image(m(-10)), rc(m(-8), 1, spn=16.0), rc(m(-8), 2, spn=14.0), rc(m(-8), 3, spn="NaN"),
          turn(m(3)), closed(m(10))]
    q, _ = run(ev)
    assert list(q.index) == [2, 3]                                # 1 is out on its projection, 2 is in on its own
    assert q.loc[2].ref_source == "spn" and q.loc[2].price == 21 and q.loc[3].ref_source == "ltp"


def test_no_quote_on_a_crossed_book_or_with_no_lay_offer():
    ev = [image(m(-10)), rc(m(-8), 1, atb=[[4.2, 9]]), rc(m(-8), 3, atl=[[3.1, 0]]), turn(m(3)), closed(m(10))]
    q, rep = mt.simulate(tape(ev), day=DAY)
    assert q.empty and rep["runners_not_quoted"]["crossed"] == 1 and rep["runners_not_quoted"]["no_lay_offer"] == 1


def test_commission_is_charged_on_the_market_net_in_both_arms():
    q, _ = run([e for e in BASE[:-1]] + [closed(m(10), winner=1)])
    q = q.reset_index()
    a = mt.measure(q)["arms"]
    # A: GBP2 at 4.2 wins 6.40, the 0.60 on runner 3 loses: net 5.80, commission on that, not on the 6.40
    gross = 2 * 3.2 - 0.6
    assert a["A"]["net"] == pytest.approx(round(gross * (1 - config.COMMISSION_US), 2))
    assert a["A"]["commission"] == pytest.approx(round(gross * config.COMMISSION_US, 2))
    assert a["A"]["backed"] == 2.6 and a["A"]["bets"] == 2 and a["A"]["markets"] == 1
    # B: each back levelled at its BSP: 2 x (4.2 / 4.0 - 1) + 0.6 x (3.1 / 3.0 - 1) whoever wins
    locked = 2 * (4.2 / 4.0 - 1) + 0.6 * (3.1 / 3.0 - 1)
    assert a["B"]["net"] == pytest.approx(round(locked * (1 - config.COMMISSION_US), 2))
    assert a["A"]["clv"] == a["B"]["clv"] == pytest.approx(round(locked / 2.6, 5))
    lose, _ = run(BASE)                                           # runner 3 wins: A loses, no commission; B the same lock
    b = mt.measure(lose.reset_index())["arms"]
    assert b["A"]["net"] == pytest.approx(round(0.6 * 2.1 - 2, 2)) and b["A"]["commission"] == 0
    assert b["B"]["net"] == a["B"]["net"]


def test_a_day_with_quotes_and_no_fill_is_a_zero_in_the_daily_series():
    q, _ = run(BASE)
    q = q.reset_index()
    none = q.assign(day="2026-12-19", matched=0.0, filled=False)
    s = mt.daily_net(pd.concat([q, none], ignore_index=True), "A")
    assert list(s.index) == [DAY, "2026-12-19"] and s.iloc[1] == 0 and s.iloc[0] == pytest.approx(0.6 * 2.1 - 2)


def test_the_verdict_needs_all_four_on_an_arm():
    m_ = {"fill": {"share_filled_in_full": 0.31},
          "arms": {"A": {"clv_ci90": [0.01, 0.05], "roi_ci90": [0.002, 0.2]},
                   "B": {"clv_ci90": [0.01, 0.05], "roi_ci90": [-0.01, 0.2]}}}
    v = mt.verdict(m_, {"A": {"passed": True}, "B": {"passed": True}})
    assert v["A"]["verdict"] == "pass" and v["B"]["verdict"] == "fail"
    assert mt.verdict(m_, {"A": {"passed": False}})["A"]["verdict"] == "fail"
    m_["fill"]["share_filled_in_full"] = 0.29
    assert mt.verdict(m_, {"A": {"passed": True}})["A"]["verdict"] == "fail"


def test_the_picks_are_marked_from_the_catalogue_join():
    q, _ = run(BASE)
    cat = [{"market_id": MID, "type": "WIN", "venue": "Aqueduct", "event_name": "Aqueduct (US) 18th Dec",
            "market_name": "R4 6f Claim", "runners": [{"selection_id": 1, "cloth": "5"}, {"selection_id": 3, "cloth": "7"}]}]
    picks = pd.DataFrame({"track": ["AQU"], "race": [4], "program": ["5"], "horse": ["Fixture Horse"]})
    keys = mt.picks_keys(picks, cat)
    assert keys == {(MID, 1)}
    marked = mt.mark_picks(q.reset_index(), keys)
    assert list(marked["pick"]) == [True, False]
    assert mt.mark_picks(q.reset_index(), None)["pick"].isna().all()          # no picks file: not known, never False


def test_the_ledger_line_is_the_codes_spec_and_counts_two_rules():
    from us import benter
    reg, results = benter.registration(mt.TAG, mt.LEDGER)
    assert reg is not None and not results
    assert reg["spec"] == json.loads(json.dumps(mt.SPEC)) and reg["n_rules"] == len(mt.ARMS) == 2
    assert reg["sport"] == "horse_racing" and mt.START_DAY > reg["when"][:10]


def test_a_forward_day_is_not_printed_before_the_read_and_the_read_needs_thirty_days(tmp_path):
    with pytest.raises(SystemExit, match="forward window"):
        mt.main(["--day", mt.START_DAY, "--tape", str(tmp_path), "--store-root", str(tmp_path), "--out", str(tmp_path)])
    from sources.common import Store
    store = Store(str(tmp_path))
    q, _ = run(BASE)
    store.put_parquet(mt.QUOTES_KEY.format(day=DAY), mt.mark_picks(q.reset_index(), None))
    assert mt.held_days(store) == [DAY]
    with pytest.raises(SystemExit, match="1 racing days held"):
        mt.read(store, mt.LEDGER)


def test_the_read_is_refused_off_a_dispatch_and_once_a_result_is_in(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with pytest.raises(SystemExit, match="workflow_dispatch"):
        mt.guard(mt.LEDGER)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    with pytest.raises(SystemExit, match="not re-run"):
        mt.guard(mt.LEDGER)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    assert mt.guard(mt.LEDGER)["tag"] == mt.TAG
    led = tmp_path / "ledger.jsonl"
    led.write_text(mt.LEDGER.read_text() + json.dumps({"when": "2027-02-01T00:00Z", "kind": "result", "tag": mt.TAG}) + "\n")
    with pytest.raises(SystemExit, match="read once"):
        mt.guard(led)
    assert mt.has_result(led) and not mt.has_result(mt.LEDGER)


def test_the_store_keeps_forward_days_and_prints_no_fill(tmp_path, capsys, monkeypatch):
    import gzip
    monkeypatch.setattr(mt, "_now", lambda: datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc))
    d = tmp_path / "tape"
    d.mkdir()
    (d / "part-000.jsonl.gz").write_bytes(gzip.compress("\n".join(tape(BASE)[0]).encode()))
    import us.tom_paper_replay as R
    real = R.tape_parts
    try:
        R.tape_parts = lambda day, tp: real(day, tp) if day == DAY else None
        mt.main(["--store", "--from", DAY, "--to", "2026-12-19", "--tape", str(d), "--store-root", str(tmp_path / "s"),
                 "--out", str(tmp_path / "o")])
    finally:
        R.tape_parts = real
    printed = capsys.readouterr().out
    out = json.loads(printed)
    assert out["days_held"] == 1 and out["days"][0]["quotes"] == 2 and out["days"][1]["kept"] is False
    assert not any(w in printed for w in ("matched", "filled", "bsp", "net", '"price"'))
    kept = pd.read_parquet(tmp_path / "s" / mt.QUOTES_KEY.format(day=DAY))
    assert len(kept) == 2 and kept["matched"].sum() == pytest.approx(2.6)


def _one_part(tmp_path):
    import gzip
    d = tmp_path / "tape"
    d.mkdir()
    (d / "part-000.jsonl.gz").write_bytes(gzip.compress("\n".join(tape(BASE)[0]).encode()))
    return d


def test_the_store_leaves_a_day_whose_tape_is_still_being_written(tmp_path, capsys, monkeypatch):
    """The recorder writes the day's parts until 06:00 UK the next morning: a day kept sooner would be held short."""
    d = _one_part(tmp_path)
    args = ["--store", "--from", DAY, "--to", DAY, "--tape", str(d), "--store-root", str(tmp_path / "s"),
            "--out", str(tmp_path / "o")]
    monkeypatch.setattr(mt, "_now", lambda: datetime(2026, 12, 19, 6, 59, tzinfo=timezone.utc))
    mt.main(args)
    out = json.loads(capsys.readouterr().out)
    assert out["days_held"] == 0 and out["days"][0]["kept"] is False and "still being written" in out["days"][0]["why"]
    monkeypatch.setattr(mt, "_now", lambda: datetime(2026, 12, 19, 7, 0, tzinfo=timezone.utc))
    mt.main(args)
    out = json.loads(capsys.readouterr().out)
    assert out["days_held"] == 1 and out["days"][0]["kept"] is True
    assert not mt.tape_closed(DAY, datetime(2026, 12, 19, 4, 45, tzinfo=timezone.utc))


def test_a_day_not_written_yyyy_mm_dd_is_refused(tmp_path):
    for bad in ("2026-12-1", " 2026-12-20", "2026-12-20/", "20261220"):
        with pytest.raises(SystemExit, match="YYYY-MM-DD"):
            mt.main(["--day", bad, "--tape", str(tmp_path), "--store-root", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="YYYY-MM-DD"):
        mt.main(["--store", "--to", "2026-12-9", "--tape", str(tmp_path), "--store-root", str(tmp_path),
                 "--out", str(tmp_path)])


def test_a_short_break_over_the_mark_is_no_quote_until_the_book_is_sent_again():
    ev = [image(m(-10)), rc(m(-1), 1, trd=[[4.2, 500]]), turn(m(3)), closed(m(10))]
    q, rep = mt.simulate(tape(ev, skip=[(m(-5, -20), m(-5, 5))]), day=DAY)   # 35 s with no line: a break, not "late"
    assert q.empty and rep["markets_missed"]["tape_break_at_mark"] == 1 and rep["markets_missed"]["late"] == 0


def test_a_scheduled_off_moved_before_the_mark_moves_the_quote():
    later = OFF + timedelta(minutes=10)
    moved = mcm(m(-8), [{"id": MID, "marketDefinition": defn(off=later)}])
    turn_ = mcm(m(13), [{"id": MID, "marketDefinition": defn(inplay=True, off=later)}])
    q, _ = run([image(m(-10)), moved, rc(m(-1), 1, trd=[[4.2, 500]]), turn_, closed(m(20))])
    assert q.loc[1].quote_t.startswith("2026-12-18T20:05:00") and q.loc[1].matched == 0     # traded before the join


def test_a_runner_with_no_bsp_is_left_out_and_counted():
    q, _ = run(BASE[:-1] + [closed(m(10), bsp={1: None, 2: 20.0, 3: 3.0})])
    assert q.loc[1].status == "unsettled" and q.loc[3].status == "ok"
    out = mt.measure(q.reset_index())
    assert out["evaluable_quotes"] == 1 and out["left_out"] == {"unsettled": 1} and out["arms"]["A"]["bets"] == 1


def test_the_read_takes_the_first_thirty_racing_days_and_no_more(tmp_path):
    from datetime import date
    from sources.common import Store
    from us import gate
    store = Store(str(tmp_path))
    q, _ = run(BASE)
    q = q.reset_index()
    days = [str(date(2026, 12, 18) + timedelta(days=i)) for i in range(32)]
    for i, d in enumerate(days):
        f = q.assign(day=d, market_id=f"1.{900 + i}")
        if i == 3:                                                # a day with quotes and none evaluable: not a racing day
            f = f.assign(status="tape_break")
        store.put_parquet(mt.QUOTES_KEY.format(day=d), mt.mark_picks(f, {(f"1.{900 + i}", 1)}))
    store.put_parquet(mt.QUOTES_KEY.format(day="2026-12-10"), mt.mark_picks(q.assign(day="2026-12-10"), None))  # before
    out = mt.read(store, mt.LEDGER)
    assert out["days"] == [days[0], days[30]] and out["racing_days"] == 30     # 31 calendar days, one not a racing day
    assert out["all_runners"]["racing_days"] == 30 and out["all_runners"]["evaluable_quotes"] == 60
    assert out["all_runners"]["left_out"] == {"tape_break": 2}
    for arm in ("A", "B"):
        assert out["gate"][arm]["days"] == 30 and out["gate"][arm]["n_trials"] == gate.us_trials(mt.LEDGER)["n_trials"]
        assert set(out["verdict"][arm]) == {"clv_ci90_above_zero", "roi_ci90_above_zero", "deflated_sharpe_passed",
                                            "fill_share_at_least_0_3", "verdict"}
        assert len(out["all_runners"]["arms"][arm]["roi_ci90"]) == 2
    assert out["verdict"]["A"]["verdict"] == "fail"               # every fixture day loses the same: no Sharpe to pass
    assert out["picks_runners_reported_never_judged"]["evaluable_quotes"] == 30


def test_the_read_is_refused_when_the_registered_spec_is_not_the_codes(tmp_path):
    lines = mt.LEDGER.read_text().splitlines()
    out = []
    for raw in lines:
        if mt.TAG in raw:
            d = json.loads(raw)
            if d.get("tag") == mt.TAG and d.get("kind") == "preregistration":
                d["spec"]["quote"]["stake_gbp"] = 4.0
                raw = json.dumps(d)
        out.append(raw)
    led = tmp_path / "ledger.jsonl"
    led.write_text("\n".join(out) + "\n")
    with pytest.raises(SystemExit, match="not the code's"):
        mt.guard(led)


def test_the_module_has_no_order_route_and_no_betfair_login():
    src = (ROOT / "us" / "maker_tape.py").read_text()
    code = src.split('"""', 2)[2]
    for word in ("BetfairData", "login", "place_orders", "placeOrders", "cancel_orders", "trading.", "auto_trade"):
        assert word not in code, word


def test_the_workflow_is_dispatch_only_reads_s3_alone_and_guards_the_read():
    text = (ROOT / ".github" / "workflows" / "us-maker-tape.yml").read_text()
    wf = yaml.safe_load(text)
    assert set(wf[True]) == {"workflow_dispatch"}                 # yaml reads the key 'on' as True
    assert wf["permissions"] == {"contents": "read"}
    assert "BETFAIR" not in text and "us-stream" not in text.replace("us-stream recorder", "")
    assert all(j["runs-on"] == "ubuntu-latest" for j in wf["jobs"].values())
    read = wf["jobs"]["read"]
    assert "inputs.task == 'read'" in read["if"] and "default_branch" in read["if"]
    run_ = "\n".join(s.get("run", "") for s in read["steps"])
    assert "git show FETCH_HEAD:reports/research_ledger.jsonl" in run_ and "us.maker_tape --read" in run_

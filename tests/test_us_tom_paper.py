"""The Tom US Model on paper: the T-60 lay and the T-15 back (us/tom_paper.py, us-tom-paper.yml, ledgers
us-tom-paper-1210 and us-tom-paper-2-1210).

Every frame and book here is a hand-built or seeded FIXTURE, never market data."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from trading.exchange import Book, Quote
from us import tom_paper as P

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "us" / "tom_paper.py"
WORKFLOW = ROOT / ".github" / "workflows" / "us-tom-paper.yml"
DAY = "2026-12-02"
OFF = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
MID = "1.250000001"


# ---------------------------------------------------------------------------------------------- the no-orders guard

#: the order path: Betfair's order methods, the live trader, the live exchange, and us/bettor.py's order path
FORBIDDEN = ("placeOrders", "place_orders", "cancelOrders", "replaceOrders", "updateOrders", "auto_trade",
             "LiveExchange", "PaperExchange", "us.bettor", "from us import bettor", "import bettor", "Bettor(",
             "early_instruction", "bsp_instruction", "sp_instruction", "_place(", "lay_at_bsp", ".back(",
             "US_LIVE", "--live", "TRADING_LIVE")


@pytest.mark.parametrize("path", [MODULE, WORKFLOW], ids=lambda p: p.name)
def test_no_order_path_is_named_in_the_module_or_the_workflow(path):
    text = path.read_text()
    hits = [w for w in FORBIDDEN if w in text]
    assert not hits, f"{path.name} names the order path: {hits}"


def test_importing_the_module_loads_no_order_code():
    code = ("import sys, us.tom_paper; print(sorted(m for m in ('us.bettor', 'auto_trade', 'trading.exchange', "
            "'trading.live', 'betfair_client') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]", out


def test_the_reader_used_refuses_every_order_method():
    from trading.exchange import BetfairData
    d = BetfairData(client=object())
    for m in ("placeOrders", "cancelOrders", "replaceOrders", "updateOrders"):
        with pytest.raises(ValueError):
            d._read(m, {})
    src = MODULE.read_text()
    assert src.count("from trading.exchange import BetfairData") == 2         # the only name taken from it
    assert "import trading" not in src and "from trading import" not in src


def test_the_strategy_is_at_the_paper_stage_and_the_kernel_never_sends():
    from desk.registry import gate_hash, load
    strategies, errs = load()
    s = next(x for x in strategies if x.id == P.STRATEGY_ID)
    assert not errs and s.stage == "paper" and s.ledger_tag == P.TAG and s.live_switch is None
    assert s.gate_sha256 == gate_hash(s.gate) and s.gate["read"] == "forward"
    assert s.limits["max_order"] == P.BACKER_STAKE == s.limits["min_stake"]
    k = P.kernel()
    assert k.paper and k.envelope is None


# --------------------------------------------------------------------------------------------------- the forecast

def _catalogue():
    """FIXTURE: two WIN markets and a PLACE market in us/stream_record.catalogue_record's shape."""
    r = lambda sid, name, cloth: {"selection_id": sid, "name": name, "cloth": cloth}
    return [
        {"market_id": MID, "start": "2026-12-02T18:00:00.000Z", "type": "WIN", "market_name": "R1 6f Clm",
         "venue": "Philadelphia", "event_name": "Philadelphia (US) 2nd Dec", "country": "US",
         "runners": [r(11, "Alpha", "1"), r(12, "Bravo", "2"), r(13, "Charlie", "3")]},
        {"market_id": "1.250000002", "start": "2026-12-03T01:30:00.000Z", "type": "WIN", "market_name": "R8 1m70y Alw",
         "venue": "Philadelphia", "event_name": "Philadelphia (US) 2nd Dec", "country": "US",
         "runners": [r(21, "Delta", "1"), r(22, "Echo", None)]},
        {"market_id": "1.250000003", "start": "2026-12-02T18:00:00.000Z", "type": "PLACE", "market_name": "R1 6f Clm",
         "event_name": "Philadelphia (US) 2nd Dec", "runners": [r(11, "Alpha", "1")]},
    ]


def test_the_catalogue_becomes_target_rows_like_the_price_files():
    t, rep = P.tonight(_catalogue(), DAY)
    assert rep["rows_out"] == 5 and rep["markets_out"] == 2 and rep["dropped_not_dated_the_day"] == 0
    r = t.set_index("selection_id")
    assert r.loc[11, "market_id"] == 250000001 and r.loc[11, "race_no"] == 1 and r.loc[11, "distance_m"] == 1207.0
    assert r.loc[11, "cloth"] == 1 and r.loc[11, "horse"] == "Alpha" and r.loc[11, "track"] == "Philadelphia"
    assert r.loc[11, "off_uk"] == "2026-12-02 18:00" and r.loc[21, "meeting_date"] == DAY   # after midnight UK: same day
    assert np.isnan(r.loc[22, "cloth"]) and r.loc[22, "horse"] == "Echo"
    assert r["bsp"].isna().all() and r["won"].isna().all()


def test_history_keeps_only_earlier_days_and_refuses_a_key_twice():
    t, _ = P.tonight(_catalogue(), DAY)
    hist = pd.DataFrame({"market_id": [1, 2, 250000001], "selection_id": [1, 1, 11],
                         "meeting_date": ["2026-12-01", DAY, "2026-12-03"]})
    both, rep = P.history_plus_tonight(hist, t, DAY)
    assert rep["history_rows"] == 1 and rep["history_dropped_on_or_after_the_day"] == 2 and len(both) == 1 + len(t)
    with pytest.raises(ValueError):
        P.history_plus_tonight(hist.assign(meeting_date="2026-12-01"), t, DAY)


def test_tonights_rows_without_results_price_as_the_day_does_with_them():
    """Tonight's rows carry no BSP, result or money. The frozen fit must price them exactly as it prices the same
    day with its results in the table (us/tom_model.predict blanks every post_off column of the day)."""
    from tests.test_us_tom_model import SMALL, synth
    from us import tom_model as T
    st = synth(end="2016-04-30")
    d, f0, info = T.m0_matrix(st)
    cfg = T.TomConfig(test_from="2016-01", test_to="2016-04", fold_months=2, rounds={m: 10 for m in T.MEMBERS},
                      params_override=SMALL)
    oos, _ = T.walk_forward(d, f0, [], cfg, T.tom_folds(cfg, str(d["meeting_date"].min())))
    m = T.freeze(d, f0, {}, oos, cfg, info["categories"])
    day = "2016-04-30"
    full = T.predict(day, st, m)
    blank = st.copy()
    today = blank["meeting_date"] == day
    blank.loc[today, ["bsp", "won"]] = np.nan
    live = T.predict(day, blank, m)
    assert np.allclose(full["p_tom_blind"], live["p_tom_blind"])
    cat = [{"market_id": f"1.{x}", "start": "2016-04-30T20:00:00Z"} for x in full["market_id"].unique()]
    f = P.forecast_frame(live, cat)
    assert np.allclose(f["forecast_bsp"], 1 / f["p_tom_blind"]) and f["off_utc"].notna().all()
    assert np.allclose(f.groupby("market_id")["p_tom_blind"].sum(), 1.0)


# ------------------------------------------------------------------------------------------------------ the watch

def _fc(forecast=(10.0, 3.0, 4.0)):
    return pd.DataFrame({"market_id": [250000001] * 3, "bf_market_id": [MID] * 3, "selection_id": [11, 12, 13],
                         "horse": ["Alpha", "Bravo", "Charlie"], "track": "Philadelphia", "race_no": 1.0,
                         "off_utc": "2026-12-02T18:00:00Z", "p_tom_blind": [1 / x for x in forecast],
                         "forecast_bsp": list(forecast)})


def _book(ltp: dict, status: dict | None = None, inplay=False, mstatus="OPEN", lay=((5.0, 40.0), (5.1, 10.0)),
          back=((4.9, 30.0),)):
    status = status or {}
    runners = {s: Quote(selection_id=s, status=status.get(s, "ACTIVE"), lay=list(lay), back=list(back),
                        last_traded=p) for s, p in ltp.items()}
    return Book(market_id=MID, status=mstatus, inplay=inplay, total_matched=1000.0, runners=runners)


MARK = OFF - timedelta(minutes=60)


def _run(reads, fc=None, risk=True):
    """Feed the watch a list of (minutes after the mark, book); returns the watch."""
    w = P.Watch(DAY, fc if fc is not None else _fc(), risk=P.kernel() if risk else None)
    for minutes, book in reads:
        now = MARK + timedelta(minutes=minutes)
        w.observe(MID, book, now)
        if now >= w.mark_of(MID) and MID not in w.done:
            w.marks.append(w.decide(MID, book, now))
    return w


def test_a_fresh_price_under_0_7_of_the_forecast_is_laid_and_recorded_both_ways():
    # Alpha: forecast 10, LTP moves 6.4 -> 6.0, first seen 2 minutes before the mark: 6.0 < 7.0, fresh -> a lay
    # Bravo: forecast 3, LTP 2.0 never changes: stale (unknown age) -> no lay; Charlie: 3.6 not under 2.8 -> none
    w = _run([(-7, _book({11: 6.4, 12: 2.0, 13: 3.5})), (-2.5, _book({11: 6.4, 12: 2.0, 13: 3.5})),
              (-2, _book({11: 6.0, 12: 2.0, 13: 3.6})), (0.2, _book({11: 6.0, 12: 2.0, 13: 3.6}))])
    assert len(w.bets) == 1
    x = w.bets[0]
    assert (x["selection_id"], x["ltp"], x["best_lay_price"], x["best_lay_size"]) == (11, 6.0, 5.0, 40.0)
    assert x["ltp_age_min"] == pytest.approx(2.7, abs=0.01)      # dated at the read before the change: conservative
    assert x["forecast_bsp"] == 10.0 and x["threshold_price"] == pytest.approx(7.0) and x["best_offer_passes_test"]
    assert x["liability_ltp"] == 5.0 and x["liability_best_offer"] == 4.0 and not x["flag_liability_over_20"]
    assert x["kernel"] == {"size": 1.0, "reason": "", "stage": "paper", "sent": False} and x["paper"] is True
    assert x["traded_at_mark"] == [11, 12, 13] and x["mark_utc"] == "2026-12-02T17:00:00Z"
    assert w.marks[0]["bets"] == 1 and w.marks[0]["not_takeable"] == {"price older than 5 min or of unknown age": 1}


def test_the_age_rule_and_the_flag():
    # Alpha changes 7.5 minutes before the read at the mark, seen 6 minutes before: dated at -7.5 -> 7.5 min old
    w = _run([(-7.5, _book({11: 6.4})), (-6, _book({11: 6.0})), (0, _book({11: 6.0}))])
    assert not w.bets and w.marks[0]["not_takeable"] == {"price older than 5 min or of unknown age": 1}
    big = _fc((60.0, 3.0, 4.0))
    w = _run([(-3, _book({11: 30.0}, lay=((32.0, 1.0),))), (-1, _book({11: 28.0}, lay=((32.0, 1.0),))),
              (0, _book({11: 28.0}, lay=((32.0, 1.0),)))], fc=big)
    assert len(w.bets) == 1 and w.bets[0]["flag_liability_over_20"] and w.bets[0]["best_lay_size"] == 1.0
    assert w.night()["night_liability_ltp"] == 27.0 and w.night()["flagged_liability_over_20"] == 1


@pytest.mark.parametrize("book,why", [
    (_book({11: 6.0, 12: 2.0}, status={12: "REMOVED"}), "a non-runner trading at the mark"),
    (_book({11: 6.0}, inplay=True), "in play"),
    (_book({11: 6.0}, mstatus="SUSPENDED"), "SUSPENDED"),
])
def test_a_race_is_skipped(book, why):
    w = _run([(-3, _book({11: 6.4, 12: 2.0})), (0, book)])
    assert not w.bets and why in w.marks[0]["skipped"]


def test_a_mark_read_too_late_is_missed():
    w = _run([(-3, _book({11: 6.4})), (-1, _book({11: 6.0})), (2.5, _book({11: 6.0}))])
    assert not w.bets and w.marks[0]["skipped"] == "no read within the grace after the mark"


class FakeData:
    """FIXTURE: the only call the watch may make is books(); anything else is an error."""

    def __init__(self, script):
        self.script, self.calls = script, []

    def books(self, ids, with_sp=False):
        self.calls.append((tuple(ids), with_sp))
        return self.script(ids, with_sp)

    def __getattr__(self, name):
        raise AssertionError(f"the watch called data.{name}")


def test_the_night_loop_reads_books_only_decides_once_and_reads_the_closed_book():
    clock = {"t": MARK - timedelta(minutes=10)}
    ltp = {"v": 6.4}

    def script(ids, with_sp):
        if with_sp:
            b = _book({11: 6.0, 12: 2.0, 13: 3.6}, mstatus="CLOSED")
            for s, st in ((11, "LOSER"), (12, "WINNER"), (13, "LOSER")):
                b.runners[s].status = st
            return {MID: b}
        if clock["t"] >= MARK - timedelta(minutes=3):
            ltp["v"] = 6.0
        return {MID: _book({11: ltp["v"], 12: 2.0, 13: 3.6})}

    def sleep(s):
        clock["t"] += timedelta(seconds=s)

    puts = []
    w = P.Watch(DAY, _fc(), risk=P.kernel())
    d = FakeData(script)
    rep = P.run_watch(w, d, OFF + timedelta(hours=2), put=lambda w_: puts.append(len(w_.bets)),
                      now=lambda: clock["t"], sleep=sleep)
    assert rep["bets"] == 1 and rep["markets_marked"] == 1 and MID in rep["decided"]
    assert len(w.closed) == 1 and w.closed[0]["runners"]["12"]["status"] == "WINNER" and puts
    assert all(c[0] == (MID,) for c in d.calls) and sum(1 for c in d.calls if c[1]) == 1
    assert len([m for m in w.marks if m["market_id"] == MID]) == 1


# ----------------------------------------------------------------------------------------------------- the settle

def _lay(sel=11, ltp=6.0, best=5.0, size=40.0, traded=(11, 12, 13), mid=MID, day=DAY):
    return {"day": day, "market_id": mid, "selection_id": sel, "ltp": ltp, "best_lay_price": best,
            "best_lay_size": size, "traded_at_mark": list(traded)}


def test_settle_joins_the_price_files_voids_a_late_non_runner_and_scores_both_marks():
    targets = pd.DataFrame({"market_id": [250000001] * 3 + [250000002] * 2, "selection_id": [11, 12, 13, 21, 22],
                            "bsp": [8.0, 2.0, 4.0, 3.0, np.nan], "won": [0, 1, 0, 1, np.nan]})
    lays = [_lay(), _lay(sel=21, ltp=2.5, best=2.6, size=1.0, traded=(21, 22), mid="1.250000002")]
    rows, rep = P.settle_day(lays, targets, [])
    a, b = rows
    assert rep == {"bets": 2, "from_targets": 1, "from_closed_book": 0, "unsettled": 0, "void": 1}
    assert a["bsp"] == 8.0 and a["won"] == 0 and not a["void"]
    assert a["pnl_gross_best_offer"] == 1.0 and a["pnl_gross_ltp"] == 1.0
    assert a["clv_best_offer"] == pytest.approx(1 - 5.0 / 8.0) and a["clv_ltp"] == pytest.approx(0.25)
    assert b["void"] and b["pnl_gross_ltp"] is None                 # 22 traded at the mark and did not run


def test_settle_falls_back_to_the_closed_book():
    closed = [{"market_id": MID, "runners": {"11": {"status": "WINNER", "bsp": 5.5}, "12": {"status": "LOSER"},
                                             "13": {"status": "LOSER"}}}]
    rows, rep = P.settle_day([_lay()], pd.DataFrame(columns=["market_id", "selection_id", "bsp", "won"]), closed)
    x = rows[0]
    assert rep["from_closed_book"] == 1 and x["won"] == 1 and x["bsp"] == 5.5 and x["result_from"] == "closed book"
    assert x["pnl_gross_best_offer"] == -4.0 and x["pnl_gross_ltp"] == -5.0


def _settled(n_days=3, per_day=4, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        for k in range(per_day):
            ltp = float(rng.uniform(2, 8))
            rows.append({**_lay(sel=k, ltp=ltp, best=ltp - 0.1, size=float(rng.choice([1.0, 5.0])),
                                mid=f"1.{d}{k}", day=f"2026-12-{d + 1:02d}"),
                         "won": int(rng.random() < 0.2), "bsp": ltp * 1.2, "void": False})
    s = pd.DataFrame(rows)
    for mk, col in (("best_offer", "best_lay_price"), ("ltp", "ltp")):
        s[f"clv_{mk}"] = 1 - s[col] / s["bsp"]
    return s


def test_measure_uses_market_net_commission_and_the_read_rule():
    from us import settle as SET
    s = _settled()
    m = P.measure(s, intervals=True)
    b = P.evaluable(s, "best_offer")
    want = SET.summary(b[["market_id", "side", "price", "stake", "won"]], P.COMMISSION)["net"]
    assert m["best_offer"]["net"] == want and m["best_offer"]["bets"] == 12
    assert m["fill"]["share"] == pytest.approx((s["best_lay_size"] >= 2).mean(), abs=1e-4)
    assert len(m["best_offer"]["clv_ci90"]) == 2 and len(m["best_offer"]["roi_ci90"]) == 2
    v = P.verdict(m)
    assert set(v) == {"clv_ci90_above_zero_at_best_offer", "roi_ci90_above_zero_at_best_offer",
                      "fill_share_at_least_0_8", "verdict"}
    good = {"best_offer": {"clv_ci90": [0.01, 0.2], "roi_ci90": [0.01, 0.3]}, "fill": {"share": 0.8}}
    assert P.verdict(good)["verdict"].startswith("pass")
    assert P.verdict({**good, "fill": {"share": 0.79}})["verdict"] == "fail"


def test_the_read_falls_due_at_60_racing_days_or_300_lays_whichever_first():
    nights = [{"day": f"2027-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", "markets_marked": 3} for i in range(70)]
    days = [n["day"] for n in nights]
    s = pd.DataFrame({"day": [d for d in days for _ in range(2)], "void": False})
    pr = P.progress(nights, s)
    assert pr["read_due_on"] == days[59] and pr["racing_days"] == 70          # 120 lays by day 60: the days bar
    s = pd.DataFrame({"day": [d for d in days for _ in range(10)], "void": False})
    assert P.progress(nights, s)["read_due_on"] == days[29]                    # 300 lays on day 30: the lays bar
    assert P.progress(nights[:10], s.iloc[:20])["read_due_on"] is None
    assert P.progress([{"day": "2027-01-01", "markets_marked": 0}], s.iloc[:0])["racing_days"] == 0


# --------------------------------------------------------------------------------------------- the registration

def _ledger_line(kind="preregistration"):
    for raw in (ROOT / "reports/research_ledger.jsonl").read_text().splitlines():
        d = json.loads(raw)
        if d.get("tag") == P.TAG and d.get("kind") == kind:
            return d
    return None


def test_the_paper_read_is_registered_with_the_code_s_spec(monkeypatch):
    # the read guard only acts on GitHub Actions; take it off so the scheduled forecast job's tests pass too
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    d = _ledger_line()
    _, spec, results = P.registered_spec(P.TAG, ROOT / "reports/research_ledger.jsonl")
    assert d and spec == json.loads(json.dumps(P.SPEC)) and d["n_rules"] == 1 and d["sport"] == "horse_racing"
    assert not results and P.SPEC["commission"] == P.COMMISSION
    assert P.SPEC["rule"]["factor"] == pytest.approx(0.7) and P.MARK_MIN == 60 and P.FRESH_MIN == 5.0
    assert (P.READ_LAYS, P.READ_DAYS, P.FILL_STAKE_GBP, P.FILL_SHARE, P.LIABILITY_FLAG_GBP) == (300, 60, 2.0, 0.8, 20.0)
    assert P.guard(P.TAG, ROOT / "reports/research_ledger.jsonl")["tag"] == P.TAG


def test_the_read_refuses_a_second_read_and_a_changed_spec(tmp_path):
    text = (ROOT / "reports/research_ledger.jsonl").read_text()
    led = tmp_path / "l.jsonl"
    led.write_text(text + json.dumps({"when": "2027-02-01T10:00Z", "kind": "result", "tag": P.TAG}) + "\n")
    with pytest.raises(SystemExit):
        P.guard(P.TAG, led)
    d = _ledger_line()
    led.write_text("\n".join(ln for ln in text.splitlines() if P.TAG not in ln) + "\n"
                   + json.dumps({**d, "spec": {**d["spec"], "price_marks": ["ltp"]}}) + "\n")
    with pytest.raises(SystemExit):
        P.guard(P.TAG, led)


# ------------------------------------------------------------------------------------------------- the workflow

def test_the_workflow_is_paper_only_runs_from_the_default_branch_and_keeps_off_other_runners():
    wf = yaml.safe_load(WORKFLOW.read_text())
    text = WORKFLOW.read_text()
    on = wf.get("on", wf.get(True))
    assert set(on) == {"schedule", "workflow_dispatch"}
    hh = [int(c["cron"].split()[1]) for c in on["schedule"]]
    assert hh and all(12 <= h < 16 for h in hh)                    # afternoon UTC, before the first T-60 mark
    assert wf["permissions"] == {"contents": "read"}
    for name, job in wf["jobs"].items():
        assert "github.ref_name == github.event.repository.default_branch" in job["if"], name
    watch = wf["jobs"]["watch"]
    assert "US_PAPER_RUNNER" in watch["runs-on"] and "BETFAIR_RUNNER" not in watch["runs-on"]
    assert "vars.US_RUNNER" in watch["steps"][0]["env"]["OTHERS"] and "vars.BETFAIR_RUNNER" in watch["steps"][0]["env"]["OTHERS"]
    # the live key (the owner, 10 Dec 2026): only in the watch step, only for the paper watch's own process
    assert "TRADER_KEY" not in text
    for jname, job in wf["jobs"].items():
        for st in job["steps"]:
            blob = str(st.get("env", {})) + str(st.get("run", ""))
            if "LIVE_APP_KEY" in blob:
                assert jname == "watch" and "paper-lay at T-60" in st.get("name", ""), (jname, st.get("name"))
    for ln in (x.strip() for x in text.splitlines()):
        if "LIVE_APP_KEY" in ln and "python" in ln:
            assert ln.startswith('BETFAIR_APP_KEY="$BETFAIR_LIVE_APP_KEY" timeout 930m python -m us.tom_paper --watch'), ln
        assert not re.search(r"echo[^;]*\$\{?BETFAIR_LIVE_APP_KEY\b", ln), ln
    run = "\n".join(s.get("run", "") for j in wf["jobs"].values() for s in j["steps"])
    for ln in run.splitlines():
        if "python -m us." in ln:
            assert "us.tom_paper" in ln, ln
    assert "--watch" in run and "--forecast" in run and "--settle" in run and "--read --tag us-tom-paper-1210" in run
    assert "python -m pytest" in run and "tests/test_us_tom_paper.py" in run
    assert re.search(r"--catalogue s3", run)


def _history_catalogue(day: str, k: int, horses, rng):
    """FIXTURE: one day's catalogue of three six-runner races at Philadelphia, drawn from a fixed pool of horses."""
    t0 = pd.Timestamp(day) + pd.Timedelta(hours=18)
    out = []
    for r in range(3):
        sel = rng.choice(len(horses), 6, replace=False)
        out.append({"market_id": f"1.{9000000 + k * 10 + r}", "start": (t0 + pd.Timedelta(minutes=30 * r)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "type": "WIN", "market_name": f"R{r + 1} {'6f' if r % 2 else '1m'} Clm",
                    "event_name": f"Philadelphia (US) {pd.Timestamp(day).day}th {pd.Timestamp(day):%b}",
                    "runners": [{"selection_id": int(s) + 1, "name": horses[s], "cloth": str(j + 1)}
                                for j, s in enumerate(sel)]})
    return out


def test_the_forecast_runs_end_to_end_on_a_local_store(tmp_path):
    """FIXTURE store: target history built from synthetic catalogues through us/data.build_targets, a frozen fit on
    it, then tonight's catalogue priced by run_forecast: catalogue -> targets -> us/starters.build -> predict."""
    from sources.common import Store
    from tests.test_us_tom_model import SMALL
    from us import starters as S
    from us import tom_model as T
    rng = np.random.default_rng(5)
    horses = [f"Horse {chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(40)]
    ability = rng.normal(0, 1, len(horses))
    frames = []
    for k, day in enumerate(pd.date_range("2026-08-01", "2026-11-30")):
        d = day.strftime("%Y-%m-%d")
        t, _ = P.tonight(_history_catalogue(d, k, horses, rng), d)
        z = ability[t["selection_id"].to_numpy() - 1] + rng.normal(0, 0.3, len(t))
        p = np.exp(z) / pd.Series(np.exp(z)).groupby(t["market_id"].to_numpy()).transform("sum").to_numpy()
        t["bsp"] = np.round(1 / (p * 1.1), 2)
        win = pd.Series(p).groupby(t["market_id"].to_numpy()).transform(lambda s: s == s.max()).to_numpy()
        t["won"] = win.astype(float)
        frames.append(t)
    hist = pd.concat(frames, ignore_index=True)
    st, _ = S.build(hist)
    d, f0, info = T.m0_matrix(st)
    cfg = T.TomConfig(test_from="2026-10", test_to="2026-11", fold_months=1, rounds={m: 10 for m in T.MEMBERS},
                      params_override=SMALL)
    oos, _ = T.walk_forward(d, f0, [], cfg, T.tom_folds(cfg, str(d["meeting_date"].min())))
    model = T.freeze(d, f0, {}, oos, cfg, info["categories"])
    store = Store(tmp_path / "store")
    for f in model.save(tmp_path / "m"):
        store.put(f"{P.MODEL_PREFIX}/{f}", (tmp_path / "m" / f).read_bytes())
    store.put_parquet("us/bsp_targets.parquet", hist)
    tonight_cat = _history_catalogue(DAY, 999, horses, rng)
    p, rep = P.run_forecast(DAY, tonight_cat, store, tmp_path / "tmp", {}, None)
    assert rep["tonight"]["rows_out"] == 18 and rep["forecast"]["runners"] == 18 and rep["forecast"]["races"] == 3
    assert rep["targets"]["history_dates"] == ["2026-08-01", "2026-11-30"] and rep["forecast"]["races_sum_p_tom_blind_1"]
    assert (p["forecast_bsp"] > 1).all() and p["bf_market_id"].str.startswith("1.").all() and p["off_utc"].notna().all()
    assert rep["hrn_db"].startswith("no data found")
    # the coverage table (17 Dec 2026): one row a feature the frozen fit reads, tonight's shares only
    cov = rep["feature_coverage"]
    assert cov["runners"] == 18 and cov["features"] == len(model.feats) == len(cov["by_feature"])
    assert {r["feature"] for r in cov["by_feature"]} == set(model.feats)
    assert all(0.0 <= r["nan_share_tonight"] <= 1.0 and "nan_share_training" not in r for r in cov["by_feature"])
    assert cov["training"].startswith("no data found") and "predict_frame" not in vars(model)
    assert list(rep).index("forecast") < list(rep).index("feature_coverage")   # the short block is printed first
    json.dumps(rep, default=str)


def test_the_settle_cli_writes_the_night_and_rebuilds_the_summary(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    store.put(f"{P.PREFIX}/{DAY}.jsonl", (json.dumps({**_lay(), "liability_ltp": 5.0}) + "\n").encode())
    store.put(f"{P.PREFIX}/nights/{DAY}.json", json.dumps({"day": DAY, "markets_marked": 4, "lays": 1}).encode())
    store.put_parquet("us/bsp_targets.parquet", pd.DataFrame({
        "market_id": [250000001] * 3, "selection_id": [11, 12, 13], "bsp": [8.0, 2.0, 4.0], "won": [0, 1, 0],
        "meeting_date": DAY}))
    assert P.main(["--settle", "--date", DAY, "--store-root", str(tmp_path / "s"), "--out", str(tmp_path / "o")]) == 0
    s = json.loads(store.get(f"{P.PREFIX}/summary.json"))
    assert s["progress"]["racing_days"] == 1 and s["progress"]["paper_bets"] == 1 and s["progress"]["read_due_on"] is None
    assert s["running"]["best_offer"]["bets"] == 1 and s["running"]["best_offer"]["net"] == pytest.approx(1 - P.COMMISSION)
    assert P.main(["--settle", "--date", DAY, "--store-root", str(tmp_path / "s"), "--out", str(tmp_path / "o")]) == 0
    assert json.loads(store.get(f"{P.PREFIX}/summary.json"))["progress"]["paper_bets"] == 1       # a rerun: the same


# ------------------------------------------------------------------------------- the T-15 back (us-tom-paper-2-1210)

MARK15 = OFF - timedelta(minutes=15)


def _run_back(reads, fc=None, risk=True):
    """Feed the T-15 back's watch a list of (minutes after its mark, book); returns the watch."""
    w = P.Watch(DAY, fc if fc is not None else _fc(), risk=P.kernel() if risk else None, rule=P.BACK)
    for minutes, book in reads:
        now = MARK15 + timedelta(minutes=minutes)
        w.observe(MID, book, now)
        if now >= w.mark_of(MID) and MID not in w.done:
            w.marks.append(w.decide(MID, book, now))
    return w


def test_the_back_rule_is_us_tom_early_s_t_15_back_t50():
    r = next(x for x in P.E.RULES2 if x["rule"] == "t_15_back_t50")
    assert (r["mark"], r["threshold"], r["side"]) == ("t_15", 0.5, "back")
    assert P.MARK_MIN2 == 15 and P.FACTOR2 == pytest.approx(1.5) and P.BACK["side"] == "back"
    assert P.BACK["tag"] == P.TAG2 == "us-tom-paper-2-1210" and P.BACK["prefix"] == "us/tom_paper/t_15_back_t50"
    assert (P.READ_BACKS, P.BACK["read_days"]) == (1000, 60) and P.LAY["read_bets"] == 300
    w = P.Watch(DAY, _fc(), rule=P.BACK)
    assert w.mark_of(MID) == OFF - timedelta(minutes=15)
    assert w.hits(4.6, 3.0) and not w.hits(4.5, 3.0) and not w.hits(4.4, 3.0)      # strictly above 1.5 x 3.0
    lay = P.Watch(DAY, _fc())
    assert lay.hits(6.9, 10.0) and not lay.hits(7.0, 10.0)                           # strictly below 0.7 x 10.0


def test_a_fresh_price_over_1_5_of_the_forecast_is_backed_at_t_15_and_recorded_both_ways():
    # Bravo: forecast 3, LTP 4.0 -> 5.0, first seen 2 minutes before the mark: 5.0 > 4.5, fresh -> a back
    # Alpha: forecast 10, 6.0: not over 15 -> none; Charlie: forecast 4, 7.0 never changes: unknown age -> none
    back = ((4.8, 25.0), (4.7, 3.0), (4.6, 1.0))
    w = _run_back([(-7, _book({11: 6.0, 12: 4.0, 13: 7.0}, back=back)),
                   (-2.5, _book({11: 6.0, 12: 4.0, 13: 7.0}, back=back)),
                   (-2, _book({11: 6.0, 12: 5.0, 13: 7.0}, back=back)),
                   (0.3, _book({11: 6.0, 12: 5.0, 13: 7.0}, back=back))])
    assert len(w.bets) == 1
    x = w.bets[0]
    assert (x["rule"], x["side"], x["tag"]) == ("t_15_back_t50", "back", P.TAG2)
    assert (x["selection_id"], x["ltp"], x["best_back_price"], x["best_back_size"]) == (12, 5.0, 4.8, 25.0)
    assert x["back_depth3"] == 29.0 and "best_lay_price" not in x and "liability_ltp" not in x
    assert x["threshold_price"] == pytest.approx(4.5) and x["best_offer_passes_test"]        # 4.8 > 4.5
    assert x["mark_utc"] == "2026-12-02T17:45:00Z" and x["test"] == "ltp 5.0 > 1.5 x forecast 3.0"
    assert x["backer_stake"] == 1.0 and x["staking_variable"] == "to_win"
    assert x["stake_variable_ltp"] == pytest.approx(0.5) and x["stake_variable_best_offer"] == pytest.approx(2 / 3.8, abs=1e-4)
    assert x["kernel"] == {"size": 1.0, "reason": "", "stage": "paper", "sent": False} and x["paper"] is True
    assert w.marks[0]["bets"] == 1 and w.marks[0]["rule"] == "t_15_back_t50"
    n = w.night()
    assert n["bets"] == 1 and n["night_stake_level"] == 1.0 and n["night_stake_variable_ltp"] == 0.5
    assert "night_liability_ltp" not in n and n["tag"] == P.TAG2


def test_the_best_back_offer_mark_is_the_back_side_of_the_book_and_may_fail_the_test():
    # the LTP clears 4.5 but the best price to back at (4.4) does not: the bet stands on the LTP (the rule's measure),
    # and the record says the best offer would not have passed
    back = ((4.4, 1.5),)
    w = _run_back([(-3, _book({12: 4.0}, back=back)), (-1, _book({12: 4.7}, back=back)), (0, _book({12: 4.7}, back=back))])
    x = w.bets[0]
    assert (x["best_back_price"], x["best_back_size"]) == (4.4, 1.5) and not x["best_offer_passes_test"]
    w = _run_back([(-3, _book({12: 4.0}, back=())), (-1, _book({12: 4.7}, back=())), (0, _book({12: 4.7}, back=()))])
    x = w.bets[0]
    assert x["best_back_price"] is None and x["stake_variable_best_offer"] is None and x["kernel"]["size"] == 1.0


def test_the_back_rule_skips_and_ages_like_the_lay():
    w = _run_back([(-3, _book({12: 4.0, 13: 2.0})), (0, _book({12: 5.0, 13: 2.0}, status={13: "REMOVED"}))])
    assert not w.bets and w.marks[0]["skipped"] == "a non-runner trading at the mark"
    w = _run_back([(-7.5, _book({12: 4.0})), (-6, _book({12: 5.0})), (0, _book({12: 5.0}))])        # 7.5 min old
    assert not w.bets and w.marks[0]["not_takeable"] == {"price older than 5 min or of unknown age": 1}


def test_one_loop_reads_books_only_and_decides_each_rule_once_at_its_own_mark():
    """The no-orders guard on the new path: both rules on one loop, the only call is books(); the lay is decided at
    T-60 and the back at T-15, each once, and the closed book is read once for both."""
    clock = {"t": MARK - timedelta(minutes=10)}
    read_at = []

    def script(ids, with_sp):
        t = clock["t"]
        read_at.append(t)
        if with_sp:
            b = _book({11: 6.0, 12: 5.0, 13: 3.6}, mstatus="CLOSED")
            for s_, st in ((11, "LOSER"), (12, "WINNER"), (13, "LOSER")):
                b.runners[s_].status = st
            return {MID: b}
        alpha = 6.0 if t >= MARK - timedelta(minutes=3) else 6.4                  # the T-60 lay on Alpha
        bravo = 5.0 if t >= MARK15 - timedelta(minutes=3) else 4.0                # the T-15 back on Bravo
        return {MID: _book({11: alpha, 12: bravo, 13: 3.6})}

    def sleep(s_):
        clock["t"] += timedelta(seconds=s_)

    puts = []
    risk = P.kernel()
    ws = [P.Watch(DAY, _fc(), risk=risk), P.Watch(DAY, _fc(), risk=risk, rule=P.BACK)]
    d = FakeData(script)
    rep = P.run_watch(ws, d, OFF + timedelta(hours=2), put=lambda w_: puts.append(w_.rule["id"]),
                      now=lambda: clock["t"], sleep=sleep)
    assert set(rep) == {"t_60_lay_t30", "t_15_back_t50"}
    assert rep["t_60_lay_t30"]["bets"] == 1 and rep["t_15_back_t50"]["bets"] == 1
    lay, back = ws[0].bets[0], ws[1].bets[0]
    assert (lay["side"], lay["selection_id"], lay["mark_utc"]) == ("lay", 11, "2026-12-02T17:00:00Z")
    assert (back["side"], back["selection_id"], back["mark_utc"]) == ("back", 12, "2026-12-02T17:45:00Z")
    assert all(b_["kernel"]["sent"] is False for b_ in (lay, back))
    assert all(c[0] == (MID,) for c in d.calls) and sum(1 for c in d.calls if c[1]) == 1
    assert [len(w.marks) for w in ws] == [1, 1] and all(len(w.closed) == 1 for w in ws)
    assert set(puts) == {"t_60_lay_t30", "t_15_back_t50"}
    # no read between the lay's decision and the back's first read 8 minutes before T-15 (T-23)
    assert not [t for t in read_at if MARK + timedelta(minutes=1) < t < MARK15 - timedelta(minutes=P.WATCH_LEAD_MIN)]
    assert min(read_at) >= MARK - timedelta(minutes=P.WATCH_LEAD_MIN)


def test_the_back_strategy_is_at_the_paper_stage_and_the_kernel_checks_backs():
    from desk.registry import gate_hash, load
    from desk.risk import Intent
    strategies, errs = load()
    s = next(x for x in strategies if x.id == P.STRATEGY_ID2)
    assert not errs and s.stage == "paper" and s.ledger_tag == P.TAG2 and s.live_switch is None
    assert s.gate_sha256 == gate_hash(s.gate) and s.gate["read"] == "forward" and s.order_ref_prefix == "utb-"
    assert s.limits["max_order"] == P.BACKER_STAKE == s.limits["min_stake"]
    k = P.kernel()
    assert k.paper and k.envelope is None and {P.STRATEGY_ID, P.STRATEGY_ID2} <= set(k.by_id)
    v = k.check(Intent(P.STRATEGY_ID2, MID, 12, "BACK", 5.0, 1.0, 5.0, 1.0))
    assert v.ok and v.size == 1.0


# ----------------------------------------------------------------------------------------------- the stakings

@pytest.mark.parametrize("price", [1.01, 1.5, 3.0, 11.0, 1000.0])
def test_the_staking_formulas(price):
    # level: GBP1 on either side
    assert P.stake_level("back", price) == P.stake_level("lay", price) == 1.0
    # to win GBP2 on a back: the stake's profit if it wins is exactly 2
    s = P.stake_to_win(price)
    assert s == pytest.approx(2.0 / (price - 1)) and P.gross("back", price, s, 1) == pytest.approx(2.0)
    assert P.gross("back", price, s, 0) == pytest.approx(-s)
    # GBP2 liability on a lay: the backer's stake whose loss if it wins is exactly 2
    s = P.stake_fixed_liability(price)
    assert s == pytest.approx(2.0 / (price - 1)) and P.gross("lay", price, s, 1) == pytest.approx(-2.0)
    assert P.gross("lay", price, s, 0) == pytest.approx(s)
    assert P.stake_variable("back", price) == P.stake_to_win(price)
    assert P.stake_variable("lay", price) == P.stake_fixed_liability(price)


def _back(sel=12, ltp=5.0, best=4.8, size=25.0, traded=(11, 12, 13), mid=MID, day=DAY):
    return {"day": day, "market_id": mid, "selection_id": sel, "side": "back", "rule": "t_15_back_t50", "ltp": ltp,
            "best_back_price": best, "best_back_size": size, "traded_at_mark": list(traded)}


def test_a_back_settles_win_and_lose_at_both_marks_and_both_stakings():
    targets = pd.DataFrame({"market_id": [250000001] * 3 + [250000002] * 2, "selection_id": [11, 12, 13, 21, 22],
                            "bsp": [8.0, 4.0, 4.0, 3.0, 6.0], "won": [0, 1, 0, 0, 1]})
    rows, rep = P.settle_day([_back(), _back(sel=21, ltp=5.0, best=4.6, size=1.0, traded=(21, 22), mid="1.250000002")],
                             targets, [])
    a, b = rows
    assert rep == {"bets": 2, "from_targets": 2, "from_closed_book": 0, "unsettled": 0, "void": 0}
    # a winner: level wins price - 1; to-win wins 2 at either mark
    assert a["won"] == 1 and a["pnl_gross_best_offer"] == pytest.approx(3.8) and a["pnl_gross_ltp"] == pytest.approx(4.0)
    assert a["pnl_gross_variable_best_offer"] == pytest.approx(2.0) and a["pnl_gross_variable_ltp"] == pytest.approx(2.0)
    assert a["clv_best_offer"] == pytest.approx(4.8 / 4.0 - 1, abs=1e-5) and a["clv_ltp"] == pytest.approx(0.25)
    # a loser: level loses 1; to-win loses its stake 2 / (price - 1)
    assert b["won"] == 0 and b["pnl_gross_best_offer"] == -1.0 and b["pnl_gross_ltp"] == -1.0
    assert b["pnl_gross_variable_best_offer"] == pytest.approx(-2 / 3.6, abs=1e-4)
    assert b["pnl_gross_variable_ltp"] == pytest.approx(-0.5)
    assert b["clv_ltp"] == pytest.approx(5.0 / 3.0 - 1, abs=1e-5)


def test_a_lay_settles_win_and_lose_at_fixed_liability():
    targets = pd.DataFrame({"market_id": [250000001] * 3, "selection_id": [11, 12, 13], "bsp": [8.0, 2.0, 4.0],
                            "won": [0, 1, 0]})
    rows, _ = P.settle_day([_lay(), _lay(sel=12, ltp=2.0, best=2.1, size=3.0)], targets, [])
    a, b = rows
    # a losing runner laid: the lay collects the backer's stake 2 / (price - 1)
    assert a["pnl_gross_variable_best_offer"] == pytest.approx(0.5) and a["pnl_gross_variable_ltp"] == pytest.approx(0.4)
    # a winner laid: the lay loses exactly the GBP2 liability at either mark
    assert b["pnl_gross_variable_best_offer"] == pytest.approx(-2.0) and b["pnl_gross_variable_ltp"] == pytest.approx(-2.0)
    assert b["pnl_gross_best_offer"] == pytest.approx(-1.1) and b["pnl_gross_ltp"] == pytest.approx(-1.0)


def test_measure_charges_commission_on_market_net_for_both_stakings():
    targets = pd.DataFrame({"market_id": [250000001] * 3 + [250000002] * 2, "selection_id": [11, 12, 13, 21, 22],
                            "bsp": [8.0, 4.0, 4.0, 3.0, 6.0], "won": [0, 1, 0, 0, 1]})
    rows, _ = P.settle_day([_back(), _back(sel=21, ltp=5.0, best=4.6, size=1.0, traded=(21, 22), mid="1.250000002")],
                           targets, [])
    m = P.measure(pd.DataFrame(rows), intervals=True)
    c = P.COMMISSION
    assert m["side"] == "back" and m["fill"] == {"bets": 2, "best_offer_size_at_least_gbp2": 1, "share": 0.5,
                                                  "needed": 0.8}
    # level, best offer: market 1 wins 3.8 (commission on it), market 2 loses 1 (none)
    assert m["best_offer"]["net"] == pytest.approx(round(3.8 * (1 - c) - 1.0, 2))
    assert m["best_offer"]["roi_on_stake"] == pytest.approx((3.8 * (1 - c) - 1.0) / 2, abs=1e-2)
    # to win, best offer: market 1 wins 2 (commission on it), market 2 loses 2 / 3.6
    v = m["best_offer"]["variable"]
    assert v["staking"] == "to_win" and v["judged"] is False
    assert v["net"] == pytest.approx(round(2 * (1 - c) - 2 / 3.6, 2)) and v["stake"] == pytest.approx(round(2 / 3.8 + 2 / 3.6, 2))
    assert len(v["roi_ci90"]) == 2 and "liability" not in v
    assert m["ltp"]["variable"]["net"] == pytest.approx(round(2 * (1 - c) - 0.5, 2))
    # the verdict reads the level staking only
    good = {"best_offer": {"clv_ci90": [0.01, 0.2], "roi_ci90": [0.01, 0.3],
                           "variable": {"roi_ci90": [-0.5, -0.1]}}, "fill": {"share": 0.8}}
    assert P.verdict(good)["verdict"].startswith("pass")
    lay = P.measure(_settled().assign(side="lay"))
    assert lay["best_offer"]["variable"]["staking"] == "fixed_liability"
    assert lay["best_offer"]["variable"]["liability"] == pytest.approx(2.0 * lay["best_offer"]["bets"])


def test_the_back_read_falls_due_at_1000_backs_or_60_racing_days():
    nights = [{"day": f"2027-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}", "markets_marked": 3} for i in range(70)]
    days = [n["day"] for n in nights]
    s = pd.DataFrame({"day": [d for d in days for _ in range(60)], "void": False})
    pr = P.progress(nights, s, P.BACK)
    assert pr["read_due_on"] == days[16] and pr["read_bets"] == 1000      # 60 a day: 1,020 by day 17
    s = pd.DataFrame({"day": [d for d in days for _ in range(5)], "void": False})
    assert P.progress(nights, s, P.BACK)["read_due_on"] == days[59]      # 5 a day: the days bar


def test_the_settle_cli_settles_both_rules_into_their_own_files(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    store.put(f"{P.PREFIX}/{DAY}.jsonl", (json.dumps(_lay()) + "\n").encode())
    store.put(f"{P.BACK['prefix']}/{DAY}.jsonl", (json.dumps(_back()) + "\n").encode())
    store.put(f"{P.BACK['prefix']}/nights/{DAY}.json", json.dumps({"day": DAY, "markets_marked": 2, "bets": 1}).encode())
    store.put_parquet("us/bsp_targets.parquet", pd.DataFrame({
        "market_id": [250000001] * 3, "selection_id": [11, 12, 13], "bsp": [8.0, 4.0, 4.0], "won": [0, 1, 0],
        "meeting_date": DAY}))
    assert P.main(["--settle", "--date", DAY, "--store-root", str(tmp_path / "s"), "--out", str(tmp_path / "o")]) == 0
    s = json.loads(store.get(f"{P.BACK['prefix']}/summary.json"))
    assert s["tag"] == P.TAG2 and s["progress"]["paper_bets"] == 1 and s["progress"]["racing_days"] == 1
    assert s["running"]["best_offer"]["net"] == pytest.approx(round(3.8 * (1 - P.COMMISSION), 2))
    assert s["running"]["best_offer"]["variable"]["net"] == pytest.approx(round(2 * (1 - P.COMMISSION), 2))
    lay = json.loads(store.get(f"{P.PREFIX}/summary.json"))
    assert lay["tag"] == P.TAG and lay["running"]["best_offer"]["bets"] == 1
    assert len(store.listing(f"{P.PREFIX}/settled/")) == 1          # the lay's settled files hold no back


# --------------------------------------------------------------------------------- the registrations (both rules)

def _line(tag, kind):
    return [json.loads(x) for x in (ROOT / "reports/research_ledger.jsonl").read_text().splitlines()
            if tag in x and json.loads(x).get("tag") == tag and json.loads(x).get("kind") == kind]


def test_the_back_read_is_registered_with_the_code_s_spec_and_says_it_failed_its_backtest(monkeypatch):
    # the read guard only acts on GitHub Actions; take it off so the scheduled forecast job's tests pass too
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    (d,) = _line(P.TAG2, "preregistration")
    assert d["spec"] == json.loads(json.dumps(P.SPEC2)) and d["n_rules"] == 1 and d["sport"] == "horse_racing"
    assert not _line(P.TAG2, "result")
    assert "DID NOT PASS IN BACKTEST" in d["question"] and "0.443 against 0.95" in d["question"]
    assert "48534386307" in d["question"] and "50,672 bets" in d["question"]
    assert "1,000 paper backs" in d["design"] and "60 racing days" in d["design"] and "about 62 a day" in d["design"]
    sp = P.SPEC2
    assert sp["rule"]["side"] == "back" and sp["rule"]["mark_minutes_before_scheduled_off"] == 15
    assert sp["rule"]["factor"] == pytest.approx(1.5) and sp["commission"] == P.COMMISSION == 0.02
    assert sp["staking"]["primary"] == "level" and sp["staking"]["descriptive"] == ["to_win"]
    assert sp["staking"]["judged"] == "level only" and sp["staking"]["to_win_gbp"] == 2.0
    assert sp["read"] == {"backs": 1000, "racing_days": 60, "rule": "once, at whichever comes first"}
    assert sp["pass"]["fill_stake_gbp"] == 2.0 and sp["pass"]["fill_share_at_least"] == 0.8
    assert P.guard(P.TAG2, ROOT / "reports/research_ledger.jsonl")["tag"] == P.TAG2


def test_the_lay_amendment_adds_fixed_liability_before_any_lay_and_leaves_the_pass_rule():
    reg = _line(P.TAG, "preregistration")[0]
    amends = _line(P.TAG, "preregistration-amendment")
    last = [a for a in amends if "spec" in a][-1]
    assert not _line(P.TAG, "result") and last["when"] > reg["when"]
    assert "before any paper lay" in last["note"] and "THE PASS RULE IS UNCHANGED" in last["note"]
    sp = last["spec"]
    assert sp["staking"]["descriptive"] == ["fixed_liability"] and sp["staking"]["fixed_liability_gbp"] == 2.0
    assert sp["pass"] == reg["spec"]["pass"] and sp["read"] == reg["spec"]["read"] and sp["rule"] == reg["spec"]["rule"]
    assert {k for k in sp if sp[k] != reg["spec"].get(k)} == {"staking", "commission"}
    # without the amendment the read is refused: the code's spec is the amended one
    text = (ROOT / "reports/research_ledger.jsonl").read_text()
    assert P.registered_spec(P.TAG, ROOT / "reports/research_ledger.jsonl")[1] == json.loads(json.dumps(P.SPEC))


def test_the_read_refuses_the_lay_spec_without_its_amendment_and_an_unknown_tag(tmp_path):
    text = (ROOT / "reports/research_ledger.jsonl").read_text()
    led = tmp_path / "l.jsonl"
    led.write_text("\n".join(ln for ln in text.splitlines()
                             if not (P.TAG in ln and '"preregistration-amendment"' in ln)) + "\n")
    with pytest.raises(SystemExit):
        P.guard(P.TAG, led)
    with pytest.raises(SystemExit):
        P.guard("us-tom-paper-9-9999", ROOT / "reports/research_ledger.jsonl")
    led.write_text(text + json.dumps({"when": "2027-02-01T10:00Z", "kind": "result", "tag": P.TAG2}) + "\n")
    with pytest.raises(SystemExit):
        P.guard(P.TAG2, led)


def test_the_workflow_reads_each_registration_by_its_own_input():
    text = WORKFLOW.read_text()
    assert "--read --tag us-tom-paper-2-1210" in text and "options: [night, settle, read, read_back, replay, read_renorm, read_renorm_back]" in text
    assert "paper-back at T-15" in text


# ------------------------------------------- the renormalised lines (us-tom-paper-renorm-1217, -renorm-2-1217)
# 17 Dec 2026, "work all improvements" (US review 17 Dec 2026, action 7). Every book and forecast below is a FIXTURE.

def _fc1():
    """FIXTURE: three runners whose stored chances sum to 1 (0.5, 0.3, 0.2): forecasts 2.0, 3.333, 5.0."""
    return _fc((2.0, 1 / 0.3, 5.0))


def _scratched(ltp):
    """FIXTURE book: Charlie (13, chance 0.2) REMOVED without ever trading, so the race is not skipped."""
    return _book({**ltp, 13: None}, status={13: "REMOVED"})


def _run_rule(rule, reads, fc, mark):
    k = P.kernel_renorm() if rule.get("renorm") else P.kernel()
    w = P.Watch(DAY, fc, risk=k, rule=rule)
    for minutes, book in reads:
        now = mark + timedelta(minutes=minutes)
        w.observe(MID, book, now)
        if now >= w.mark_of(MID) and MID not in w.done:
            w.marks.append(w.decide(MID, book, now))
    return w


def test_the_registered_rules_are_the_two_of_10_dec_and_the_new_lines_sit_beside_them():
    assert list(P.RULES) == ["t_60_lay_t30", "t_15_back_t50"]                  # what the replay walks: unchanged
    assert list(P.ALL_RULES) == ["t_60_lay_t30", "t_15_back_t50", "t_60_lay_t30_renorm", "t_15_back_t50_renorm"]
    assert not any(r.get("renorm") or r.get("dsr") for r in P.RULES.values())
    for base, new in ((P.LAY, P.LAY_R), (P.BACK, P.BACK_R)):
        same = ("side", "mark_min", "factor", "read_bets", "read_days", "variable", "variable_gbp")
        assert all(new[k] == base[k] for k in same) and new["renorm"] and new["dsr"]
        assert new["tag"] != base["tag"] and new["strategy"] != base["strategy"]
        assert new["prefix"].startswith(f"{P.PREFIX}/renorm/") and not base["prefix"].startswith(new["prefix"])
    assert len({r["prefix"] for r in P.ALL_RULES.values()}) == 4 and len(P.BY_TAG) == 4


def test_a_scratch_shortens_the_forecast_so_the_renormalised_lay_passes_where_the_registered_one_lays():
    # Alpha: stored forecast 2.0, lay threshold 1.4. With Charlie out the active chances sum to 0.8: the forecast
    # is 0.8 / 0.5 = 1.6 and the threshold 1.12. A fresh price of 1.3 is laid by the registered line only.
    reads = [(-7, _scratched({11: 1.35, 12: 3.4})), (-2.5, _scratched({11: 1.35, 12: 3.4})), (-2, _scratched({11: 1.3, 12: 3.4})),
             (0.2, _scratched({11: 1.3, 12: 3.4}))]
    reg, new = _run_rule(P.LAY, reads, _fc1(), MARK), _run_rule(P.LAY_R, reads, _fc1(), MARK)
    assert [b["selection_id"] for b in reg.bets] == [11] and not new.bets
    assert "p_removed_share" not in reg.marks[0] and "renorm" not in reg.bets[0]
    m = new.marks[0]
    assert m["p_removed_share"] == pytest.approx(0.2) and m["p_active_sum"] == pytest.approx(0.8)
    assert m["p_forecast_sum"] == pytest.approx(1.0) and m["forecast_runners_not_active"] == [13]
    assert (m["forecast_runners"], m["forecast_runners_active"], m["runners_active"]) == (3, 2, 2)
    # a price under the renormalised threshold is laid by both, and the record says which forecast was tested
    reads = [(-7, _scratched({11: 1.2, 12: 3.4})), (-2.5, _scratched({11: 1.2, 12: 3.4})), (-2, _scratched({11: 1.1, 12: 3.4})),
             (0.2, _scratched({11: 1.1, 12: 3.4}))]
    reg, new = _run_rule(P.LAY, reads, _fc1(), MARK), _run_rule(P.LAY_R, reads, _fc1(), MARK)
    assert len(reg.bets) == len(new.bets) == 1
    x, y = reg.bets[0], new.bets[0]
    assert x["forecast_bsp"] == 2.0 and x["threshold_price"] == pytest.approx(1.4) and x["tag"] == P.TAG
    assert y["forecast_bsp"] == pytest.approx(1.6) and y["threshold_price"] == pytest.approx(1.12)
    assert y["forecast_bsp_stored"] == 2.0 and y["p_tom_renorm"] == pytest.approx(0.625) and y["renorm"] is True
    assert y["p_removed_share"] == pytest.approx(0.2) and y["stored_forecast_passes_test"] is True
    assert y["tag"] == P.TAG_R and y["rule"] == "t_60_lay_t30_renorm" and y["paper"] is True
    assert y["kernel"] == {"size": 1.0, "reason": "", "stage": "paper", "sent": False}
    assert new.night()["p_removed"] == {"races": 1, "races_with_any_removed": 1, "mean_share": 0.2, "max_share": 0.2}


def test_a_scratch_lowers_the_back_threshold_so_the_renormalised_line_backs_more():
    # Bravo: stored forecast 3.333, back threshold 5.0; renormalised 0.8 / 0.3 = 2.667, threshold 4.0. 4.5 is fresh.
    reads = [(-7, _scratched({11: 1.9, 12: 4.2})), (-2.5, _scratched({11: 1.9, 12: 4.2})), (-2, _scratched({11: 1.9, 12: 4.5})),
             (0.2, _scratched({11: 1.9, 12: 4.5}))]
    reg, new = _run_rule(P.BACK, reads, _fc1(), MARK15), _run_rule(P.BACK_R, reads, _fc1(), MARK15)
    assert not reg.bets and [b["selection_id"] for b in new.bets] == [12]
    y = new.bets[0]
    assert y["side"] == "back" and y["forecast_bsp"] == pytest.approx(2.6667, abs=1e-4)
    assert y["threshold_price"] == pytest.approx(4.0, abs=1e-4) and y["stored_forecast_passes_test"] is False
    assert y["best_back_price"] == 4.9 and y["best_offer_passes_test"] is True and y["tag"] == P.TAG_R2


def test_with_every_runner_active_the_renormalised_line_makes_the_registered_line_s_bets():
    reads = [(-7, _book({11: 1.35, 12: 3.4, 13: 5.5})), (-2.5, _book({11: 1.35, 12: 3.4, 13: 5.5})), (-2, _book({11: 1.3, 12: 3.4, 13: 5.5})),
             (0.2, _book({11: 1.3, 12: 3.4, 13: 5.5}))]
    reg, new = _run_rule(P.LAY, reads, _fc1(), MARK), _run_rule(P.LAY_R, reads, _fc1(), MARK)
    assert len(reg.bets) == len(new.bets) == 1 and new.marks[0]["p_removed_share"] == pytest.approx(0.0, abs=1e-9)
    drop = ("tag", "rule", "test", "renorm", "p_tom_renorm", "forecast_bsp_stored", "stored_forecast_passes_test",
            "p_active_sum", "p_removed_share", "forecast_runners_not_active")
    strip = lambda b: {k: v for k, v in b.items() if k not in drop}
    assert strip(reg.bets[0]) == strip(new.bets[0])


def test_the_renormalised_line_keeps_the_registered_skips():
    # a non-runner that traded: skipped, as the registered line; no active runner with a forecast: skipped
    w = _run_rule(P.LAY_R, [(-3, _book({11: 1.3, 12: 2.0})), (0, _book({11: 1.3, 12: 2.0}, status={12: "REMOVED"}))],
                  _fc1(), MARK)
    assert not w.bets and w.marks[0]["skipped"] == "a non-runner trading at the mark"
    gone = _book({11: None, 12: None, 13: None}, status={11: "REMOVED", 12: "REMOVED", 13: "REMOVED"})
    w = _run_rule(P.LAY_R, [(-3, gone), (0, gone)], _fc1(), MARK)
    assert not w.bets and w.marks[0]["skipped"] == "no active runner with a forecast at the mark"
    assert w.marks[0]["p_removed_share"] == pytest.approx(1.0)


def _night_loop(rules, until=OFF + timedelta(hours=2), script=None, stopped=None):
    """FIXTURE loop: one market with Charlie scratched; Alpha goes fresh to 1.3 before T-60 and Bravo to 4.5 before
    T-15. Returns the watches, the calls and each put's bets as written."""
    clock = {"t": MARK - timedelta(minutes=10)}

    def default(ids, with_sp):
        t = clock["t"]
        if with_sp:
            b = _book({11: 1.3, 12: 4.5, 13: None}, mstatus="CLOSED")
            for s_, st in ((11, "WINNER"), (12, "LOSER"), (13, "REMOVED")):
                b.runners[s_].status = st
            return {MID: b}
        alpha = 1.3 if t >= MARK - timedelta(minutes=3) else 1.35
        bravo = 4.5 if t >= MARK15 - timedelta(minutes=3) else 4.2
        return {MID: _scratched({11: alpha, 12: bravo})}

    def sleep(s_):
        clock["t"] += timedelta(seconds=s_)

    risk, risk_r = P.kernel(), P.kernel_renorm()
    ws = [P.Watch(DAY, _fc1(), risk=risk_r if r.get("renorm") else risk, rule=r) for r in rules]
    d = FakeData(script or default)
    written: dict = {}
    P.run_watch(ws, d, until, put=lambda w_: written.__setitem__(w_.rule["id"], json.dumps(w_.bets, sort_keys=True)),
                now=lambda: clock["t"], sleep=sleep, stopped=stopped)
    return ws, d, written, clock


def test_the_registered_lines_are_the_same_to_the_byte_with_the_new_lines_beside_them():
    """The two lines of 10 Dec on one loop, then the same night with the renormalised lines beside them: every
    bet, mark and closed book of the registered two is identical, and so is every read of the book."""
    two, d2, w2, _ = _night_loop(list(P.RULES.values()))
    four, d4, w4, _ = _night_loop(list(P.ALL_RULES.values()))
    dump = lambda w: json.dumps({"bets": w.bets, "marks": w.marks, "closed": w.closed, "night": w.night()},
                                sort_keys=True, default=str)
    assert [dump(w) for w in two] == [dump(w) for w in four[:2]]
    assert d2.calls == d4.calls                                   # no extra read: the new lines share the books
    assert {k: v for k, v in w4.items() if k in w2} == w2
    assert [len(w.bets) for w in four] == [1, 0, 0, 1]            # the lay only registered, the back only renormalised
    assert all(b["tag"] in (P.TAG, P.TAG2) for w in four[:2] for b in w.bets)
    assert all(b["tag"] in (P.TAG_R, P.TAG_R2) for w in four[2:] for b in w.bets)


def test_the_new_lines_have_a_kernel_of_their_own_and_strategies_at_the_paper_stage():
    from desk.registry import gate_hash, load
    strategies, errs = load()
    assert not errs
    k, kr = P.kernel(), P.kernel_renorm()
    assert set(k.by_id) == {P.STRATEGY_ID, P.STRATEGY_ID2} and set(kr.by_id) == {P.STRATEGY_ID_R, P.STRATEGY_ID_R2}
    assert kr.paper and kr.envelope is None and kr.state is not k.state
    for sid, tag in ((P.STRATEGY_ID_R, P.TAG_R), (P.STRATEGY_ID_R2, P.TAG_R2)):
        s = next(x for x in strategies if x.id == sid)
        assert s.stage == "paper" and s.ledger_tag == tag and s.live_switch is None
        assert s.gate_sha256 == gate_hash(s.gate) and s.gate["read"] == "forward" and s.gate["dsr"] == 0.95
        assert s.limits["max_order"] == P.BACKER_STAKE and "work all improvements" in s.approved["source"]


# ------------------------------------------------------------------- the watch ends when nothing is left to watch

def test_an_abandoned_card_ends_the_watch_long_before_the_stop_time():
    """Every forecast market CLOSED before its marks (an abandoned card, as Philadelphia on 16 Dec 2026): each rule
    decides it as skipped at its mark and the loop returns then, hours before ``until``, with nothing left."""
    closed = lambda ids, with_sp: {MID: _book({11: None, 12: None, 13: None}, mstatus="CLOSED")}
    stopped: dict = {}
    until = OFF + timedelta(hours=10)
    ws, d, _, clock = _night_loop(list(P.ALL_RULES.values()), until=until, script=closed, stopped=stopped)
    assert all(not w.bets and len(w.marks) == 1 and "CLOSED" in w.marks[0]["skipped"] for w in ws)
    assert stopped["why"] == "nothing left to watch" and stopped["markets_not_decided"] == []
    assert stopped["closed_books_not_read"] == [] and clock["t"] < MARK15 + timedelta(minutes=3) < until
    assert not any(c[1] for c in d.calls)                         # no bet, so no closed book is asked for


def test_a_market_whose_book_never_comes_is_given_up_and_the_watch_still_ends():
    stopped: dict = {}
    ws, _, _, clock = _night_loop(list(P.RULES.values()), until=OFF + timedelta(hours=10),
                                  script=lambda ids, with_sp: {}, stopped=stopped)
    assert all(w.marks[0]["skipped"] == "no book read at the mark" for w in ws)
    assert stopped["why"] == "nothing left to watch" and clock["t"] < OFF


def test_the_watch_says_what_was_left_when_it_reaches_the_stop_time():
    # stopped 5 minutes after the off: the lay's closed book (due 20 minutes after the off) is still to read
    stopped: dict = {}
    ws, _, _, _ = _night_loop(list(P.RULES.values()), until=OFF + timedelta(minutes=5), stopped=stopped)
    assert stopped["why"] == "the stop time" and stopped["markets_not_decided"] == []
    assert stopped["closed_books_not_read"] == [MID] and len(ws[0].bets) == 1 and not ws[0].closed


def test_the_workflow_s_time_limit_is_after_the_watch_s_own_stop():
    """16 Dec 2026, run 49813192727: the watch step's 14h limit fell at about 04:08 UTC, before the 04:45 UK stop,
    and the job failed with exit 124. The limit must be later than the longest watch: from the schedule's start to
    04:45 the next morning with UK time on UTC (winter, the longest case)."""
    wf = yaml.safe_load(WORKFLOW.read_text())
    on = wf.get("on", wf.get(True))
    (cron,) = [c["cron"] for c in on["schedule"]]
    mm, hh = (int(x) for x in cron.split()[:2])
    run = next(s["run"] for s in wf["jobs"]["watch"]["steps"] if "--watch" in s.get("run", ""))
    until = re.search(r"--until (\d\d):(\d\d)", run)
    longest = (24 * 60 - (hh * 60 + mm)) + int(until.group(1)) * 60 + int(until.group(2))
    lim = re.search(r"timeout (\d+)([mh]) python -m us.tom_paper --watch", run)       # one number, one unit (GNU)
    step_limit = int(lim.group(1)) * (60 if lim.group(2) == "h" else 1)
    assert longest == 14 * 60 + 52 and step_limit > longest
    assert wf["jobs"]["watch"]["timeout-minutes"] > step_limit        # the step's limit acts first


# ------------------------------------------------------------------------------------------------- the CLV flag

def _clv_rows(clvs, per_market=1, day=DAY):
    """FIXTURE: settled lays with the given CLV at both marks (the price and BSP are placeholders that settle)."""
    rows = []
    for i, c in enumerate(clvs):
        rows.append({**_lay(sel=i, ltp=5.0, best=5.0, mid=f"1.9{i // per_market:05d}", day=day), "side": "lay",
                     "won": 0, "bsp": 5.0, "void": False, "clv_best_offer": c, "clv_ltp": -c})
    return pd.DataFrame(rows)


def test_the_clv_flag_needs_100_bets_and_an_interval_wholly_below_zero():
    rng = np.random.default_rng(3)
    neg = list(rng.normal(-0.2, 0.05, 99))
    w = P.clv_watch(_clv_rows(neg))
    assert w["best_offer"]["bets"] == 99 and w["best_offer"]["clv_ci90"][1] < 0
    assert w["best_offer"]["enough_bets"] is False and w["flag"] is False          # 99 bets: no flag yet
    w = P.clv_watch(_clv_rows(neg + [-0.2]))
    assert w["best_offer"]["bets"] == 100 and w["best_offer"]["flag"] is True and w["flag"] is True
    assert w["best_offer"]["mean_clv"] == pytest.approx(np.mean(neg + [-0.2]), abs=1e-5)
    assert w["ltp"]["flag"] is False and w["ltp"]["clv_ci90"][0] > 0               # the other mark is its own
    wide = P.clv_watch(_clv_rows(list(rng.normal(-0.01, 0.5, 150))))
    lo, hi = wide["best_offer"]["clv_ci90"]
    assert lo < 0 < hi and wide["flag"] is False                                   # spans zero: no flag
    assert w["min_bets"] == P.CLV_FLAG_BETS == 100 and "stops nothing" in w["note"]


def test_the_clv_flag_leaves_out_void_and_unsettled_bets_and_reads_an_empty_line():
    s = _clv_rows([-0.2] * 120)
    s.loc[:29, "void"] = True
    s.loc[30:39, "clv_best_offer"] = None
    w = P.clv_watch(s)
    assert w["best_offer"]["bets"] == 80 and w["flag"] is False
    empty = P.clv_watch(pd.DataFrame(columns=["day", "market_id", "void", "won"]))
    assert empty["best_offer"] == {"bets": 0, "note": P.NONE, "flag": False} and empty["flag"] is False


def test_the_summary_carries_the_flag_for_every_line_and_stops_nothing(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    store.put(f"{P.PREFIX}/{DAY}.jsonl", (json.dumps(_lay()) + "\n").encode())
    store.put(f"{P.LAY_R['prefix']}/{DAY}.jsonl", (json.dumps({**_lay(), "renorm": True}) + "\n").encode())
    store.put(f"{P.LAY_R['prefix']}/nights/{DAY}.json", json.dumps({
        "day": DAY, "markets_marked": 2, "marks": [{"p_removed_share": 0.2}, {"p_removed_share": 0.0},
                                                   {"skipped": "market CLOSED at the mark"}]}).encode())
    store.put_parquet("us/bsp_targets.parquet", pd.DataFrame({
        "market_id": [250000001] * 3, "selection_id": [11, 12, 13], "bsp": [8.0, 2.0, 4.0], "won": [0, 1, 0],
        "meeting_date": DAY}))
    assert P.main(["--settle", "--date", DAY, "--store-root", str(tmp_path / "s"), "--out", str(tmp_path / "o")]) == 0
    for rule in P.ALL_RULES.values():
        s = json.loads(store.get(f"{rule['prefix']}/summary.json"))
        assert s["tag"] == rule["tag"] and s["clv_watch"]["flag"] is False and "note" in s["clv_watch"]
    lay, new = (json.loads(store.get(f"{r['prefix']}/summary.json")) for r in (P.LAY, P.LAY_R))
    assert lay["clv_watch"]["best_offer"]["bets"] == 1 and "p_removed" not in lay
    assert lay["clv_watch"]["best_offer"]["mean_clv"] == pytest.approx(1 - 5.0 / 8.0)
    assert new["progress"]["paper_bets"] == 1 and new["progress"]["racing_days"] == 1
    assert new["p_removed"] == {"races": 2, "races_with_any_removed": 1, "mean_share": 0.1, "max_share": 0.2}
    # each line's settled rows lie under its own prefix: the registered lay's read lists none of the new line's
    assert len(store.listing(f"{P.PREFIX}/settled/")) == 1 and len(store.listing(f"{P.LAY_R['prefix']}/settled/")) == 1
    assert (tmp_path / "o" / f"settled_{DAY}.jsonl").exists()
    assert (tmp_path / "o" / f"settled_t_60_lay_t30_renorm_{DAY}.jsonl").exists()
    # a replay row under the new line's prefix is never read
    store.put(f"{P.LAY_R['prefix']}/settled/2026-12-01.jsonl",
              (json.dumps({**_lay(day="2026-12-01"), "replay": True, "won": 0, "void": False}) + "\n").encode())
    assert len(P._settled_and_nights(store, P.LAY_R)[0]) == 1


# ------------------------------------------------------------------------------- the feature coverage (descriptive)

def test_the_coverage_table_gives_each_feature_s_nan_share_tonight_and_says_training_is_not_held():
    class M:                                                  # FIXTURE: a model's feature list, blocks and meta
        feats, blocks, meta = ["h_n", "sp_last", "ud_x"], {"speed": ["sp_last"], "usdata": ["ud_x"]}, {}
    X = pd.DataFrame({"h_n": [1.0, 2.0, 3.0, 4.0], "sp_last": [np.nan, 1.0, np.nan, 2.0], "ud_x": [np.nan] * 4})
    c = P.feature_coverage(X, M)
    assert [(r["feature"], r["block"], r["nan_share_tonight"]) for r in c["by_feature"]] == [
        ("ud_x", "usdata", 1.0), ("sp_last", "speed", 0.5), ("h_n", "m0", 0.0)]
    assert c["features_all_nan_tonight"] == ["ud_x"] and c["runners"] == 4 and c["features"] == 3
    assert c["by_block"]["usdata"] == {"features": 1, "all_nan_tonight": 1, "mean_nan_share_tonight": 1.0}
    assert c["training"].startswith(P.NONE) and "nan_share_training" not in c["by_feature"][0]
    M.meta = {"feature_nan_share": {"ud_x": 0.25, "h_n": 0.0}}        # a later fit that holds its training shares
    c = P.feature_coverage(X, M)
    by = {r["feature"]: r for r in c["by_feature"]}
    assert by["ud_x"]["nan_share_training"] == 0.25 and by["sp_last"]["nan_share_training"] is None
    assert "meta.feature_nan_share" in c["training"]


# ------------------------------------------------------------------------------ the new lines' registrations

def test_the_renormalised_lines_are_registered_with_the_code_s_spec_before_any_bet(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    led = ROOT / "reports/research_ledger.jsonl"
    for tag, spec, base_tag, base in ((P.TAG_R, P.SPEC_R, P.TAG, P.SPEC), (P.TAG_R2, P.SPEC_R2, P.TAG2, P.SPEC2)):
        (d,) = _line(tag, "preregistration")
        assert d["spec"] == json.loads(json.dumps(spec)) and d["n_rules"] == 1 and d["sport"] == "horse_racing"
        assert not _line(tag, "result") and d["when"] >= "2026-12-17T00:00Z"
        assert "work all improvements" in d["question"] and base_tag in d["question"] and "not changed" in d["question"]
        assert "ACTIVE" in d["design"] and "deflated Sharpe at least 0.95" in d["design"] and "POWER" in d["design"]
        assert "never a paper bet of this tag" in d["design"]
        assert P.guard(tag, led)["tag"] == tag
        # the spec is the registered line's but for the forecast, the source and the deflated Sharpe in the pass
        assert {k for k in spec if spec[k] != base.get(k)} == {"source", "rule", "pass"}
        assert {k for k in spec["rule"] if spec["rule"][k] != base["rule"][k]} == {"forecast"}
        assert spec["read"] == base["read"] and spec["commission"] == base["commission"] == P.COMMISSION
        assert {k: v for k, v in spec["pass"].items() if k in base["pass"]} == base["pass"]
        assert spec["pass"]["dsr_at_least"] == 0.95 and "active" in spec["rule"]["forecast"].lower()
    assert "DID NOT PASS IN BACKTEST" in _line(P.TAG_R2, "preregistration")[0]["question"]
    # the registered lines' specs still stand as registered on 10 Dec
    assert P.registered_spec(P.TAG, led)[1] == json.loads(json.dumps(P.SPEC))
    assert P.registered_spec(P.TAG2, led)[1] == json.loads(json.dumps(P.SPEC2))


def test_a_renormalised_line_needs_the_deflated_sharpe_to_pass_and_a_registered_line_is_judged_as_before():
    good = {"best_offer": {"clv_ci90": [0.01, 0.05], "roi_ci90": [0.02, 0.2]}, "fill": {"share": 0.9}}
    assert P.verdict(good)["verdict"].startswith("pass") and "deflated_sharpe_at_least_0_95" not in P.verdict(good)
    assert P.verdict(good, P.LAY) == P.verdict(good)
    assert P.verdict(good, P.LAY_R)["verdict"] == "fail"                       # no gate: never a pass
    assert P.verdict({**good, "gate": {"passed": False}}, P.BACK_R)["verdict"] == "fail"
    v = P.verdict({**good, "gate": {"passed": True}}, P.BACK_R)
    assert v["deflated_sharpe_at_least_0_95"] is True and v["verdict"].startswith("pass")


def test_the_deflated_sharpe_gate_reads_the_daily_net_at_the_best_offer():
    g = P.dsr_gate(_settled(n_days=5, per_day=4), ROOT / "reports/research_ledger.jsonl")     # FIXTURE bets
    assert g["days"] == 5 and g["passed"] is False and g["min_days"] == 30 and g["dsr_pass"] == 0.95
    assert g["n_trials"] >= 417                                                # 415 at the 10 Dec read, plus these two
    from us import settle as SET
    s = _settled(n_days=5, per_day=4)
    net = lambda mk: round(float(SET.by_day(P.evaluable(s, mk)[["market_id", "side", "price", "stake", "won", "day"]],
                                            P.COMMISSION)["net"].sum()), 2)
    assert net("best_offer") != net("ltp")                                     # the fixture tells the marks apart
    assert round(float(g["total_pnl"]), 2) == net("best_offer")


def test_an_error_in_a_renormalised_decision_does_not_end_the_registered_lines_night(monkeypatch):
    """FIXTURE night: the renormalisation raises at every mark. The registered lines' bets, marks, closed books and
    book reads are the ones of a night without the new lines; each new line's mark says what went wrong."""
    two, d2, _, _ = _night_loop(list(P.RULES.values()))

    def boom(self, mid, book):
        raise ZeroDivisionError("fixture")
    monkeypatch.setattr(P.Watch, "renorm", boom)
    four, d4, _, _ = _night_loop(list(P.ALL_RULES.values()))
    dump = lambda w: json.dumps({"bets": w.bets, "marks": w.marks, "closed": w.closed}, sort_keys=True, default=str)
    assert [dump(w) for w in two] == [dump(w) for w in four[:2]] and d2.calls == d4.calls
    for w in four[2:]:
        assert not w.bets and w.marks[0]["skipped"] == "error in the decision" and "fixture" in w.marks[0]["error"]
    # an error in a registered line is raised, as before
    monkeypatch.setattr(P.Watch, "decide", lambda self, m, b, n: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _night_loop(list(P.RULES.values()))


def test_a_renormalised_read_already_written_is_not_read_again(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    for rule in P.ALL_RULES.values():
        P.refuse_second_read(store, rule)                                      # nothing written: no refusal
    store.put(f"{P.LAY_R['prefix']}/read.json", b"{}")
    store.put(f"{P.PREFIX}/read.json", b"{}")
    with pytest.raises(SystemExit, match="read once"):
        P.refuse_second_read(store, P.LAY_R)
    P.refuse_second_read(store, P.BACK_R)                                      # the other new line's is its own
    P.refuse_second_read(store, P.LAY)                                         # a 10 Dec line: guarded as registered


def test_the_workflow_reads_the_renormalised_lines_by_their_own_inputs():
    text = WORKFLOW.read_text()
    assert "--read --tag us-tom-paper-renorm-1217" in text and "--read --tag us-tom-paper-renorm-2-1217" in text
    assert text.count("python -m us.tom_paper --read --tag") == 4
    wf = yaml.safe_load(text)
    assert all(f"inputs.task == '{t}'" in wf["jobs"]["read"]["if"]
               for t in ("read", "read_back", "read_renorm", "read_renorm_back"))
    assert "!startsWith(inputs.task, 'read')" in wf["jobs"]["forecast"]["if"]

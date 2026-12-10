"""The Tom US Model's T-60 lay on paper (us/tom_paper.py, us-tom-paper.yml, ledger us-tom-paper-1210).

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


def _book(ltp: dict, status: dict | None = None, inplay=False, mstatus="OPEN", lay=((5.0, 40.0), (5.1, 10.0))):
    status = status or {}
    runners = {s: Quote(selection_id=s, status=status.get(s, "ACTIVE"), lay=list(lay), back=[(4.9, 30.0)],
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
    assert len(w.lays) == 1
    x = w.lays[0]
    assert (x["selection_id"], x["ltp"], x["best_lay_price"], x["best_lay_size"]) == (11, 6.0, 5.0, 40.0)
    assert x["ltp_age_min"] == pytest.approx(2.7, abs=0.01)      # dated at the read before the change: conservative
    assert x["forecast_bsp"] == 10.0 and x["threshold_price"] == pytest.approx(7.0) and x["best_offer_passes_test"]
    assert x["liability_ltp"] == 5.0 and x["liability_best_offer"] == 4.0 and not x["flag_liability_over_20"]
    assert x["kernel"] == {"size": 1.0, "reason": "", "stage": "paper", "sent": False} and x["paper"] is True
    assert x["traded_at_mark"] == [11, 12, 13] and x["mark_utc"] == "2026-12-02T17:00:00Z"
    assert w.marks[0]["lays"] == 1 and w.marks[0]["not_takeable"] == {"price older than 5 min or of unknown age": 1}


def test_the_age_rule_and_the_flag():
    # Alpha changes 7.5 minutes before the read at the mark, seen 6 minutes before: dated at -7.5 -> 7.5 min old
    w = _run([(-7.5, _book({11: 6.4})), (-6, _book({11: 6.0})), (0, _book({11: 6.0}))])
    assert not w.lays and w.marks[0]["not_takeable"] == {"price older than 5 min or of unknown age": 1}
    big = _fc((60.0, 3.0, 4.0))
    w = _run([(-3, _book({11: 30.0}, lay=((32.0, 1.0),))), (-1, _book({11: 28.0}, lay=((32.0, 1.0),))),
              (0, _book({11: 28.0}, lay=((32.0, 1.0),)))], fc=big)
    assert len(w.lays) == 1 and w.lays[0]["flag_liability_over_20"] and w.lays[0]["best_lay_size"] == 1.0
    assert w.night()["night_liability_ltp"] == 27.0 and w.night()["flagged_liability_over_20"] == 1


@pytest.mark.parametrize("book,why", [
    (_book({11: 6.0, 12: 2.0}, status={12: "REMOVED"}), "a non-runner trading at the mark"),
    (_book({11: 6.0}, inplay=True), "in play"),
    (_book({11: 6.0}, mstatus="SUSPENDED"), "SUSPENDED"),
])
def test_a_race_is_skipped(book, why):
    w = _run([(-3, _book({11: 6.4, 12: 2.0})), (0, book)])
    assert not w.lays and why in w.marks[0]["skipped"]


def test_a_mark_read_too_late_is_missed():
    w = _run([(-3, _book({11: 6.4})), (-1, _book({11: 6.0})), (2.5, _book({11: 6.0}))])
    assert not w.lays and w.marks[0]["skipped"] == "no read within the grace after the mark"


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
    rep = P.run_watch(w, d, OFF + timedelta(hours=2), put=lambda w_: puts.append(len(w_.lays)),
                      now=lambda: clock["t"], sleep=sleep)
    assert rep["lays"] == 1 and rep["markets_marked"] == 1 and MID in rep["decided"]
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
    assert rep == {"lays": 2, "from_targets": 1, "from_closed_book": 0, "unsettled": 0, "void": 1}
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
    assert m["best_offer"]["net"] == want and m["best_offer"]["lays"] == 12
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


def test_the_paper_read_is_registered_with_the_code_s_spec():
    d = _ledger_line()
    assert d and d["spec"] == json.loads(json.dumps(P.SPEC)) and d["n_rules"] == 1 and d["sport"] == "horse_racing"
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
            assert ln.startswith('BETFAIR_APP_KEY="$BETFAIR_LIVE_APP_KEY" timeout 14h python -m us.tom_paper --watch'), ln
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
    assert s["progress"]["racing_days"] == 1 and s["progress"]["paper_lays"] == 1 and s["progress"]["read_due_on"] is None
    assert s["running"]["best_offer"]["lays"] == 1 and s["running"]["best_offer"]["net"] == pytest.approx(0.95)
    assert P.main(["--settle", "--date", DAY, "--store-root", str(tmp_path / "s"), "--out", str(tmp_path / "o")]) == 0
    assert json.loads(store.get(f"{P.PREFIX}/summary.json"))["progress"]["paper_lays"] == 1       # a rerun: the same

"""The replay of a past day through the Tom paper rules (us/tom_paper_replay.py, python -m us.tom_paper --replay).

Every frame, book, tape line and database here is a hand-built or seeded FIXTURE, never market data."""

from __future__ import annotations

import gzip
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us import tom_paper as P
from us import tom_paper_replay as R

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "us" / "tom_paper_replay.py"
DAY = "2026-12-02"
OFF = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
MID = "1.250000001"
MID2 = "1.250000002"
LABS = [f"t{k}" for k in (60, 30, 15, 10, 5, 2)]


# ---------------------------------------------------------------------------------------------- the no-orders guard

def test_the_replay_names_no_order_path_and_no_betfair_reader():
    from tests.test_us_tom_paper import FORBIDDEN
    text = MODULE.read_text()
    assert not [w for w in FORBIDDEN if w in text]
    for w in ("BetfairData", "import trading", "from trading", ".login(", "read_catalogue_betfair", "listMarketBook"):
        assert w not in text, w


def test_importing_the_replay_loads_no_order_or_exchange_code():
    code = ("import sys, us.tom_paper_replay; print(sorted(m for m in ('us.bettor', 'auto_trade', 'trading.exchange', "
            "'trading.live', 'betfair_client') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]", out


# ------------------------------------------------------------------------------------------------------- fixtures

def _fc(forecast=(10.0, 3.0, 4.0), mid=MID, off="2026-12-02T18:00:00Z", sids=(11, 12, 13)):
    """FIXTURE: one race's forecasts in run_forecast's shape."""
    return pd.DataFrame({"market_id": int(mid[2:]), "bf_market_id": mid, "selection_id": list(sids),
                         "horse": [f"H{s}" for s in sids], "track": "Philadelphia", "race_no": 1.0, "off_utc": off,
                         "p_tom_blind": [1 / x for x in forecast], "forecast_bsp": list(forecast)})


def _run(rows: dict, mid=MID, turn="2026-12-02 18:02:00+00:00", late=()):
    """FIXTURE: a runner table in us/review_day.scan's shape (as stored: off and turn as text). ``rows`` maps a
    selection to {field_lab: value, 'status', 'bsp', 'won'}; anything left out is empty."""
    out = []
    for sid, v in rows.items():
        r = {"market_id": mid, "selection_id": sid, "off": "2026-12-02 18:00:00+00:00", "turn": turn,
             "status": v.get("status", "LOSER"), "bsp": v.get("bsp", np.nan), "won": v.get("won", 0.0)}
        for lab in LABS:
            for f in ("bb", "bl", "ltp", "bbsize", "backd3", "layd3", "rmatched", "mmatched"):
                r[f"{f}_{lab}"] = v.get(f"{f}_{lab}", np.nan)
            r[f"seen_{lab}"] = "2026-12-02T17:00:00.000000Z"
            r[f"late_{lab}"] = lab in late
        out.append(r)
    return pd.DataFrame(out)


def _night(alpha_won=0.0, bravo_won=1.0):
    """FIXTURE: Alpha (forecast 10) trades 6.0 at T-60 with 6.2 the best lay; Bravo (forecast 3) trades 5.0 at T-15
    with 4.9 to back for GBP7; Charlie in neither rule."""
    return _run({
        11: {"ltp_t60": 6.0, "bl_t60": 6.2, "bb_t60": 5.9, "layd3_t60": 30.0, "ltp_t15": 7.0, "bb_t15": 6.8,
             "bbsize_t15": 3.0, "bsp": 8.0, "won": alpha_won, "status": "WINNER" if alpha_won else "LOSER"},
        12: {"ltp_t60": 3.2, "bl_t60": 3.3, "ltp_t15": 5.0, "bb_t15": 4.9, "bbsize_t15": 7.0, "backd3_t15": 20.0,
             "bsp": 4.0, "won": bravo_won, "status": "WINNER" if bravo_won else "LOSER"},
        13: {"ltp_t60": 4.0, "bl_t60": 4.1, "ltp_t15": 4.0, "bb_t15": 3.9, "bbsize_t15": 1.0, "bsp": 4.5, "won": 0.0},
    })


def _marks(age60=2.0, age15=1.0, status="OPEN", inplay=False, rstatus=None, late=False):
    """FIXTURE: tape_marks' output for MID at both marks."""
    rstatus = rstatus or {}
    run = lambda ages, ltps: {s: {"status": rstatus.get(s, "ACTIVE"), "ltp": ltps[s], "age_min": ages[s]}
                              for s in (11, 12, 13)}
    return {(MID, 60): {"seen_utc": "2026-12-02T17:00:01Z", "late": late, "status": status, "inplay": inplay,
                        "runners": run({11: age60, 12: age60, 13: age60}, {11: 6.0, 12: 3.2, 13: 4.0})},
            (MID, 15): {"seen_utc": "2026-12-02T17:45:01Z", "late": late, "status": status, "inplay": inplay,
                        "runners": run({11: age15, 12: age15, 13: age15}, {11: 7.0, 12: 5.0, 13: 4.0})}}


# --------------------------------------------------------------------------------------- the rules on a runners table

def test_the_lay_at_t_60_and_the_back_at_t_15_on_the_runners_table_both_marks():
    lay = R.apply_rule(DAY, _fc(), _night(), P.LAY, _marks())
    back = R.apply_rule(DAY, _fc(), _night(), P.BACK, _marks())
    assert [b["selection_id"] for b in lay["bets"]] == [11] and [b["selection_id"] for b in back["bets"]] == [12]
    lb, bb = lay["bets"][0], back["bets"][0]
    # the lay: LTP 6.0 < 0.7 x 10; priced at the T-60 best lay offer and at the LTP
    assert lb["side"] == "lay" and lb["ltp"] == 6.0 and lb["best_lay_price"] == 6.2 and lb["mark_utc"] == "2026-12-02T17:00:00Z"
    assert lb["best_offer_passes_test"] is True and lb["liability_ltp"] == 5.0 and lb["liability_best_offer"] == 5.2
    assert lb["lay_depth3"] == 30.0 and lb["fresh_checked"] is True and lb["ltp_age_min"] == 2.0
    # the back: LTP 5.0 > 1.5 x 3; priced at the T-15 best back offer (4.9, still above 4.5) and at the LTP
    assert bb["side"] == "back" and bb["ltp"] == 5.0 and bb["best_back_price"] == 4.9 and bb["best_back_size"] == 7.0
    assert bb["mark_utc"] == "2026-12-02T17:45:00Z" and bb["best_offer_passes_test"] is True
    assert lay["marks"][0]["traded_at_mark"] == [11, 12, 13]


def test_no_lay_size_is_made_up():
    run = _night()
    assert not [c for c in run.columns if c.startswith("blsize")]        # the review's table has none
    b = R.apply_rule(DAY, _fc(), run, P.LAY, _marks())["bets"][0]
    assert b["best_lay_size"] is None and b["best_lay_size_note"].startswith("no data found")
    rows, rep = R.replay(DAY, _fc(), run, _marks())
    assert rep["rules"][P.SOURCE_RULE]["fill"].startswith("no data found")
    assert rep["runner_table"]["best_lay_size_present"] == "no data found"
    assert rep["runner_table"]["best_back_size_present"] == [f"bbsize_{x}" for x in LABS]
    f = rep["rules"][P.SOURCE_RULE2]["fill"]
    assert f["with_a_size"] == 1 and f["best_offer_size_at_least_gbp2"] == 1


@pytest.mark.parametrize("marks, why", [
    (_marks(age60=7.0), "price older than 5 min or of unknown age"),
    (_marks(age60=None), "price older than 5 min or of unknown age"),
])
def test_the_live_age_rule_applies_at_the_mark(marks, why):
    lay = R.apply_rule(DAY, _fc(), _night(), P.LAY, marks)
    assert lay["bets"] == [] and lay["marks"][0]["not_takeable"][why] == 3


@pytest.mark.parametrize("marks, run, why", [
    (_marks(status="SUSPENDED"), _night(), "market SUSPENDED at the mark"),
    (_marks(inplay=True), _night(), "market OPEN in play at the mark"),
    (_marks(late=True), _night(), "no book within 60 seconds of the mark (tape)"),
    ({}, _night(), "no book within 60 seconds of the mark (tape)"),
    (_marks(), _night().assign(market_id=MID2), "market not in the runner table"),
])
def test_a_race_is_skipped_like_live(marks, run, why):
    res = R.apply_rule(DAY, _fc(), run, P.LAY, marks)
    assert res["bets"] == [] and res["marks"][0]["skipped"] == why


def test_a_non_runner_trading_at_the_mark_skips_the_race():
    run = _night()
    run.loc[run["selection_id"] == 13, ["status", "bsp"]] = ["REMOVED", np.nan]
    res = R.apply_rule(DAY, _fc(), run, P.LAY, _marks(rstatus={13: "REMOVED"}))
    assert res["bets"] == [] and res["marks"][0]["skipped"] == "a non-runner trading at the mark"
    # removed after the mark: the bet is recorded and void at the settle (the backtest's rule)
    res = R.apply_rule(DAY, _fc(), run, P.LAY, _marks())
    settled, rep = R.settle(res["bets"], run)
    assert len(settled) == 1 and settled[0]["void"] is True and rep["void"] == 1


def test_without_the_tape_the_age_is_not_known_and_the_table_decides_the_rest():
    lay = R.apply_rule(DAY, _fc(), _night(), P.LAY, None)
    assert [b["selection_id"] for b in lay["bets"]] == [11] and lay["bets"][0]["fresh_checked"] is False
    assert lay["bets"][0]["ltp_age_min"] is None
    early = R.apply_rule(DAY, _fc(), _run({11: {"ltp_t60": 6.0}}, turn="2026-12-02 16:59:00+00:00"), P.LAY, None)
    assert early["marks"][0]["skipped"] == "market in play at the mark (runner table turn)"
    late = R.apply_rule(DAY, _fc(), _run({11: {"ltp_t60": 6.0}}, late=("t60",)), P.LAY, None)
    assert late["marks"][0]["skipped"] == "no book within 60 seconds of the mark (runner table)"
    _, rep = R.replay(DAY, _fc(), _night(), None)
    assert rep["freshness"].startswith("no data found") and rep["rules"][P.SOURCE_RULE]["bets_fresh_checked"] == 0


# -------------------------------------------------------------------------------------------- settle, both stakings

def test_both_stakings_settle_at_both_marks_with_market_net_commission():
    rows, rep = R.replay(DAY, _fc(), _night(alpha_won=0.0, bravo_won=1.0), _marks())
    c = P.COMMISSION
    lay = rep["rules"][P.SOURCE_RULE]["measures"]
    # the lay loses (Alpha lost): level GBP1 backer stake won at both marks; fixed liability GBP2 -> stake 2 / (p - 1)
    assert lay["best_offer"]["net"] == pytest.approx(round(1 * (1 - c), 2))
    assert lay["ltp"]["net"] == pytest.approx(round(1 * (1 - c), 2))
    assert lay["best_offer"]["variable"]["staking"] == "fixed_liability"
    assert lay["best_offer"]["variable"]["net"] == pytest.approx(round(2 / 5.2 * (1 - c), 2))
    assert lay["ltp"]["variable"]["net"] == pytest.approx(round(2 / 5.0 * (1 - c), 2))
    assert lay["best_offer"]["mean_clv"] == pytest.approx(1 - 6.2 / 8.0, abs=1e-5)       # a lay's CLV vs the BSP
    assert lay["ltp"]["mean_clv"] == pytest.approx(1 - 6.0 / 8.0, abs=1e-5)
    back = rep["rules"][P.SOURCE_RULE2]["measures"]
    # the back wins (Bravo won): level (p - 1); to win GBP2 at either price, less 2% on the market's net
    assert back["best_offer"]["net"] == pytest.approx(round(3.9 * (1 - c), 2))
    assert back["ltp"]["net"] == pytest.approx(round(4.0 * (1 - c), 2))
    assert back["best_offer"]["variable"]["staking"] == "to_win"
    assert back["best_offer"]["variable"]["net"] == pytest.approx(round(2 * (1 - c), 2))
    assert back["ltp"]["variable"]["net"] == pytest.approx(round(2 * (1 - c), 2))
    assert back["best_offer"]["mean_clv"] == pytest.approx(4.9 / 4.0 - 1, abs=1e-5)
    assert rep["rules"][P.SOURCE_RULE2]["winners_n"] == 1 and rep["rules"][P.SOURCE_RULE]["winners_n"] == 0
    assert rep["rules"][P.SOURCE_RULE2]["winners"][0]["horse"] == "H12"


def test_a_winning_lay_and_a_losing_back_lose_their_liability_and_stake():
    _, rep = R.replay(DAY, _fc(), _night(alpha_won=1.0, bravo_won=0.0), _marks())
    lay, back = rep["rules"][P.SOURCE_RULE]["measures"], rep["rules"][P.SOURCE_RULE2]["measures"]
    assert lay["best_offer"]["net"] == pytest.approx(-5.2) and lay["ltp"]["net"] == pytest.approx(-5.0)
    assert lay["best_offer"]["variable"]["net"] == pytest.approx(-2.0)              # fixed liability: GBP2 lost
    assert back["ltp"]["net"] == pytest.approx(-1.0)
    assert back["ltp"]["variable"]["net"] == pytest.approx(round(-2 / 4.0, 2))      # to win GBP2 at 5.0: stake 0.5


def test_the_joins_count_every_runner_dropped_with_its_reason():
    fc = pd.concat([_fc(), _fc(mid=MID2, sids=(21, 22), forecast=(3.0, 2.0))], ignore_index=True)
    run = pd.concat([_night(), _run({14: {"ltp_t60": 9.0}})], ignore_index=True)       # 14: in the table, no forecast
    j = R.joins(fc, run)
    assert j["forecast_runners"] == 5 and j["table_runners"] == 4 and j["joined_runners"] == 3
    assert j["dropped"]["forecast runner, market not in the runner table"] == 2
    assert j["dropped"]["table runner in a forecast market with no forecast"] == 1
    res = R.apply_rule(DAY, fc, run, P.LAY, None)
    assert res["marks"][0]["not_takeable"]["runner without a forecast"] == 1


# ------------------------------------------------------------------------------------- the replay flag and the reads

def test_every_record_is_a_replay_and_never_a_paper_bet():
    rows, rep = R.replay(DAY, _fc(), _night(), _marks())
    assert rows and all(r["replay"] is True and r["paper"] is False for r in rows)
    assert {r["replay_of"] for r in rows} == {P.TAG, P.TAG2} and not any("tag" in r for r in rows)
    assert rep["replay"] is True and "never a paper bet" in rep["note"]
    doc = R.__doc__ + P.__doc__
    assert "A REPLAY IS NOT A PAPER BET" in R.__doc__ and "cannot be a paper bet" in P.__doc__
    assert "recorded book, not a live decision" in doc.replace("\n", " ").replace("  ", " ")


def test_the_registered_reads_ignore_replay_records(tmp_path):
    """Replay rows put in the worst places (the paper prefix's own settled and nights folders) and the replay prefix:
    the running summary and the read's progress count none of them, for either tag."""
    from sources.common import Store
    store = Store(tmp_path / "s")
    rows, _ = R.replay(DAY, _fc(), _night(), _marks())
    body = "".join(json.dumps(r) + "\n" for r in rows).encode()
    store.put(f"{R.REPLAY_PREFIX}/{DAY}.jsonl", body)
    for rule in P.RULES.values():
        mine = "".join(json.dumps(r) + "\n" for r in rows if r["rule"] == rule["id"]).encode()
        store.put(f"{rule['prefix']}/settled/{DAY}.jsonl", mine)
        store.put(f"{rule['prefix']}/nights/{DAY}.json", json.dumps({"day": DAY, "markets_marked": 1,
                                                                     "replay": True}).encode())
    for rule in P.RULES.values():
        s, nights, _ = P._settled_and_nights(store, rule)
        assert len(s) == 0 and nights == []
        pr = P.progress(nights, s, rule)
        assert pr["paper_bets"] == 0 and pr["racing_days"] == 0 and pr["read_due_on"] is None
        assert P.summary(store, rule)["running"] == P.NONE
    # the replay prefix is not under either rule's settled or nights folder
    for rule in P.RULES.values():
        assert not any(k.startswith(R.REPLAY_PREFIX) for k in store.listing(f"{rule['prefix']}/settled/"))


def test_a_replay_adds_no_ledger_line():
    text = MODULE.read_text() + (ROOT / "us" / "tom_paper.py").read_text()
    assert "research_ledger" not in MODULE.read_text()
    assert "adds no line to the research ledger" in R.__doc__.replace("\n", " ") and "no trial" in R.__doc__
    assert "write_text" not in "".join(ln for ln in text.splitlines() if "LEDGER" in ln)


# --------------------------------------------------------------------------------------------------- the leak guard

def test_the_leak_guard_cuts_every_frame_and_refuses_a_day_row():
    df = pd.DataFrame({"date": ["2026-12-01", DAY, "2026-12-03"], "x": [1, 2, 3]})
    cut = R.cut_frame(df, "date", DAY)
    assert cut["date"].tolist() == ["2026-12-01"]
    assert R.leak_guard(DAY, {"a": (cut, "date")})["a"] == {"rows": 1, "latest": "2026-12-01"}
    with pytest.raises(ValueError, match="leak"):
        R.leak_guard(DAY, {"a": (df, "date")})


def test_the_hrn_database_is_cut_to_the_forecast_job_s_morning(tmp_path):
    src, dst = tmp_path / "h.sqlite", tmp_path / "cut.sqlite"
    con = sqlite3.connect(src)
    con.executescript("""
      create table pages (slug text, race_date text, kind text, fetched_at_utc text);
      create table entries (slug text, race_date text, kind text, race int, horse text);
      create table results (slug text, race_date text, race int, horse text);""")
    con.executemany("insert into pages values (?,?,?,?)", [
        ("prx", "2026-12-01", "evening", "2026-12-02T03:00:00Z"), ("prx", DAY, "morning", "2026-12-02T11:00:00Z"),
        ("aqu", DAY, "morning", "2026-12-02T15:00:00Z"), ("prx", DAY, "evening", "2026-12-03T03:00:00Z"),
        ("prx", "2026-12-03", "morning", "2026-12-03T11:00:00Z")])
    con.executemany("insert into entries values (?,?,?,?,?)", [
        ("prx", "2026-12-01", "evening", 1, "A"), ("prx", DAY, "morning", 1, "B"), ("aqu", DAY, "morning", 1, "C"),
        ("prx", DAY, "evening", 1, "B"), ("prx", "2026-12-03", "morning", 1, "D")])
    con.executemany("insert into results values (?,?,?,?)", [("prx", "2026-12-01", 1, "A"), ("prx", DAY, 1, "B")])
    con.commit()
    con.close()
    before = src.read_bytes()
    rep = R.cut_hrn_db(str(src), str(dst), DAY)
    assert src.read_bytes() == before                                  # the source is read-only
    con = sqlite3.connect(dst)
    assert con.execute("select slug, race_date, kind from entries order by 1, 2").fetchall() == [
        ("prx", "2026-12-01", "evening"), ("prx", DAY, "morning")]    # aqu's page came at 15:00, after 13:53
    assert con.execute("select race_date from results").fetchall() == [("2026-12-01",)]
    assert rep["cut_at_utc"] == f"{DAY}T13:53:00Z" and rep["results_dropped"] == 1


def test_as_live_keeps_the_day_s_morning_cards_fetched_again_after_the_cut(tmp_path):
    """US review, 17 Dec 2026: us/hrn_feed.store replaces a morning page and its fetch time at the 16:11 UTC fetch,
    so the default cut (13:53 UTC) drops a card the forecast job held. FIXTURE database: both tracks' morning pages
    were fetched again at 16:20."""
    src = tmp_path / "h.sqlite"
    con = sqlite3.connect(src)
    con.executescript("""
      create table pages (slug text, race_date text, kind text, fetched_at_utc text);
      create table entries (slug text, race_date text, kind text, race int, horse text);
      create table results (slug text, race_date text, race int, horse text);""")
    con.executemany("insert into pages values (?,?,?,?)", [
        ("prx", DAY, "morning", "2026-12-02T16:20:00Z"), ("aqu", DAY, "morning", "2026-12-02T16:21:00Z"),
        ("tam", DAY, "morning", "2026-12-02T12:50:00Z"), ("prx", DAY, "evening", "2026-12-03T06:20:00Z"),
        ("prx", "2026-12-03", "morning", "2026-12-03T12:50:00Z")])
    con.executemany("insert into entries values (?,?,?,?,?)", [
        ("prx", DAY, "morning", 1, "B"), ("aqu", DAY, "morning", 1, "C"), ("tam", DAY, "morning", 1, "E"),
        ("prx", DAY, "evening", 1, "B"), ("prx", "2026-12-03", "morning", 1, "D")])
    con.executemany("insert into results values (?,?,?,?)", [("prx", DAY, 1, "B")])
    con.commit()
    con.close()

    def held(dst):
        c = sqlite3.connect(dst)
        try:
            return c.execute("select slug, kind from entries order by 1, 2").fetchall(), c.execute("select count(*) from results").fetchone()[0]
        finally:
            c.close()
    rep = R.cut_hrn_db(str(src), str(tmp_path / "a.sqlite"), DAY)                  # the replay as it was
    assert held(tmp_path / "a.sqlite") == ([("tam", "morning")], 0) and "day_morning_pages_kept_past_the_cut" not in rep
    rep = R.cut_hrn_db(str(src), str(tmp_path / "b.sqlite"), DAY, "14:08:34", keep_day_morning=True)
    assert held(tmp_path / "b.sqlite") == ([("aqu", "morning"), ("prx", "morning"), ("tam", "morning")], 0)
    assert rep["cut_at_utc"] == f"{DAY}T14:08:34Z" and rep["day_morning_pages_kept_past_the_cut"] == 2
    assert rep["results_dropped"] == 1                                             # the day's results and evening page still go


def test_the_forecast_job_s_own_report_says_what_it_held(tmp_path):
    from sources.common import Store
    store = Store(tmp_path / "s")
    assert R.live_inputs(store, DAY) is None
    store.put(f"{P.PREFIX}/forecasts/{DAY}.json", json.dumps({                     # FIXTURE report
        "built_utc": f"{DAY}T14:08:34Z", "targets": {"history_rows": 7, "history_dates": ["2012-09-18", "2026-11-30"]},
        "starters": {"hrn_on_card_tonight": 3}}).encode())
    li = R.live_inputs(store, DAY)
    assert (li["at_utc"], li["targets_last"], li["hrn_on_card_tonight"]) == ("14:08:34", "2026-11-30", 3)
    store.put(f"{P.PREFIX}/forecasts/2026-12-03.json", json.dumps({"built_utc": "2026-12-05T10:00:00Z"}).encode())
    assert R.live_inputs(store, "2026-12-03") is None                              # not built on its own day: not used


def test_as_live_is_off_by_default_and_writes_under_its_own_prefix(tmp_path, monkeypatch):
    from sources.common import Store
    seen = []

    def fake_forecast(day, cat, store, tmp, sources, drf, cut_before_day=False, **kw):
        seen.append(kw)
        return _fc(), {"day": day}
    monkeypatch.setattr(P, "run_forecast", fake_forecast)
    store = Store(tmp_path / "s")
    store.put_parquet(R.RUNNERS_KEY.format(day=DAY), _night())
    out = tmp_path / "o"
    out.mkdir()
    cat = [{"market_id": MID, "start": "2026-12-02T18:00:00Z", "type": "WIN"}]
    R.run(DAY, cat, store, tmp_path, out, {}, None, tape="none")
    assert seen == [{}]                                                            # the default passes nothing new
    with pytest.raises(SystemExit, match="no data found"):
        R.run(DAY, cat, store, tmp_path, out, {}, None, tape="none", as_live=True)   # no forecast report to cut to
    store.put(f"{P.PREFIX}/forecasts/{DAY}.json", json.dumps({
        "built_utc": f"{DAY}T14:08:34Z", "targets": {"history_dates": ["2012-09-18", "2026-11-30"]}}).encode())
    before = {k: store.get(k) for k in store.listing(R.REPLAY_PREFIX + "/")}
    rep = R.run(DAY, cat, store, tmp_path, out, {}, None, tape="none", as_live=True)
    assert seen[-1]["as_live"]["targets_last"] == "2026-11-30" and rep["as_live"]["at_utc"] == "14:08:34"
    after = set(store.listing(R.REPLAY_PREFIX + "/"))
    assert {k for k in after - set(before)} and all(k.startswith(R.AS_LIVE_PREFIX + "/") for k in after - set(before))
    assert all(store.get(k) == v for k, v in before.items())                       # the stored replay is not touched


def test_the_replay_forecast_cuts_every_source_and_prices_as_before_racing(tmp_path):
    """FIXTURE store: the day's own rows (BSP, result) already in the targets and US_Data, as after racing. The
    replay's forecast must cut them and price the day exactly as the forecast job would have before racing."""
    from sources.common import Store
    from tests.test_us_tom_model import SMALL
    from tests.test_us_tom_paper import _history_catalogue
    from us import starters as S
    from us import tom_model as T
    from us.us_data import CLEAN_KEY
    rng = np.random.default_rng(7)
    horses = [f"Horse {chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(40)]
    ability = rng.normal(0, 1, len(horses))
    frames, cats = [], {}
    for k, day in enumerate(pd.date_range("2026-08-01", DAY)):
        d = day.strftime("%Y-%m-%d")
        cats[d] = _history_catalogue(d, k, horses, rng)
        t, _ = P.tonight(cats[d], d)
        z = ability[t["selection_id"].to_numpy() - 1] + rng.normal(0, 0.3, len(t))
        p = np.exp(z) / pd.Series(np.exp(z)).groupby(t["market_id"].to_numpy()).transform("sum").to_numpy()
        t["bsp"] = np.round(1 / (p * 1.1), 2)
        t["won"] = pd.Series(p).groupby(t["market_id"].to_numpy()).transform(lambda s: s == s.max()).to_numpy().astype(float)
        frames.append(t)
    hist = pd.concat(frames, ignore_index=True)
    before = hist[hist["meeting_date"] < DAY]
    st, _ = S.build(before)
    d, f0, info = T.m0_matrix(st)
    cfg = T.TomConfig(test_from="2026-10", test_to="2026-11", fold_months=1, rounds={m: 10 for m in T.MEMBERS},
                      params_override=SMALL)
    oos, _ = T.walk_forward(d, f0, [], cfg, T.tom_folds(cfg, str(d["meeting_date"].min())))
    model = T.freeze(d, f0, {}, oos, cfg, info["categories"])
    clean = pd.DataFrame({"date": ["2026-11-30", DAY], "horse_norm": ["HORSE AA", "HORSE AB"],
                          "birth_year": [2022, 2022]})

    def store_with(targets, root):
        s = Store(tmp_path / root)
        for f in model.save(tmp_path / "m"):
            s.put(f"{P.MODEL_PREFIX}/{f}", (tmp_path / "m" / f).read_bytes())
        s.put_parquet("us/bsp_targets.parquet", targets)
        return s

    after = store_with(hist, "after")                       # the day's rows are in, as on the morning after
    p_after, rep = P.run_forecast(DAY, cats[DAY], after, tmp_path / "t1", {}, None, cut_before_day=True)
    pre = store_with(before, "pre")                          # what the forecast job held before racing
    p_pre, _ = P.run_forecast(DAY, cats[DAY], pre, tmp_path / "t2", {}, None)
    assert np.allclose(p_after["p_tom_blind"].to_numpy(), p_pre["p_tom_blind"].to_numpy())
    assert rep["targets"]["history_dates"][1] < DAY and rep["targets"]["history_dropped_on_or_after_the_day"] == 18
    assert rep["leak_guard"]["targets_history"]["latest"] < DAY
    # as live (--as-live): the forecast job held the targets to 30 Nov only; the replay is cut to the same
    held = store_with(before[before["meeting_date"] <= "2026-11-30"], "held")
    p_held, _ = P.run_forecast(DAY, cats[DAY], held, tmp_path / "t4", {}, None)
    p_as, rep3 = P.run_forecast(DAY, cats[DAY], after, tmp_path / "t5", {}, None, cut_before_day=True,
                                as_live={"targets_last": "2026-11-30", "at_utc": "14:08:34"})
    assert np.allclose(p_as["p_tom_blind"].to_numpy(), p_held["p_tom_blind"].to_numpy())
    assert rep3["targets"]["history_dates"][1] == "2026-11-30"
    assert rep3["as_live"]["targets_rows_dropped_after_the_live_last_day"] == int((before["meeting_date"] == "2026-12-01").sum())
    assert not np.allclose(p_as["p_tom_blind"].to_numpy(), p_after["p_tom_blind"].to_numpy())   # the extra day moved the prices
    # the forecast job itself never takes it: without cut_before_day the argument is not read
    p_live, _ = P.run_forecast(DAY, cats[DAY], pre, tmp_path / "t6", {}, None, as_live={"targets_last": "2026-11-30"})
    assert np.allclose(p_live["p_tom_blind"].to_numpy(), p_pre["p_tom_blind"].to_numpy())
    # US_Data with a day row is cut too
    after.put_parquet(CLEAN_KEY, clean)
    _, rep2 = P.run_forecast(DAY, cats[DAY], after, tmp_path / "t3", {}, None, cut_before_day=True)
    assert rep2["leak_guard"]["us_data_clean"] == {"rows": 1, "latest": "2026-11-30"}


# -------------------------------------------------------------------------------------------------------- the tape

def _line(t: datetime, msg: dict) -> str:
    return json.dumps({"rt": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "m": json.dumps({**msg, "pt": int(t.timestamp() * 1000)})})


def _mc(t, rc, img=False, status="OPEN", inplay=False):
    d = {"marketTime": "2026-12-02T18:00:00.000Z", "status": status, "inPlay": inplay, "marketType": "WIN",
         "runners": [{"id": s, "status": "ACTIVE"} for s in (11, 12, 13)]}
    return _line(t, {"op": "mcm", "mc": [{"id": MID, "img": img, "marketDefinition": d, "rc": rc}]})


def test_the_tape_dates_each_price_change_and_reads_the_book_at_the_mark():
    m60 = OFF - timedelta(minutes=60)
    hb = lambda t: _line(t, {"op": "mcm", "ct": "HEARTBEAT"})
    lines = [_mc(m60 - timedelta(minutes=30), [{"id": 11, "ltp": 6.4}, {"id": 12, "ltp": 3.0}, {"id": 13, "ltp": 4.0}],
                 img=True)]
    t = m60 - timedelta(minutes=30)
    while t < m60 + timedelta(seconds=10):                 # a heartbeat every 5 seconds, no gap
        t += timedelta(seconds=5)
        lines.append(hb(t))
        if t == m60 - timedelta(minutes=2):
            lines.append(_mc(t, [{"id": 11, "ltp": 6.0}]))
        if t == m60 - timedelta(minutes=8):
            lines.append(_mc(t, [{"id": 12, "ltp": 3.2}]))
    out = R.tape_marks([lines], {MID: [(60, m60), (15, OFF - timedelta(minutes=15))]})
    a = out[(MID, 60)]
    assert a["late"] is False and a["status"] == "OPEN" and a["inplay"] is False
    assert a["runners"][11]["ltp"] == 6.0 and a["runners"][11]["age_min"] == pytest.approx(2.0)
    assert a["runners"][12]["age_min"] == pytest.approx(8.0)
    assert a["runners"][13]["age_min"] is None                # seen only in the image: age not known (as live)
    assert out[(MID, 15)] == {"seen_utc": None, "late": True}  # the tape never reached T-15


def test_a_change_after_a_gap_is_dated_at_the_start_of_the_gap():
    m60 = OFF - timedelta(minutes=60)
    t0 = m60 - timedelta(minutes=10)
    lines = [_mc(t0, [{"id": 11, "ltp": 6.4}], img=True), _mc(t0 + timedelta(seconds=5), [{"id": 11, "ltp": 6.2}]),
             # 4 minutes of silence, then a change: dated at the line before the gap
             _mc(m60 - timedelta(seconds=20), [{"id": 11, "ltp": 6.0}]),
             _line(m60 + timedelta(seconds=1), {"op": "mcm", "ct": "HEARTBEAT"})]
    out = R.tape_marks([lines], {MID: [(60, m60)]})
    assert out[(MID, 60)]["runners"][11]["age_min"] == pytest.approx((m60 - (t0 + timedelta(seconds=5))).total_seconds() / 60, abs=1e-3)


# ------------------------------------------------------------------------------------------------------- the CLI

def test_the_replay_cli_writes_only_the_replay_prefix_and_never_touches_betfair(tmp_path, monkeypatch):
    from sources.common import Store
    import trading.exchange as X

    def boom(*a, **k):
        raise AssertionError("the replay reached Betfair")
    monkeypatch.setattr(X.BetfairData, "__init__", boom)
    monkeypatch.setattr(P, "read_catalogue_betfair", boom)
    seen = {}

    def fake_forecast(day, cat, store, tmp, sources, drf, cut_before_day=False):
        seen["cut"] = cut_before_day
        return _fc(), {"day": day}
    monkeypatch.setattr(P, "run_forecast", fake_forecast)
    store = Store(tmp_path / "s")
    store.put_parquet(R.RUNNERS_KEY.format(day=DAY), _night())
    cat = tmp_path / "cat.json"
    cat.write_text(json.dumps([{"market_id": MID, "start": "2026-12-02T18:00:00Z", "type": "WIN"}]))
    args = ["--replay", "--date", DAY, "--catalogue", str(cat), "--tape", "none", "--store-root", str(tmp_path / "s"),
            "--tmp", str(tmp_path / "t"), "--out", str(tmp_path / "o")]
    assert P.main(args) == 0 and seen["cut"] is True
    keys = set(store.listing(""))
    written = {k for k in keys if not k.startswith("us/review/")}
    assert written and all(k.startswith(f"{R.REPLAY_PREFIX}/") for k in written), written
    rows = P._jsonl(store.get(f"{R.REPLAY_PREFIX}/{DAY}.jsonl"))
    assert len(rows) == 2 and all(r["replay"] is True for r in rows)
    summ = json.loads(store.get(f"{R.REPLAY_PREFIX}/{DAY}.json"))
    assert summ["replay"] is True and set(summ["rules"]) == set(P.RULES)
    assert (tmp_path / "o" / f"replay_{DAY}.jsonl").exists() and (tmp_path / "o" / f"replay_{DAY}.json").exists()
    assert P.main(args) == 0                                  # a rerun: the same files, rewritten
    assert P._jsonl(store.get(f"{R.REPLAY_PREFIX}/{DAY}.jsonl")) == rows
    with pytest.raises(SystemExit):
        P.main(args[:4] + ["--catalogue", "betfair"] + args[6:])
    with pytest.raises(SystemExit):
        P.main(["--replay", "--date", "2999-01-01"] + args[3:])


def test_a_missing_runner_table_with_no_tape_stops_with_no_data_found(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run_forecast", lambda *a, **k: (_fc(), {}))
    from sources.common import Store
    with pytest.raises(SystemExit, match="no data found"):
        R.run(DAY, [], Store(tmp_path / "s"), tmp_path, tmp_path, {}, None, tape="none")


def test_a_missing_runner_table_is_rebuilt_from_the_tape(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "run_forecast", lambda *a, **k: (_fc(), {}))
    from sources.common import Store
    m60 = OFF - timedelta(minutes=60)
    lines = [_mc(m60 - timedelta(minutes=10), [{"id": 11, "ltp": 6.4, "atl": [[6.6, 5.0]]}], img=True)]
    t = m60 - timedelta(minutes=10)
    while t < m60 + timedelta(seconds=10):
        t += timedelta(seconds=5)
        lines.append(_line(t, {"op": "mcm", "ct": "HEARTBEAT"}))
        if t == m60 - timedelta(minutes=1):
            lines.append(_mc(t, [{"id": 11, "ltp": 6.0, "atl": [[6.2, 9.0]]}]))
    tape = tmp_path / "tape"
    tape.mkdir()
    (tape / "part-0001.jsonl.gz").write_bytes(gzip.compress("\n".join(lines).encode()))
    out = tmp_path / "o"
    out.mkdir()
    store = Store(tmp_path / "s")
    rep = R.run(DAY, [{"market_id": MID, "type": "WIN"}], store, tmp_path, out, {}, None, tape=str(tape))
    assert rep["runner_table_from"].startswith("rebuilt from the tape")
    assert store.get(f"{R.REPLAY_PREFIX}/runners/{DAY}.parquet") is not None
    assert store.get(R.RUNNERS_KEY.format(day=DAY)) is None          # the review's own table is not written
    lay = rep["rules"][P.SOURCE_RULE]
    assert lay["bets"] == 1 and lay["bets_fresh_checked"] == 1


# -------------------------------------------------------------------------------------------------- the workflow

def test_the_replay_job_is_a_manual_dispatch_on_github_s_runner_with_s3_and_no_betfair():
    import yaml
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "us-tom-paper.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert "replay" in on["workflow_dispatch"]["inputs"]["task"]["options"]
    assert "date" in on["workflow_dispatch"]["inputs"]
    job = wf["jobs"]["replay"]
    assert job["runs-on"] == "ubuntu-latest"
    assert "inputs.task == 'replay'" in job["if"] and "workflow_dispatch" in job["if"]
    assert "default_branch" in job["if"]
    blob = json.dumps(job)
    assert "BETFAIR" not in blob and "LIVE_APP_KEY" not in blob and "AWS_ACCESS_KEY_ID" in blob
    run = "\n".join(str(st.get("run", "")) for st in job["steps"])
    assert "python -m us.tom_paper --replay --date \"$D\" --catalogue s3 --tape s3" in run
    # as_live (US review, 17 Dec 2026) is off unless the dispatch asks for it
    assert on["workflow_dispatch"]["inputs"]["as_live"]["default"] == "no"
    assert 'ASLIVE=""; [ "$AS_LIVE_IN" = yes ] && ASLIVE="--as-live"' in run
    assert "tests/test_us_tom_paper_replay.py" in run
    # the other jobs do not run on a replay dispatch
    assert "inputs.task != 'replay'" in wf["jobs"]["forecast"]["if"]
    assert "inputs.task == 'night'" in wf["jobs"]["watch"]["if"]
    assert "inputs.task == 'read'" in wf["jobs"]["read"]["if"] and "replay" not in wf["jobs"]["read"]["if"]

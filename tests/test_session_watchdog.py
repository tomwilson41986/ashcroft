"""The trading watchdog's rules (scripts/session_watchdog.py; the owner, 3 Nov 2026).

The case that made it: on 3 Nov the session made at 05:17 UTC ended in "failure" at 06:09 UTC (the UK runner's
shutdown signal) and nothing restarted it until 07:16.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import session_watchdog as w  # noqa: E402


def run(i, made, status="completed", conclusion=None, updated=None, event="schedule", actor="tomwilson41986"):
    return {"id": i, "created_at": made, "updated_at": updated or made, "status": status, "conclusion": conclusion,
            "event": event, "triggering_actor": {"login": actor}}


def at(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


SETTLE = run(1, "2026-11-02T22:29:43Z", conclusion="success")
DIED = run(2, "2026-11-03T05:17:14Z", conclusion="failure", updated="2026-11-03T06:09:49Z")


def test_the_3_nov_drop_is_restarted():
    d = w.decide([DIED, SETTLE], at("2026-11-03T06:20"), stop="0")
    assert d.action == "restart" and "failure" in d.reason and d.key == "dropped:2"


def test_a_running_session_is_left_alone():
    live = run(3, "2026-11-03T05:17:14Z", status="in_progress")
    assert w.decide([live, SETTLE], at("2026-11-03T09:00"), stop="0").action == "ok"


def test_yesterdays_settle_is_not_todays_session():
    # before 05:45 UTC nothing is due; after it, no session today is a missed schedule
    assert w.decide([SETTLE], at("2026-11-03T05:30"), stop="0").action == "ok"
    d = w.decide([SETTLE], at("2026-11-03T05:50"), stop="0")
    assert d.action == "restart" and d.key == "missing:2026-11-03"


def test_the_owners_cancel_and_a_session_that_ended_itself_are_not_restarted():
    cancelled = run(4, "2026-11-03T05:17:14Z", conclusion="cancelled")
    ended = run(5, "2026-11-03T05:17:14Z", conclusion="success")
    assert w.decide([cancelled], at("2026-11-03T08:00"), stop="0").action == "ok"
    assert w.decide([ended], at("2026-11-03T21:40"), stop="0").action == "ok"


def test_the_kill_switch_set_or_unreadable_never_restarts():
    assert w.decide([DIED], at("2026-11-03T06:20"), stop="1").action == "alert"
    assert w.decide([DIED], at("2026-11-03T06:20"), stop="unknown").action == "alert"


def test_no_restart_late_in_the_day():
    late = run(6, "2026-11-03T05:17:14Z", conclusion="failure", updated="2026-11-03T20:35:00Z")
    assert w.decide([late], at("2026-11-03T20:40"), stop="0").action == "alert"


def test_at_most_three_restarts_a_day():
    bot = [run(10 + k, f"2026-11-03T0{6 + k}:20:00Z", conclusion="failure", event="workflow_dispatch",
               actor=w.BOT) for k in range(3)]
    assert w.decide(bot + [DIED], at("2026-11-03T09:30"), stop="0").action == "alert"
    assert w.decide(bot[:2] + [DIED], at("2026-11-03T09:30"), stop="0").action == "restart"


def test_a_session_stuck_waiting_for_the_runner_is_reported_not_restarted():
    stuck = run(7, "2026-11-03T05:17:14Z", status="queued")
    assert w.decide([stuck], at("2026-11-03T05:30"), stop="0").action == "ok"
    d = w.decide([stuck], at("2026-11-03T05:40"), stop="0")
    assert d.action == "alert" and d.key == "queued:7"


def test_in_summer_time_the_uk_day_is_used():
    # 1 Jul: the 05:15 UTC schedule is 06:15 UK; a run made at 23:30 UTC the day before is the previous UK day's settle
    prev = run(8, "2026-06-30T22:30:00Z", conclusion="success")
    died = run(9, "2026-07-01T05:15:00Z", conclusion="failure", updated="2026-07-01T06:00:00Z")
    assert w.decide([died, prev], at("2026-07-01T06:10"), stop="0").action == "restart"


def test_the_watchdog_runs_off_the_uk_runner_and_never_holds_the_live_key():
    spec = yaml.safe_load((ROOT / ".github" / "workflows" / "trading-watchdog.yml").read_text())
    job = spec["jobs"]["watch"]
    assert job["runs-on"] == "ubuntu-latest"
    text = (ROOT / ".github" / "workflows" / "trading-watchdog.yml").read_text()
    assert "BETFAIR" not in text and "TRADING_LIVE" not in text


# ---------------------------------------------------------------- a session off the UK server (26 Dec 2026)

def _jobs(bounce=True, retry="success"):
    guard = {"name": w.GUARD_STEP, "conclusion": "failure" if bounce else "success"}
    return [{"name": "live", "conclusion": "failure", "steps": [guard, {"name": "Trade or settle", "conclusion": None}]},
            {"name": w.RETRY_JOB, "conclusion": retry if bounce else "skipped", "steps": []}]


#: Christmas Day 2026 as GitHub has it: three bounces a minute apart, then the UK server, its shutdown signal at 06:44
XMAS = [run(51731097660, "2026-12-25T05:20:45Z", conclusion="failure", updated="2026-12-25T06:44:07Z",
            event="workflow_dispatch", actor=w.BOT),
        run(51730894738, "2026-12-25T05:19:08Z", conclusion="failure", updated="2026-12-25T05:20:48Z",
            event="workflow_dispatch", actor=w.BOT),
        run(51730732990, "2026-12-25T05:17:49Z", conclusion="failure", updated="2026-12-25T05:19:10Z",
            event="workflow_dispatch", actor=w.BOT),
        run(51730567671, "2026-12-25T05:16:30Z", conclusion="failure", updated="2026-12-25T05:17:52Z")]


def _xmas_jobs(run_id):
    return _jobs(bounce=run_id != 51731097660)


def test_the_bounces_of_25_dec_do_not_use_up_the_restarts():
    assert w.restarts_today(XMAS, _xmas_jobs) == 0
    d = w.decide(XMAS, at("2026-12-25T06:45"), "0", _xmas_jobs)
    assert d.action == "restart" and d.key == "dropped:51731097660"
    # its jobs unread, every dispatch counts, as before
    assert w.decide(XMAS, at("2026-12-25T06:45"), "0").action == "alert"


def test_three_real_restarts_are_still_the_limit_however_often_they_bounce():
    """24 Dec's shape: a restart that bounced twice before it reached the UK server is one restart."""
    runs, off, k = [run(1, "2026-12-24T05:16:00Z", conclusion="failure", updated="2026-12-24T06:00:00Z")], set(), 2
    for hour in (7, 8, 9):
        for minute, up in ((0, 1), (1, 2), (2, 30)):                   # two bounces, then a session that dropped
            runs.insert(0, run(k, f"2026-12-24T{hour:02}:{minute:02}:00Z", conclusion="failure",
                               updated=f"2026-12-24T{hour:02}:{up:02}:05Z", event="workflow_dispatch", actor=w.BOT))
            off |= {k} if up < 30 else set()
            k += 1
        got = w.decide(runs, at(f"2026-12-24T{hour:02}:40"), "0", lambda i: _jobs(bounce=i in off))
        assert w.restarts_today(runs, lambda i: _jobs(bounce=i in off)) == hour - 6
        assert got.action == ("alert" if hour == 9 else "restart"), hour


def test_the_retry_job_is_left_to_ask_for_the_session_again():
    bounce = [XMAS[-1]]                                                # ended 05:17:52
    d = w.decide(bounce, at("2026-12-25T05:18"), "0", lambda i: _jobs())
    assert d.action == "ok" and "retry" in d.reason
    d = w.decide(bounce, at("2026-12-25T05:30"), "0", lambda i: _jobs())                  # its run never came
    assert d.action == "restart" and "never came" in d.reason
    d = w.decide(bounce, at("2026-12-25T05:18"), "0", lambda i: _jobs(retry="failure"))   # it gave up
    assert d.action == "restart" and "gave up" in d.reason
    # a restart after a retry that gave up, or whose run never came, is a restart
    again = run(9, "2026-12-25T05:30:10Z", conclusion="failure", event="workflow_dispatch", actor=w.BOT)
    assert w.restarts_today([again] + bounce, lambda i: _jobs()) == 1
    soon = run(9, "2026-12-25T05:18:10Z", conclusion="failure", event="workflow_dispatch", actor=w.BOT)
    assert w.restarts_today([soon] + bounce, lambda i: _jobs(retry="failure")) == 1


def test_the_watchdog_reads_the_guard_and_the_retry_by_the_names_live_trade_gives_them():
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "live-trade.yml").read_text())["jobs"]
    assert jobs["live"]["steps"][0]["name"] == w.GUARD_STEP and w.RETRY_JOB in jobs


def test_jobs_that_cannot_be_read_never_stop_the_watchdog(monkeypatch):
    def no(method, path, body=None):
        raise OSError("no answer")
    monkeypatch.setattr(w, "github", no)
    assert w.run_jobs(987654321) == []


# ---------------------------------------------------------------- the day's ledger (OPS-2; toy rows)

def _row(event, status, sid="7", mid="1.9"):
    return {"event": event, "status": status, "market_id": mid, "selection_id": sid, "runner": "Toy Horse",
            "off": "13:30", "venue": "York"}


def test_a_quiet_ledger_raises_nothing():
    rows = [_row("back", "SUCCESS"), _row("trade_out", "SUCCESS"), _row("skip", ""), _row("settle", "")]
    assert w.ledger_alerts(rows) == [] and w.ledger_alerts([]) == []


def test_an_order_or_lay_of_unknown_state_is_told_once_each():
    rows = [_row("back", "UNKNOWN"), _row("back", "UNKNOWN"), _row("trade_out", "UNKNOWN", sid="8")]
    got = w.ledger_alerts(rows)
    assert [d.key for d in got] == ["unknown:back:1.9:7", "unknown:trade_out:1.9:8"]
    assert all(d.action == "alert" for d in got) and "unhedged" in got[1].reason


def test_a_back_left_to_the_result_after_five_refused_lays_is_told():
    four = [_row("trade_out", "FAILURE")] * 4
    assert w.ledger_alerts(four) == []
    got = w.ledger_alerts(four + [_row("trade_out", "FAILURE")])
    assert [d.key for d in got] == ["unhedged:1.9:7"] and "refused 5 times" in got[0].reason
    # refusals on other horses are not added together, and a lay that went through is not a refusal
    mixed = [_row("trade_out", "FAILURE", sid=str(k)) for k in range(5)] + [_row("trade_out", "PENDING")] * 5
    assert w.ledger_alerts(mixed) == []


def test_the_ledger_is_read_from_the_downloaded_file(tmp_path):
    import csv
    f = tmp_path / "ledger.csv"
    with f.open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(_row("back", "UNKNOWN")))
        wr.writeheader()
        wr.writerow(_row("back", "UNKNOWN"))
    assert [d.key for d in w.ledger_alerts(w.read_ledger(str(f)))] == ["unknown:back:1.9:7"]
    assert w.read_ledger(None) == [] and w.read_ledger(str(tmp_path / "absent.csv")) == []


def test_ledger_alerts_are_told_without_a_restart(monkeypatch, tmp_path):
    import csv
    f = tmp_path / "ledger.csv"
    with f.open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(_row("back", "UNKNOWN")))
        wr.writeheader()
        wr.writerow(_row("trade_out", "UNKNOWN"))
    told, dispatched = [], []
    monkeypatch.setenv("LEDGER", str(f))
    monkeypatch.setenv("STOP", "0")
    monkeypatch.setattr(w, "github", lambda method, path, body=None: {"workflow_runs": []})
    monkeypatch.setattr(w, "restart", lambda day: dispatched.append(day))
    monkeypatch.setattr(w, "tell_owner", lambda day, d, restarted, url, advice=None: told.append((d.key, restarted)))
    monkeypatch.setattr(w, "decide", lambda runs, now, stop, jobs_of: w.Decision("ok", "running"))
    assert w.main([]) == 0
    assert told == [("unknown:trade_out:1.9:7", False)] and dispatched == []


def test_the_watchdog_reads_the_ledger_read_only():
    text = (ROOT / ".github" / "workflows" / "trading-watchdog.yml").read_text()
    assert "trading/live/$DAY/ledger.csv" in text and "LEDGER:" in text
    assert "s3 cp \"s3://" in text and "s3 rm" not in text and "put-object" not in text

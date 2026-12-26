"""The hold on the US paper machine (scripts/hold_runner.py, hold-us-paper.yml; the owner, 26 Dec 2026): it keeps the
UK server's jobs off that machine and is never in the way of the US paper watch. Toy runs and clocks only."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))

import hold_runner as H  # noqa: E402


def at(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


class World:
    """A clock that moves as the hold sleeps, and GitHub's answers by the time: {from: jobs or an error}."""

    def __init__(self, start, answers):
        self.t, self.answers, self.looks = at(start), {at(k): v for k, v in answers.items()}, 0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)

    def get(self, path):
        jobs = [v for k, v in sorted(self.answers.items(), key=lambda kv: kv[0]) if k <= self.t][-1]
        if isinstance(jobs, Exception):
            raise jobs
        if path.startswith("actions/workflows/us-tom-paper.yml/runs"):
            self.looks += 1
            return {"workflow_runs": [{"id": 7, "status": "in_progress" if jobs else "completed"}]}
        assert path == "actions/runs/7/jobs", path
        return {"jobs": jobs}

    def hold(self):
        return H.hold(get=self.get, clock=self.clock, sleep=self.sleep, log=lambda *_: None)


def job(status, label="us-paper"):
    return {"name": "x", "status": status, "labels": [label]}


def test_it_lets_go_within_two_minutes_of_the_watch_waiting():
    w = World("2026-12-26T14:31", {"2026-12-26T14:00": [job("in_progress", "ubuntu-latest")],
                                   "2026-12-26T14:39:28": [job("completed", "ubuntu-latest"), job("queued")]})
    assert w.hold() == "wanted"
    assert at("2026-12-26T14:39:28") <= w.t <= at("2026-12-26T14:41:28")


def test_the_forecast_on_githubs_runner_and_a_running_watch_are_not_waiting():
    for jobs in ([job("queued", "ubuntu-latest")], [job("in_progress")], []):
        assert H.wanted(World("2026-12-26T15:00", {"2026-12-26T00:00": jobs}).get) is None
    w = World("2026-12-26T15:00", {"2026-12-26T00:00": [job("queued", "another-label")]})
    assert H.wanted(w.get) is None and H.wanted(w.get, {"us-paper", "another-label"}) == 7


def test_it_lets_go_at_1345_utc_whatever_github_says_and_never_holds_in_the_watchs_hour():
    for answer in ([], [job("completed")]):
        w = World("2026-12-26T14:31", {"2026-12-26T00:00": answer})
        assert w.hold() == "clock" and at("2026-12-27T13:45") <= w.t < at("2026-12-27T13:46")
    w = World("2026-12-27T04:50", {"2026-12-26T00:00": []})             # a hold that began before the trader
    assert w.hold() == "clock" and at("2026-12-27T13:45") <= w.t < at("2026-12-27T13:46")
    for now in ("2026-12-27T13:45:05", "2026-12-27T13:53", "2026-12-27T14:24"):
        w = World(now, {"2026-12-26T00:00": []})
        assert w.hold() == "clock" and w.t == at(now) and w.looks == 0


def test_a_hold_that_cannot_look_lets_go_after_half_an_hour_and_a_passing_fault_does_not():
    w = World("2026-12-26T20:00", {"2026-12-26T00:00": OSError("no answer")})
    assert w.hold() == "blind" and timedelta(minutes=30) <= w.t - at("2026-12-26T20:00") <= timedelta(minutes=32)
    w = World("2026-12-26T20:00", {"2026-12-26T00:00": [], "2026-12-26T21:00": OSError("no answer"),
                                   "2026-12-26T21:20": [], "2026-12-26T21:40": OSError("no answer"),
                                   "2026-12-26T22:00": []})
    assert w.hold() == "clock"


def test_the_released_output_sends_the_second_hold_behind_the_watch(monkeypatch, tmp_path):
    for why, said in (("wanted", "true"), ("blind", "true"), ("clock", "false")):
        out = tmp_path / why
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        monkeypatch.setattr(H, "hold", lambda labels, why=why: why)
        assert H.main() == 0 and out.read_text() == f"released={said}\n"


def test_the_workflow_holds_that_machine_alone_reads_only_and_carries_no_secret():
    text = (WORKFLOWS / "hold-us-paper.yml").read_text()
    wf = yaml.safe_load(text)
    assert wf["permissions"] == {"contents": "read", "actions": "read"}
    assert wf["concurrency"] == {"group": "hold-us-paper", "cancel-in-progress": False}
    assert set(wf["jobs"]) == {"hold", "again"} and "secrets." not in text
    for j in wf["jobs"].values():
        assert j["runs-on"] == H.LABEL and "permissions" not in j
        assert 23 * 60 + 20 < j["timeout-minutes"] < 24 * 60             # the longest hold; the token's 24 hours
        assert j["steps"][0]["name"] == "Never on the UK server" and "exit 1" in j["steps"][0]["run"]
        assert j["steps"][-1]["run"] == "python3 scripts/hold_runner.py"
        assert not any("setup-python" in str(s) or "pip install" in str(s) for s in j["steps"])
    again = wf["jobs"]["again"]
    assert again["needs"] == "hold" and "needs.hold.outputs.released == 'true'" in again["if"]
    crons = [c["cron"] for c in wf[True]["schedule"]]
    assert crons == ["30 14 * * *", "55 4 * * *"]
    # the free time covers the watch's schedule, and the hold's own run comes after it
    watch = yaml.safe_load((WORKFLOWS / H.WATCH).read_text())
    minute, hour = [int(x) for x in watch[True]["schedule"][0]["cron"].split()[:2]]
    assert H.FREE_FROM < (hour, minute) < H.FREE_TO < (14, 30)


def test_no_other_workflow_uses_the_held_machine_unseen():
    """A job on 'us-paper' of a workflow the hold does not look at would wait for it until 13:45 UTC."""
    using = set()
    for p in WORKFLOWS.glob("*.yml"):
        for j in (yaml.safe_load(p.read_text()).get("jobs") or {}).values():
            if "us-paper" in str(j.get("runs-on", "")) or "US_PAPER_RUNNER" in str(j.get("runs-on", "")):
                using.add(p.name)
    assert using == {H.WATCH, "hold-us-paper.yml"}

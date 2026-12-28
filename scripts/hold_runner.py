"""Hold the US paper machine, so a job meant for the UK server cannot land on it (the owner, 26 Dec 2026: "fix all
the findings").

The live jobs ask for vars.BETFAIR_RUNNER, the generic label 'self-hosted'. Two machines answer to it: 'ashcroft',
the UK server, and 'vultr-us-paper', registered with the default labels beside its own 'us-paper'. Whenever the US
paper watch does not run there, it is free and takes the UK server's jobs, which their guard then stops: the market
recorder's every run from 15 Dec 2026 (10:19 UTC) to 26 Dec but Christmas Day's, the trader's 05:15 start on 8 of
the 11 mornings from 16 to 26 Dec (started again a minute at a time), the price files' nights of 17, 24 and 25 Dec.
Registering that machine again without the default labels is the cure and needs the owner; until then
hold-us-paper.yml runs this on it: a job that does nothing but keep it busy, so a 'self-hosted' job can go to the UK
server only.

It lets go:
- when a job of the watch's workflow (us-tom-paper.yml, the one user of the machine) waits for it: a look at GitHub
  once a minute; the job 'again' then queues behind the watch and holds the machine once more when that ends;
- at 13:45 UTC every day whatever GitHub answers, eight minutes before the watch's own schedule (13:53 UTC), and it
  holds nothing until 14:25: the watch, queued as its forecast ends (14:06 to 14:26 UTC from 15 to 26 Dec), finds the
  machine free even if this script cannot see it wait;
- when it has not been able to look for 30 minutes: 'again' then takes over with a new token, behind whatever waits.

    python3 scripts/hold_runner.py

Standard library only (nothing is installed on that machine for it). It reads the runs and jobs of one workflow with
the job's own token (GH_TOKEN, actions: read) and changes nothing anywhere. The token lasts 24 hours at the most; a
hold is never longer than 23 h 20 min.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

#: the workflow whose jobs the machine is for, and the label it asks for (tests/test_hold_runner.py fails when another
#: workflow asks for that label: add it here first)
WATCH = "us-tom-paper.yml"
LABEL = "us-paper"
#: UTC: the machine is never held between these two (the watch is scheduled at 13:53)
FREE_FROM, FREE_TO = (13, 45), (14, 25)
EVERY = 60.0
BLIND_FOR = timedelta(minutes=30)
#: a job that wants a machine and has none yet
WAITING = {"queued", "waiting", "requested", "pending"}


def github(path: str, timeout: float = 20.0) -> dict:
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    req = urllib.request.Request(
        f"{base}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        headers={"Authorization": f"Bearer {os.environ.get('GH_TOKEN', '')}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wanted(get=github, labels=(LABEL,)) -> int | None:
    """The watch's run with a job waiting for this machine, or None. Its forecast, on GitHub's runner, is not one."""
    for run in get(f"actions/workflows/{WATCH}/runs?per_page=10").get("workflow_runs") or []:
        if run.get("status") == "completed":
            continue
        for job in get(f"actions/runs/{run['id']}/jobs").get("jobs") or []:
            if job.get("status") in WAITING and set(labels) & set(job.get("labels") or []):
                return int(run["id"])
    return None


def free_hour(now: datetime) -> bool:
    return FREE_FROM <= (now.hour, now.minute) < FREE_TO


def ends(now: datetime) -> datetime:
    """The next 13:45 UTC."""
    end = now.replace(hour=FREE_FROM[0], minute=FREE_FROM[1], second=0, microsecond=0)
    return end if end > now else end + timedelta(days=1)


def hold(get=github, labels=(LABEL,), every: float = EVERY, sleep=time.sleep,
         clock=lambda: datetime.now(timezone.utc), log=print) -> str:
    """Keep the machine until it is wanted. Why it was let go: 'wanted', 'clock' or 'blind'."""
    now = clock()
    if free_hour(now):
        log(f"{now:%H:%M} UTC: the watch's hour: the machine is not held")
        return "clock"
    end, seen, said = ends(now), now, None
    log(f"{now:%Y-%m-%d %H:%M} UTC: held until {end:%Y-%m-%d %H:%M} UTC, or until {WATCH} wants it")
    while now < end:
        try:
            run = wanted(get, labels)
            seen = now
            if run is not None:
                log(f"{now:%H:%M} UTC: run {run} of {WATCH} waits for the machine: let go")
                return "wanted"
        except Exception as exc:
            if said is None or now - said >= timedelta(minutes=10):
                log(f"{now:%H:%M} UTC: GitHub could not be read ({type(exc).__name__}: {str(exc)[:120]})")
                said = now
            if now - seen >= BLIND_FOR:
                log(f"::warning::{WATCH}'s jobs could not be read for {BLIND_FOR.seconds // 60} minutes: let go")
                return "blind"
        sleep(max(1.0, min(every, (end - clock()).total_seconds())))
        now = clock()
    log(f"{now:%H:%M} UTC: the watch's hour: let go")
    return "clock"


def main() -> int:
    why = hold(labels={LABEL, os.environ.get("RUNNER_LABEL") or LABEL})
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"released={'true' if why in ('wanted', 'blind') else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())

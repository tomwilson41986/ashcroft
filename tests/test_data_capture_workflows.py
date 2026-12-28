"""The workflows that keep the market data (the owner's ask, 30 Sep 2026) must never get in the way of the trading or
of the nightly results.

One UK runner serves the live trader and the data jobs, and one job (daily-results.yml) writes the database. So: the
morning recording run gives way when the trader is live; the price files are fetched after the last race and through
the night, never past 04:50 UTC (06:15 until 12 Oct, when the trading moved to 05:15 UTC), and that job never touches
the database; the nightly loads cannot fail the night;
the trader records its books on the UK runner only.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def _spec(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _on(spec: dict) -> dict:
    return spec.get("on", spec.get(True))            # YAML 1.1 reads a bare `on:` key as True


def _step(spec: dict, job: str, contains: str) -> dict:
    for s in spec["jobs"][job]["steps"]:
        if contains.lower() in str(s.get("name", "")).lower():
            return s
    raise AssertionError(f"no step matching {contains!r}")


def test_the_morning_recording_gives_way_to_the_live_trader():
    spec = _spec("live-record.yml")
    crons = [c["cron"] for c in _on(spec)["schedule"]]
    assert crons == ["55 6 * * *", "10 10 * * *", "31 21 * * *"]
    gate = _step(spec, "record", "Choose the run")["run"]
    assert "'55 6 * * *'" in gate and '"$LIVE" = yes' in gate and "GO=false" in gate
    steps = spec["jobs"]["record"]["steps"]
    assert [s.get("name") for s in steps[:2]] == ["On the UK server only", "Choose the run"]   # the guard first (15 Dec)
    for s in steps[2:]:
        assert "steps.run.outputs.go == 'true'" in str(s.get("if", "")), s.get("name", s.get("uses"))
    assert spec["jobs"]["record"]["runs-on"] == "${{ vars.BETFAIR_RUNNER }}"


def _runs(event: str, schedule: str = "", live: str = "yes", runner: str = "self-hosted") -> bool:
    """live-record.yml's job condition, worked out for one event."""
    expr = _spec("live-record.yml")["jobs"]["record"]["if"]
    for name, value in (("vars.BETFAIR_RUNNER", runner), ("vars.TRADING_LIVE", live),
                        ("github.event_name", event), ("github.event.schedule", schedule)):
        expr = expr.replace(name, repr(value))
    return eval(expr.replace("&&", " and ").replace("||", " or "), {"__builtins__": {}})


def test_with_the_trader_live_the_recorder_is_never_left_waiting_for_a_runner_through_the_day():
    """26 Dec 2026: a job queued behind the UK server goes to the US paper machine, which answers to 'self-hosted' too,
    the moment that is free (run 49923395843). So with the trader live only the 21:31 UTC run asks for the runner, after
    the trader's 21:30 UK end in winter and summer; with it off, the two morning runs as before. By hand: always."""
    crons = [c["cron"] for c in _on(_spec("live-record.yml"))["schedule"]]
    assert [c for c in crons if _runs("schedule", c, live="yes")] == ["31 21 * * *"]
    for off in ("no", ""):
        assert [c for c in crons if _runs("schedule", c, live=off)] == ["55 6 * * *", "10 10 * * *"]
    assert _runs("workflow_dispatch", live="yes") and _runs("workflow_dispatch", live="no")
    assert not _runs("workflow_dispatch", runner="") and not _runs("schedule", "31 21 * * *", runner="")
    settle = [c["cron"] for c in _on(_spec("live-trade.yml"))["schedule"]][1]
    assert settle == "25 22 * * *"                          # 54 minutes for the evening's part (47 on 7 Dec 2026)


def test_the_recorder_never_reaches_the_order_api():
    import betfair_recorder
    text = Path(betfair_recorder.__file__).read_text()
    assert "placeOrders" not in text and "cancelOrders" not in text
    assert "LiveExchange" not in text


def test_the_price_file_job_runs_only_at_night_and_never_writes_the_database():
    spec = _spec("betfair-prices.yml")
    crons = [c["cron"] for c in _on(spec)["schedule"]]
    assert crons and all(c.split()[1] in ("22", "23") for c in crons), crons      # after the 21:45 UTC settlement
    assert spec["jobs"]["archive"]["runs-on"] == "${{ vars.BETFAIR_RUNNER }}"
    assert spec["jobs"]["archive"]["timeout-minutes"] <= 480                       # 22:30 UTC + 8 h, before the trader
    step = _step(spec, "archive", "Archive the price files")
    assert "betfair_prices.py --archive" in step["run"] and '--max-minutes "$MAX"' in step["run"]
    text = (WORKFLOWS / "betfair-prices.yml").read_text()
    body = text.split("\non:", 1)[1]
    for writer in ("backup_to_s3", "--upload-db", "fetch_data.py", "--load", "--pull-s3", "setup-python",
                   "horse_racing.db"):
        assert writer not in body, writer
    groups = {_spec(w)["concurrency"]["group"] for w in ("live-record.yml", "live-trade.yml")}
    assert spec["concurrency"]["group"] not in groups


def test_no_step_of_the_price_file_job_runs_after_its_guard_said_no():
    """24 and 25 Dec 2026: the guard stopped the job on the US machine, and the steps that go on after a failure (for
    the probe's sake) went on there, the overnight record to 04:51 UTC. Each now asks for the guard's own success."""
    spec = _spec("betfair-prices.yml")
    steps = spec["jobs"]["archive"]["steps"]
    assert steps[0]["id"] == "uk" and steps[0]["name"] == "On the UK server only"
    going_on = [s for s in steps[1:] if any(w in str(s.get("if", "")) for w in ("cancelled()", "always()", "failure()"))]
    assert len(going_on) == 5 and all("steps.uk.outcome == 'success'" in s["if"] for s in going_on)
    # the night asked for again after a wrong machine is still the night: its overnight record runs too
    for contains in ("overnight record of tomorrow", "Wait for the overnight record"):
        assert "inputs.night == 'yes'" in _step(spec, "archive", contains)["if"]
    retry = spec["jobs"]["retry"]["steps"][0]
    assert retry["env"]["NIGHT"].startswith("${{ (github.event_name == 'schedule' || inputs.night == 'yes')")
    assert 'inputs[night]=$NIGHT' in retry["run"]


def _budget(start: str, want: str = "") -> str:
    """The archive step's shell, at a chosen start time (UTC), with the fetch itself replaced by an echo."""
    if not shutil.which("bash") or subprocess.run(["date", "-u", "-d", "@0"], capture_output=True).returncode:
        pytest.skip("needs bash and GNU date")
    run = _step(_spec("betfair-prices.yml"), "archive", "Archive the price files")["run"]
    run = run.replace("now=$(date -u +%s)", 'now=$(date -u -d "$START" +%s)')
    run = run.replace("python betfair_prices.py", "echo python betfair_prices.py")
    env = {"PATH": "/usr/bin:/bin", "START": start, "WANT": want, "DATE_FROM": "", "DATE_TO": "", "MARKET": ""}
    out = subprocess.run(["bash", "-e", "-c", run], env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_the_price_files_take_the_night_and_stop_before_the_morning_trading():
    assert _budget("2026-10-01 22:30").endswith("--max-minutes 380")       # 22:30 to 04:50 UTC at the most
    assert _budget("2026-10-02 01:00").endswith("--max-minutes 230")       # a late start still stops by 04:50
    assert _budget("2026-10-02 04:45").endswith("--max-minutes 5")         # the trader starts at 05:15 UTC
    assert _budget("2026-10-01 10:05").endswith("--max-minutes 15")        # by day, between the runner's jobs
    assert _budget("2026-10-01 21:35").endswith("--max-minutes 5")         # never into the 21:45 settlement
    assert _budget("2026-10-01 22:30", want="60").endswith("--max-minutes 60")
    assert _budget("2026-10-01 22:30", want="900").endswith("--max-minutes 380")


def test_the_recorder_fetches_the_uk_and_irish_price_files_only_after_the_last_race():
    spec = _spec("live-record.yml")
    names = [s.get("name", "") for s in spec["jobs"]["record"]["steps"]]
    step = _step(spec, "record", "price files")
    assert names.index(step["name"]) > names.index("Record the day's markets to the last race")
    assert step.get("continue-on-error") is True and "!cancelled()" in step["if"]
    assert step["run"].startswith("timeout ") and "--archive" in step["run"] and "--max-minutes" in step["run"]
    assert "--market ukwin,ukplace,irewin,ireplace" in step["run"]
    assert "--push-s3" not in (WORKFLOWS / "live-record.yml").read_text()    # no stale copy over a rewritten file


def test_the_nightly_market_loads_cannot_fail_the_night():
    spec = _spec("daily-results.yml")
    names = [s.get("name", "") for s in spec["jobs"]["collect-results"]["steps"]]
    for contains in ("Load Betfair's price files", "Load the live Betfair record"):
        step = _step(spec, "collect-results", contains)
        assert step.get("continue-on-error") is True
        assert step["run"].startswith("timeout ")
        assert names.index(step["name"]) < names.index("Upload updated database to S3")
    prices = _step(spec, "collect-results", "Load Betfair's price files")["run"]
    assert "--max-files" in prices and "--load-from 2018-01-01" in prices      # a long backfill loads over nights


def test_the_trader_records_its_books_on_the_uk_runner():
    spec = _spec("live-trade.yml")
    env = _step(spec, "live", "Trade or settle")["env"]
    assert env["BETFAIR_RECORD"] == "1"


def test_on_a_trading_day_the_trade_job_records_the_markets_beside_the_trader():
    run = _step(_spec("live-trade.yml"), "live", "Trade or settle")["run"]
    rec = run.index("betfair_recorder.py --record --final --until 21:30")
    assert run[rec:].split("\n", 1)[0].rstrip().endswith("&")           # in the background
    assert rec < run.index("python auto_trade.py \"${ARGS[@]}\" --trade-until") < run.index('wait "$REC"')
    assert "exit $CODE" in run                                            # the job is the trader's verdict


def _trade(tmp_path: Path, clock: list[str], code: int, markets: int, places: int = 0) -> tuple[int, str]:
    """live-trade.yml's own 'Trade or settle' shell on a toy day: the trader ends with `code`, the two market records
    say how many markets Betfair lists, the UK clock reads `clock` in turn (the trader's start, its end)."""
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (tmp_path / "times").write_text("\n".join(clock) + "\n")
    (bin_dir / "python").write_text(
        "#!/bin/bash\n"
        'case "$*" in\n'
        "  -c*) echo 10:00 ;;\n"
        '  *other_place*) echo "INFO Recording $PLACES markets on 2026-12-24 until 21:30 UTC" ;;\n'
        '  *--final*) echo "INFO Recording $MARKETS markets on 2026-12-24 until 21:30 UTC" ;;\n'
        '  auto_trade.py*) sleep 0.5; exit "$TRADER_CODE" ;;\n'
        "esac\nexit 0\n")
    (bin_dir / "date").write_text(
        "#!/bin/bash\n"
        'case "$*" in\n'
        "  +%H:%M) head -n 1 times; sed -i 1d times ;;\n"
        "  +%F) echo 2026-12-24 ;;\n"
        "  *) echo 2026-12-25 ;;\n"
        "esac\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    run = _step(_spec("live-trade.yml"), "live", "Trade or settle")["run"]
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "RUNNER_TEMP": str(tmp_path), "MODE": "trade", "DAY": "",
           "TRADE_UNTIL": "", "UNTIL": "", "BETFAIR_APP_KEY": "toy", "TRADER_CODE": str(code), "MARKETS": str(markets),
           "PLACES": str(places)}
    out = subprocess.run(["bash", "-e", "-c", run], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    return out.returncode, out.stdout


def test_a_day_without_racing_ends_quietly_and_a_day_with_racing_never_does(tmp_path):
    """24 Dec 2026: no card, so no predictions; the trader waited to 10:00 and failed, the watchdog restarted it and
    told the owner (runs 51516595069, 51562046042). It is no failure when Betfair lists no market on the day; with one
    market, before the window's end, or in a session started once races may be over, it fails as before."""
    code, out = _trade(tmp_path, ["05:19", "10:00"], code=1, markets=0)
    assert code == 0 and out.count("no racing in GB or IE on 2026-12-24") == 1 and "::error::" not in out
    assert "evening recorder exited 0" in out                           # tomorrow's markets are still recorded
    for why, a in {"racing, predictions missing": dict(clock=["05:19", "10:00"], markets=77),
                   "one record saw a market": dict(clock=["05:19", "10:00"], markets=0, places=1),
                   "before the window's end": dict(clock=["05:19", "06:10"], markets=0),
                   "started late in the day": dict(clock=["20:15", "20:16"], markets=0)}.items():
        code, out = _trade(tmp_path, a["clock"], code=1, markets=a["markets"], places=a.get("places", 0))
        assert code == 1 and "::error::the trader exited 1" in out and "no racing" not in out, why
    code, out = _trade(tmp_path, ["05:19", "21:30"], code=0, markets=77)
    assert code == 0 and "no racing" not in out


def test_the_trade_job_records_tomorrows_win_markets_the_evening_before_beside_the_trader():
    """The owner's question of 4 Oct (betting at 7pm the evening before): read-only, to its own files, in the
    background, and never in the way of the trader or of its verdict."""
    run = _step(_spec("live-trade.yml"), "live", "Trade or settle")["run"]
    flat = run.replace("\\\n", " ")
    line = next(x for x in flat.splitlines() if "--tag evening" in x)
    assert "betfair_recorder.py --record" in line and '--date "$TOMORROW"' in line
    assert "--evening 17:00-21:30" in line and "--market-types WIN" in line and "--final" not in line
    assert line.rstrip().endswith("&")                                     # in the background
    assert '|| TOMORROW=""' in flat                                       # a failed date cannot stop the trading
    trader = flat.index('python auto_trade.py "${ARGS[@]}" --trade-until')
    assert flat.index("--tag evening") < trader < flat.index('wait "$EVE"') < flat.rindex("exit $CODE")
    # a trader that fails before its end stops the records and fails the run at once, so the watchdog restarts it
    # (audit OPS-1, 24 Nov 2026); a trader that ends well, or after its UNTIL, waits for the records as before
    early = flat.index('if [ "$CODE" -ne 0 ] && [[ "$NOW_UK" < "$UNTIL" ]]')
    assert trader < early < flat.index("kill $REC $OTHER $TOTE $STREAM $EVE") < flat.index("exit $CODE") \
        < flat.index('wait "$REC"')


def test_tomorrows_markets_are_recorded_the_evening_before_apart_and_bounded():
    spec = _spec("live-record.yml")
    names = [s.get("name", "") for s in spec["jobs"]["record"]["steps"]]
    step = _step(spec, "record", "the evening before")
    assert names.index(step["name"]) > names.index("Market types on tomorrow's racing (census, read-only)")
    assert step.get("continue-on-error") is True and "!cancelled()" in step["if"]
    run = " ".join(step["run"].split())
    assert run.startswith("timeout ") and "--record" in run and "-d tomorrow" in run
    assert "--tag evening" in run and "--for-minutes" in run and "--market-types WIN" in run
    assert "--final" not in run                     # tomorrow's markets are unsettled; the day's own run settles them


# ---------------------------------------------------------------------------------------------------------------
# The trader comes first: the recorder gives way to a Live trading run waiting for the runner (from 7 Oct 2026)
# ---------------------------------------------------------------------------------------------------------------

def test_the_recorder_gives_way_to_a_trader_waiting_for_the_runner():
    """7 Oct: the recorder's 10:10 UTC run took the one UK runner when the owner cancelled the trader to restart it,
    and held it; both restarts waited behind it. It now looks for a waiting trader before anything slow and every
    minute while it records, and once it has given way nothing else of the run goes on."""
    spec = _spec("live-record.yml")
    assert spec["permissions"] == {"contents": "read", "actions": "write"}
    steps = spec["jobs"]["record"]["steps"]
    names = [s.get("name", s.get("uses", "")) for s in steps]
    first = _step(spec, "record", "Give way to a Live trading run")
    assert names.index(first["name"]) == names.index("actions/checkout@v4") + 1      # before Python and the installs
    assert "python3 scripts/give_way.py --check" in first["run"]                     # the system's Python 3
    assert first["env"]["GH_TOKEN"] == "${{ github.token }}"
    for s in steps[names.index(first["name"]) + 1:]:
        assert "env.GAVE_WAY != '1'" in str(s.get("if", "")), s.get("name")
    rec = _step(spec, "record", "Record the day's markets to the last race")
    assert rec["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert 'give_way.py --watch --pids "$REC,$OTHER"' in rec["run"]
    # the trader's own workflow is untouched by the recorder: the recorder only reads it
    assert "give_way" not in (WORKFLOWS / "live-trade.yml").read_text().split("\njobs:", 1)[1]


def _stub_python(tmp_path: Path, name: str) -> dict:
    """A stand-in for python: logs its arguments; give_way.py answers as told; the records sleep a moment."""
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / name
    stub.write_text("#!/bin/bash\n"
                    'echo "$*" >> "$LOG"\n'
                    'case "$*" in\n'
                    '  *give_way.py\\ --check*) exit "${CHECK_RC:-3}" ;;\n'
                    '  *give_way.py\\ --watch*) exit "${WATCH_RC:-3}" ;;\n'
                    '  *give_way.py\\ --requeue*) exit "${REQUEUE_RC:-0}" ;;\n'
                    '  *betfair_recorder.py*--tag*) sleep 0.2; exit 0 ;;\n'
                    '  *betfair_recorder.py*) sleep 0.2; exit "${MAIN_RC:-0}" ;;\n'
                    "esac\n"
                    "exit 99\n")
    stub.chmod(0o755)
    return {"PATH": f"{bin_dir}:/usr/bin:/bin", "LOG": str(tmp_path / "calls.log"),
            "GITHUB_ENV": str(tmp_path / "github_env"), "UNTIL": "21:30"}


def _run_step(tmp_path: Path, contains: str, env: dict, **answers) -> tuple[int, str, str]:
    run = _step(_spec("live-record.yml"), "record", contains)["run"]
    for f in (env["LOG"], env["GITHUB_ENV"]):
        Path(f).write_text("")
    out = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", run], cwd=tmp_path,
                         env={**env, **{k: str(v) for k, v in answers.items()}}, capture_output=True, text=True,
                         timeout=60)
    return out.returncode, Path(env["LOG"]).read_text(), Path(env["GITHUB_ENV"]).read_text()


def test_the_record_step_stops_and_queues_again_when_the_trader_waits(tmp_path):
    env = _stub_python(tmp_path, "python")
    # a trader waits: the run gives way, queues again to the same time, and the step ends clean
    rc, calls, genv = _run_step(tmp_path, "Record the day's markets", env, WATCH_RC=0)
    assert rc == 0 and "GAVE_WAY=1" in genv
    watch = next(line for line in calls.splitlines() if "--watch" in line)
    pids = watch.split("--pids ", 1)[1].split()[0].split(",")
    assert len(pids) == 2 and all(p.isdigit() for p in pids)        # the main record and the other place markets
    assert "scripts/give_way.py --requeue --until 21:30" in calls
    # a failed requeue is a warning, not a failed step
    rc, calls, genv = _run_step(tmp_path, "Record the day's markets", env, WATCH_RC=0, REQUEUE_RC=1)
    assert rc == 0 and "GAVE_WAY=1" in genv
    # the records ran to their end: no requeue, and the step is the main record's verdict, as before
    for watch_rc in (3, 1):                                     # ended by themselves, or the watch itself failed
        rc, calls, genv = _run_step(tmp_path, "Record the day's markets", env, WATCH_RC=watch_rc)
        assert rc == 0 and "GAVE_WAY" not in genv and "--requeue" not in calls
        rc, calls, genv = _run_step(tmp_path, "Record the day's markets", env, WATCH_RC=watch_rc, MAIN_RC=2)
        assert rc == 2 and "GAVE_WAY" not in genv
    assert calls.count("betfair_recorder.py --record --final --until 21:30") == 2   # greyhounds: their own runner


def test_the_first_look_gives_way_before_anything_slow(tmp_path):
    env = _stub_python(tmp_path, "python3")
    rc, calls, genv = _run_step(tmp_path, "Give way to a Live trading run", env, CHECK_RC=0)
    assert rc == 0 and "GAVE_WAY=1" in genv and "scripts/give_way.py --requeue --until 21:30" in calls
    rc, calls, genv = _run_step(tmp_path, "Give way to a Live trading run", env, CHECK_RC=0, REQUEUE_RC=1)
    assert rc == 0 and "GAVE_WAY=1" in genv
    for check_rc in (3, 1):                                     # nothing waits, or GitHub could not be read
        rc, calls, genv = _run_step(tmp_path, "Give way to a Live trading run", env, CHECK_RC=check_rc)
        assert rc == 0 and genv == "" and "--requeue" not in calls



def _overnight(start: str) -> str:
    """The overnight record's start step at a chosen time (UTC), the recorder replaced by an echo."""
    if not shutil.which("bash") or subprocess.run(["date", "-u", "-d", "@0"], capture_output=True).returncode:
        pytest.skip("needs bash and GNU date")
    run = _step(_spec("betfair-prices.yml"), "archive", "overnight record of tomorrow")["run"]
    run = run.replace("now=$(date -u +%s)", 'now=$(date -u -d "$START" +%s)')
    run = run.replace("setsid nohup python betfair_recorder.py", "echo python betfair_recorder.py")
    run = run.replace("> overnight.log 2>&1 < /dev/null &", "")
    run = run.replace("echo $! > overnight.pid", "")
    out = subprocess.run(["bash", "-e", "-c", run], env={"PATH": "/usr/bin:/bin", "START": start},
                         capture_output=True, text=True, check=True)
    return out.stdout


def test_the_overnight_record_is_read_only_and_ends_before_the_trader():
    """The owner, 4 Nov 2026 (when to bet: "Night before? At 4am?"): tomorrow's win books through the night, beside
    the price archive on the UK runner, read-only on the delayed key, done by 04:52 UTC (the trader at 05:15)."""
    spec = _spec("betfair-prices.yml")
    start = _step(spec, "archive", "overnight record of tomorrow")
    wait = _step(spec, "archive", "Wait for the overnight record")
    for s in (start, wait):
        assert s.get("continue-on-error") is True and "github.event_name == 'schedule'" in s["if"]
    assert "BETFAIR_LIVE_APP_KEY" not in str(start["env"]) and "BETFAIR_APP_KEY" in str(start["env"])
    assert "--tag overnight --market-types WIN" in start["run"] and "--for-minutes" in start["run"]
    names = [s.get("name", s.get("uses")) for s in spec["jobs"]["archive"]["steps"]]
    assert names.index(start["name"]) < names.index(_step(spec, "archive", "Archive the price files")["name"])
    assert names[-1] == wait["name"]
    out = _overnight("2026-11-04 22:30")                     # GMT: 22:30 UK, the racing day 5 Nov
    assert "--date 2026-11-05" in out and "--for-minutes 382" in out
    out = _overnight("2026-10-20 22:30")                     # BST: 23:30 UK, the racing day still 21 Oct's tomorrow
    assert "--date 2026-10-21" in out
    out = _overnight("2026-10-21 00:40")                     # a late start after midnight UTC: the same racing day
    assert "--date 2026-10-21" in out and "--for-minutes 252" in out
    assert "no record" in _overnight("2026-11-05 04:45")      # too close to the trader
    assert "no record" in _overnight("2026-11-05 12:00")      # never by day

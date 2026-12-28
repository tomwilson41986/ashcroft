"""The nightly ingestion threw away its own work for six months, silently.

`daily-results.yml` scraped a night of results, failed on the step that emails a
report about them, and because the S3 upload that followed carried no condition,
GitHub's default skipped it. The runner was destroyed and the night went with it.
Every night from the day the workflow was written. `horse_racing.db` stayed at
2026-03-22 while the 06:00 predictions kept pricing cards on six-month-old form,
and the failure-alert step needed the same missing credentials, so nobody was told.

Two shapes of bug, both tested here:

1. A reporting step that can fail the job before the step that persists the data.
2. `VAR: ${{ secrets.MISSING }}`, which sets the variable to an EMPTY STRING
   rather than leaving it unset -- so every `os.getenv(name, default)` downstream
   returns "" and the default never applies. That made `int("")` raise in
   results_report.py, and it defeated config.py's SMTP_USERNAME fallback.

These are cheap assertions about YAML and about two env readers. They are here
because the failure mode was silence: nothing crashed loudly enough to notice.
"""

import re
import os
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def _steps(workflow: str, job: str) -> list[dict]:
    spec = yaml.safe_load((WORKFLOWS / workflow).read_text())
    return spec["jobs"][job]["steps"]


def _step(workflow: str, job: str, name_contains: str) -> dict:
    for s in _steps(workflow, job):
        if name_contains.lower() in str(s.get("name", "")).lower():
            return s
    raise AssertionError(f"no step matching {name_contains!r} in {workflow}:{job}")


# ---------------------------------------------------------------------------
# The night's data must outlive the email about it
# ---------------------------------------------------------------------------

def test_the_results_email_cannot_fail_the_job():
    email = _step("daily-results.yml", "collect-results", "Send results email")
    assert email.get("continue-on-error") is True, (
        "a notification failing must never cost the day's data -- this is the "
        "exact step that froze horse_racing.db at 2026-03-22"
    )


def test_the_database_upload_survives_a_failed_report():
    upload = _step("daily-results.yml", "collect-results", "Upload updated database")
    cond = str(upload.get("if", ""))
    assert cond, "the upload step needs a condition, or any earlier failure skips it"
    assert "always()" in cond, cond


def test_the_upload_is_keyed_on_the_scrape_not_on_always_alone():
    """A half-written database must not overwrite a good remote copy."""
    upload = _step("daily-results.yml", "collect-results", "Upload updated database")
    cond = str(upload.get("if", ""))
    assert "steps.scrape" in cond and "success" in cond, (
        f"upload should run when the scrape succeeded, whatever the reporting "
        f"did -- and not when the scrape itself failed; got {cond!r}"
    )
    scrape = _step("daily-results.yml", "collect-results", "Scrape results from HRB")
    assert scrape.get("id") == "scrape", "the condition above references steps.scrape"


# ---------------------------------------------------------------------------
# A workflow must pass the secret names the code actually reads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workflow,job", [
    ("daily-results.yml", "collect-results"),
    ("settle.yml", "settle"),
    ("paper-trade.yml", "paper"),
])
def test_no_live_workflow_passes_the_unset_smtp_aliases(workflow, job):
    """`SMTP_USER`/`SMTP_PASS` are not set; passing them blanks the fallback."""
    for step in _steps(workflow, job):
        env = step.get("env") or {}
        for alias in ("SMTP_USER", "SMTP_PASS"):
            assert alias not in env, (
                f"{workflow} step {step.get('name')!r} passes {alias}, which is "
                f"unset -- the empty string it becomes shadows the "
                f"SMTP_USERNAME/SMTP_PASSWORD the code falls back to"
            )


def test_the_paper_trading_workflow_only_paper_trades():
    """It runs the paper trader and nothing that can send an order (TRADING.md)."""
    runs = "\n".join(str(s.get("run", "")) for s in _steps("paper-trade.yml", "paper"))
    assert "auto_trade.py" in runs
    for live in ("pipeline.execute", "pipeline/execute", "placeOrders", "TRADING_MODE", "--live"):
        assert live not in runs, f"paper-trade.yml runs {live!r}"
    env = {k for s in _steps("paper-trade.yml", "paper") for k in (s.get("env") or {})}
    assert not {"TRADING_MODE", "LIVE_ACK"} & env


# ---------------------------------------------------------------------------
# Empty is absent
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_smtp_env(monkeypatch):
    for k in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASS",
              "SMTP_USERNAME", "SMTP_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_config_treats_an_empty_variable_as_missing(clean_smtp_env):
    """This is what an unset GitHub secret actually looks like to Python."""
    import importlib

    from ultra_betting import config

    clean_smtp_env.setenv("SMTP_PORT", "")          # the unset-secret shape
    clean_smtp_env.setenv("SMTP_USER", "")
    clean_smtp_env.setenv("SMTP_USERNAME", "real@example.com")

    reloaded = importlib.reload(config)             # module scope: it must not raise
    assert reloaded.SMTP_PORT == 587
    assert reloaded.SMTP_USER == "real@example.com", (
        "an empty SMTP_USER must not shadow SMTP_USERNAME")

    for k in ("SMTP_PORT", "SMTP_USER", "SMTP_USERNAME"):
        clean_smtp_env.delenv(k, raising=False)
    importlib.reload(config)                        # leave the module as we found it


def test_results_report_does_not_die_on_an_empty_port(clean_smtp_env):
    """`int("")` used to raise two lines before the credentials check."""
    import results_report

    clean_smtp_env.setenv("SMTP_PORT", "")
    clean_smtp_env.setenv("SMTP_HOST", "")
    # No username or password, so it must report that and return False --
    # rather than raising ValueError on the port and never getting there.
    assert results_report.send_email("x@example.com", "s", "t", "<p>h</p>") is False


def test_only_the_trader_runs_on_the_live_key():
    """The owner's live application key (6 Oct) is for betting: Betfair permits no read-only use of live data, so
    the market records beside the trader, and every other workflow, keep the delayed key (BETFAIR_APP_KEY)."""
    step = _step("live-trade.yml", "live", "Trade or settle")
    assert step["env"]["BETFAIR_LIVE_APP_KEY"] == "${{ secrets.BETFAIR_LIVE_APP_KEY }}"
    assert step["env"]["BETFAIR_APP_KEY"] == "${{ secrets.BETFAIR_APP_KEY }}"
    lines = [ln.strip() for ln in step["run"].splitlines()]
    assert 'TRADER_KEY="${BETFAIR_LIVE_APP_KEY:-$BETFAIR_APP_KEY}"' in lines
    traders = [ln for ln in lines if "auto_trade.py" in ln and not ln.startswith("#")]
    assert len(traders) == 2 and all(ln.startswith('BETFAIR_APP_KEY="$TRADER_KEY" python auto_trade.py') for ln in traders)
    recorders = [ln for ln in lines if "betfair_recorder.py" in ln and not ln.startswith("#")]
    assert recorders and not any("TRADER_KEY" in ln or "LIVE_APP_KEY" in ln for ln in recorders)
    assert not any("echo" in ln and "$TRADER_KEY" in ln for ln in lines)       # the key is never printed
    # the workflows that place bets, and nothing else, name the live key; in each, only a trader's own process
    # takes it (the horse trader, the greyhound trader: greyhound-trade.yml, 6 Oct; the football trader, and only
    # with FOOTBALL_LIVE=yes: football-trade.yml and beside the horse trader, 7 Oct), never a record beside it
    # paper-models.yml too, from 2 Nov 2026 (the owner: "use the live key, just don't execute bets yet"): its greyhound
    # paper trader and greyhound book recorder only, read-only, checked in the paper-models test below
    named = {p.name for p in WORKFLOWS.glob("*.yml") if "BETFAIR_LIVE_APP_KEY" in p.read_text()}
    # greyhound-au-paper.yml (the owner, 17 Nov 2026: "Record the Australian books live for a paper test"): the
    # Australian greyhound book recorder alone, read-only (test_the_australian_paper_test_only_records below)
    assert named <= {"live-trade.yml", "greyhound-trade.yml", "football-trade.yml", "paper-models.yml",
                     "morning-models.yml", "greyhound-au-paper.yml",
                     "sports-stream.yml",           # the owner, 26 Nov 2026: every sport's main markets, read-only
                     "us-stream.yml",               # the owner, 2 Dec 2026: the US markets in detail, read-only
                     "us-tom-paper.yml",            # the owner, 10 Dec 2026: the Tom paper watch on the live key, read-only
                     "lay-book.yml"}, named         # the owner, 25 Dec 2026: the lay book, on it only with LAY_BOOK_LIVE=yes
    # the greyhound stream recorder too (the owner, 5 Nov 2026, the audit C1): read-only, no order subscription; and
    # the horse WIN markets' stream beside the horse trader (the owner, 10 Nov 2026): read-only, no delayed key opens it
    traders = ("auto_trade.py", "greyhound.live --trade", "football.live --trade", "greyhound.book_record",
               "greyhound.stream_record", "research.horse_stream_record",
               "greyhound.early_lay --trade", "greyhound.quote_mid --trade", "greyhound.fav_back --trade",
               "greyhound.take_close --trade", "morning.live", "laybook.live",
               "greyhound.sp_lay --trade",                    # the owner, 21 Nov 2026: the residual's lay at the SP
               "allsports.stream",                            # the owner, 26 Nov 2026: read-only, no order route
               "us.stream_record",                            # the owner, 2 Dec 2026: read-only, no order route
               "us.bettor --trade", "us.bettor --settle",    # the owner, 2 Dec 2026: GBP2 a bet; on paper from 27 Dec
               "us.tom_paper --watch")                       # the owner, 10 Dec 2026: paper only, no order route
    for name in named:
        text = (WORKFLOWS / name).read_text()
        for ln in text.splitlines():
            ln = ln.strip()
            if ln.startswith("#"):
                continue
            # losing: on paper whatever US_LIVE says (the owner, 26 Dec 2026; tests/test_us_bettor_paper.py)
            assert "us.bettor" not in ln or "--live" not in ln, (name, ln)
            if "python" in ln and any(k in ln for k in ("LIVE_APP_KEY", "TRADER_KEY", "FBKEY", "GHKEY", "MKEY", "LAYKEY")):
                assert any(t in ln for t in traders), (name, ln)
            if "FBKEY=" in ln and ("LIVE_APP_KEY" in ln or "TRADER_KEY" in ln):
                # the football trader reads on the live key (the owner, 4 Nov 2026: "use live key"); it bets only with
                # FOOTBALL_LIVE=yes, held by test_the_football_trader_bets_small_and_only_when_switched_on
                assert name == "football-trade.yml" and "LIVEFLAG" not in ln, (name, ln)
            if "MKEY=" in ln and ("LIVE_APP_KEY" in ln or "TRADER_KEY" in ln):
                assert '"$MORNING_LIVE" = yes' in ln, (name, ln)
            if "LAYKEY=" in ln and ("LIVE_APP_KEY" in ln or "TRADER_KEY" in ln):
                assert '"$LAY_BOOK_LIVE" = yes' in ln, (name, ln)
            if "betfair_recorder.py" in ln or "tote_recorder.py" in ln:
                assert not any(k in ln for k in ("LIVE_APP_KEY", "TRADER_KEY", "FBKEY", "GHKEY")), (name, ln)
        # on paper: read-only, the delayed key (paper-models.yml gives the football trader the delayed key by default,
        # with no FBKEY at all: its own test below holds that)
        if "football.live --trade" in text and name != "paper-models.yml":
            assert 'FBKEY="$BETFAIR_APP_KEY"' in text, name
            assert not re.search(r"echo[^;]*\$\{?(BETFAIR_LIVE_APP_KEY|TRADER_KEY)\b", ln), (name, ln)


def test_the_paper_models_run_apart_from_the_live_trader_and_cannot_bet():
    """The owner, 2 Nov 2026: the greyhound paper trader runs in paper-models.yml, never in the live trader's job or
    on its runner, with no route to a real order; the delayed key for everything but the greyhound paper trader and
    the greyhound book recorder (the owner, 2 Nov 2026: "use the live key, just don't execute bets yet"), which take it
    only through GHKEY. One exception, the owner, 3 Nov 2026 ("lets go live now, i will monitor and stop manually if
    any concerns"; "use early lay"): the greyhound early lay (greyhound/early_lay.py), given --live, sending orders
    only with GREYHOUND_EARLY_LAY=live; and the owner, 4 Nov 2026 ("go live with live trading today"): the greyhound
    quotes around the mid (greyhound/quote_mid.py), given --live, sending orders only with GREYHOUND_QUOTE_MID=live.
    No other process here is given --live. The football trader left this job on 3 Nov 2026 for
    football-trade.yml (test_the_football_trader_bets_small_and_only_when_switched_on)."""
    import yaml as _yaml
    live = (WORKFLOWS / "live-trade.yml").read_text()
    for t in ("greyhound.live --trade", "football.live --trade", "GREYHOUND_LIVE", "FOOTBALL_LIVE"):
        assert t not in live, f"live-trade.yml still names {t!r}"
    text = (WORKFLOWS / "paper-models.yml").read_text()
    wf = _yaml.safe_load(text)
    job = wf["jobs"]["paper"]
    assert "BETFAIR_RUNNER" not in str(job["runs-on"]), job["runs-on"]
    steps = job["steps"]
    assert any("Not on the live trader's runner" == s.get("name") for s in steps)
    runs = "\n".join(str(s.get("run", "")) for s in steps)
    # the live key: only in the trading step's env, only through GHKEY, only for the two greyhound processes
    trade = "Trade (the greyhound early lay live, the quotes and the rest on paper)"
    for s in steps:
        if s.get("name") != trade:
            assert "LIVE_APP_KEY" not in str(s.get("env", {})) + str(s.get("run", "")), s.get("name")
    for ln in (x.strip() for x in runs.splitlines()):
        if ln.startswith("#") or not ln:
            continue
        if "LIVE_APP_KEY" in ln:
            assert ln == 'GHKEY="${BETFAIR_LIVE_APP_KEY:-$BETFAIR_APP_KEY}"', ln
        if "GHKEY" in ln and "python" in ln:
            assert ln.startswith('BETFAIR_APP_KEY="$GHKEY" python -m greyhound.'), ln
            assert any(t in ln for t in ("greyhound.live --trade", "greyhound.book_record", "greyhound.stream_record",
                                         "greyhound.early_lay --trade", "greyhound.quote_mid --trade",
                                         "greyhound.fav_back --trade", "greyhound.take_close --trade",
                                         "greyhound.sp_lay --trade")), ln
        if "--live" in ln:                          # the early lay and the quotes alone, on the live key
            assert ln.startswith(('BETFAIR_APP_KEY="$GHKEY" python -m greyhound.early_lay --trade --live ',
                                  'BETFAIR_APP_KEY="$GHKEY" python -m greyhound.quote_mid --trade --live ',
                                  'BETFAIR_APP_KEY="$GHKEY" python -m greyhound.take_close --trade --live ',
                                  'BETFAIR_APP_KEY="$GHKEY" python -m greyhound.sp_lay --trade --live ')), ln
        if "football" in ln or "betfair_recorder.py" in ln:
            assert "GHKEY" not in ln and "LIVE_APP_KEY" not in ln, ln
        assert not re.search(r"echo[^;]*\$\{?(BETFAIR_LIVE_APP_KEY|GHKEY)\b", ln), ln
    assert "greyhound.live --trade" in runs and "football.live --trade" not in runs
    assert [ln for ln in runs.splitlines() if "--live" in ln and not ln.strip().startswith("#")] == \
        [ln for ln in runs.splitlines() if "greyhound.early_lay --trade --live" in ln
         or "greyhound.quote_mid --trade --live" in ln or "greyhound.take_close --trade --live" in ln
         or "greyhound.sp_lay --trade --live" in ln]
    assert "greyhound.live --trade --live" not in runs and "football.live --trade --live" not in runs
    # the favourite back (the owner, 10 Nov 2026: "Yes build it"): paper only, never --live, and its module has no
    # call that could send an order
    fav = [ln for ln in runs.splitlines() if "greyhound.fav_back --trade" in ln]
    assert len(fav) == 1 and "--live" not in fav[0], fav
    src = (WORKFLOWS.parent.parent / "greyhound" / "fav_back.py").read_text()
    for call in ("_place(", "placeOrders", "back_at_sp(", "lay_at_bsp(", "cancelOrders", "._call("):
        assert call not in src, call
    # the early lay's paper books (the owner, 4 Nov 2026: "run this on paper. Keep running 10% too"): never --live
    paper = [ln for ln in runs.splitlines() if "--paper-variants" in ln]
    assert len(paper) == 1 and "--live" not in paper[0] and "GREYHOUND_EARLY_LAY" not in paper[0], paper
    env = next(s["env"] for s in steps if s.get("name") == trade)
    assert env["GREYHOUND_LIVE"] == "no" and "FOOTBALL_LIVE" not in env and "API_FOOTBALL_KEY" not in env
    # no football here at all (the owner, 3 Nov 2026: football apart from greyhounds and racing, football-trade.yml)
    code = "\n".join(ln for ln in runs.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    for t in ("football", "--event-type 1", "api_football"):
        assert t not in code, f"paper-models.yml still runs {t!r}"
    assert not any("football" in s.get("name", "").lower() for s in steps)
    # paper unless switched on, and live only with a daily loss limit (the owner, 5 Nov 2026, the audit)
    # from 17 Dec 2026 the repository variable is not read: live only by a dispatch input (the greyhound review)
    assert env["GREYHOUND_EARLY_LAY"] == "${{ inputs.early_lay || 'paper' }}"
    assert wf[True]["workflow_dispatch"]["inputs"]["early_lay"]["default"] == "paper"
    assert env["GREYHOUND_EARLY_LAY_DAILY_LOSS"] == "${{ vars.GREYHOUND_EARLY_LAY_DAILY_LOSS }}"
    # on paper unless switched on (4 Nov 2026: losing on the corrected simulator)
    assert env["GREYHOUND_QUOTE_MID"] == "${{ inputs.quote_mid || vars.GREYHOUND_QUOTE_MID || 'paper' }}"
    assert env["GREYHOUND_QUOTE_MID_DAILY_LOSS"] == "${{ vars.GREYHOUND_QUOTE_MID_DAILY_LOSS }}"
    assert wf[True]["workflow_dispatch"]["inputs"]["quote_mid"]["default"] == "paper"
    # the take and close (the owner, 18 Nov 2026: "Run the take-and-close LIVE"): paper unless the repository
    # variable says live, and live only with its own daily loss limit
    assert env["GREYHOUND_TAKE_CLOSE"] == "${{ inputs.take_close || vars.GREYHOUND_TAKE_CLOSE || 'paper' }}"
    assert wf[True]["workflow_dispatch"]["inputs"]["take_close"]["default"] == "paper"
    assert env["GREYHOUND_TAKE_CLOSE_DAILY_LOSS"] == \
        "${{ inputs.take_close_daily_loss || vars.GREYHOUND_TAKE_CLOSE_DAILY_LOSS }}"
    # the residual's lay at the SP (the owner, 21 Nov 2026: "Put any possible profitable strategies live"; the
    # bottom-10% SP lay, GBP50 a lay, GBP300 a day): paper unless the dispatch input or the repository variable says
    # live; its stake and limit are fixed in greyhound/sp_lay.py CONFIG
    assert env["GREYHOUND_SP_LAY"] == "${{ inputs.sp_lay || vars.GREYHOUND_SP_LAY || 'paper' }}"
    assert wf[True]["workflow_dispatch"]["inputs"]["sp_lay"]["default"] == "paper"
    from greyhound import sp_lay
    # the owner, 21 Nov 2026, later that day: "yes add the place lay live, same limit", then "daily loss limit GBP1000"
    assert sp_lay.CONFIG["liability"] == 50.0 and sp_lay.CONFIG["daily_loss_limit"] == 1000.0
    assert sp_lay.CONFIG["place"] and sp_lay.CONFIG["place_liability"] == 50.0
    assert sp_lay.CONFIG["place_mode"] == "paper"      # the owner, 21 Dec 2026: "stop place lays in live", tracked on paper
    assert sp_lay.STOP_KEYS == ("greyhound/sp_lay/STOP", "trading/STOP") and sp_lay.REF == "spl-"
    assert env["BETFAIR_APP_KEY"] == "${{ secrets.BETFAIR_APP_KEY }}"
    # no other workflow starts the greyhound trader; the football trader only football-trade.yml
    for p in WORKFLOWS.glob("*.yml"):
        body = p.read_text()
        if p.name != "paper-models.yml":
            assert "greyhound.live --trade" not in body, p.name
        if p.name != "football-trade.yml":
            assert "football.live --trade" not in body, p.name


def test_the_football_trader_bets_small_and_only_when_switched_on():
    """The owner, 3 Nov 2026: every football match on Betfair recorded and paper-traded from the live feed; 4 Nov 2026:
    the trader's process reads on the live key, under Betfair's limits. --live (real bets) only with FOOTBALL_LIVE=yes; its own
    runner, never the live horse trader's or the paper models'; the real stakes capped at GBP2 a bet and GBP20 a day."""
    import json as _json

    import yaml as _yaml
    text = (WORKFLOWS / "football-trade.yml").read_text()
    job = _yaml.safe_load(text)["jobs"]["trade"]
    assert "BETFAIR_RUNNER" not in str(job["runs-on"]) and "PAPER_MODELS_RUNNER" not in str(job["runs-on"])
    guard = next(s for s in job["steps"] if s.get("name") == "Not on another job's runner")["run"]
    assert '"$FOOTBALL_RUNNER_LABEL" = "$LIVE_RUNNER_LABEL"' in guard and '"$FOOTBALL_RUNNER_LABEL" = "$PAPER_RUNNER_LABEL"' in guard
    # 14 Dec 2026: the morning models took the idle football runner; football refuses to start there
    assert '"$FOOTBALL_RUNNER_LABEL" = "$MORNING_RUNNER_LABEL"' in guard
    step = next(s for s in job["steps"] if s.get("name", "").startswith("Football (the trader"))
    assert step["env"]["FOOTBALL_LIVE"] == "${{ vars.FOOTBALL_LIVE || 'no' }}"
    assert step["env"]["BETFAIR_APP_KEY"] == "${{ secrets.BETFAIR_APP_KEY }}"
    lines = [ln.strip() for ln in step["run"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert lines[:3] == ["set +e", 'FBKEY="$BETFAIR_APP_KEY"', 'LIVEFLAG=""']
    switch = [ln for ln in lines if "BETFAIR_LIVE_APP_KEY" in ln]
    # the owner, 4 Nov 2026 ("use live key", "do not pass betfair thresholds"): the trader's process reads on the live
    # key, through the feed's throttle; --live (real bets) still only with FOOTBALL_LIVE=yes
    assert switch == ['if [ -n "$BETFAIR_LIVE_APP_KEY" ]; then FBKEY="$BETFAIR_LIVE_APP_KEY"; fi',
                      'if [ "$FOOTBALL_LIVE" = yes ] && [ -n "$BETFAIR_LIVE_APP_KEY" ]; then LIVEFLAG="--live"; fi']
    assert sum('LIVEFLAG="--live"' in ln for ln in lines) == 1
    # the key the trader may hold reaches the trader alone; the records and the collector read on the delayed key
    keyed = [ln for ln in lines if "FBKEY" in ln and "python" in ln]
    assert len(keyed) == 1 and keyed[0].startswith('BETFAIR_APP_KEY="$FBKEY" ')
    assert "football.live --trade --all-games" in keyed[0] and keyed[0].endswith("$LIVEFLAG")
    others = [ln for ln in lines if "python" in ln and ln is not keyed[0]]
    assert others and not any(k in ln for ln in others for k in ("FBKEY", "LIVE_APP_KEY", "LIVEFLAG", "--live"))
    assert sum("betfair_recorder.py --record" in ln for ln in others) == 3       # the day, the evening, the collection
    assert any("sources.api_football_lineups --collect" in ln for ln in others)
    assert all("--event-type 1" in ln for ln in others if "betfair_recorder.py" in ln)
    tables = next(s for s in job["steps"] if s.get("name") == "Football line-up tables")
    assert "api_football_lineups --build" in tables["run"] and "LIVE" not in str(tables.get("env"))
    for name in ("live-trade.yml", "live-record.yml", "paper-models.yml"):
        assert "football-trade" not in (WORKFLOWS / name).read_text() or name == "paper-models.yml"
    cfg = _json.loads((Path(__file__).resolve().parents[1] / "football" / "live_config.json").read_text())
    lim = {**cfg["limits"], **cfg["live_limits"]}
    assert lim["level_stake"] <= 2.0 and lim["max_match_stake"] <= 2.0 and lim["max_daily_turnover"] <= 20.0


def test_the_live_horse_jobs_carry_nothing_from_another_sport():
    """The owner, 2 Nov 2026: nothing in the live UK/IE horse system changes for another sport or country; other
    models reuse its features and setup from their own modules and jobs (paper-models.yml)."""
    for name in ("live-trade.yml", "live-record.yml"):
        text = (WORKFLOWS / name).read_text()
        for other in ("betfair_census", "census-racing", "parse_odds", "parse_racing", "greyhound.live --trade",
                      "football.live --trade", "paper-models", "--event-type 1 "):
            assert other not in text, f"{name} names {other!r}"
    import betfair_recorder
    assert not hasattr(betfair_recorder, "census_racing_countries")
    assert not hasattr(betfair_recorder, "SOCCER")


def test_the_runner_setup_registers_only_its_own_label():
    """scripts/setup_runner.sh: a new runner on the UK server carries only its own label (no 'self-hosted', which the
    live horse trader's runner label may be), for the two jobs that need one, from a checked download."""
    text = (Path(__file__).resolve().parents[1] / "scripts" / "setup_runner.sh").read_text()
    assert "--no-default-labels" in text and '--labels "$LABEL"' in text
    assert "football|paper-models|data|morning|streams|us) ;;" in text
    assert "sha256sum -c -" in text and 'read -r -s -p "Registration token' in text
    for name, label in (("football-trade.yml", "'football'"), ("paper-models.yml", "'paper-models'"),
                        ("other-data.yml", "'data'"), ("morning-models.yml", "'football'"),
                        ("sports-stream.yml", "'streams'"), ("us-stream.yml", "'us'"), ("lay-book.yml", "'football'")):
        assert label in (WORKFLOWS / name).read_text()


def test_the_horse_racing_runner_runs_horse_racing_alone():
    """The owner, 3 Nov 2026: nothing but horse racing on the horse racing runner (vars.BETFAIR_RUNNER). Every workflow
    there runs no greyhound, football, tennis or other-sport code; the price archive there leaves out the greyhound
    files, which the greyhound runner archives; the other sports' fetches run on the data runner."""
    import yaml as _yaml
    on_horse = []
    for p in WORKFLOWS.glob("*.yml"):
        wf = _yaml.safe_load(p.read_text())
        for job in (wf.get("jobs") or {}).values():
            if "BETFAIR_RUNNER" in str(job.get("runs-on", "")):
                on_horse.append((p.name, job))
    assert {n for n, _ in on_horse} >= {"live-trade.yml", "live-record.yml", "betfair-prices.yml"}
    banned = ("4339", "greyhound", "tennis", "betfair_historic", "football", "--event-type 1", "api_football",
              "census-sports", "source_data.py")
    for name, job in on_horse:
        for step in job.get("steps", []):
            code = "\n".join(ln for ln in str(step.get("run", "")).splitlines()
                              if ln.strip() and not ln.strip().startswith("#"))
            code = code.replace("--skip-market-prefix greyhound", "")      # the one mention: leaving them out
            for t in banned:
                assert t not in code.lower(), f"{name}: {step.get('name')!r} runs {t!r} on the horse racing runner"
    prices = (WORKFLOWS / "betfair-prices.yml").read_text()
    assert 'betfair_prices.py --archive "${ARGS[@]}" --skip-market-prefix greyhound' in prices
    # where the moved work runs now: never the horse racing runner
    dogs = _yaml.safe_load((WORKFLOWS / "greyhound-prices.yml").read_text())["jobs"]["archive"]
    assert "PAPER_MODELS_RUNNER" in str(dogs["runs-on"]) and "BETFAIR_RUNNER" not in str(dogs["runs-on"])
    assert "betfair_prices.py --archive --market-prefix greyhound" in str(dogs["steps"])
    data = _yaml.safe_load((WORKFLOWS / "other-data.yml").read_text())["jobs"]["fetch"]
    assert "DATA_RUNNER" in str(data["runs-on"]) and "BETFAIR_RUNNER" not in str(data["runs-on"])
    runs = str(data["steps"])
    assert "tennis_odds" in runs and "betfair_historic.py --fetch" in runs and "LIVE_APP_KEY" not in runs
    paper = (WORKFLOWS / "paper-models.yml").read_text()
    assert "betfair_recorder.py --record --final --until 21:30 --event-type 4339 --tag greyhound" in paper
    for wf_name, job_name in (("greyhound-prices.yml", "archive"), ("other-data.yml", "fetch")):
        guard = _yaml.safe_load((WORKFLOWS / wf_name).read_text())["jobs"][job_name]["steps"][0]
        assert guard["name"] == "Not on the horse racing runner" and '"$LIVE_RUNNER_LABEL"' in guard["run"]


def test_the_runner_fix_keeps_upgrades_off_the_trader_and_is_dispatched_by_hand():
    """The owner, 4 Nov 2026 ("fix the update issue"): needrestart never restarts the runner's service, and the
    upgrade timer runs after the trading day; a dispatch only, never a schedule, and it changes nothing without sudo."""
    import yaml as _yaml
    wf = _yaml.safe_load((WORKFLOWS / "runner-fix-upgrades.yml").read_text())
    assert set(wf.get("on", wf.get(True))) == {"workflow_dispatch"}
    job = wf["jobs"]["fix"]
    assert job["runs-on"] == "${{ vars.BETFAIR_RUNNER }}"
    run = job["steps"][1]["run"]
    assert "sudo -n true" in run and run.index("sudo -n true") < run.index("sudo tee")
    assert "$nrconf{override_rc}{qr(^actions\\.runner\\.)} = 0;" in run
    assert "OnCalendar=*-*-* 21:45" in run and "OnCalendar=\\n" in run
    assert "reboot" not in run.split("== unattended-upgrades")[0].lower().replace("a reboot would", "")


def test_netlify_builds_nothing():
    """The owner, 4 Nov 2026: "block any netlify builds or connection, not needed". The site is still linked on
    Netlify's side, so both places Netlify reads its config from (the repository root and the frontend base
    directory) skip every context, and nothing else in the repository points at Netlify."""
    import tomllib
    for p in (ROOT / "netlify.toml", ROOT / "frontend" / "netlify.toml"):
        cfg = tomllib.loads(p.read_text())
        assert cfg["build"]["ignore"] == "exit 0", p
        for ctx in ("production", "deploy-preview", "branch-deploy"):
            assert cfg["context"][ctx]["ignore"] == "exit 0", (p, ctx)
        assert "functions" not in cfg and "redirects" not in cfg, p
    assert not (ROOT / "frontend" / "netlify").exists()
    assert not (ROOT / "frontend" / "_redirects").exists()


def test_the_morning_models_bet_only_when_switched_on_and_never_beside_the_live_trader():
    """The owner, 4 Nov 2026: the steamer and quick-return models live, WIN at 10:00 UK, half stakes. The live key and
    --live only with MORNING_LIVE=yes, to morning.live alone; the trade on its own runner, never the live horse
    trader's or the paper models' (from 14 Dec 2026 the football runner, idle since football-trade.yml was disabled on
    4 Dec, which then refuses to start there); the selection on GitHub's runner with no Betfair key at all."""
    import yaml as _yaml
    text = (WORKFLOWS / "morning-models.yml").read_text()
    wf = _yaml.safe_load(text)
    sel, trade = wf["jobs"]["select"], wf["jobs"]["trade"]
    assert sel["runs-on"] == "ubuntu-latest" and "BETFAIR" not in str(sel["steps"])
    assert trade["runs-on"] == "${{ vars.MORNING_RUNNER || 'football' }}"
    guard = next(s for s in trade["steps"] if s.get("name") == "Not on another job's runner")["run"]
    for lab in ("$LIVE_RUNNER_LABEL", "$PAPER_RUNNER_LABEL"):
        assert f'"$MORNING_RUNNER_LABEL" = "{lab}"' in guard
    assert "exit 1" not in guard.split('"$MORNING_RUNNER_LABEL" = "$FOOTBALL_RUNNER_LABEL"')[1]
    step = next(s for s in trade["steps"] if s.get("name", "").startswith("Trade or settle"))
    assert step["env"]["MORNING_LIVE"] == "${{ vars.MORNING_LIVE || 'no' }}"
    lines = [ln.strip() for ln in step["run"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert 'MKEY="$BETFAIR_APP_KEY"' in lines and 'LIVEFLAG=""' in lines
    assert [ln for ln in lines if "BETFAIR_LIVE_APP_KEY" in ln] == [
        'if [ "$MORNING_LIVE" = yes ] && [ -n "$BETFAIR_LIVE_APP_KEY" ]; then MKEY="$BETFAIR_LIVE_APP_KEY"; '
        'LIVEFLAG="--live"; fi']
    py = [ln for ln in lines if "python" in ln]
    assert py == ['BETFAIR_APP_KEY="$MKEY" python -m morning.live --"$STEP" ${DAY:+--date "$DAY"} $LIVEFLAG']
    assert not re.search(r"echo[^;]*\$\{?(BETFAIR_LIVE_APP_KEY|MKEY)\b", step["run"])
    for name in ("live-trade.yml", "live-record.yml", "paper-models.yml", "football-trade.yml"):
        assert "morning.live" not in (WORKFLOWS / name).read_text()
    import morning.live as ML
    assert ML.TO_WIN == 50.0 and ML.MAX_STAKE == 100.0 and ML.DAY_LIMIT == 2000.0
    assert not any(p.startswith(ML.LIVE_TRADER_PREFIX) for p in ML.MODELS.values())


def test_the_lay_book_bets_only_when_switched_on_and_is_out_of_the_way_in_time():
    """The owner, 25 Dec 2026: "Bring all profitable strategies live". The live key and --live only with
    LAY_BOOK_LIVE=yes, to laybook.live alone; the football runner, never the live horse trader's or the paper models';
    started early enough for 05:15 UK in winter and in summer, off the runner before the morning models' 08:05 UTC."""
    import yaml as _yaml
    from datetime import date, datetime, timedelta, timezone
    text = (WORKFLOWS / "lay-book.yml").read_text()
    wf = _yaml.safe_load(text)
    assert set(wf["jobs"]) == {"lay-book"}
    job = wf["jobs"]["lay-book"]
    assert job["runs-on"] == "${{ vars.LAY_BOOK_RUNNER || 'football' }}"
    guard = job["steps"][0]
    assert guard["name"] == "Not on another job's runner" and guard["run"].count("exit 1") == 2
    for lab in ("$LIVE_RUNNER_LABEL", "$PAPER_RUNNER_LABEL"):
        assert f'"$LAY_BOOK_RUNNER_LABEL" = "{lab}"' in guard["run"]
    step = next(s for s in job["steps"] if s.get("name", "").startswith("Trade or settle"))
    # the owner, 26 Dec 2026: "Go live with lay book"; the repository variable at 'no' puts it back on paper
    assert step["env"]["LAY_BOOK_LIVE"] == "${{ vars.LAY_BOOK_LIVE || 'yes' }}"
    assert not any("LIVE_APP_KEY" in str(s) for s in job["steps"] if s is not step)
    lines = [ln.strip() for ln in step["run"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert 'LAYKEY="$BETFAIR_APP_KEY"' in lines and 'LIVEFLAG=""' in lines
    assert [ln for ln in lines if "BETFAIR_LIVE_APP_KEY" in ln] == [
        'if [ "$LAY_BOOK_LIVE" = yes ] && [ -n "$BETFAIR_LIVE_APP_KEY" ]; then LAYKEY="$BETFAIR_LIVE_APP_KEY"; '
        'LIVEFLAG="--live"; fi']
    assert [ln for ln in lines if "python" in ln] == [lines[-1]] == [
        'BETFAIR_APP_KEY="$LAYKEY" exec timeout -s INT -k 60 "$SECS" nice -n 10 python -m laybook.live --"$STEP" '
        '${DAY:+--date "$DAY"} $LIVEFLAG']
    assert "$LAYKEY" not in "".join(ln for ln in lines if "echo" in ln)
    # the clock: a start inside the two hours the trader waits, in both seasons, and the settle after the morning models'
    from laybook import live as LB
    crons = [c["cron"].split()[:2] for c in wf[True]["schedule"]]
    assert crons == [["35", "3"], ["35", "4"], ["5", "23"]] and "- cron: '50 22 * * *'" in (WORKFLOWS / "morning-models.yml").read_text()
    for day in (date(2026, 12, 27), date(2026, 7, 1)):
        opens, closes = (LB.uk_time_on(day, LB.load_settings()[k]) for k in ("from", "close_until"))
        start = datetime(day.year, day.month, day.day, 3, 35, tzinfo=timezone.utc)
        assert opens - LB.EARLIEST <= start <= opens - timedelta(minutes=30)
        assert closes <= datetime(day.year, day.month, day.day, 7, 45, tzinfo=timezone.utc)
        assert (closes - start).total_seconds() / 60 + 5 <= job["timeout-minutes"]
    assert "date -d 07:43 +%s" in step["run"]
    assert all(s["timeout-minutes"] == 15 for s in job["steps"] if s.get("name", "").startswith(("Python", "Install")))
    # the runs of a public repository: nothing kept on them as a file
    assert not any("upload-artifact" in str(s.get("uses")) for s in job["steps"])
    for name in ("live-trade.yml", "live-record.yml", "paper-models.yml", "football-trade.yml", "morning-models.yml"):
        assert "laybook" not in (WORKFLOWS / name).read_text()

# ---------------------------------------------------------------------------
# The live horse server installs requirements.txt: nothing built for another model may pin a package there
# ---------------------------------------------------------------------------

def test_the_shared_requirements_carry_no_pin_of_the_football_warehouse():
    """live-trade.yml and live-record.yml run `pip install -r requirements.txt` on the UK server's kept
    environment. The football warehouse's own pins (football/warehouse/requirements.txt) once sat in that file and
    would have changed a package under the live trader; they stay in their own."""
    shared = {re.split(r"[<>=!~\[ ]", line.strip(), maxsplit=1)[0].lower()
              for line in (ROOT / "requirements.txt").read_text().splitlines()
              if line.strip() and not line.lstrip().startswith("#")}
    own = [line.strip() for line in (ROOT / "football" / "warehouse" / "requirements.txt").read_text().splitlines()
           if line.strip() and not line.lstrip().startswith("#")]
    assert own and all("==" in line for line in own)                        # the warehouse's packages are pinned
    assert not shared & {line.split("==")[0].lower() for line in own}       # ... and not in the shared file
    for workflow in ("live-trade.yml", "live-record.yml"):
        assert "football/warehouse/requirements.txt" not in (WORKFLOWS / workflow).read_text()


def test_the_australian_paper_test_only_records():
    """greyhound-au-paper.yml (the owner, 17 Nov 2026: "Record the Australian books live for a paper test"): the live
    key reaches the Australian book recorder alone (read-only by construction), never on the live trader's runner;
    the paper module makes no Betfair call at all."""
    import yaml as _yaml
    text = (WORKFLOWS / "greyhound-au-paper.yml").read_text()
    wf = _yaml.safe_load(text)
    assert "BETFAIR_RUNNER" not in str(wf["jobs"]["record"]["runs-on"])
    assert "LIVE_APP_KEY" not in str(wf["jobs"]["price"])
    for ln in (x.strip() for x in text.splitlines()):
        if ln.startswith("#") or not ln:
            continue
        if "GHKEY" in ln and "python" in ln:
            assert ln.startswith('BETFAIR_APP_KEY="$GHKEY" python -m greyhound.book_record --date'), ln
            assert "--countries AU" in ln and "--tag greyhound_au_n" in ln, ln
        assert "--live" not in ln and "--trade" not in ln, ln
        assert not re.search(r"echo[^;]*\$\{?(BETFAIR_LIVE_APP_KEY|GHKEY)\b", ln), ln
    src = (WORKFLOWS.parent.parent / "greyhound" / "au_paper.py").read_text()
    for call in ("placeOrders", "BetfairData", "login(", "cancelOrders"):
        assert call not in src, call


def test_training_and_serving_run_one_python():
    """The owner, 21 Nov 2026: "move training to Python 3.12". The model is trained (train-bfsp.yml), evaluated
    (research-loop.yml) and served (predict.yml) on the same Python, so the pinned requirements give each the same
    numpy and scipy (on 3.11 they cannot: numpy 2.5 and scipy 1.18 need 3.12)."""
    import yaml as _yaml

    def version(name):
        wf = _yaml.safe_load((WORKFLOWS / name).read_text())
        v = str(wf.get("env", {}).get("PYTHON_VERSION", ""))
        if not v:
            for job in wf["jobs"].values():
                for step in job.get("steps", []):
                    if "setup-python" in str(step.get("uses", "")):
                        v = str(step["with"]["python-version"])
        return v
    assert version("train-bfsp.yml") == version("research-loop.yml") == version("predict.yml") == "3.12"


def test_the_back_to_lay_strategy_bets_what_the_owner_set():
    """The owner, 25 Nov 2026 ("live, £2 a bet, £50 a day"; "Live on all four"; ledger football-b2l-live-1125): the
    back-to-lay strategy runs inside the football trader's one process (no second command on the live key), at GBP 2 a
    bet and GBP 50 of backs a day, every order fill-or-kill, real only when the trader runs live. The value bets keep
    their own GBP 20 a day (test_the_football_trader_bets_small_and_only_when_switched_on)."""
    src = (Path(__file__).resolve().parents[1] / "football" / "b2l_trader.py").read_text()
    assert "\nSTAKE = 2.0\n" in src and "\nDAY_CAP = 50.0\n" in src
    assert src.count('"FILL_OR_KILL"') == 1 and "min_fill=size" in src          # the lay here; the back is the trader's
    live = (Path(__file__).resolve().parents[1] / "football" / "live.py").read_text()
    assert "B2L(ex, store, mode, kill_switch(store))" in live                   # the trader's exchange and mode, its STOP
    text = (WORKFLOWS / "football-trade.yml").read_text()
    assert "b2l" not in text                                                    # no command of its own


def test_the_football_trader_ends_at_a_fixed_time_before_the_warehouse_fetch():
    """The trader ends at 04:50 UTC whatever time it starts, so the football runner is free for the warehouse fetch
    (05:12-05:36 UTC) every night; a fixed 23.5 hours from a late start ran over it (26 Nov 2026)."""
    wf = (ROOT / ".github" / "workflows" / "football-trade.yml").read_text()
    assert "--hours 23.5" not in wf
    assert '04:50" +%s)' in wf and '--hours "$HRS"' in wf
    fetch = (ROOT / ".github" / "workflows" / "football-warehouse.yml").read_text()
    assert "cron: '12 5 * * *'" in fetch


def test_the_back_to_lay_trader_skips_thin_books():
    """The owner, 26 Nov 2026: "Apply the thin books fix" (GBP 5,000 matched in the market at the back)."""
    src = (ROOT / "football" / "b2l_trader.py").read_text()
    assert "MIN_MARKET_MATCHED = 5000.0" in src and "if not mm >= MIN_MARKET_MATCHED:" in src


def test_the_back_to_lay_trader_backs_nothing_over_ten():
    """football-b2l-refine-1130 (30 Nov 2026): the live back is capped at a price of 10."""
    src = (ROOT / "football" / "b2l_trader.py").read_text()
    assert "MAX_BACK_PRICE = 10.0" in src and "if price > MAX_BACK_PRICE:" in src


def test_the_back_to_lay_trader_places_no_new_live_back():
    """The owner, 4 Dec 2026: "stop the trader" (football-b2l-busy-1202). No new live back; open backs are still laid."""
    src = (ROOT / "football" / "b2l_trader.py").read_text()
    assert "\nLIVE_NEW_BACKS = False\n" in src
    assert 'if self.mode == "live" and not LIVE_NEW_BACKS:' in src


def test_the_us_m2_read_never_runs_without_the_name_clash_split(monkeypatch):
    """Ledger us-bsp-m2-hrn-1202 (amendment, 4 Dec 2026): the one M2 read is run with --split-name-clashes. The
    workflow has no input for the flag, so it rides with hrn_years in the command; the schedule never scores M2;
    and us/model.py refuses --hrn-years without it before it reads anything."""
    import yaml as _yaml
    text = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "us-model.yml").read_text()
    wf = _yaml.safe_load(text)
    step = next(s for s in wf["jobs"]["model"]["steps"] if "us.model" in str(s.get("run", "")))
    calls = [ln for ln in step["run"].splitlines() if "python -m us.model" in ln]
    assert len(calls) == 1
    assert '${HRN_YEARS:+--hrn-years "$HRN_YEARS" --split-name-clashes}' in calls[0]
    assert calls[0].count("--hrn-years") == 1                     # no second way to pass it without the split
    assert step["env"]["HRN_YEARS"] == "${{ github.event_name == 'workflow_dispatch' && inputs.hrn_years || '' }}"
    assert wf[True]["workflow_dispatch"]["inputs"]["hrn_years"]["default"] == ""

    from us import model
    monkeypatch.setattr("sources.common.Store", lambda *a, **k: pytest.fail("the store was opened"))
    with pytest.raises(SystemExit, match="split-name-clashes"):
        model.main(["--targets", "no-such-file.parquet", "--hrn-years", "2025-2026"])


def test_no_literal_commission_in_the_us_package():
    """US review, 4 Dec 2026 (section 2 item 7): commission was 2% in some US scripts and 5% in others. The rate is
    us/config.py's alone (COMMISSION_US, the confirmed 2%, with COMMISSION_US_UNCONFIRMED, the earlier 5%, shown beside it); every other us/*.py file takes
    it from there. Read from the syntax tree, so a docstring or a comment that says 5% is not a hit: the numbers
    0.02, 0.05, 0.95 and 0.98 may not appear as code in us/*.py outside config.py, except as the value of one of the
    named constants below, none of which is a commission (the deflated Sharpe's 0.95 bar is research/overfit.py's,
    imported by us/gate.py as DSR_PASS)."""
    import ast
    banned = {0.02, 0.05, 0.95, 0.98}
    named = {("model.py", "THRESHOLDS")}          # the early trade's edge thresholds: 0, 5, 10 and 20%
    named |= {("benter.py", "HOLM_SECOND")}        # the Holm level of the two-block read (us-benter-hrn-psr-1205): a p-value
    named |= {("tom_early.py", "THRESHOLDS2")}     # us-tom-earlyprice-2-1210's price thresholds: 5% to 100% above the forecast
    hits = []
    for path in sorted((ROOT / "us").glob("*.py")):
        if path.name == "config.py":
            continue
        tree = ast.parse(path.read_text())
        allowed = set()
        for node in ast.walk(tree):
            targets = (node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign)
                       else [])
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            if names and all((path.name, n) in named or "DSR" in n for n in names):
                allowed |= {id(c) for c in ast.walk(node)}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, float) and node.value in banned
                    and id(node) not in allowed):
                hits.append(f"us/{path.name}:{node.lineno}: {node.value}")
    assert not hits, "a literal commission (or a bare 0.95) in us/: use us.config.COMMISSION_US: " + "; ".join(hits)
    from us import config
    assert config.COMMISSIONS_SHOWN == (config.COMMISSION_US, config.COMMISSION_US_UNCONFIRMED) == (0.02, 0.05)
    assert (ROOT / "us" / "gate.py").read_text().count("DSR_PASS = DSR_THRESHOLD") == 1


def test_the_us_lay_study_is_not_read_again_by_a_push():
    """us-lay-bsp-1204 is a registered read, run once (run 47308970259). A push that touches us/lay_study.py runs its
    tests; the study itself runs on a dispatch, or on a push whose commit message asks for it."""
    wf = yaml.safe_load((WORKFLOWS / "us-lay-study.yml").read_text())
    step = next(s for s in wf["jobs"]["study"]["steps"] if s.get("name") == "Study")
    assert "github.event_name != 'push'" in step["if"] and "[us-lay-run]" in step["if"]


def test_live_runner_jobs_run_only_on_the_uk_server():
    """The owner, 15 Dec 2026 ("cancel. Fix"): the live runner's label was the generic 'self-hosted' and a restart of
    the live trader ran on the US server. Every job on vars.BETFAIR_RUNNER first stops unless the runner is the UK
    server by name."""
    import yaml as _yaml
    seen = 0
    for p in sorted(WORKFLOWS.glob("*.yml")):
        wf = _yaml.safe_load(p.read_text())
        for name, job in (wf.get("jobs") or {}).items():
            if not str(job.get("runs-on", "")).startswith("${{ vars.BETFAIR_RUNNER"):
                continue
            seen += 1
            first = job["steps"][0]
            assert first["name"] == "On the UK server only", (p.name, name)
            assert first["env"]["UK_RUNNER"] == "${{ vars.BETFAIR_RUNNER_NAME || 'ashcroft' }}", (p.name, name)
            assert '[ "$RUNNER_NAME" != "$UK_RUNNER" ]' in first["run"] and "exit 1" in first["run"], (p.name, name)
    assert seen >= 8


def test_the_hedge_check_only_reads_and_stays_off_the_live_runner():
    """The owner, 15 Dec 2026 ("Check all bets have equivalent SP lay"): read-only, on the UK server behind its guard."""
    import yaml as _yaml
    wf = _yaml.safe_load((WORKFLOWS / "horse-hedge-check.yml").read_text())
    assert set(wf.get("on", wf.get(True))) == {"workflow_dispatch"}
    job = wf["jobs"]["check"]
    assert job["steps"][0]["name"] == "On the UK server only"
    text = (WORKFLOWS / "horse-hedge-check.yml").read_text()
    assert "BETFAIR_LIVE_APP_KEY" not in text and "TRADING_LIVE" not in text
    src = (ROOT / "research" / "horse_hedge_check.py").read_text()
    for call in ("placeOrders", "cancelOrders", "replaceOrders", "updateOrders"):
        assert call not in src
    assert "BetfairData" in src


def test_a_session_on_the_wrong_runner_is_asked_for_again_and_nothing_else():
    """The owner, 17 Dec 2026 (the review's first-hour-uptime): the 05:15 schedule landed on the US server on 16 and
    17 Dec. The retry job only dispatches the same workflow again, capped, and only after the guard stopped the job."""
    import yaml as _yaml
    wf = _yaml.safe_load((WORKFLOWS / "live-trade.yml").read_text())
    live, retry = wf["jobs"]["live"], wf["jobs"]["retry"]
    assert live["outputs"]["wrong_runner"] == "${{ steps.uk.outputs.wrong_runner }}"
    assert live["steps"][0]["id"] == "uk" and 'wrong_runner=true' in live["steps"][0]["run"]
    assert retry["needs"] == "live" and retry["if"] == "always() && needs.live.outputs.wrong_runner == 'true'"
    assert retry["runs-on"] == "ubuntu-latest" and retry["permissions"] == {"actions": "write"}
    assert len(retry["steps"]) == 1
    run = retry["steps"][0]["run"]
    assert '"$ATTEMPT" -ge 8' in run and "actions/workflows/live-trade.yml/dispatches" in run
    env = retry["steps"][0]["env"]
    assert not any("secrets." in str(v) for v in env.values())          # no key reaches GitHub's runner
    assert "auto_trade" not in run and "TRADING_LIVE" not in run


def test_every_timeout_in_a_workflow_is_one_number_and_one_unit():
    """GNU timeout takes '930m' but refuses '15h30m' (exit 125 before the command starts): the US paper watch did not
    run on 17 Dec 2026 (us-tom-paper.yml, run 50069202505) for that reason. Literal durations only: a computed one
    ($((...)), "${LIMIT}m") is not read here."""
    import glob
    import re
    bad = []
    for f in sorted(glob.glob(".github/workflows/*.yml")):
        for n, ln in enumerate(open(f, encoding="utf-8"), 1):
            if ln.lstrip().startswith("#"):
                continue
            for m in re.finditer(r"(?<![\w-])timeout\s+(\d\S*)\s", ln):
                if not re.fullmatch(r"\d+(\.\d+)?[smhd]?", m.group(1)):
                    bad.append(f"{f}:{n}: timeout {m.group(1)}")
    assert not bad, bad



def test_the_recorder_and_the_price_files_are_asked_for_again_off_the_wrong_runner():
    """The recorder's first retry (PR 713) was removed on 18 Dec 2026: nine tries by day all went to the US server, the
    UK one being the trader's. From 26 Dec its run on a live day is at 21:31 UTC, when the UK server is free, and it is
    asked for again as live-trade.yml's session is; so are the price files, whose nights of 17, 24 and 25 Dec were lost."""
    import yaml as _yaml
    for name, main, cap in (("live-record.yml", "record", 8), ("betfair-prices.yml", "archive", 5)):
        wf = _yaml.safe_load((WORKFLOWS / name).read_text())
        assert set(wf["jobs"]) == {main, "retry"}
        job, retry = wf["jobs"][main], wf["jobs"]["retry"]
        assert job["outputs"]["wrong_runner"] == "${{ steps.uk.outputs.wrong_runner }}"
        assert job["steps"][0]["id"] == "uk" and "wrong_runner=true" in job["steps"][0]["run"]
        assert retry["needs"] == main and retry["if"] == f"always() && needs.{main}.outputs.wrong_runner == 'true'"
        assert retry["runs-on"] == "ubuntu-latest" and retry["permissions"] == {"actions": "write"}
        run, env = retry["steps"][0]["run"], retry["steps"][0]["env"]
        assert len(retry["steps"]) == 1 and f'"$ATTEMPT" -ge {cap}' in run and f"actions/workflows/{name}/dispatches" in run
        assert not any("secrets." in str(v) for v in env.values())

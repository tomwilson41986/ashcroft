"""us/stream_record.py: the US WIN and PLACE markets on the Exchange Stream, read-only, every change, the US night.

Format fixtures only (market ids, times and names written for the code); no figure here is data."""
import json
from datetime import date, datetime, timedelta, timezone

import logging

from greyhound import stream_record as sr
from research import horse_stream_record as hs
from us import stream_record as us

T0 = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)


def test_the_us_night_runs_from_the_afternoon_to_the_next_morning():
    start, end = us.window(date(2026, 12, 2))
    assert start == datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)          # GMT in December
    assert end == datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc)
    assert us.stop_at(date(2026, 12, 2), "04:45") == datetime(2026, 12, 3, 4, 45, tzinfo=timezone.utc)
    assert us.stop_at(date(2026, 12, 2), "23:30") == datetime(2026, 12, 2, 23, 30, tzinfo=timezone.utc)
    s, e = us.window(date(2026, 7, 4))                                        # summer time: an hour earlier in UTC
    assert (s.hour, e.hour) == (13, 5)


def test_the_catalogue_keeps_what_a_pick_needs_to_find_its_runner():
    got = us.catalogue_record([{"marketId": "1.9", "marketStartTime": "2026-12-02T18:00:00.000Z", "marketName": "R1 6f Clm",
                                "description": {"marketType": "WIN"}, "event": {"venue": "Fixture Park", "countryCode": "US"},
                                "runners": [{"selectionId": 7, "runnerName": "Fixture Horse", "sortPriority": 1,
                                             "metadata": {"CLOTH_NUMBER": "3", "JOCKEY_NAME": "A Rider"}}]}])
    assert got[0]["type"] == "WIN" and got[0]["venue"] == "Fixture Park"
    assert got[0]["runners"][0] == {"selection_id": 7, "name": "Fixture Horse", "cloth": "3", "stall": None,
                                    "jockey": "A Rider", "trainer": None, "sort": 1}


def test_it_subscribes_every_change_and_never_to_orders(tmp_path):
    class Clock:
        t = T0

        def __call__(self):
            return self.t

    clock, conns, puts = Clock(), [], {}

    class Conn:
        def __init__(self):
            self.sent, self.q = [], [json.dumps({"op": "connection"})]

        def send(self, msg):
            self.sent.append(msg)
            if msg["op"] == "authentication":
                self.q.append(json.dumps({"op": "status", "statusCode": "SUCCESS"}))

        def line(self):
            clock.t += timedelta(seconds=30)
            return self.q.pop(0) if self.q else json.dumps({"op": "mcm", "ct": "HEARTBEAT"})

        def close(self):
            pass

    def connect():
        conns.append(Conn())
        return conns[-1]

    w = sr.Writer(date(2026, 12, 2), put=lambda k, b: puts.update({k: b}), root=tmp_path, clock=lambda: 0.0,
                  prefix=us.PREFIX, keep_local=False)
    cat = [{"marketId": "1.1", "marketStartTime": (T0 + timedelta(hours=1)).isoformat()}]
    tape = us.Tape(w)
    sr.run(date(2026, 12, 2), T0 + timedelta(minutes=3), lambda: ("KEY", "TOKEN"), lambda: cat, connect, tape,
           now=clock, sleep=lambda s: None, pick=tape.pick, subscribe=tape.subscribe)
    sub = [m for m in conns[0].sent if m["op"] == "marketSubscription"][0]
    assert sub["conflateMs"] == 0 and sub["marketFilter"] == {"marketIds": ["1.1"]}
    assert not any(m["op"] == "orderSubscription" for c in conns for m in c.sent)
    assert list(puts) == ["betfair_stream/us/2026-12-02/part-000.jsonl.gz"]


def test_nothing_in_it_can_place_an_order():
    text = open(us.__file__).read()
    for word in ("placeOrders", "cancelOrders", "orderSubscription", "auto_trade", "trading.orders"):
        assert word not in text


def test_the_us_recorder_runs_only_on_its_own_runner():
    import yaml
    from pathlib import Path
    wf = yaml.safe_load((Path(__file__).resolve().parents[1] / ".github/workflows/us-stream.yml").read_text())
    job = wf["jobs"]["record"]
    assert job["runs-on"] == "${{ vars.US_RUNNER || 'us' }}" and "if" not in job
    assert job["steps"][0]["name"] == "Not on another job's runner"
    assert "vars.BETFAIR_RUNNER" in job["steps"][0]["env"]["OTHERS"]


# --- the review of 4 Dec 2026, items 9 and 10: the recorder keeps the tape -------------------------------------------

def mcm(n, **kw):
    return json.dumps({"op": "mcm", "id": n, **kw})


def defn(status="OPEN", runners=None, market_type="WIN"):
    return {"status": status, "marketType": market_type, "runners": runners or [{"id": 1, "status": "ACTIVE"}]}


CLOSED = defn("CLOSED", [{"id": 1, "status": "WINNER", "bsp": 3.2}, {"id": 2, "status": "LOSER", "bsp": 1.6}])


class Sink:
    """A writer that keeps the lines in memory (the fixture for greyhound.stream_record.Writer)."""

    def __init__(self):
        self.got, self.uploaded = [], []

    @property
    def lines(self):
        return len(self.got)

    def write(self, received, line):
        self.got.append((received, line))

    def maybe_roll(self, force=False):
        pass


def test_a_race_off_late_stays_subscribed_until_it_is_closed_or_45_minutes_past_its_off():
    """The horse recorder's rule drops a market 15 minutes after its scheduled off; a US race that goes off 20
    minutes late then loses its in-running tape, its BSP and its result. The US rule keeps it."""
    tape = us.Tape(Sink())
    offs = {"1.late": T0, "1.next": T0 + timedelta(minutes=30)}
    at = T0 + timedelta(minutes=20)
    assert hs.not_yet_off(offs, at) == ["1.next"]                     # today's rule: the late race is gone
    assert tape.pick(offs, at) == ["1.late", "1.next"]                # kept, and nearest its off first
    assert tape.pick(offs, T0 + timedelta(minutes=45)) == ["1.late", "1.next"]
    assert tape.pick(offs, T0 + timedelta(minutes=45, seconds=1)) == ["1.next"]      # 45 minutes: let go
    # closed sooner: dropped at once, and only once the CLOSED definition (the BSP and the result) is on the tape
    tape.write(at, mcm(1, mc=[{"id": "1.late", "marketDefinition": defn("SUSPENDED")}]))
    assert tape.pick(offs, at) == ["1.late", "1.next"]
    tape.write(at, mcm(1, mc=[{"id": "1.late", "marketDefinition": CLOSED}]))
    assert tape.pick(offs, at) == ["1.next"]
    assert tape.writer.lines == 2                                     # every line still reaches the writer


def test_markets_over_the_subscription_limit_are_logged_not_dropped_in_silence(caplog):
    tape = us.Tape(Sink(), max_markets=3)
    offs = {f"1.{i}": T0 + timedelta(minutes=10 * i) for i in range(5)}
    with caplog.at_level(logging.WARNING, logger="us.stream_record"):
        assert tape.pick(offs, T0) == ["1.0", "1.1", "1.2"]           # the nearest three
        tape.pick(offs, T0)                                           # the same two wait: said once
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "2 markets over the subscription limit of 3" in said[0] and "1.3" in said[0]
    assert tape.left_out == ["1.3", "1.4"] and tape.status_extra()["left_out"] == 2
    tape.write(T0, mcm(1, mc=[{"id": "1.0", "marketDefinition": CLOSED}]))
    assert tape.pick(offs, T0) == ["1.1", "1.2", "1.3"]               # a closed market makes room
    assert tape.status_extra()["left_out_ever"] == 2 and tape.completeness()["left_out_ids"] == ["1.3", "1.4"]
    assert us.MAX_MARKETS == sr.MAX_MARKETS == 190


def _night(script, until_minutes=4, cat=None, **tape_kw):
    """greyhound.stream_record.run against scripted connections: ``script[i]`` is what connection i sends after the
    authentication reply (a line, or an exception to drop the connection). Each line takes 5 seconds."""
    class Clock:
        t = T0

        def __call__(self):
            return self.t

    clock, conns = Clock(), []

    class Conn:
        def __init__(self, lines):
            self.sent, self.q = [], [json.dumps({"op": "connection", "connectionId": f"fixture-{len(conns)}"})] + list(lines)

        def send(self, msg):
            self.sent.append(msg)
            if msg["op"] == "authentication":
                self.q.insert(0, json.dumps({"op": "status", "id": msg["id"], "statusCode": "SUCCESS"}))

        def line(self):
            clock.t += timedelta(seconds=5)
            nxt = self.q.pop(0) if self.q else mcm(self.sent[-1]["id"], ct="HEARTBEAT", clk="hb")
            if isinstance(nxt, Exception):
                raise nxt
            return nxt(self) if callable(nxt) else nxt

        def close(self):
            pass

    def connect():
        conns.append(Conn(script[len(conns)] if len(conns) < len(script) else []))
        return conns[-1]

    tape = us.Tape(Sink(), **tape_kw)
    cat = cat or [{"marketId": "1.1", "marketStartTime": (T0 + timedelta(hours=1)).isoformat()}]
    out = sr.run(date(2026, 12, 2), T0 + timedelta(minutes=until_minutes), lambda: ("KEY", "TOKEN"),
                 lambda: cat if not callable(cat) else cat(clock.t), connect, tape, now=clock, sleep=lambda s: None,
                 pick=tape.pick, subscribe=tape.subscribe)
    subs = [[m for m in c.sent if m["op"] == "marketSubscription"] for c in conns]
    return tape, subs, out


def test_a_dropped_connection_resumes_from_the_stored_clk():
    image = lambda c: mcm(c.sent[-1]["id"], ct="SUB_IMAGE", initialClk="INIT-A", clk="A1",          # noqa: E731
                          mc=[{"id": "1.1", "img": True, "marketDefinition": defn()}])
    delta = lambda c: mcm(c.sent[-1]["id"], clk="A2", mc=[{"id": "1.1", "rc": []}])                 # noqa: E731
    tape, subs, out = _night([[image, delta, ConnectionError("fixture: the stream closed the connection")], []])
    assert "initialClk" not in subs[0][0] and "clk" not in subs[0][0]            # the first subscription: an image
    assert subs[1][0]["initialClk"] == "INIT-A" and subs[1][0]["clk"] == "A2"    # the reconnect: resumed
    assert subs[1][0]["marketFilter"] == subs[0][0]["marketFilter"] and subs[1][0]["conflateMs"] == 0
    assert tape.resumes == 1 and tape.resumes_failed == 0 and out["connects"] == 2
    assert tape.clk == "hb"                                                      # and the clk keeps moving after it
    gaps = tape.completeness()["reconnect_gaps"]
    assert gaps["count"] == 1 and gaps["gaps"][0]["seconds"] == 5.0 and gaps["gaps"][0]["markets_open"] == 1
    assert not any(m["op"] == "orderSubscription" for s in subs for m in s)


def test_no_resume_when_it_is_turned_off_or_the_markets_have_changed():
    image = lambda c: mcm(c.sent[-1]["id"], ct="SUB_IMAGE", initialClk="INIT-A", clk="A1",          # noqa: E731
                          mc=[{"id": "1.1", "img": True, "marketDefinition": defn()}])
    drop = ConnectionError("fixture")
    _, subs, _ = _night([[image, drop], []], resume=False)
    assert "clk" not in subs[1][0]
    closing = lambda c: mcm(c.sent[-1]["id"], clk="A2", mc=[{"id": "1.1", "marketDefinition": CLOSED}])   # noqa: E731
    cat = [{"marketId": "1.1", "marketStartTime": (T0 + timedelta(hours=1)).isoformat()},
           {"marketId": "1.2", "marketStartTime": (T0 + timedelta(hours=2)).isoformat()}]
    tape, subs, _ = _night([[image, closing, drop], []], cat=cat)
    assert subs[0][0]["marketFilter"] == {"marketIds": ["1.1", "1.2"]}
    assert subs[1][0]["marketFilter"] == {"marketIds": ["1.2"]} and "clk" not in subs[1][0]   # a new set: a new image
    assert tape.resumes == 0


def test_a_refused_resume_falls_back_to_a_full_image():
    image = lambda c: mcm(c.sent[-1]["id"], ct="SUB_IMAGE", initialClk="INIT-A", clk="A1",          # noqa: E731
                          mc=[{"id": "1.1", "img": True, "marketDefinition": defn()}])
    refused = lambda c: json.dumps({"op": "status", "id": c.sent[-1]["id"], "statusCode": "FAILURE",   # noqa: E731
                                    "errorCode": "INVALID_CLOCK"})
    drop = ConnectionError("fixture")
    tape, subs, _ = _night([[image, drop], [refused], []])
    assert subs[1][0]["clk"] == "A1" and "clk" not in subs[2][0] and "initialClk" not in subs[2][0]
    assert tape.resumes == 1 and tape.resumes_failed == 1
    # a resumed connection that dies before any market message answers it: the same fallback
    tape, subs, _ = _night([[image, drop], [drop], []])
    assert subs[1][0]["clk"] == "A1" and "clk" not in subs[2][0] and tape.resumes_failed == 1


def test_a_line_that_cannot_be_read_is_still_written():
    tape = us.Tape(Sink())
    tape.write(T0, "not json")
    tape.write(T0, json.dumps(["a", "list"]))
    assert tape.lines == 2 and tape.unread == 2 and tape.status_extra()["lines_unread"] == 2


def test_the_completeness_line_counts_closed_markets_with_a_bsp_and_a_winner():
    tape = us.Tape(Sink())
    tape.subscribe(["1.1", "1.2", "1.3", "1.4", "1.5"], 7)
    tape.write(T0, mcm(7, mc=[
        {"id": "1.1", "marketDefinition": CLOSED},
        {"id": "1.2", "marketDefinition": defn("SUSPENDED")},                                  # never closed on tape
        {"id": "1.3", "marketDefinition": defn("CLOSED", [{"id": 1, "status": "REMOVED"}])},   # void: no winner
        {"id": "1.4", "marketDefinition": defn("CLOSED", [{"id": 1, "status": "WINNER"},       # settled, no BSP
                                                          {"id": 2, "status": "LOSER"}], "PLACE")}]))
    c = tape.completeness(catalogue_ids=["1.1", "1.2", "1.3", "1.4", "1.5", "1.6"])
    assert c["subscribed"] == 5 and c["markets_on_tape"] == 4 and c["complete"] == 1 and c["share_complete"] == 0.25
    assert c["not_closed_ids"] == ["1.2"] and c["closed_no_winner_ids"] == ["1.3"] and c["closed_no_bsp_ids"] == ["1.4"]
    assert c["settled_runners_no_bsp"] == 2 and c["subscribed_never_on_tape_ids"] == ["1.5"]
    assert c["by_type"] == {"WIN": {"markets": 3, "complete": 1, "share": 0.3333},
                            "PLACE": {"markets": 1, "complete": 0, "share": 0.0}}
    assert c["catalogue_markets"] == 6 and c["catalogue_never_on_tape"] == 2
    assert c["share_of_catalogue_complete"] == 0.1667 and c["reconnect_gaps"]["count"] == 0
    assert us.completeness({}, [])["share_complete"] is None         # nothing recorded: no share, never a made-up one
    json.dumps(c)


def test_a_second_run_on_the_day_never_writes_over_the_first_runs_parts():
    keys = ["betfair_stream/us/2026-12-02/part-000.jsonl.gz", "betfair_stream/us/2026-12-02/part-017.jsonl.gz",
            "betfair_stream/us/2026-12-02/catalogue.json", "betfair_stream/us/2026-12-02/completeness-134700.json"]
    assert us.next_part(keys) == 18 and us.next_part([]) == 0 and us.next_part(keys, local=30) == 30
    assert us.next_part(["betfair_stream/us/2026-12-02/part-1000.jsonl.gz"]) == 1001


def test_a_missing_or_stale_status_file_is_a_problem():
    until = datetime(2026, 12, 3, 4, 45, tzinfo=timezone.utc)
    ok = {"time_utc": "2026-12-03T04:45:02Z", "markets": 180, "lines": 5000}
    assert us.status_problem(ok, until, until + timedelta(minutes=1)) is None
    assert "no status file" in us.status_problem(None, until, until)
    stopped = {**ok, "time_utc": "2026-12-02T22:10:00Z"}                       # the recorder stopped mid-evening
    assert "stale" in us.status_problem(stopped, until, until + timedelta(minutes=1))
    # still running, before --until: measured against now
    assert us.status_problem(stopped, until, datetime(2026, 12, 2, 22, 12, tzinfo=timezone.utc)) is None
    assert "stale" in us.status_problem(stopped, until, datetime(2026, 12, 2, 22, 30, tzinfo=timezone.utc))
    assert "no line recorded" in us.status_problem({**ok, "lines": 0}, until, until)
    assert us.status_problem({"time_utc": "2026-12-03T04:45:02Z", "markets": 0, "lines": 0}, until, until) is None
    assert "no time" in us.status_problem({"lines": 5}, until, until)


def test_a_fresh_status_file_with_no_market_data_is_a_problem():
    """A night can end with a fresh status file, lines above zero and exit status 0, and no market recorded: the
    connection loop writes the connection message and the authentication reply before it checks the reply."""
    until = datetime(2026, 12, 3, 4, 45, tzinfo=timezone.utc)
    ok = {"time_utc": "2026-12-03T04:45:02Z", "markets": 150, "lines": 5000, "connects": 4, "auth_failures": 1,
          "errors": 3, "last_error": "timed out", "subscribed": 12, "markets_on_tape": 148}
    assert us.status_problem(ok, until, until) is None
    # one expired session cured by a new login, then a clean night: not a problem
    assert us.status_problem({**ok, "connects": 2, "auth_failures": 1}, until, until) is None
    why = us.status_problem({**ok, "connects": 40, "auth_failures": 40, "lines": 80, "subscribed": 0,
                             "markets_on_tape": 0, "last_error": "authentication: INVALID_SESSION_INFORMATION None"},
                            until, until)
    assert "refused the authentication on 40 of 40" in why and "INVALID_SESSION_INFORMATION" in why
    assert "no subscription" in us.status_problem({**ok, "subscribed": 0, "markets_on_tape": 0}, until, until)
    assert "0 of 150 catalogue markets" in us.status_problem({**ok, "markets_on_tape": 0}, until, until)
    assert "60 of 150 catalogue markets" in us.status_problem({**ok, "markets_on_tape": 60}, until, until)
    assert us.status_problem({**ok, "markets_on_tape": 75}, until, until) is None           # the floor is a half
    # the catalogue call failed all night: no market, no line, errors
    why = us.status_problem({"time_utc": ok["time_utc"], "markets": 0, "lines": 0, "errors": 55,
                             "last_error": "listMarketCatalogue: 503"}, until, until)
    assert "catalogue was never read" in why and "503" in why
    # no US racing that night: no market and no error
    assert us.status_problem({"time_utc": ok["time_utc"], "markets": 0, "lines": 0, "errors": 0}, until, until) is None
    # a status written before these fields existed is judged on what it carries
    assert us.status_problem({"time_utc": ok["time_utc"], "markets": 150, "lines": 5000}, until, until) is None


def _auth_night(tmp_path, refuse, token="TOKEN"):
    """The connection loop on a scripted connection (a fixture): ``refuse(session)`` says whether the stream refuses
    the authentication. Returns the last status written, the tape and the logins made."""
    class Clock:
        t = T0

        def __call__(self):
            return self.t

    clock, statuses = Clock(), []

    class Client:
        app_key, session_token, logins = "KEY", token, 0

    class Data:
        client = Client()

        def login(self):
            self.client.logins += 1
            self.client.session_token = f"NEW{self.client.logins}"

    class Conn:
        def __init__(self):
            self.q = [json.dumps({"op": "connection", "connectionId": "fixture"})]

        def send(self, msg):
            if msg["op"] == "authentication":
                bad = refuse(msg["session"])
                self.q.append(json.dumps({"op": "status", "id": msg["id"], "statusCode": "FAILURE" if bad else "SUCCESS",
                                          **({"errorCode": "INVALID_SESSION_INFORMATION"} if bad else {})}))
            elif msg["op"] == "marketSubscription":
                self.q.append(json.dumps({"op": "mcm", "id": msg["id"], "ct": "SUB_IMAGE", "initialClk": "i", "clk": "c",
                                          "mc": [{"id": "1.1", "img": True, "marketDefinition": {
                                              "status": "OPEN", "marketType": "WIN", "runners": []}}]}))

        def line(self):
            clock.t += timedelta(seconds=10)
            return self.q.pop(0) if self.q else json.dumps({"op": "mcm", "ct": "HEARTBEAT"})

        def close(self):
            pass

    w = sr.Writer(date(2026, 12, 2), put=lambda k, b: None, root=tmp_path, clock=lambda: 0.0, prefix=us.PREFIX,
                  keep_local=False)
    cat = [{"marketId": "1.1", "marketStartTime": (T0 + timedelta(hours=1)).isoformat()}]
    tape, data = us.Tape(w), Data()
    mono = lambda: (clock.t - T0).total_seconds()                              # noqa: E731
    until = T0 + timedelta(minutes=15)
    sr.run(date(2026, 12, 2), until, us.credentials_from(data, tape, clock=mono), lambda: cat, Conn, tape, now=clock,
           sleep=lambda s: None, status=lambda b: statuses.append({**b, **tape.status_extra()}), pick=tape.pick,
           subscribe=tape.subscribe)
    return statuses[-1], tape, data.client, until


def test_a_night_of_refused_authentications_does_not_finish_green(tmp_path):
    """The recorder exits 0 with a fresh status file and lines above zero; the status check must still fail."""
    st, tape, client, until = _auth_night(tmp_path, refuse=lambda session: True)
    assert st["connects"] == st["auth_failures"] > 3 and st["lines"] == 2 * st["connects"]
    assert st["subscribed"] == 0 and st["markets"] == 1 and st["markets_on_tape"] == 0
    assert tape.auth_failures == st["auth_failures"]
    why = us.status_problem(st, until, until + timedelta(seconds=30))
    assert why and "refused the authentication" in why
    # a refusal that a new login does not cure: one login every RELOGIN_SECONDS, not one every connection
    assert 1 <= client.logins <= 15 * 60 / us.RELOGIN_SECONDS + 1 < st["connects"]


def test_an_expired_session_is_replaced_after_the_stream_refuses_it(tmp_path):
    st, tape, client, until = _auth_night(tmp_path, refuse=lambda session: session == "TOKEN")
    assert client.logins == 1 and st["auth_failures"] == 1 and st["connects"] == 2
    assert st["subscribed"] == 1 and st["markets_on_tape"] == 1 and not tape.auth_refused
    assert us.status_problem(st, until, until + timedelta(seconds=30)) is None


def test_no_token_logs_in_as_before():
    class Client:
        app_key, session_token = "KEY", ""

    class Data:
        client, logins = Client(), 0

        def login(self):
            self.logins += 1
            self.client.session_token = "T"

    class T:
        auth_refused = False

    d = Data()
    cred = us.credentials_from(d, T(), clock=lambda: 0.0)
    assert cred() == ("KEY", "T") and cred() == ("KEY", "T") and d.logins == 1


def test_the_night_fails_when_the_recorder_stopped_early_and_tests_run_first():
    import yaml
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / ".github/workflows/us-stream.yml").read_text()
    steps = yaml.safe_load(text)["jobs"]["record"]["steps"]
    names = [s.get("name") for s in steps]
    assert names.index("Tests (the US recorder, bettor and picks)") < names.index("Record (read-only)")
    assert "tests/test_us_stream_record.py" in steps[names.index("Tests (the US recorder, bettor and picks)")]["run"]
    run = steps[names.index("Record (read-only)")]["run"]
    assert 'wait "$STREAM" || true' not in run                                 # the recorder's exit is not swallowed
    assert 'wait "$STREAM" || RC=$?' in run and "--check-status" in run and 'exit "$FAIL"' in run
    # the bettor's three calls, as they were
    for call in ('python -m us.bettor --settle --date "$YDAY" || echo "::warning::yesterday\'s US bets not settled"',
                 'python -m us.bettor --trade --live --until "$UNTIL" || echo "::warning::the US bettor stopped"',
                 'python -m us.bettor --trade --until "$UNTIL" || echo "::warning::the US bettor (paper) stopped"'):
        assert call in run
    assert run.index("us.stream_record --until") < run.index("us.bettor --settle") < run.index('wait "$STREAM"')

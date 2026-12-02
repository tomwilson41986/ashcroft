"""us/stream_record.py: the US WIN and PLACE markets on the Exchange Stream, read-only, every change, the US night.

Format fixtures only (market ids, times and names written for the code); no figure here is data."""
import json
from datetime import date, datetime, timedelta, timezone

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
    sr.run(date(2026, 12, 2), T0 + timedelta(minutes=3), lambda: ("KEY", "TOKEN"), lambda: cat, connect, w,
           now=clock, sleep=lambda s: None, pick=hs.not_yet_off, subscribe=hs.subscription(us.CONFLATE_MS))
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
    assert job["runs-on"] == "${{ vars.US_RUNNER }}" and job["if"] == "vars.US_RUNNER != ''"
    assert job["steps"][0]["name"] == "Not on another job's runner"
    assert "vars.BETFAIR_RUNNER" in job["steps"][0]["env"]["OTHERS"]

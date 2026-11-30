"""The line-up trader's paper test and the Sportmonks line-up watch, on synthetic replies (no figure here is a
reported one)."""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from football import lineup_watch as lw
from research.open_close import football_lineup_trial as lt

KO = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)


def xi(team, base, n=11):
    return [{"type_id": 11, "team_id": team, "player_id": base + i, "player_name": f"Ann P{base + i}",
             "jersey_number": i + 1} for i in range(n)]


class Store:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v


def test_the_watch_keeps_a_record_only_when_the_eleven_or_the_flag_changes():
    clock = {"t": KO - timedelta(minutes=100)}

    def get(url, params):
        if "/fixtures/date/" in url:
            return {"data": [{"id": 7, "starting_at_timestamp": int(KO.timestamp()), "league": {"name": "L"},
                              "participants": [{"id": 1, "name": "A", "meta": {"location": "home"}},
                                               {"id": 2, "name": "B", "meta": {"location": "away"}}]}]}
        m = (KO - clock["t"]).total_seconds() / 60
        home = xi(1, 0) if m > 60 else xi(1, 0, 10) + [{"type_id": 11, "team_id": 1, "player_id": 99,
                                                          "player_name": "Zed Q"}]
        return {"data": [{"id": 7, "lineups": home + xi(2, 100),
                          "metadata": [{"type": {"code": "lineup-confirmed"}, "values": {"confirmed": m <= 60}}]}]}
    w = lw.Watch(get, Store(), now=lambda: clock["t"])
    w.discover("2026-12-05")
    for _ in range(50):
        w.poll()
        clock["t"] += timedelta(minutes=1)
    assert [r["confirmed"] for r in w.records] == [False, True]
    assert w.records[1]["minutes_before_ko"] == 60.0
    w.save("2026-12-05")
    assert gzip.decompress(w.store.d["sportmonks/lineup_watch/2026-12-05.jsonl.gz"]).decode().count("\n") == 2


def test_names_match_across_the_two_feeds():
    assert lt.name_keys("Bruno Fernandes") == ("b", "fernandes") == lt.name_keys("B. Fernandes")
    assert lt.name_keys("Rodri") == ("", "rodri")
    squad = pd.DataFrame({"apif_player_id": [10, 11, 12], "player": ["B. Fernandes", "L. Shaw", "Rodri"]})
    got = lt.map_players([{"player_id": 1, "name": "Bruno Fernandes"}, {"player_id": 2, "name": "Luke Shaw"},
                          {"player_id": 3, "name": "Rodrigo Hernández"}, {"player_id": 4, "name": "Nobody Known"}], squad)
    assert got == {1: 10, 2: 11}


def test_the_confirmed_match_takes_the_last_predicted_eleven_before_the_flag():
    rec = pd.DataFrame([
        {"fixture_id": 7, "kickoff": 1, "league": "L", "home": "A", "away": "B", "home_id": 1, "away_id": 2,
         "polled_utc": "2026-12-05T12:00:00+00:00", "minutes_before_ko": 180.0, "confirmed": False,
         "starters": [{"team_id": 1, "player_id": i} for i in range(11)] + [{"team_id": 2, "player_id": 100 + i}
                                                                             for i in range(11)]},
        {"fixture_id": 7, "kickoff": 1, "league": "L", "home": "A", "away": "B", "home_id": 1, "away_id": 2,
         "polled_utc": "2026-12-05T13:55:00+00:00", "minutes_before_ko": 65.0, "confirmed": True,
         "starters": [{"team_id": 1, "player_id": i} for i in range(1, 12)] + [{"team_id": 2, "player_id": 100 + i}
                                                                                for i in range(11)]}])
    m = lt.confirmed_matches(rec)
    assert len(m) == 1 and m[0]["confirmed_min"] == 65.0 and len(m[0]["predicted_xi"]) == 22
    assert {p["player_id"] for p in m[0]["confirmed_xi"]} - {p["player_id"] for p in m[0]["predicted_xi"]} == {11}


def test_the_trade_backs_the_favoured_side_and_greens_at_the_close():
    d = pd.DataFrame({"surprise": [0.25, -0.3, 0.05], "back_h": [2.0, 2.0, 2.0], "back_a": [4.0, 4.0, 4.0],
                      "lay_close_h": [1.9, 2.0, 2.0], "lay_close_a": [4.0, 4.4, 4.0], "day": ["d1", "d1", "d1"]})
    t = lt.trade_returns(d, 0.2)
    assert list(t["side"]) == ["home", "away"]
    assert round(t["ret"].iloc[0], 6) == round((2.0 / 1.9 - 1) * 0.98, 6) and round(t["ret"].iloc[1], 6) == round(4.0 / 4.4 - 1, 6)


def test_nothing_is_read_before_the_start():
    from datetime import date
    assert lt.run(Store(), today=date(2026, 11, 30))["status"] == "not started"

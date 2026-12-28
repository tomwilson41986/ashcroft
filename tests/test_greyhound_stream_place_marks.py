"""research/greyhound/stream_place_marks.py: the price standing at a mark is the last traded before it; the race key
is the UK date and off time; a race key two place markets share is dropped by sp_lay_place_short."""
import bz2
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from research.greyhound import sp_lay_place_short as ps
from research.greyhound import stream_place_marks as sm

OFF = datetime(2026, 6, 1, 18, 0, tzinfo=timezone.utc)                # 19:00 in London (BST)


def _msg(at, rc=None, defn=None):
    mc = {"id": "1.1"}
    if rc:
        mc["rc"] = rc
    if defn:
        mc["marketDefinition"] = defn
    return json.dumps({"pt": int(at.timestamp() * 1000), "mc": [mc]})


def _file():
    d = {"marketType": "PLACE", "countryCode": "GB", "venue": "Romford", "marketTime": OFF.isoformat().replace("+00:00", "Z"),
         "numberOfWinners": 2, "inPlay": False,
         "runners": [{"id": 11, "name": "1. Alpha", "status": "WINNER", "bsp": 1.3},
                     {"id": 22, "name": "2. Beta", "status": "LOSER", "bsp": 4.0}]}
    lines = [_msg(OFF - timedelta(minutes=20), defn=d),
             _msg(OFF - timedelta(minutes=12), rc=[{"id": 11, "ltp": 1.6}, {"id": 22, "ltp": 3.0}]),
             _msg(OFF - timedelta(minutes=10), rc=[{"id": 11, "ltp": 1.4}]),     # at the mark: after its snapshot
             _msg(OFF - timedelta(minutes=2), rc=[{"id": 11, "ltp": 1.35}]),
             _msg(OFF + timedelta(seconds=5), defn={**d, "inPlay": True}),
             _msg(OFF + timedelta(seconds=20), rc=[{"id": 11, "ltp": 1.01}])]
    return bz2.compress("\n".join(lines).encode())


def test_marks_are_the_last_trade_before():
    r = {x["selection_id"]: x for x in sm.parse(_file())}
    assert r[11]["ltp_t_15"] is None
    assert r[11]["ltp_t_10"] == 1.6 and r[22]["ltp_t_10"] == 3.0
    assert r[11]["ltp_t_5"] == 1.4 and r[11]["ltp_t_1"] == 1.35
    assert r[11]["ltp_close"] == 1.35                                   # in-play trades are not the close


def test_key_is_uk_local():
    k = sm.keyed(pd.DataFrame(sm.parse(_file())))
    assert k.race_date.iloc[0] == "2026-06-01" and k.race_time.iloc[0] == "19:00"
    assert sorted(k.trap.tolist()) == [1, 2]


def _picks():
    return pd.DataFrame({"day": ["2026-06-01"] * 2, "race_id": [7, 7], "race_date": ["2026-06-01"] * 2,
                         "race_time": ["19:00", "19:00"], "track": ["Romford"] * 2, "trap": [1, 2],
                         "places_paid": [2.0, 2.0], "place_bsp": [1.3, 4.0], "placed": [1.0, 0.0], "fold": ["x"] * 2})


def test_stream_skip_and_shared_keys():
    marks = sm.keyed(pd.DataFrame(sm.parse(_file())))
    r = ps.study_stream(_picks(), marks, 10)
    assert r["rows"]["with_stream_price"] == 2 and r["rows"]["skipped"] == 0     # 1.6 and 3.0 at 10 minutes out
    two = pd.concat([marks, marks.assign(market_id="1.2")])
    pp, notes = ps.stream_prices(two)
    assert len(pp) == 0 and notes["rows_dropped_shared_key"] == 4


def test_stream_skip_short():
    marks = sm.keyed(pd.DataFrame(sm.parse(_file())))
    marks.loc[marks.selection_id == 11, "ltp_t_10"] = 1.4
    r = ps.study_stream(_picks(), marks, 10)
    assert r["rows"]["skipped"] == 1 and r["skipped"]["net"] == -1.0
    assert r["rows"]["skipped_by_fold"] == {"2026-Q2": 1}

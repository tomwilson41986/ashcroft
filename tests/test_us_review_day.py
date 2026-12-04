"""us/review_day.py on hand-built stream messages (test fixtures, not market data)."""
import json

import pandas as pd

from us.review_day import b2l, scan


def line(pt_ms, mc):
    return json.dumps({"rt": "2026-12-03T20:00:00Z", "m": json.dumps({"op": "mcm", "pt": pt_ms, "mc": [mc]})})


def test_scan_checkpoints_turn_and_inplay_low():
    off_ms = 1_764_792_000_000                       # 2025-12-03T20:00:00Z
    defn = {"marketType": "WIN", "marketTime": "2025-12-03T20:00:00.000Z", "inPlay": False,
            "runners": [{"id": 1, "status": "ACTIVE"}, {"id": 2, "status": "ACTIVE"}]}
    ls = [
        line(off_ms - 40 * 60_000, {"id": "1.1", "img": True, "marketDefinition": defn,
                                    "rc": [{"id": 1, "atb": [[4.0, 50]], "atl": [[4.2, 50]], "trd": [[4.0, 10]]},
                                           {"id": 2, "atb": [[2.0, 50]], "atl": [[2.1, 50]]}]}),
        line(off_ms - 20 * 60_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[4.0, 0], [3.5, 60]]}]}),
        line(off_ms + 60_000, {"id": "1.1", "marketDefinition": {**defn, "inPlay": True}}),
        line(off_ms + 90_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[4.0, 10], [1.8, 5]]}]}),
        line(off_ms + 300_000, {"id": "1.1", "marketDefinition": {**defn, "inPlay": True, "status": "CLOSED",
                                "runners": [{"id": 1, "status": "LOSER", "bsp": 3.6},
                                            {"id": 2, "status": "WINNER", "bsp": 2.05}]}}),
    ]
    df = scan([ls]).set_index("selection_id")
    assert df.loc[1, "bb_t30"] == 4.0 and df.loc[1, "bb_t15"] == 3.5 and df.loc[1, "bb_turn"] == 3.5
    assert df.loc[1, "ip_min"] == 1.8 and pd.isna(df.loc[2, "ip_min"])
    assert df.loc[1, "bbsize_t15"] == 60 and df.loc[1, "backd3_t30"] == 50 and df.loc[1, "mmatched_t30"] == 10
    from us.review_day import liquidity
    lq = liquidity(df.reset_index())
    assert lq["t30"]["takes_whole_at_best_back"]["50"] == 1.0 and lq["t30"]["takes_whole_at_best_back"]["100"] == 0.0
    assert df.loc[1, "bsp"] == 3.6 and df.loc[1, "won"] == 0 and df.loc[2, "won"] == 1


def test_b2l_greens_when_matched():
    d = pd.DataFrame({"p": [5.0, 5.0], "won": [0, 1], "ip_min": [2.0, None]})
    r = b2l(d, "p", 0.0)
    m = r["b2l_0.5"]                                  # L = 3.0: runner 1 traded 2.0 in running, matched
    assert m["matched"] == 1 and m["losers_saved"] == 1
    assert abs(m["pl"] - ((5 / 3 - 1) + 4.0)) < 0.01
    assert r["back_only"]["pl"] == 3.0


def test_salvage_keeps_whole_lines_of_a_cut_part():
    import gzip
    from us.review_day import salvage
    raw = gzip.compress(("\n".join(f"line {i}" for i in range(5000)) + "\n").encode())
    got = salvage(raw[: len(raw) // 2])
    assert got and got[0] == "line 0" and all(x.startswith("line ") for x in got)

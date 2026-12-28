"""us/review_day.py on hand-built stream messages (test fixtures, not market data)."""
import json

import pandas as pd

from us.review_day import b2l, scan


def line(pt_ms, mc):
    return json.dumps({"rt": "2026-12-03T20:00:00Z", "m": json.dumps({"op": "mcm", "pt": pt_ms, "mc": [mc]})})


def beats(from_ms, to_ms, step_ms=15_000):
    """Heartbeats as the recorder writes them (the stream sends one when nothing else is sent), a fixture every 15 s."""
    return [json.dumps({"rt": "2026-12-03T20:00:00Z", "m": json.dumps({"op": "mcm", "pt": t, "ct": "HEARTBEAT"})})
            for t in range(from_ms + step_ms, to_ms, step_ms)]


def with_beats(events):
    """The hand-built (time, market change) messages with heartbeats between them."""
    out = []
    for (t0, a), nxt in zip(events, events[1:] + [None]):
        out.append(line(t0, a))
        if nxt is not None:
            out += beats(t0, nxt[0])
    return out


OFF_MS = 1_764_792_000_000                           # 2025-12-03T20:00:00Z
DEFN = {"marketType": "WIN", "marketTime": "2025-12-03T20:00:00.000Z", "inPlay": False, "status": "OPEN",
        "runners": [{"id": 1, "status": "ACTIVE"}, {"id": 2, "status": "ACTIVE"}]}
SETTLED = {**DEFN, "inPlay": True, "status": "CLOSED", "runners": [{"id": 1, "status": "LOSER", "bsp": 3.6},
                                                                 {"id": 2, "status": "WINNER", "bsp": 2.05}]}
IMAGE = {"id": "1.1", "img": True, "marketDefinition": DEFN,
         "rc": [{"id": 1, "atb": [[4.0, 50]], "atl": [[4.2, 50]], "trd": [[4.0, 10]]},
                {"id": 2, "atb": [[2.0, 50]], "atl": [[2.1, 50]]}]}


def test_scan_checkpoints_turn_and_inplay_low():
    off_ms = 1_764_792_000_000                       # 2025-12-03T20:00:00Z
    defn = {"marketType": "WIN", "marketTime": "2025-12-03T20:00:00.000Z", "inPlay": False,
            "runners": [{"id": 1, "status": "ACTIVE"}, {"id": 2, "status": "ACTIVE"}]}
    ls = with_beats([
        (off_ms - 40 * 60_000, {"id": "1.1", "img": True, "marketDefinition": defn,
                                "rc": [{"id": 1, "atb": [[4.0, 50]], "atl": [[4.2, 50]], "trd": [[4.0, 10]]},
                                       {"id": 2, "atb": [[2.0, 50]], "atl": [[2.1, 50]]}]}),
        (off_ms - 20 * 60_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[4.0, 0], [3.5, 60]]}]}),
        (off_ms + 60_000, {"id": "1.1", "marketDefinition": {**defn, "inPlay": True}}),
        (off_ms + 90_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[4.0, 10], [1.8, 5]]}]}),
        (off_ms + 300_000, {"id": "1.1", "marketDefinition": {**defn, "inPlay": True, "status": "CLOSED",
                            "runners": [{"id": 1, "status": "LOSER", "bsp": 3.6},
                                        {"id": 2, "status": "WINNER", "bsp": 2.05}]}}),
    ])
    df = scan([ls]).set_index("selection_id")
    # each checkpoint keeps the time of the line it was read at: a heartbeat on the checkpoint, here
    assert df.loc[1, "seen_t30"] == "2025-12-03T19:30:00.000000Z" and not df.loc[1, "late_t30"]
    # the market reached the tape 40 minutes out: its 60 minute checkpoint was never seen in time
    assert pd.isna(df.loc[1, "bb_t60"]) and df.loc[1, "late_t60"]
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


def test_a_checkpoint_first_seen_late_is_left_empty():
    """The review of 4 Dec 2026, item 11. The market reaches the tape 12 minutes before the off: its 60, 30 and 15
    minute checkpoints were all filled from that one book before; now they are empty and marked late."""
    ls = with_beats([(OFF_MS - 12 * 60_000, IMAGE),
                     (OFF_MS - 6 * 60_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[4.0, 0], [3.8, 40]]}]}),
                     (OFF_MS + 60_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True}}),
                     (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})])
    df = scan([ls]).set_index("selection_id")
    for lab in ("t60", "t30", "t15"):
        assert pd.isna(df.loc[1, f"bb_{lab}"]) and pd.isna(df.loc[1, f"ltp_{lab}"]) and df.loc[1, f"late_{lab}"]
        assert df.loc[1, f"seen_{lab}"] == "2025-12-03T19:48:15.000000Z"       # the first line after the image
    assert df.loc[1, "bb_t10"] == 4.0 and df.loc[1, "seen_t10"] == "2025-12-03T19:50:00.000000Z"
    assert df.loc[1, "bb_t5"] == 3.8 and df.loc[1, "bb_t2"] == 3.8 and not df.loc[1, "late_t2"]
    assert df.loc[1, "first_seen"] == "2025-12-03T19:48:00.000000Z"
    from us.review_day import drift, liquidity, tape_quality
    q = tape_quality(df.reset_index())["checkpoints"]
    assert q["t30"] == {"runners": 2, "with_snapshot": 0, "seen_late": 2, "not_reached": 0}
    assert q["t10"]["with_snapshot"] == 2
    drift(df.reset_index()), liquidity(df.reset_index())                      # an all-empty checkpoint still reports


def test_a_checkpoint_inside_a_gap_in_the_tape_is_left_empty():
    """The stream is silent from 20 to 9.5 minutes out (a dropped connection): the 15 and 10 minute checkpoints
    would be read from the book held before the gap. The 10 minute one is seen only 30 s late, and still empty."""
    ls = (with_beats([(OFF_MS - 40 * 60_000, IMAGE), (OFF_MS - 20 * 60_000, {"id": "1.1", "rc": []})])
          + with_beats([(OFF_MS - 570_000, {**IMAGE, "rc": [{"id": 1, "atb": [[3.0, 20]]}, {"id": 2}]}),
                        (OFF_MS + 60_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True}}),
                        (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})]))
    tape = {}
    df = scan([ls], tape=tape).set_index("selection_id")
    assert df.loc[1, "bb_t30"] == 4.0
    assert pd.isna(df.loc[1, "bb_t15"]) and df.loc[1, "late_t15"]
    assert pd.isna(df.loc[1, "bb_t10"]) and df.loc[1, "late_t10"]
    assert df.loc[1, "bb_t5"] == 3.0
    assert [(g["seconds"], g["reconnect"], g["markets_open"]) for g in tape["gaps"]] == [(630.0, False, 1)]


def test_the_in_running_window_starts_one_message_after_the_turn():
    """The review of 4 Dec 2026, item 12. The message that turns the market in play also carries traded volume (a
    fixture for money matched at the reconciliation): the old window read its price as traded in running."""
    ls = with_beats([(OFF_MS - 40 * 60_000, IMAGE),
                     (OFF_MS + 60_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True},
                                        "rc": [{"id": 1, "trd": [[3.6, 25]]}]}),
                     (OFF_MS + 90_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[5.0, 4]]}, {"id": 2, "trd": [[1.5, 8]]}]}),
                     (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})])
    df = scan([ls]).set_index("selection_id")
    assert df.loc[1, "ip_min_incl_turn"] == 3.6 and df.loc[1, "ip_max_incl_turn"] == 5.0     # the old window
    assert df.loc[1, "ip_min"] == 5.0 and df.loc[1, "ip_max"] == 5.0                         # after the turn message
    assert df.loc[2, "ip_min"] == 1.5 and df.loc[2, "ip_min_incl_turn"] == 1.5
    assert df.loc[1, "pre_vol"] == 10 and df.loc[1, "turn_msg_vol"] == 25 and df.loc[2, "turn_msg_vol"] == 0
    assert df.loc[1, "turn_clean"] and df.loc[1, "bb_turn"] == 4.0
    from us.review_day import tape_quality
    w = tape_quality(df.reset_index())["in_running_window"]
    assert w["runners_with_volume_in_turn_message"] == 1 and w["volume_in_turn_message"] == 25.0
    assert w["ip_min_differs"] == 1


def test_a_turn_that_arrives_on_a_fresh_image_has_no_turn_book():
    """The market turns in play inside a gap and comes back on a new image: the book held is from before the gap, so
    the turn carries no prices, and what traded in the gap is not read as in-running."""
    ls = (with_beats([(OFF_MS - 40 * 60_000, IMAGE), (OFF_MS - 60_000, {"id": "1.1", "rc": []})])
          + with_beats([(OFF_MS + 120_000, {**IMAGE, "marketDefinition": {**DEFN, "inPlay": True},
                                            "rc": [{"id": 1, "trd": [[4.0, 10], [2.2, 30]]}, {"id": 2}]}),
                        (OFF_MS + 150_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[6.0, 3]]}]}),
                        (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})]))
    df = scan([ls]).set_index("selection_id")
    assert df.loc[1, "turn_clean"] == False and pd.isna(df.loc[1, "bb_turn"]) and df.loc[1, "late_turn"]   # noqa: E712
    # no in-running low for a turn that is not clean; the old window's figure is kept beside it
    assert pd.isna(df.loc[1, "ip_min"]) and pd.isna(df.loc[1, "ip_max"]) and df.loc[1, "ip_min_incl_turn"] == 2.2


def _conn(pt_ms):
    """A connection message as the recorder writes it (no publish time of its own: the receive time is read)."""
    rt = pd.Timestamp(pt_ms, unit="ms", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return json.dumps({"rt": rt, "m": json.dumps({"op": "connection", "connectionId": "fixture"})})


def _resumed_turn():
    """The market turns in play inside a 40 s reconnect gap, and the resumed connection answers with a delta, not
    an image: the last line is 20 s after the off, the new connection at 60 s, then the catch-up message."""
    return (with_beats([(OFF_MS - 40 * 60_000, IMAGE), (OFF_MS + 20_000, {"id": "1.1", "rc": []})])
            + [_conn(OFF_MS + 60_000)]
            + with_beats([(OFF_MS + 61_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True},
                                             "rc": [{"id": 1, "trd": [[4.0, 10], [2.2, 30]]}]}),
                          (OFF_MS + 75_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[6.0, 3]]}]}),
                          (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})]))


def test_a_turn_in_the_first_message_after_a_reconnect_is_not_clean():
    """A gap of 20 to 60 s is under the 60 s silence test and a resumed connection sends no image: before, this
    turn was clean, its book 40 s old, and the 30 traded at 2.2 during the gap was in neither figure."""
    tape = {}
    df = scan([_resumed_turn()], tape=tape).set_index("selection_id")
    assert [(g["seconds"], g["reconnect"]) for g in tape["gaps"]] == [(40.0, True)]
    assert df.loc[1, "turn_clean"] == False and df.loc[1, "late_turn"] and pd.isna(df.loc[1, "bb_turn"])   # noqa: E712
    assert pd.isna(df.loc[1, "ip_min"]) and pd.isna(df.loc[1, "ip_max"])
    assert df.loc[1, "ip_min_incl_turn"] == 2.2 and df.loc[1, "ip_max_incl_turn"] == 6.0
    from us.review_day import tape_quality
    assert tape_quality(df.reset_index())["in_running_window"]["markets_turn_not_clean"] == 1
    # the back-to-lay leaves the market's runners out and counts them: a lay at 2.3 is not scored unmatched
    df = df.reset_index()
    df["p"] = [5.0, 5.0]
    r = b2l(df, "p", 0.0)
    assert r == {"bets": 0, "turn_not_clean_left_out": 2}


def test_a_turn_after_a_quiet_of_over_20_seconds_is_not_clean():
    """No connection line (the lines were lost): 25 s without a line, then the turn."""
    ls = (with_beats([(OFF_MS - 40 * 60_000, IMAGE), (OFF_MS + 20_000, {"id": "1.1", "rc": []})])
          + with_beats([(OFF_MS + 45_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True}}),
                        (OFF_MS + 60_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[6.0, 3]]}]}),
                        (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})]))
    df = scan([ls]).set_index("selection_id")
    assert df.loc[1, "turn_clean"] == False and pd.isna(df.loc[1, "ip_min"])   # noqa: E712


def test_a_reconnect_long_before_the_turn_leaves_it_clean():
    """The catch-up message after the reconnect is not the turn: the book is whole again by the turn. A resumed
    connection with nothing to send answers with an empty RESUB_DELTA, which ends the catch-up too."""
    delta = json.dumps({"rt": "x", "m": json.dumps({"op": "mcm", "pt": OFF_MS - 10 * 60_000 + 1_000, "ct": "RESUB_DELTA"})})
    for catch_up in ([line(OFF_MS - 10 * 60_000 + 1_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[4.0, 0], [3.9, 20]]}]})],
                     [delta]):
        ls = (with_beats([(OFF_MS - 40 * 60_000, IMAGE), (OFF_MS - 10 * 60_000 - 30_000, {"id": "1.1", "rc": []})])
              + [_conn(OFF_MS - 10 * 60_000)] + catch_up + beats(OFF_MS - 10 * 60_000, OFF_MS + 60_000)
              + with_beats([(OFF_MS + 60_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True}}),
                            (OFF_MS + 90_000, {"id": "1.1", "rc": [{"id": 1, "trd": [[4.0, 10], [1.8, 5]]}]}),
                            (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED})]))
        df = scan([ls]).set_index("selection_id")
        assert df.loc[1, "turn_clean"] and not df.loc[1, "late_turn"] and df.loc[1, "ip_min"] == 1.8
        assert df.loc[1, "bb_turn"] in (3.9, 4.0)
    r = b2l(df.reset_index().assign(p=5.0), "p", 0.0)
    assert r["bets"] == 2 and r["turn_not_clean_left_out"] == 0 and r["b2l_0.3"]["matched"] == 1


def test_the_days_completeness_counts_win_and_place_markets():
    place = {**DEFN, "marketType": "PLACE"}
    conn = json.dumps({"rt": "2025-12-03T19:20:55.000000Z", "m": json.dumps({"op": "connection"})})
    ls = (with_beats([(OFF_MS - 40 * 60_000, IMAGE), (OFF_MS - 40 * 60_000, {**IMAGE, "id": "1.2", "marketDefinition": place}),
                      (OFF_MS - 40 * 60_000, {**IMAGE, "id": "1.3"})]) + [conn]
          + with_beats([(OFF_MS - 39 * 60_000, {"id": "1.3", "rc": []}),
                        (OFF_MS + 300_000, {"id": "1.1", "marketDefinition": SETTLED}),
                        (OFF_MS + 300_000, {"id": "1.2", "marketDefinition": {**place, "status": "CLOSED", "runners": [
                            {"id": 1, "status": "REMOVED"}, {"id": 2, "status": "REMOVED"}]}})]))
    tape = {}
    scan([ls], tape=tape)
    from us.stream_record import completeness
    c = completeness(tape["states"], tape["gaps"], catalogue_ids=["1.1", "1.2", "1.3", "1.4"])
    assert c["markets_on_tape"] == 3 and c["complete"] == 1 and c["share_complete"] == 0.3333
    assert c["not_closed_ids"] == ["1.3"] and c["closed_no_winner_ids"] == ["1.2"]
    assert c["by_type"]["WIN"] == {"markets": 2, "complete": 1, "share": 0.5}
    assert c["catalogue_never_on_tape_ids"] == ["1.4"] and c["share_of_catalogue_complete"] == 0.25
    assert c["reconnect_gaps"]["count"] == 1 and c["reconnect_gaps"]["gaps"][0]["reconnect"]
    assert tape["connections"] == 1 and tape["lines"] == len(ls)


def test_scan_reads_the_book_minutes_before_the_real_off():
    """Fixture messages. The race goes off 3 minutes late: the book at 5, 2 and 1 minutes before the turn in play is
    read back from the history held (the owner, 8 Dec 2026: "how about the real off time"; "measure it")."""
    ls = with_beats([
        (OFF_MS - 40 * 60_000, IMAGE),
        (OFF_MS - 4 * 60_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[4.0, 0], [3.8, 60]]}]}),
        (OFF_MS + 30_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[3.8, 0], [3.6, 60]]}]}),
        (OFF_MS + 3 * 60_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True}}),
        (OFF_MS + 8 * 60_000, {"id": "1.1", "marketDefinition": SETTLED}),
    ])
    df = scan([ls]).set_index("selection_id")
    assert df.loc[1, "bb_r5"] == 3.8 and df.loc[1, "bb_r2"] == 3.6 and df.loc[1, "bb_r1"] == 3.6
    assert df.loc[1, "bb_t2"] == 3.8 and df.loc[1, "bb_turn"] == 3.6
    assert df.loc[2, "bb_r5"] == 2.0 and not df.loc[1, "late_r2"]
    assert df.loc[1, "seen_r5"] == "2025-12-03T19:56:00.000000Z"


def test_a_break_before_the_real_off_leaves_that_book_empty():
    """Fixture messages. The tape goes silent from 4 minutes before the scheduled off to 30 s after it, across turn - 5
    minutes: that book is not known, so r5 is left empty and marked late; r2 and r1 come after the catch-up message,
    whose book is the market as it then stood, and are read."""
    ls = with_beats([
        (OFF_MS - 40 * 60_000, IMAGE),
        (OFF_MS - 4 * 60_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[4.0, 0], [3.8, 60]]}]}),
    ])
    ls.append(line(OFF_MS + 30_000, {"id": "1.1", "rc": [{"id": 1, "atb": [[3.8, 0], [3.6, 60]]}]}))   # 4.5 min quiet
    ls += beats(OFF_MS + 30_000, OFF_MS + 3 * 60_000)
    ls.append(line(OFF_MS + 3 * 60_000, {"id": "1.1", "marketDefinition": {**DEFN, "inPlay": True}}))
    ls += beats(OFF_MS + 3 * 60_000, OFF_MS + 8 * 60_000)
    ls.append(line(OFF_MS + 8 * 60_000, {"id": "1.1", "marketDefinition": SETTLED}))
    df = scan([ls]).set_index("selection_id")
    assert pd.isna(df.loc[1, "bb_r5"]) and df.loc[1, "late_r5"]
    assert df.loc[1, "bb_r2"] == 3.6 and not df.loc[1, "late_r2"]
    assert df.loc[1, "bb_r1"] == 3.6 and not df.loc[1, "late_r1"]

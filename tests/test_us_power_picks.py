"""us/power_picks.py: the contest entries from HRN's ranked picks, as winchell_ea_ratings builds them.

Format fixtures only (horses, scores and lines written for the code); no figure here is data."""
from us.power_picks import entries, frac, picks_rows


def _race(scores, mls):
    return [{"race": "1", "pick_rank": str(i + 1), "score": str(s), "ml": m, "program": str(i + 1),
             "horse": f"Fixture {i + 1}", "post_time_et": "12:00"} for i, (s, m) in enumerate(zip(scores, mls))]


def test_a_big_lead_plays_rank_one_on_both_entries():
    e = entries(_race([10, 31, 40, 50], ["2/1", "5/1", "6/1", "8/1"]))[0]
    assert e["entry1"]["pick_rank"] == "1" and e["entry2"]["pick_rank"] == "1"


def test_a_small_lead_plays_rank_two_and_the_first_four_to_ten_to_one():
    e = entries(_race([10, 15, 40, 50], ["2/1", "3/1", "6/1", "8/1"]))[0]
    assert e["entry1"]["pick_rank"] == "2" and e["entry2"]["pick_rank"] == "3"
    rows = picks_rows("PRX", "2026-12-03", [e])
    assert [(r["program"], r["lines"]) for r in rows] == [("2", "entry1"), ("3", "entry2")]


def test_a_mid_lead_plays_rank_one_first_then_the_price_rule():
    e = entries(_race([10, 22, 40, 50], ["9/2", "3/1", "6/1", "8/1"]))[0]   # lead 12: entry 1 rank 1; entry 2 by price
    assert e["entry1"]["pick_rank"] == "1" and e["entry2"]["pick_rank"] == "1"   # rank 1 is 9/2, inside 4-10
    assert frac("8-5") == 1.6 and frac("") is None


# ---- the parser's and the download's guards (US review, 4 Dec 2026, items 5 and 6). Fixtures only: the horses,
# ---- scores, lines and the track 'Fixture Park' are invented; tests/fixtures/us/FIX_2026-12-05.pdf is a built file

import io  # noqa: E402
import re  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from us import power_picks as pp  # noqa: E402

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "us" / "FIX_2026-12-05.pdf"
#: the pick pattern as it stood before 4 Dec 2026, kept to show what it dropped
OLD_PICK = re.compile(r"^\s*(\d+[A-Z]?)\s+(.+?)\s+(\d+[/-]\d+)\s+(1st|2nd|3rd|4th)\s+(\d+)\s*$")
META = {"track_code": "FIX", "date": "2026-12-05", "title_date": "2026-12-05"}


def _lines(*picks):
    return [(0, "Race #1"), (0, "1:00 ET - FIXTURE Claiming")] + [(0, p) for p in picks]


def test_an_even_or_blank_morning_line_keeps_its_row():
    parse = pytest.importorskip("us.power_picks_parse", reason="pdfplumber (us/requirements-picks.txt)")
    even, blank = "1 Fixture Alpha Even 1st 10", "3 Fixture Charlie 3rd 40"
    assert OLD_PICK.match(even) is None and OLD_PICK.match(blank) is None      # the defect: both lines were dropped
    rows = parse.parse_lines(_lines(even, "2 Fixture Bravo 5/1 2nd 31", blank, "4 Fixture Delta 8-1 4th 50"), META)
    assert [(r["program"], r["horse"], r["ml"], r["pick_rank"], r["score"]) for r in rows] == [
        ("1", "Fixture Alpha", "Even", 1, 10), ("2", "Fixture Bravo", "5/1", 2, 31),
        ("3", "Fixture Charlie", "", 3, 40), ("4", "Fixture Delta", "8-1", 4, 50)]
    assert parse.check(rows) == {"file": "", "races": {}}
    for word in ("EVEN", "Evens", "EVS"):
        assert parse.PICK.match(f"1 Fixture Alpha {word} 1st 10").group(2, 3) == ("Fixture Alpha", word)
    # a horse whose name ends in a number keeps its name, and a fraction is still the line
    assert parse.PICK.match("5 Fixture 22 7/2 2nd 14").group(2, 3) == ("Fixture 22", "7/2")
    assert frac("Even") == 1.0 and frac("EVS") == 1.0 and frac("") is None and frac("9/2") == 4.5
    # the rules on the kept rows: rank 1 at Even leads by 21, so it plays on both entries
    e = entries(rows)[0]
    assert e["hrn_lead"] == 21 and e["entry1"]["horse"] == "Fixture Alpha" and e["entry2"]["horse"] == "Fixture Alpha"


def test_a_race_with_a_rank_missing_is_unusable_and_its_ranks_are_never_shifted():
    three = _race([10, 31, 40, 50], ["2/1", "5/1", "6/1", "8/1"])[1:]          # HRN's rank 1 lost: ranks 2, 3, 4
    assert entries(three) == []                                                # before: rank 2 played as "rank 1"
    assert pp.unusable(three) == {1: "ranks [2, 3, 4] (needs 1, 2, 3, 4 once each)"}
    twice = _race([10, 31, 40, 50], ["2/1", "5/1", "6/1", "8/1"]) + _race([10], ["2/1"])
    assert entries(twice) == [] and list(pp.unusable(twice)) == [1]            # a rank doubled is no better
    good = _race([10, 31, 40, 50], ["2/1", "5/1", "6/1", "8/1"])
    two = good + [dict(p, race="2") for p in three]
    assert [e["race"] for e in entries(two)] == [1] and list(pp.unusable(two)) == [2]


def test_the_fixture_pdf_even_blank_missing_rank_and_title_date():
    parse = pytest.importorskip("us.power_picks_parse", reason="pdfplumber (us/requirements-picks.txt)")
    rows = parse.parse_track(FIXTURE_PDF)
    assert [(r["race"], r["program"], r["ml"], r["pick_rank"]) for r in rows] == [
        (1, "1", "Even", 1), (1, "2", "5/1", 2), (1, "3", "", 3), (1, "4", "8/1", 4),
        (3, "1A", "9/2", 1), (3, "2", "3/1", 2), (3, "5", "6/1", 3), (3, "7", "10/1", 4),
        (2, "6", "2/1", 1), (2, "7", "7/2", 2), (2, "9", "12/1", 4)]
    assert {(r["track_code"], r["track_name"], r["date"], r["title_date"]) for r in rows} == \
        {("FIX", "Fixture Park", "2026-12-05", "2026-12-05")}
    assert parse.check(rows) == {"file": "", "races": {2: "ranks [1, 2, 4] (needs 1, 2, 3, 4 once each)"}}
    assert [e["race"] for e in entries(rows)] == [1, 3]
    # the title's date against the file's: another day's file under this name is unusable, as is a title not read
    assert parse.check([dict(r, date="2026-12-06") for r in rows])["file"] == \
        "title date 2026-12-05 is not the file's date 2026-12-06"
    assert parse.check([dict(r, title_date="") for r in rows])["file"] == "title date not read is not the file's date 2026-12-05"
    assert parse.title_of("Fixture Park - Saturday, Dec 05, 2026") == ("Fixture Park", "2026-12-05")
    assert parse.title_of("Introduction") == ("", "")


class _Reply:
    def __init__(self, status, content=b"%PDF-fixture"):
        self.status_code, self.content = status, content


class _Session:
    """HRN's bucket as a fixture: {track code: reply or exception}; any other file is not posted (403)."""

    def __init__(self, by_code):
        self.by_code, self.calls = by_code, []

    def get(self, url, timeout=60):
        code = url.rsplit("/", 1)[1].split("_")[0]
        self.calls.append(code)
        r = self.by_code.get(code, _Reply(403, b""))
        if isinstance(r, Exception):
            raise r
        return r


class _Store:
    def __init__(self, held=None):
        self.held, self.puts = dict(held or {}), []

    def get(self, key):
        return self.held.get(key)

    def put(self, key, data):
        self.puts.append(key)
        self.held[key] = data


def _rows(code, day, lead=30):
    return [{"track_code": code, "date": day, "title_date": day, "race": 1, "post_time_et": "1:00", "program": str(i + 1),
             "horse": f"Fixture {code} {i + 1}", "ml": "5/1", "pick_rank": i + 1, "score": 10 + i * lead} for i in range(4)]


def _run(monkeypatch, session, store, rows_by_code, dry_run=False):
    parse = pytest.importorskip("us.power_picks_parse", reason="pdfplumber (us/requirements-picks.txt)")

    def fake(path):
        got = rows_by_code[path.stem.split("_")[0]]
        if isinstance(got, Exception):
            raise got
        return got
    monkeypatch.setattr(parse, "parse_track", fake)
    monkeypatch.setattr(pp.time, "sleep", lambda s: None)
    return pp.run_day(date(2026, 12, 5), store, session, pause=0, dry_run=dry_run)


class _Folders:
    """HRN's bucket as a fixture, by folder: {"2026/12/GP_2027-01-01.pdf": reply}; anything else is not posted."""

    def __init__(self, files):
        self.files, self.calls = files, []

    def get(self, url, timeout=60):
        k = url.split("/uploads/", 1)[1]
        self.calls.append(k)
        return self.files.get(k, _Reply(403, b""))


def test_a_card_posted_in_the_month_before_is_found(monkeypatch):
    """1 Jan 2027: the day's seven cards were under 2026/12 and the download, asking 2027/01 alone, found none."""
    monkeypatch.setattr(pp.time, "sleep", lambda s: None)
    jan = date(2027, 1, 1)
    assert pp.folders(jan) == ["2027/01", "2026/12"] and pp.folders(date(2027, 3, 2)) == ["2027/03", "2027/02"]
    assert pp.folders(date(2026, 12, 31)) == ["2026/12"] and pp.folders(date(2027, 1, 4)) == ["2027/01"]
    n = "GP_2027-01-01.pdf"
    s = _Folders({f"2026/12/{n}": _Reply(200)})
    assert pp.fetch_posted(s, jan, n) == (b"%PDF-fixture", "") and s.calls == [f"2027/01/{n}", f"2026/12/{n}"]
    own = _Folders({f"2027/01/{n}": _Reply(200), f"2026/12/{n}": _Reply(200, b"%PDF-old")})
    assert pp.fetch_posted(own, jan, n)[0] == b"%PDF-fixture" and len(own.calls) == 1      # its own month comes first
    assert pp.fetch_posted(_Folders({}), jan, n) == (None, pp.NOT_POSTED)
    for bad in (f"2027/01/{n}", f"2026/12/{n}"):                     # a failure in either is never "not posted"
        assert pp.fetch_posted(_Folders({bad: _Reply(500, b"")}), jan, n) == (None, "fetch failed: status 500")


def test_the_whole_day_is_built_from_the_month_before(monkeypatch):
    parse = pytest.importorskip("us.power_picks_parse", reason="pdfplumber (us/requirements-picks.txt)")
    monkeypatch.setattr(pp.time, "sleep", lambda s: None)
    monkeypatch.setattr(parse, "parse_track", lambda path: _rows(path.stem.split("_")[0], "2027-01-01"))
    store = _Store()
    rep = pp.run_day(date(2027, 1, 1), store, _Folders({"2026/12/GP_2027-01-01.pdf": _Reply(200)}), pause=0)
    assert list(rep["tracks"]) == ["GP"] and rep["picks"] == 1 and "GP" not in rep["not_posted"]
    assert _tracks(store, "us/picks/2027-01-01.csv") == ["GP"]


def _tracks(store, key="us/picks/2026-12-05.csv"):
    return sorted(pd.read_csv(io.BytesIO(store.held[key]), dtype=str).track.unique())


def test_a_failed_fetch_never_erases_a_tracks_stored_picks(monkeypatch):
    day = "2026-12-05"
    store = _Store()
    first = _run(monkeypatch, _Session({"AQU": _Reply(200), "PRX": _Reply(200)}), store,
                 {"AQU": _rows("AQU", day), "PRX": _rows("PRX", day)})
    assert first["picks"] == 2 and _tracks(store) == ["AQU", "PRX"] and first["kept_from_store"] == {}
    stored = store.held["us/picks/2026-12-05.csv"]
    # the later run: PRX's fetch fails (a 500, tried twice), AQU is posted again. Before, PRX's picks were written over
    s2 = _Session({"AQU": _Reply(200), "PRX": _Reply(500, b"")})
    second = _run(monkeypatch, s2, store, {"AQU": _rows("AQU", day)})
    assert second["fetch_failed"] == {"PRX": "fetch failed: status 500"} and "PRX" not in second["not_posted"]
    assert "BEL" in second["not_posted"] and "BEL" not in second["fetch_failed"]       # a 403 is "not posted", apart
    assert s2.calls.count("PRX") == 2 and s2.calls.count("BEL") == 1                   # a failure is tried once more
    assert _tracks(store) == ["AQU", "PRX"] and second["kept_from_store"] == {"PRX": 1}
    assert second["picks"] == 2 and second["picks_this_run"] == 1
    assert store.held["us/picks/2026-12-05.csv"] == stored                             # byte for byte what was stored
    assert sorted(pd.read_csv(io.BytesIO(store.held["us/power_picks/parsed/2026-12-05.csv"])).track_code.unique()) == ["AQU", "PRX"]
    # no answer at all, a body that is not a PDF, a file that will not parse, another day's file: all keep the store
    s3 = _Session({"AQU": ConnectionError("fixture"), "PRX": _Reply(200, b"<html>")})
    third = _run(monkeypatch, s3, store, {})
    assert third["fetch_failed"] == {"AQU": "fetch failed: ConnectionError", "PRX": "fetch failed: status 200, not a PDF"}
    assert store.held["us/picks/2026-12-05.csv"] == stored and third["kept_from_store"] == {"AQU": 1, "PRX": 1}
    fourth = _run(monkeypatch, _Session({"AQU": _Reply(200), "PRX": _Reply(200)}), store,
                  {"AQU": ValueError("fixture"), "PRX": [dict(r, title_date="2026-12-04") for r in _rows("PRX", day)]})
    assert fourth["tracks"]["AQU"].startswith("parse failed") and fourth["tracks"]["PRX"].startswith("file unusable: title date")
    assert store.held["us/picks/2026-12-05.csv"] == stored
    # a whole run with nothing fetched writes no picks file at all
    empty = _Store()
    assert _run(monkeypatch, _Session({}), empty, {})["picks"] == 0 and "us/picks/2026-12-05.csv" not in empty.held


def test_a_track_posted_again_replaces_its_own_rows_and_a_first_run_writes_what_it_always_did(monkeypatch):
    day = "2026-12-05"
    store = _Store()
    rows = {"AQU": _rows("AQU", day), "PRX": _rows("PRX", day)}
    rep = _run(monkeypatch, _Session({"AQU": _Reply(200), "PRX": _Reply(200)}), store, rows)
    # with nothing stored the file is the run's table as before this change: DataFrame(rows).to_csv
    want = pd.DataFrame(picks_rows("AQU", day, entries(rows["AQU"])) + picks_rows("PRX", day, entries(rows["PRX"])))
    assert store.held["us/picks/2026-12-05.csv"] == want.to_csv(index=False).encode()
    assert rep["against_store"]["stored_rows"] == 0 and rep["against_store"]["n_only_in_run"] == 2
    # PRX posted again with a smaller lead: its row changes (rank 2 now), AQU (not posted this time) is kept
    again = _run(monkeypatch, _Session({"PRX": _Reply(200)}), store, {"PRX": _rows("PRX", day, lead=5)})
    got = pd.read_csv(io.BytesIO(store.held["us/picks/2026-12-05.csv"]), dtype=str)
    assert got[["track", "program"]].values.tolist() == [["AQU", "1"], ["PRX", "2"], ["PRX", "1"]]
    assert again["kept_from_store"] == {"AQU": 1} and again["against_store"]["only_in_store"] == [("PRX", "1", "1", "entry1+entry2")]


def test_a_dry_run_writes_nothing_and_says_what_would_change(monkeypatch):
    day = "2026-12-05"
    store = _Store()
    _run(monkeypatch, _Session({"AQU": _Reply(200)}), store, {"AQU": _rows("AQU", day)})
    held, puts = dict(store.held), list(store.puts)
    rep = _run(monkeypatch, _Session({"AQU": _Reply(200)}), store, {"AQU": _rows("AQU", day)}, dry_run=True)
    assert store.held == held and store.puts == puts and rep["dry_run"] == "nothing written"
    assert rep["against_store"] == {"stored_rows": 1, "run_rows": 1, "same_bytes": True, "only_in_store": [],
                                    "only_in_run": [], "n_only_in_store": 0, "n_only_in_run": 0}
    rep2 = _run(monkeypatch, _Session({"AQU": _Reply(200)}), store, {"AQU": _rows("AQU", day, lead=5)}, dry_run=True)
    assert store.held == held and rep2["against_store"]["n_only_in_run"] == 2 and rep2["against_store"]["same_bytes"] is False


def test_a_store_that_cannot_be_read_is_not_written_over(monkeypatch):
    class Broken(_Store):
        def get(self, key):
            raise RuntimeError("fixture: S3 not answering")
    store = Broken()
    rep = _run(monkeypatch, _Session({"AQU": _Reply(200)}), store, {"AQU": _rows("AQU", "2026-12-05")})
    assert rep["store"].startswith("stored picks not read") and not [k for k in store.puts if k.endswith(".csv")]


def test_a_push_to_a_branch_only_ever_dry_runs_the_download():
    """us-power-picks.yml runs on a push to claude/us-betfair-model-*: with the branch's code, so it must not write
    the picks the US bettor reads. The schedule and a manual run are not dry runs."""
    text = (Path(__file__).parents[1] / ".github" / "workflows" / "us-power-picks.yml").read_text()
    assert "DRY: ${{ github.event_name == 'push' && '--dry-run' || '' }}" in text
    assert 'python -m us.power_picks ${DAY:+--date "$DAY"} $DRY | tee power_picks.json' in text
    assert text.count("python -m us.power_picks") == 1


# ------------------------------------------------------------------------------- the first-seen stamp (us/panel.py)

def _filed(code, day, sha="aaaa"):
    return [dict(r, file=f"{code}_{day}.pdf", file_sha256_16=sha) for r in _rows(code, day)]


def test_a_file_keeps_the_stamp_of_the_run_that_first_stored_its_bytes():
    day = "2026-12-05"
    first = pp.first_seen(_filed("AQU", day), None, "2026-12-05T02:37:00Z")
    assert {r["fetched_at_utc"] for r in first} == {"2026-12-05T02:37:00Z"}
    stored = pd.DataFrame(first).to_csv(index=False).encode()
    # the run after the races downloads the same bytes again: the stamp does not move
    again = pp.first_seen(_filed("AQU", day), stored, "2026-12-06T02:37:00Z")
    assert {r["fetched_at_utc"] for r in again} == {"2026-12-05T02:37:00Z"}
    # other bytes under the same name are a new file, held from this run on
    changed = pp.first_seen(_filed("AQU", day, sha="bbbb"), stored, "2026-12-06T02:37:00Z")
    assert {r["fetched_at_utc"] for r in changed} == {"2026-12-06T02:37:00Z"}
    # a table stored before this column existed gives no stamp to carry
    old = pd.DataFrame(_filed("AQU", day)).to_csv(index=False).encode()
    assert {r["fetched_at_utc"] for r in pp.first_seen(_filed("AQU", day), old, "2026-12-06T02:37:00Z")} == {"2026-12-06T02:37:00Z"}


def test_the_stamp_goes_in_the_parsed_table_and_never_in_the_picks_the_bettor_reads(monkeypatch):
    parse = pytest.importorskip("us.power_picks_parse", reason="pdfplumber (us/requirements-picks.txt)")
    day, rows = "2026-12-05", {"AQU": _filed("AQU", "2026-12-05")}
    monkeypatch.setattr(parse, "parse_track", lambda path: rows[path.stem.split("_")[0]])
    monkeypatch.setattr(pp.time, "sleep", lambda s: None)
    store = _Store()
    pp.run_day(date(2026, 12, 5), store, _Session({"AQU": _Reply(200)}), pause=0, now="2026-12-05T02:37:00Z")
    picks = store.held["us/picks/2026-12-05.csv"]
    assert picks == pd.DataFrame(picks_rows("AQU", day, entries(rows["AQU"]))).to_csv(index=False).encode()
    assert b"fetched_at_utc" not in picks
    pp.run_day(date(2026, 12, 5), store, _Session({"AQU": _Reply(200)}), pause=0, now="2026-12-06T02:37:00Z")
    parsed = pd.read_csv(io.BytesIO(store.held["us/power_picks/parsed/2026-12-05.csv"]), dtype=str)
    assert set(parsed["fetched_at_utc"]) == {"2026-12-05T02:37:00Z"} and store.held["us/picks/2026-12-05.csv"] == picks

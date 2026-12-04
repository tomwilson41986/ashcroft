"""us/hrn_feed.py and us/hrn_parse.py: the HRN feed's database, read from a page fixture written for the parser.

The page below is a format fixture (names and figures invented for the code); no figure here is data."""
import pytest

from us import hrn_feed as f
from us.hrn_parse import SLUG2CODE


def test_morning_lines_convert_to_decimal():
    assert f.ml_decimal("5/2") == 3.5 and f.ml_decimal("8-5") == 2.6 and f.ml_decimal("") is None


def test_the_tracks_include_the_busiest_on_betfair():
    for slug in ("parx-racing", "gulfstream-park", "santa-anita", "charles-town", "turf-paradise"):
        assert slug in SLUG2CODE
    assert len(set(SLUG2CODE.values())) == len(SLUG2CODE)


def test_the_database_has_its_tables(tmp_path):
    con = f.connect(tmp_path / "x.sqlite")
    names = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    assert {"pages", "entries", "results", "exotics"} <= names


def test_the_feed_never_writes_into_the_repository():
    assert "contests" not in str(f.DEFAULT_DB) and f.S3_KEY.startswith("us/hrn/")


# ----------------------------------------------------------------------------------------------- the page fixture

def _row(program, pp, horse, ml, note="", scratched=False):
    """One runner's row in HRN's entries table as the pages of Nov 2026 write it (a format fixture: invented names)."""
    ml_cell = ('<p></p><p class="table-entries-scratch-sm"><abbr title="(Scratched)">SCR</abbr></p>' if scratched
               else f"<p>{ml}</p>")
    tr = '<tr class="scratched">' if scratched else "<tr>"
    prog = "" if scratched else f'<img alt="{program}" />'
    mark = "(Scratched)" if scratched else note
    return (f'{tr}<td data-label="Program Number: ">{prog}</td><td data-label="Post Position">{pp}</td>'
            f'<td data-label="Horse / Sire"><h4><a class="horse-link" href="#">{horse}</a><span class="small"></span></h4>'
            f'<p>Fixture Sire</p></td><td data-label="Trainer / Jockey"><p>Fixture Trainer</p><p>Fixture Jockey</p></td>'
            f'<td data-label="Scratched?" class="table-entries-scratch-col">{mark}</td>'
            f'<td data-label="Morning Line Odds">{ml_cell}</td></tr>')


def page(scratched=(), results=False):
    """A one-race HRN card: four runners and an also-eligible. ``scratched`` names the runners the page marks (their
    line is then blank, as on the real pages); ``results`` adds the payouts table (the evening page)."""
    runners = [("1", "1", "Fixture One", "Even", ""), ("2", "2", "Fixture Two", "3/1", ""),
               ("3", "3", "Fixture Three", "4/1", ""), ("4", "4", "Fixture Four", "9/1", ""),
               ("5", "5", "Fixture Five", "19/1", "(Also-eligible)")]
    rows = "".join(_row(pr, pp, h, ml, note, scratched=h in scratched) for pr, pp, h, ml, note in runners)
    pay = ('<table class="table table-hrn table-payouts"><tbody>'
           '<tr><td>Fixture One (90*)</td><td><img alt="1" /></td><td>$4.00</td><td>$3.00</td><td>$2.20</td></tr>'
           '<tr><td>Fixture Five</td><td><img alt="5" /></td><td>-</td><td>$5.00</td><td>$3.00</td></tr>'
           '</tbody></table><div class="mb-3 race-also-rans">Also rans: Fixture Two</div>') if results else ""
    return (f'<h2><a class="race-header" id="race-1">Fixture Park Race # 1, <time>12:05 PM</time></a></h2>'
            f'<table class="table table-sm table-hrn table-entries"><tbody>{rows}</tbody></table>{pay}')


def _db(tmp_path, morning=None, evening=None, slug="parx-racing", date="2026-12-02"):
    con = f.connect(tmp_path / "hrn.sqlite")
    for kind, html in (("morning", morning), ("evening", evening)):
        if html is not None:
            f.store(con, slug, date, kind, html, "fixture", 200, "2026-12-02T12:00:00Z")
    con.close()
    return str(tmp_path / "hrn.sqlite")


def _targets(track="Philadelphia", date="2026-12-02", names=("fixtureone", "fixturetwo", "fixturethree", "fixturefive")):
    import pandas as pd
    return pd.DataFrame({"market_id": 1, "selection_id": range(1, len(names) + 1), "track": track,
                         "meeting_date": date, "race_no": 1, "horse_norm": list(names)})


PARX = {"philadelphia": "parx-racing"}


# ------------------------------------------------------------------------------------- the join (review items 13-16)

def test_the_printed_line_reads_even_and_fractions():
    import math

    from us.hrn_join import line_decimal
    assert line_decimal("Even") == 2.0 and line_decimal("5/2") == 3.5 and line_decimal("8-5") == 2.6
    assert math.isnan(line_decimal("")) and math.isnan(line_decimal("SCR")) and math.isnan(line_decimal(None))


def test_the_line_is_normalised_over_every_listed_runner_scratched_and_also_eligible_included(tmp_path):
    import numpy as np

    from us.hrn_join import HRN_FEATURES, load_entries, ml_features
    e = ml_features(load_entries(_db(tmp_path, evening=page(results=True))))
    book = 1 / 2 + 1 / 4 + 1 / 5 + 1 / 10 + 1 / 20                       # all five listed runners, the AE too
    one = e[e["horse_norm"] == "fixtureone"].iloc[0]
    assert len(e) == 5 and one["ml_book"] == pytest.approx(book) and np.exp(one["ml_lp"]) == pytest.approx((1 / 2) / book)
    assert one["ml_listed"] == 5 and one["ml_line_share"] == 1.0
    assert "race_scratched" not in HRN_FEATURES and not {"scratched", "race_scratched"} & set(HRN_FEATURES)


def test_a_scratch_mark_does_not_move_any_runners_features(tmp_path):
    """The old join dropped a marked runner from the book (and counted the marks): a feature known only after the
    morning. The morning page here marks Fixture Four; the evening page prints every line."""
    import pandas as pd

    from us.hrn_join import HRN_FEATURES, load_entries, ml_features
    feats = [c for c in HRN_FEATURES if c != "ml_vs_hist"]
    plain = ml_features(load_entries(_db(tmp_path / "a", evening=page(results=True))))
    marked = ml_features(load_entries(_db(tmp_path / "b", morning=page(scratched=("Fixture Four",)),
                                          evening=page(results=True))))
    k = "horse_norm"
    pd.testing.assert_frame_equal(plain.sort_values(k)[[k] + feats].reset_index(drop=True),
                                  marked.sort_values(k)[[k] + feats].reset_index(drop=True))
    four = marked[marked[k] == "fixturefour"].iloc[0]
    assert four["ml_from"] == "evening" and four["ml_text"] == "9/1"     # the line came from the page that prints it
    assert set(marked.loc[marked[k] != "fixturefour", "ml_from"]) == {"morning"}


def test_a_card_whose_only_page_blanks_a_scratched_line_says_so(tmp_path):
    from us.hrn_join import load_entries, ml_features
    e = ml_features(load_entries(_db(tmp_path, morning=page(scratched=("Fixture Four",)))))
    assert len(e) == 5 and e["ml_listed"].iloc[0] == 5 and e["ml_line_share"].iloc[0] == 0.8
    assert e.loc[e["horse_norm"] == "fixturefour", "ml_missing"].iloc[0] == 1.0
    assert not e["ml_complete"].any()


def test_a_race_with_a_blanked_line_gives_no_morning_line_feature(tmp_path):
    """A blank may be a line the page took away with a scratch mark, so the book over the lines left is not a
    morning figure: 1/2 + 1/4 + 1/5 + 1/20 here against 1/2 + 1/4 + 1/5 + 1/10 + 1/20 on the full card. The model's
    features are empty for the whole race, and the join report counts it."""
    import numpy as np

    from us.hrn_join import HRN_FEATURES, LINE_COLUMNS, join, load_entries, ml_features
    card = load_entries(_db(tmp_path, morning=page(scratched=("Fixture Four",))))
    raw_book = ml_features(card, complete_only=False)
    assert raw_book["ml_book"].iloc[0] == pytest.approx(1 / 2 + 1 / 4 + 1 / 5 + 1 / 20)     # what a blank does
    e = ml_features(card)
    assert e[list(LINE_COLUMNS)].isna().all().all()
    assert not {"ml_line_share", "ml_missing"} & set(HRN_FEATURES)
    out, rep = join(_targets(), card, PARX)
    assert out[[c for c in HRN_FEATURES if c in out and c != "ml_listed"]].isna().all().all()
    assert rep["matched"] == 0 and rep["on_card"] == 4 and rep["on_card_in_a_race_with_a_missing_line"] == 4
    assert rep["hrn_races"] == 1 and rep["hrn_races_with_a_missing_line"] == 1 and rep["hrn_runners_in_those_races"] == 5
    assert np.isnan(out["ml_lp"]).all() and (out["hrn_ml_line_share"] == 0.8).all()


def test_an_also_eligible_with_a_bsp_keeps_its_line(tmp_path):
    import numpy as np

    from us.hrn_join import join, load_entries
    out, rep = join(_targets(), load_entries(_db(tmp_path, evening=page(results=True))), PARX)
    five = out[out["horse_norm"] == "fixturefive"].iloc[0]
    assert rep["matched"] == 4 and rep["on_card_also_eligible"] == 1 and five["hrn_also_eligible"] == 1
    assert np.exp(five["ml_lp"]) == pytest.approx((1 / 20) / (1 / 2 + 1 / 4 + 1 / 5 + 1 / 10 + 1 / 20))


def test_tracks_join_by_the_whole_name_in_the_table_never_by_a_word(tmp_path):
    import pandas as pd

    from us.hrn_join import join, load_entries
    e = load_entries(_db(tmp_path, evening=page(results=True)))
    t = pd.concat([_targets("Philadelphia"), _targets("Philadelphia Park Fixture"), _targets("Fixture Downs")])
    out, rep = join(t, e, {"Philadelphia": "parx-racing", "Fixture Downs": ""})
    assert rep["matched"] == 4 and len(out) == 12                       # the longer name holds the word and is not joined
    assert rep["tracks_not_in_the_map"] == {"Philadelphia Park Fixture": 4}
    assert rep["tracks_in_the_map_without_a_slug"] == {"Fixture Downs": 4}
    assert rep["by_track"]["Philadelphia Park Fixture"]["hrn_slug"] == "NOT IN THE MAP"


def test_covered_is_counted_by_track_day_not_by_date(tmp_path):
    """HRN holds Parx on 2 Dec only. A second mapped track racing that day is not covered (the old report counted
    it, because the date was held for some track)."""
    import pandas as pd

    from us.hrn_join import join, load_entries
    e = load_entries(_db(tmp_path, evening=page(results=True)))
    t = pd.concat([_targets("Philadelphia"), _targets("Laurel Park"), _targets("Philadelphia", date="2026-12-03")])
    _, rep = join(t, e, {"philadelphia": "parx-racing", "laurel park": "laurel-park"})
    assert rep["covered_track_days"] == 1 and rep["covered_track_days_rows"] == 4
    assert rep["by_track"]["Laurel Park"]["covered_track_days"] == 0 and rep["by_track"]["Philadelphia"]["track_days"] == 2
    assert rep["by_year"]["2026"]["mapped_track_days"] == 3 and rep["by_year"]["2026"]["covered_track_days"] == 1
    assert rep["match_rate_on_covered"] == 1.0 and rep["slugs_in_the_map_never_held"] == ["laurel-park"]


def test_two_pages_printing_different_lines_are_counted(tmp_path):
    from us.hrn_join import join, load_entries
    e = load_entries(_db(tmp_path, morning=page(), evening=page(results=True).replace("<p>3/1</p>", "<p>5/2</p>")))
    two = e[e["horse_norm"] == "fixturetwo"].iloc[0]
    assert two["ml_pages_disagree"] and two["ml_text"] == "3/1" and int(e["ml_pages_disagree"].sum()) == 1
    assert join(_targets(), e, PARX)[1]["hrn_runners_pages_disagree"] == 1


def test_the_track_table_is_explicit_and_names_only_slugs_the_feed_fetches():
    from us.hrn_join import TRACK_MAP, load_track_map
    m = load_track_map()
    assert TRACK_MAP.name == "hrn_track_map.csv" and m["philadelphia"] == "parx-racing"
    assert {v for v in m.values() if v} <= set(SLUG2CODE)
    assert all(k == k.strip().lower() for k in m)
    # whole names only: 'Delaware Park' and 'Delta Downs' are their own rows, a harness or quarter-horse meeting at a
    # track of the same name has no slug, and Belmont At The Big A is not Belmont Park or Aqueduct
    assert m["delaware park"] == "delaware-park" and m["delta downs"] == "delta-downs"
    assert m["woodb (harness)"] == "" and m["deltad (qh)"] == "" and m["belmont at the big a"] == ""
    assert m["mountaineer"] == m["mountaineer park"] == "mountaineer"


# ------------------------------------------------------------------------------- the feed (review items 15 and 22)

def test_the_racing_day_is_the_eastern_date_with_daylight_saving():
    import datetime as dt
    utc = dt.timezone.utc
    assert f.et_today(dt.datetime(2026, 7, 1, 4, 30, tzinfo=utc)) == "2026-07-01"     # 00:30 EDT (a fixed UTC-5: 30 June)
    assert f.et_today(dt.datetime(2026, 12, 1, 4, 30, tzinfo=utc)) == "2026-11-30"    # 23:30 EST


class _Resp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text


class _Session:
    """HRN stood in for: {slug: a list of answers, the last repeated}; every URL asked is kept."""
    def __init__(self, answers):
        self.answers, self.asked = {k: list(v) for k, v in answers.items()}, []

    def get(self, url, timeout=30):
        slug = url.split("/")[-2]
        self.asked.append(slug)
        a = self.answers[slug]
        return a.pop(0) if len(a) > 1 else a[0]


def _backfill(tmp_path, session, **kw):
    import argparse
    args = argparse.Namespace(db=str(tmp_path / "hrn.sqlite"), start="2026-12-01", end="2026-12-01", max_minutes=5,
                              refetch_legacy=False)
    vars(args).update(kw)
    f.backfill(args, session=session, sleep=lambda s: None)
    con = f.connect(args.db)
    pages = {r[0]: r[1:] for r in con.execute("select slug, http_status, attempts, length(body_zlib) from pages")}
    cards = {r[0] for r in con.execute("select distinct slug from entries")}
    con.close()
    return pages, cards


def test_the_backfill_stores_what_hrn_answered_and_asks_again_for_a_miss(tmp_path, monkeypatch):
    """Review item 15: any miss was written as a 404 with an empty body and never asked again. Now a 404 is a 404
    (asked once), a 200 with no entries is asked twice, a 503 up to four times, and a card that arrives is kept."""
    monkeypatch.setattr(f, "SLUG2CODE", {"aqueduct": "AQU", "del-mar": "DMR", "parx-racing": "PRX", "saratoga": "SAR",
                                         "woodbine": "WO"})
    s = _Session({"parx-racing": [_Resp(200, page(results=True))], "aqueduct": [_Resp(404, "not found")],
                  "del-mar": [_Resp(200, "<html>no card</html>")], "saratoga": [_Resp(503, "busy")],
                  "woodbine": [_Resp(503, "busy"), _Resp(503, "busy"), _Resp(200, page(results=True))]})
    pages, cards = _backfill(tmp_path, s)
    assert cards == {"parx-racing"}
    assert pages["aqueduct"][:2] == (404, 1) and pages["del-mar"][:2] == (200, 1)
    assert pages["saratoga"][:2] == (503, 1) and pages["woodbine"][:2] == (503, 1)      # never rewritten as a 404
    assert s.asked.count("saratoga") == 2                         # a 503 is tried once more inside the run
    s.asked.clear()
    pages, cards = _backfill(tmp_path, s)                         # the next night
    assert cards == {"parx-racing", "woodbine"} and pages["woodbine"][:2] == (200, 2)
    assert "parx-racing" not in s.asked and "aqueduct" not in s.asked                   # held; a real 404
    assert pages["del-mar"][:2] == (200, 2) and pages["saratoga"][:2] == (503, 2)
    for _ in range(4):
        s.asked.clear()
        pages, _ = _backfill(tmp_path, s)
    assert pages["saratoga"][:2] == (503, 4) and s.asked == []    # settled: asked four times in all, then left


def test_a_failed_request_is_tried_again_and_stored_as_nothing(tmp_path, monkeypatch):
    import requests

    class Down(_Session):
        def get(self, url, timeout=30):
            self.asked.append(url)
            raise requests.ConnectionError("fixture: no route")
    monkeypatch.setattr(f, "SLUG2CODE", {"parx-racing": "PRX"})
    s = Down({})
    pages, cards = _backfill(tmp_path, s)
    assert pages == {} and cards == set() and len(s.asked) == 2


def test_the_misses_written_before_the_fix_are_left_alone_unless_asked_for(tmp_path, monkeypatch):
    """A row written before 4 Dec 2026: status 404, empty body, attempts NULL (what HRN answered is not known)."""
    monkeypatch.setattr(f, "SLUG2CODE", {"parx-racing": "PRX"})
    con = f.connect(tmp_path / "hrn.sqlite")
    con.execute("insert into pages (slug, race_date, kind, fetched_at_utc, url, http_status, body_zlib) values "
                "('parx-racing', '2026-12-01', 'evening', '2026-12-02T08:30:00Z', 'fixture', 404, x'')")
    con.commit(); con.close()
    s = _Session({"parx-racing": [_Resp(200, page(results=True))]})
    pages, cards = _backfill(tmp_path, s)
    assert s.asked == [] and cards == set() and pages["parx-racing"][:2] == (404, None)
    pages, cards = _backfill(tmp_path, s, refetch_legacy=True)
    assert s.asked == ["parx-racing"] and cards == {"parx-racing"} and pages["parx-racing"][:2] == (200, 1)


def test_a_database_from_before_the_fix_gains_the_attempts_column(tmp_path):
    import sqlite3
    con = sqlite3.connect(tmp_path / "old.sqlite")
    con.execute("create table pages (slug text, race_date text, kind text, fetched_at_utc text, url text, "
                "http_status int, body_zlib blob, primary key (slug, race_date, kind))")
    con.execute("insert into pages values ('parx-racing', '2026-12-01', 'evening', 'x', 'fixture', 404, x'')")
    con.commit(); con.close()
    con = f.connect(tmp_path / "old.sqlite")
    assert [r[1] for r in con.execute("pragma table_info(pages)")][-1] == "attempts"
    assert con.execute("select http_status, attempts from pages").fetchall() == [(404, None)]
    assert f.settled((404, None), False) is True and f.settled((404, None), False, refetch_legacy=True) is False
    assert f.settled(None, False) is False and f.settled((503, 3), False) is False and f.settled((503, 9), True) is True


def test_an_empty_page_or_an_error_never_erases_a_card_already_held(tmp_path):
    con = f.connect(tmp_path / "hrn.sqlite")
    args = ("parx-racing", "2026-12-02", "morning")
    assert f.store(con, *args, page(), "fixture", 200, "2026-12-02T12:47:00Z")[0] == 5
    assert f.store(con, *args, "<html>maintenance</html>", "fixture", 200, "2026-12-02T16:11:00Z") == (0, 0, 0)
    f.record_miss(con, *args, "fixture", 503, "2026-12-02T16:11:00Z", "busy")
    assert con.execute("select count(*) from entries").fetchone()[0] == 5
    assert con.execute("select http_status, fetched_at_utc, attempts from pages").fetchall() == [(200, "2026-12-02T12:47:00Z", 1)]

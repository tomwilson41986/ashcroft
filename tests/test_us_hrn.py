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

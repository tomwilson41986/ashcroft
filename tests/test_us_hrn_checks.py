"""us/finish_order_check.py and us/hrn_lastfig.py on hand-built fixtures.

Every page, horse, figure, track-day and DRF row here is a FIXTURE written for the test (invented names, invented
figures): none is a real race, a real HRN figure or a real DRF result."""

import json
import sqlite3

import pandas as pd
import pytest

from us import finish_order_check as foc
from us import hrn_feed as feed
from us import hrn_lastfig as lf

SLUG = "parx-racing"                      # SLUG2CODE -> PRX; the DRF fixture uses the same code


def runner_row(program, horse, last="", scratched=False):
    """One runner in HRN's entries table as the Nov 2026 pages write it (format fixture)."""
    small = f'<span class="small">({last})</span>' if last != "" else '<span class="small"></span>'
    prog = "" if scratched else f'<img alt="{program}" />'
    mark = "(Scratched)" if scratched else ""
    return (f'<tr><td>{prog}</td><td>{program}</td><td><h4><a class="horse-link" href="#">{horse}</a>{small}</h4>'
            f'<p>Fixture Sire</p></td><td><p>Fixture Trainer</p><p>Fixture Jockey</p></td><td>{mark}</td>'
            f'<td><p>5/1</p></td></tr>')


def race_html(race, field, placed=(), also=(), note="", lasts=None, scratched=()):
    """One race chunk. ``field`` the card (program order), ``placed`` [(horse, figure, preliminary)], ``also`` the
    also-rans line in the order printed, ``note`` free text printed under the race (a footnote)."""
    lasts = lasts or {}
    rows = "".join(runner_row(str(i + 1), h, lasts.get(h, ""), h in scratched) for i, h in enumerate(field))
    html = (f'<h2><a class="race-header" id="race-{race}">Fixture Park Race # {race}, <time>1:00 PM</time></a></h2>'
            f'<table class="table table-entries"><tbody>{rows}</tbody></table>')
    if placed:
        body = "".join(f'<tr><td>{h} ({fig}{"*" if pre else ""})</td><td><img alt="{field.index(h) + 1}" /></td>'
                       f'<td>$4.00</td><td>$3.00</td><td>$2.20</td></tr>' for h, fig, pre in placed)
        html += f'<table class="table table-payouts"><tbody>{body}</tbody></table>'
    if also:
        html += f'<div class="mb-3 race-also-rans">Also rans: {", ".join(also)}</div>'
    if note:
        html += f'<div class="race-footnote">{note}</div>'
    return html


FIELD = ["Alpha Fix", "Bravo Fix", "Charlie Fix", "Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"]


def drf_db(path, races):
    """A DRF fixture with the three tables the check reads. ``races``: [(track, date, race, top3, also_rans)]."""
    con = sqlite3.connect(path)
    con.executescript("""
      create table races (id integer primary key, track_id text, country text, race_date text, race_number int,
                          day_evening text);
      create table runners (id integer primary key, race_id int, finish_position int, horse_name text);
      create table also_rans (id integer primary key, race_id int, list_order int, horse_name text);""")
    for i, (track, date, race, top, also) in enumerate(races, 1):
        con.execute("insert into races values (?,?,?,?,?,?)", (i, track, "USA", date, race, "D"))
        for p, h in enumerate(top, 1):
            con.execute("insert into runners (race_id, finish_position, horse_name) values (?,?,?)", (i, p, h))
        for o, h in enumerate(also, 1):
            con.execute("insert into also_rans (race_id, list_order, horse_name) values (?,?,?)", (i, o, h))
    con.commit()
    con.close()
    return str(path)


def hrn_db(path, pages):
    """An HRN feed database (us.hrn_feed's own schema and store) from [(slug, date, kind, html, fetched_at)]."""
    con = feed.connect(path)
    for slug, date, kind, html, fetched in pages:
        feed.store(con, slug, date, kind, html, "fixture", 200, fetched)
    con.close()
    return str(path)


# --------------------------------------------------------------------------------------------- the order parse

def test_the_page_order_gives_each_starter_its_printed_position():
    html = race_html(1, FIELD, placed=[("Charlie Fix", 90, False), ("Alpha Fix", 85, False), ("Golf Fix", 80, False),
                                       ("Bravo Fix", 78, False)],
                     also=["Foxtrot Fix", "Delta Fix", "Echo Fix"], note="Echo Fix was eased in the stretch.")
    o = foc.page_order(html, SLUG, "2026-07-01")
    assert list(o["horse"]) == ["Charlie Fix", "Alpha Fix", "Golf Fix", "Bravo Fix", "Foxtrot Fix", "Delta Fix", "Echo Fix"]
    assert list(o["pos_in_page"]) == [1, 2, 3, 4, 5, 6, 7]
    assert list(o["section"]) == ["placed"] * 4 + ["also_ran"] * 3
    assert set(o["track"]) == {"PRX"} and o["eased"].all() and not o["dq"].any()
    assert list(o.loc[o["section"] == "also_ran", "program"]) == ["6", "4", "5"]   # from the same page's card


def test_a_horse_name_holding_the_word_is_not_an_eased_flag():
    o = foc.page_order(race_html(1, ["Eased Up Fix", "Bravo Fix", "Charlie Fix"],
                                 placed=[("Bravo Fix", 80, False)], also=["Eased Up Fix", "Charlie Fix"]),
                       SLUG, "2026-07-01")
    assert not o["eased"].any()        # names on the card, the payouts and the also-rans line are never read as flags
    o2 = foc.page_order(race_html(1, ["Bravo Fix", "Charlie Fix"], placed=[("Bravo Fix", 80, False)],
                                  also=["Charlie Fix"], note="Charlie Fix disqualified and placed last."),
                        SLUG, "2026-07-01")
    assert o2["dq"].all() and not o2["eased"].any()


# ------------------------------------------------------------------------------------- the join and the counting

def _hrn_frame(races):
    return pd.concat([foc.page_order(race_html(r, FIELD, placed=[(h, 80, False) for h in top], also=also, note=note),
                                     SLUG, date) for date, r, top, also, note in races], ignore_index=True)


def test_races_join_on_date_track_race_and_names_and_matches_are_counted(tmp_path):
    top = ["Alpha Fix", "Bravo Fix", "Charlie Fix"]
    h = _hrn_frame([("2026-07-01", 1, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"], ""),
                    ("2026-07-01", 2, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"], "DQ: Echo Fix"),
                    ("2026-07-02", 1, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"], ""),
                    ("2026-07-03", 1, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"], "")])
    d = foc.drf_orders(drf_db(tmp_path / "drf.sqlite", [
        ("PRX", "2026-07-01", 1, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"]),   # the same order
        ("PRX", "2026-07-01", 2, top, ["Echo Fix", "Delta Fix", "Foxtrot Fix", "Golf Fix"]),   # two swapped
        ("PRX", "2026-07-02", 1, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"]),
        ("GP", "2026-07-03", 1, top, ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"])]))   # another track
    assert set(d.loc[d["section"] == "also_ran", "drf_pos"]) == {4, 5, 6, 7}
    _, rows, rep = foc.compare(h, d)
    assert rep["races_on_both"] == 3 and rep["comparable_races"] == 3
    assert rep["races_full_match"] == 2 and rep["races_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert rep["also_ran_found_in_drf"] == 12 and rep["also_ran_positions_equal"] == 10
    assert rep["positions_rate"] == pytest.approx(10 / 12, abs=1e-4) and rep["verdict"] == "fail"
    assert rep["misses_by_dq"]["True"]["races_missed"] == 1 and rep["misses_by_dq"]["False"]["races_missed"] == 0
    assert rep["misses_by_track"]["PRX"]["positions_missed"] == 2
    assert len(rows) == 21 and rows["equal"].sum() == 19


def test_all_equal_passes_and_a_name_missing_from_drf_is_not_a_full_match(tmp_path):
    top = ["Alpha Fix", "Bravo Fix", "Charlie Fix"]
    also = ["Golf Fix", "Delta Fix", "Foxtrot Fix", "Echo Fix"]
    h = _hrn_frame([("2026-07-01", r, top, also, "") for r in range(1, 6)])
    d = foc.drf_orders(drf_db(tmp_path / "drf.sqlite", [("PRX", "2026-07-01", r, top, also) for r in range(1, 6)]))
    _, _, rep = foc.compare(h, d)
    assert rep["races_rate"] == 1.0 and rep["positions_rate"] == 1.0 and rep["verdict"] == "pass"
    # the program control: Golf (7), Delta (4), ... is not program order, nor alphabetical
    c = rep["controls_on_races_with_two_or_more_also_rans"]
    assert c["hrn_list_alphabetical"] == 0 and c["hrn_list_in_program_order"] == 0
    d2 = foc.drf_orders(drf_db(tmp_path / "drf2.sqlite", [("PRX", "2026-07-01", 1, top, also[:3])]))
    _, _, rep2 = foc.compare(h[h["race"] == 1], d2)
    assert rep2["races_full_match"] == 0 and rep2["also_ran_not_found_in_drf"] == 1 and rep2["positions_rate"] == 1.0


def test_the_pass_rule_is_exact_and_never_decided_by_a_rounded_rate():
    """4,899 full matches in 4,999 races is 97.9996%: it rounds to 0.98 at 4 places but is under the bar."""
    def table(full, n):
        return pd.DataFrame({"track": "PRX", "race_date": "2026-07-01", "race": range(n), "full_match": [True] * full
                             + [False] * (n - full), "names_equal": True, "hrn_also_rans": 1, "also_ran_found": 1,
                             "also_ran_equal": 1, "eased": False, "dq": False, "hrn_also_rans_alphabetical": False,
                             "drf_also_rans_alphabetical": False, "hrn_also_rans_program_order": None,
                             "placed_found": 0, "placed_equal": 0})
    under = foc.summarise(table(4899, 4999))
    assert under["races_rate"] == 0.98 and under["verdict"] == "fail"
    assert foc.summarise(table(98, 100))["verdict"] == "pass"


def test_a_name_twice_or_two_drf_cards_set_the_race_aside(tmp_path):
    top = ["Alpha Fix", "Bravo Fix", "Charlie Fix"]
    h = _hrn_frame([("2026-07-01", 1, top, ["Delta Fix", "Delta Fix"], "")])
    d = foc.drf_orders(drf_db(tmp_path / "drf.sqlite", [("PRX", "2026-07-01", 1, top, ["Delta Fix", "Echo Fix"])]))
    _, _, rep = foc.compare(h, d)
    assert rep["set_aside"]["a name twice or blank on the HRN page"] == 1 and rep["comparable_races"] == 0
    assert rep["verdict"].startswith("no data found")


def test_the_read_end_to_end_from_the_two_databases(tmp_path):
    top = ["Alpha Fix", "Bravo Fix", "Charlie Fix"]
    also = ["Delta Fix", "Echo Fix", "Foxtrot Fix", "Golf Fix"]
    page = race_html(1, FIELD, placed=[(h, 80, False) for h in top], also=also)
    db = hrn_db(tmp_path / "hrn.sqlite", [(SLUG, "2026-07-01", "evening", page, "2026-07-02T03:00:00Z")])
    drf = drf_db(tmp_path / "drf.sqlite", [("PRX", "2026-07-01", 1, top, also)])
    out = tmp_path / "out"
    assert foc.main(["--hrn-db", db, "--drf-db", drf, "--out", str(out)]) == 0
    rep = json.loads((out / "finish_order_check.json").read_text())
    assert rep["verdict"] == "pass" and rep["comparable_races"] == 1 and rep["hrn_pages"]["evening_pages_parsed"] == 1
    assert (out / "finish_order_rows.parquet").exists()


def test_no_drf_database_reads_nothing_and_says_so(tmp_path, capsys):
    assert foc.main(["--hrn-db", "x", "--drf-db", str(tmp_path / "absent.sqlite"), "--out", str(tmp_path)]) == 1
    assert "no data found" in capsys.readouterr().out


def test_the_read_needs_its_registration_and_is_read_once(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    led = tmp_path / "ledger.jsonl"
    led.write_text("")
    with pytest.raises(SystemExit, match="not registered"):
        foc.guard_read("us-hrn-order-check-1207", led)
    led.write_text(json.dumps({"tag": "us-hrn-order-check-1207", "kind": "preregistration"}) + "\n")
    assert foc.guard_read("us-hrn-order-check-1207", led)["kind"] == "preregistration"
    led.write_text(led.read_text() + json.dumps({"tag": "us-hrn-order-check-1207", "kind": "result"}) + "\n")
    with pytest.raises(SystemExit, match="read once"):
        foc.guard_read("us-hrn-order-check-1207", led)


def test_both_registered_tags_are_in_the_ledger_with_their_pass_rules():
    from us.benter import registration
    for tag, words in ((foc.TAG, (">= 98%", ">= 99%")), (lf.TAG, ("= 0", ">= 97%"))):
        reg, _ = registration(tag)
        assert reg is not None and reg["kind"] == "preregistration"
        assert all(w in reg["reading"] for w in words)


# ----------------------------------------------------------------------------------------- the next-card figure

def _three_days(evening_lasts=None, day2_morning=True):
    """Fixture archive: Alpha and Bravo run on 1 Jul (Alpha placed 88, Bravo an also-ran); both are carded on 8 Jul,
    whose morning page prints their '(last)' figures 88 and 71; Bravo runs again on 15 Jul."""
    d1 = race_html(1, ["Alpha Fix", "Bravo Fix", "Charlie Fix"], placed=[("Alpha Fix", 88, False),
                                                                          ("Charlie Fix", 80, True)],
                   also=["Bravo Fix"])
    lasts = {"Alpha Fix": 88, "Bravo Fix": 71}
    d2m = race_html(3, ["Alpha Fix", "Bravo Fix"], lasts=lasts)
    d2e = race_html(3, ["Alpha Fix", "Bravo Fix"], lasts=evening_lasts or lasts,
                    placed=[("Bravo Fix", 93, False)], also=["Alpha Fix"])
    d3 = race_html(2, ["Bravo Fix", "Delta Fix"], lasts={"Bravo Fix": 93}, placed=[("Delta Fix", 75, False)],
                   also=["Bravo Fix"])
    pages = [(SLUG, "2026-07-01", "evening", d1, "2026-07-02T03:00:00Z")]
    if day2_morning:
        pages.append(("laurel-park", "2026-07-08", "morning", d2m, "2026-07-08T11:00:00Z"))
    pages += [("laurel-park", "2026-07-08", "evening", d2e, "2026-07-09T03:00:00Z"),
              (SLUG, "2026-07-15", "evening", d3, "2026-07-16T03:00:00Z")]
    return pages


def _run(tmp_path, pages):
    db = hrn_db(tmp_path / "hrn.sqlite", pages)
    cards, pays, _ = lf.read_pages(db)
    res, lst = lf.read_tables(db)
    out, rep = lf.backfill(res, lst, cards, pays)
    return out.set_index(["race_date", "horse_norm"]), rep, cards, pays


def test_the_figure_comes_from_the_next_card_with_available_from_its_fetch_time(tmp_path):
    out, rep, _, _ = _run(tmp_path, _three_days())
    a = out.loc[("2026-07-01", "alphafix")]
    b = out.loc[("2026-07-01", "bravofix")]
    assert a["backfig"] == 88 and a["next_kind"] == "morning" and a["available_from"] == "2026-07-08T11:00:00Z"
    assert a["next_slug"] == "laurel-park" and a["next_date"] == "2026-07-08" and a["missing_reason"] == ""
    assert b["backfig"] == 71 and not b["placed"]                       # an also-ran's figure, from its next card
    b2 = out.loc[("2026-07-08", "bravofix")]
    assert b2["backfig"] == 93 and b2["available_from"] == "2026-07-16T03:00:00Z" and b2["next_kind"] == "evening"
    assert out.loc[("2026-07-15", "bravofix")]["missing_reason"] == "no later card held"
    assert out.loc[("2026-07-01", "charliefix")]["missing_reason"] == "no later card held"
    assert rep["rows_in_minus_out_equals_dropped"] and rep["duplicates_on_the_key"] == 0
    assert rep["available_from_after_the_run_day"] == rep["with_a_backfig"]


def test_the_evening_page_is_used_only_without_a_morning_body(tmp_path):
    out, _, _, _ = _run(tmp_path, _three_days(day2_morning=False))
    a = out.loc[("2026-07-01", "alphafix")]
    assert a["next_kind"] == "evening" and a["available_from"] == "2026-07-09T03:00:00Z"


def test_a_next_run_held_without_its_card_gives_no_figure():
    res = pd.DataFrame([{"slug": SLUG, "race_date": "2026-07-01", "race": 1, "finish": "1", "horse": "Alpha Fix",
                         "speed": "88"},
                        {"slug": "x", "race_date": "2026-07-05", "race": 1, "finish": "also-ran", "horse": "Alpha Fix",
                         "speed": ""}])
    lst = pd.DataFrame([{"slug": "laurel-park", "race_date": "2026-07-08", "race": 3, "horse": "Alpha Fix"}])
    o, _ = lf.backfill(res, lst, lf.page_cards("", "", "", "", "")[0], lf.page_cards("", "", "", "", "")[1])
    assert o.set_index("race_date").loc["2026-07-01", "missing_reason"] == "next run held without its card"


def test_placed_match_counts_equal_figures(tmp_path):
    out, _, _, _ = _run(tmp_path, _three_days())
    pm = lf.placed_match(out.reset_index())
    # Alpha 88 -> 88 on the next card; Bravo 93 on 8 Jul -> 93; Charlie and Delta have no later card
    assert pm["placed_with_both"] == 2 and pm["equal"] == 2 and pm["rate"] == 1.0


def test_morning_vs_evening_counts_differences_and_leaves_scratch_marks_aside(tmp_path):
    _, _, cards, pays = _run(tmp_path, _three_days())
    same = lf.morning_vs_evening(cards, pays)
    assert same["track_days_both"] == 1 and same["runners_on_both"] == 2 and same["differences"] == 0
    # the evening page printing that day's figure for Bravo (93): one difference, two numbers, equal to the payout
    _, _, cards2, pays2 = _run(tmp_path / "b", _three_days(evening_lasts={"Alpha Fix": 88, "Bravo Fix": 93}))
    leak = lf.morning_vs_evening(cards2, pays2)
    assert leak["differences"] == 1 and leak["differences_two_numbers"] == 1
    assert leak["of_differences_evening_equals_that_days_payout_figure"] == 1
    # a blank against a number is a difference too
    _, _, cards3, pays3 = _run(tmp_path / "c", _three_days(evening_lasts={"Alpha Fix": 88, "Bravo Fix": ""}))
    assert lf.morning_vs_evening(cards3, pays3)["differences_morning_number_evening_blank"] == 1


def test_a_scratch_marked_runners_difference_is_not_counted():
    m = race_html(1, ["Alpha Fix", "Bravo Fix"], lasts={"Alpha Fix": 80, "Bravo Fix": 70})
    e = race_html(1, ["Alpha Fix", "Bravo Fix"], lasts={"Alpha Fix": 80, "Bravo Fix": 99}, scratched=("Bravo Fix",))
    cm, _ = lf.page_cards(m, SLUG, "2026-07-01", "morning", "t1")
    ce, pe = lf.page_cards(e, SLUG, "2026-07-01", "evening", "t2")
    r = lf.morning_vs_evening(pd.concat([cm, ce], ignore_index=True), pe)
    assert r["differences"] == 0 and r["not_judged_scratch_marked_differences"] == 1


def test_the_lastfig_read_end_to_end(tmp_path):
    db = hrn_db(tmp_path / "hrn.sqlite", _three_days())
    out = tmp_path / "out"
    assert lf.main(["--hrn-db", db, "--out", str(out)]) == 0
    rep = json.loads((out / "hrn_lastfig_check.json").read_text())
    assert rep["verdict"] == "pass" and rep["morning_vs_evening"]["differences"] == 0
    got = pd.read_parquet(out / "hrn_lastfig.parquet")
    assert {"available_from", "missing_reason", "backfig"} <= set(got.columns)


def test_the_checks_open_both_databases_read_only(tmp_path):
    db = hrn_db(tmp_path / "hrn.sqlite", _three_days())
    con = lf._connect(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("delete from pages")
    con.close()
    con = foc._connect(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("delete from results")
    con.close()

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

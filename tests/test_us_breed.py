"""us/breed.py on hand-built tables (test fixtures: every horse, track row and price here is made up)."""
import pandas as pd
import pytest

from us import breed


def test_betfairs_own_marks_are_read_from_the_track_name():
    assert breed.marker("Meadow (Harness)") == breed.R_HARNESS
    assert breed.marker("Meadow(harness)") == breed.R_HARNESS
    assert breed.marker("Fraserd (Harness) (Us) Downs") == breed.R_HARNESS
    assert breed.marker("Hawth Harness") == breed.R_HARNESS_WORD
    assert breed.marker("Remp (Qh)") == breed.R_QH and breed.marker("Sunray (QH) (Us) Park") == breed.R_QH
    for plain in ("Charles Town", "Meadow", "Harrahs", "Remp", None, "Qh Park"):
        assert breed.marker(plain) is None


def test_the_country_tag_is_taken_off_a_name():
    assert breed.clean("Remington (Us) Park") == "Remington Park"
    assert breed.clean("Remington Park (Us") == "Remington Park"
    assert breed.clean("Charlt Us)") == "Charlt" and breed.clean("Santa Anita Park Us") == "Santa Anita Park"
    assert breed.clean("Sunp (") == "Sunp" and breed.clean("Remington  Park") == "Remington Park"
    assert breed.clean("Belmont At The Big A") == "Belmont At The Big A"          # 'Us' inside a word is not a tag


@pytest.mark.parametrize("short,full", [("Charlt", "Charles Town"), ("Prisled", "Presque Isle Downs"),
                                        ("Tpara", "Turf Paradise"), ("Willrd", "Will Rogers Downs"),
                                        ("Mount P", "Mountaineer Park"), ("Lonestar Park", "Lone Star Park"),
                                        ("Woodb", "Woodbine"), ("Forte", "Fort Erie")])
def test_an_abbreviation_is_the_starts_of_the_words_in_order(short, full):
    assert breed.abbreviates(short, full)


def test_a_word_gives_its_first_letter_and_then_later_letters_in_order():
    assert breed.abbreviates("Keenl", "Keeneland")                       # KEEN-e-L-and
    assert breed.related("Keenland", "Keeneland") and breed.related("Monmmouth Park", "Monmouth Park")
    assert not breed.abbreviates("Delaw", "Delta Downs")                 # the w is not the start of Downs
    assert not breed.abbreviates("Enela", "Keeneland")                   # not from the word's first letter


@pytest.mark.parametrize("short,full", [("Parx", "Philadelphia"), ("Prlsled", "Presque Isle Downs"),
                                        ("Indiana", "Horseshoe Indianapolis"), ("Ch", "Charles Town"),
                                        ("Town", "Charles Town"), ("Charit", "Charles Town")])
def test_what_is_not_an_abbreviation(short, full):
    assert not breed.abbreviates(short, full)


def test_an_abbreviation_that_fits_two_tracks_is_not_unambiguous():
    names = ["Sunland Park", "Sunray Park", "Charles Town", "Turf Paradise", "Turfway Park", "Sam Houston"]
    assert breed.unambiguous_abbreviation("Charlt", "Charles Town", names)
    assert not breed.unambiguous_abbreviation("Sunp", "Sunland Park", names)
    assert not breed.unambiguous_abbreviation("Turf", "Turf Paradise", names)
    assert breed.unambiguous_abbreviation("Sunr", "Sunray Park", names)
    assert breed.unambiguous_abbreviation("Sam Houston Race Park", "Sam Houston", names)     # the longer way round


def _best(own=0.0, harness=0.0, qh=0.0):
    return {"own": own, "harness": harness, "quarter horse": qh}


def test_the_rule_merges_on_an_abbreviation_or_on_shared_runners_and_on_nothing_else():
    names = ["Charles Town", "Philadelphia", "Sunland Park", "Sunray Park", "Keeneland"]
    d = breed.decide("Charlt", "Charles Town", names, _best())
    assert d["merged"] == "yes" and d["canonical"] == "Charles Town" and "abbreviation" in d["basis"]
    d = breed.decide("Parx", "Philadelphia", names, _best(own=0.8))
    assert d["merged"] == "yes" and "shared runners 80%" in d["basis"]
    d = breed.decide("Parx", "Philadelphia", names, _best(own=0.3))            # by eye alone is not a ground
    assert d["merged"] == "no" and d["canonical"] == "Parx" and d["basis"].startswith("UNMERGED")
    d = breed.decide("Sunp", "Sunland Park", names, _best())
    assert d["merged"] == "no" and "more than one track" in d["basis"]
    assert breed.decide("Sunp", "Sunland Park", names, _best(own=0.5))["merged"] == "yes"
    assert breed.decide("Keeneland", "Keeneland", names, _best())["basis"] == "its own name"
    d = breed.decide("Sunrp", "Sunray Park", ["Sunray Park"], _best(), abbreviation=False)      # runners_only
    assert d["merged"] == "no" and "withdrawn" in d["basis"]
    assert breed.decide("Sunrp", "Sunray Park", ["Sunray Park"], _best(own=0.6), abbreviation=False)["merged"] == "yes"


def test_the_rule_gives_a_breed_on_a_mark_or_on_shared_runners():
    assert breed.decide("Meadow (Harness)", "Meadow (Harness)", [], _best())["breed"] == "harness"
    assert breed.decide("Remp (Qh)", "Remp (Qh)", [], _best())["breed"] == "quarter horse"
    d = breed.decide("Meadow", "Meadow", [], _best(harness=0.9))
    assert d["breed"] == "harness" and d["merged"] == "no"
    assert breed.decide("Meadow", "Meadow", [], _best(harness=0.4))["breed"] == ""


def _targets():
    """Fixture. Horses a-e run at 'Oldp' in 2020 and at 'Old Park' in 2021 (one track, renamed); f and g run at
    'Trotter (Harness)' and at the unmarked 'Trotter'; h runs at 'Dash (Qh)'; a also once at 'Elsewhere'."""
    rows = []
    mk = [0]

    def add(day, track, horses, bsp=4.0):
        mk[0] += 1
        for i, h in enumerate(horses):
            rows.append((mk[0], i + 1, day, track, h, bsp, int(i == 0)))
    add("2020-12-01", "Oldp", "abcde")
    add("2020-12-20", "Oldp", "abcde")
    add("2021-01-10", "Old Park", "abcde")
    add("2021-02-01", "Old Park", "abcd")
    add("2021-02-10", "Elsewhere", "a")
    add("2019-05-01", "Trotter (Harness)", "fg")
    add("2019-05-10", "Trotter", "fg")
    add("2019-05-20", "Trotter (Harness)", "fg")
    add("2019-06-01", "Dash (Qh)", "h")
    t = pd.DataFrame(rows, columns=["market_id", "selection_id", "meeting_date", "track", "horse_norm", "bsp", "won"])
    t.loc[t["track"] == "Dash (Qh)", "bsp"] = float("nan")          # a row with no BSP is counted apart
    t["distance_m"], t["race_type"] = 1200.0, "Clm"
    return t


def test_neighbours_are_the_same_names_nearest_runs_at_another_spelling():
    nb = breed.neighbours(_targets())
    oldp_next = nb[(nb["track"] == "Oldp") & (nb["side"] == "next")]
    assert len(oldp_next) == 5 and set(oldp_next["other"]) == {"Old Park"}        # the 20 Dec runs, each to Old Park
    assert nb[(nb["track"] == "Oldp") & (nb["side"] == "prev")].empty
    assert set(nb[nb["track"] == "Trotter"]["other"]) == {"Trotter (Harness)"}
    assert not ((nb["track"] == nb["other"]).any())


def test_the_evidence_merges_the_renamed_track_and_finds_the_unmarked_harness_spelling(monkeypatch):
    monkeypatch.setattr(breed, "MIN_NEIGHBOURS", 4)                 # the fixture is small
    proposed = [{"betfair_track": "Oldp", "proposed_canonical": "Xyz Racing"},      # not an abbreviation: runners only
                {"betfair_track": "Old Park", "proposed_canonical": "Xyz Racing"},
                {"betfair_track": "Trotter", "proposed_canonical": "Trotter"}]
    rows, info = breed.evidence(_targets(), proposed)
    by = {r["betfair_track"]: r for r in rows}
    assert by["Oldp"]["merged"] == "yes" and by["Oldp"]["canonical"] == "Xyz Racing"
    assert by["Oldp"]["n_tail"] == 5 and by["Oldp"]["own_tail"] == 5
    assert by["Trotter"]["breed"] == "harness" and by["Trotter"]["harness_all"] == 4
    assert by["Trotter (Harness)"]["breed"] == "harness" and by["Dash (Qh)"]["breed"] == "quarter horse"
    assert by["Elsewhere"]["merged"] == "no" and by["Elsewhere"]["basis"] == "its own name"
    assert "Elsewhere" in info["spellings_not_in_the_proposals"]


def test_a_spelling_next_to_a_proved_harness_spelling_is_found_on_the_second_pass(monkeypatch):
    """Fixture: m-p run at 'Pacer (Harness)', then twice at the unmarked 'Pacer', then once at 'Pacer Us)'. The
    last spelling's only nearest runs are at 'Pacer', which carries no mark: the first pass proves 'Pacer' (4 of
    its 8 nearest other runs are at the marked spelling), the second then counts it for 'Pacer Us)'."""
    monkeypatch.setattr(breed, "MIN_NEIGHBOURS", 4)
    rows = []
    for i, (day, track) in enumerate([("2019-05-01", "Pacer (Harness)"), ("2019-05-10", "Pacer"),
                                      ("2019-05-20", "Pacer"), ("2019-05-30", "Pacer Us)")]):
        rows += [(i, j, day, track, h, 4.0, 0, 1609.3, "Stks") for j, h in enumerate("mnop")]
    t = pd.DataFrame(rows, columns=["market_id", "selection_id", "meeting_date", "track", "horse_norm", "bsp", "won",
                                    "distance_m", "race_type"])
    by = {r["betfair_track"]: r for r in breed.evidence(t, [])[0]}
    assert by["Pacer"]["breed"] == "harness" and by["Pacer"]["harness_all"] == 4 and by["Pacer"]["n_all"] == 8
    assert by["Pacer Us)"]["harness_all"] == 0                        # no marked neighbour at all
    assert by["Pacer Us)"]["breed"] == "harness" and "first pass" in by["Pacer Us)"]["basis"]


def test_a_short_band_is_quarter_horse_only_at_a_spelling_whose_runners_race_nowhere_longer(monkeypatch):
    """Fixture: at 'Mixed Park' q1-q3 race only at 300 m, one of their meetings under a (Qh) mark; at 'Dash Park'
    t1-t3 race once at 400 m (a two-year-old dash) and then at 1200 m. Both sit in the 250-450 band."""
    rows, mk = [], [0]

    def add(day, track, horses, dist):
        mk[0] += 1
        rows.extend((mk[0], i + 1, day, track, h, 4.0, 0, dist, "Clm") for i, h in enumerate(horses))
    for day in ("2020-01-01", "2020-01-20", "2020-02-10"):
        add(day, "Mixed Park", ["q1", "q2", "q3"], 300.0)
    add("2020-03-01", "Mixed Park (Qh)", ["q1", "q2", "q3"], 300.0)
    add("2020-01-05", "Dash Park", ["t1", "t2", "t3"], 400.0)
    for day in ("2020-01-25", "2020-02-15"):
        add(day, "Dash Park", ["t1", "t2", "t3"], 1200.0)
    t = pd.DataFrame(rows, columns=["market_id", "selection_id", "meeting_date", "track", "horse_norm", "bsp", "won",
                                    "distance_m", "race_type"])
    monkeypatch.setattr(breed, "MIN_NEIGHBOURS", 3)
    ev = breed.distance_evidence(t, {})
    cell = {(r["betfair_track"], r["from_m"]): r for r in ev}
    # the q rows: 3 + 6 + 6 nearest runs, all short or marked; the t dash: 3 nearest runs, none short
    assert cell[("Mixed Park", 250)]["nearest_other_runs"] == 15 and cell[("Mixed Park", 250)]["breed"] == "quarter horse"
    assert cell[("Dash Park", 250)]["nearest_other_runs"] == 3 and cell[("Dash Park", 250)]["breed"] == ""
    total = cell[(breed.ALL_TRACKS, 250)]
    assert total["rows"] == 12 and total["nearest_other_runs"] == 18 and total["breed"] == ""    # a total drops nothing
    assert ("Dash Park", 1100) not in cell and cell[(breed.ALL_TRACKS, 1100)]["rows"] == 6        # long bands: totals only

    bands = [(r["betfair_track"], float(r["from_m"]), float(r["to_m"]), r["breed"]) for r in ev if r["breed"]]
    assert bands == [("Mixed Park", 250.0, 450.0, "quarter horse")]
    d, rep = breed.apply(t, {}, bands)
    assert rep["dropped"][breed.R_QH] == 3 and rep["dropped"][breed.R_QH_DISTANCE] == 9
    assert set(d["track"]) == {"Dash Park"} and len(d) == 9 and rep["rows_in_minus_out_equals_dropped"]
    assert sorted(d["distance_m"].unique()) == [400.0, 1200.0]       # the dash is kept: its runners race on


def test_apply_drops_by_reason_renames_and_accounts_for_every_row():
    canon = {"Oldp": {"canonical": "Old Park", "merged": "yes", "breed": "", "proposed_canonical": "Old Park", "basis": "x"},
             "Old Park": {"canonical": "Old Park", "merged": "no", "breed": "", "proposed_canonical": "Old Park", "basis": "its own name"},
             "Trotter": {"canonical": "Trotter", "merged": "no", "breed": "harness", "proposed_canonical": "Trotter", "basis": "x"},
             "Elsewhere": {"canonical": "Elsewhere", "merged": "no", "breed": "", "proposed_canonical": "Old Park",
                           "basis": "UNMERGED: not an abbreviation"}}
    t = _targets()
    d, rep = breed.apply(t, canon, [])
    assert rep["rows_in"] == len(t) == 27 and rep["rows_out"] == len(d) == 20 and rep["rows_in_minus_out_equals_dropped"]
    assert rep["dropped"][breed.R_HARNESS] == 4 and rep["dropped"][breed.R_HARNESS_FILE] == 2
    assert rep["dropped"][breed.R_QH] == 1 and rep["dropped_with_a_bsp"][breed.R_QH] == 0
    assert {"track": "Trotter", "reason": breed.R_HARNESS_FILE, "rows": 2} in rep["dropped_by_track"]
    assert set(d["track"]) == {"Old Park", "Elsewhere"} and rep["tracks"]["spellings_dropped"] == 3
    assert set(d.loc[d["track"] == "Old Park", "track_betfair"]) == {"Oldp", "Old Park"}
    assert rep["merged"] == {"Old Park": {"Oldp": 10}} and rep["tracks"]["rows_renamed"] == 10
    assert rep["tracks"]["names_out"] == 2 and rep["tracks"]["spellings_kept"] == 3
    assert rep["unmerged_proposals"]["Elsewhere"]["proposed"] == "Old Park"
    assert list(t.columns) == [c for c in d.columns if c != "track_betfair"]       # the input is not changed
    assert "track_betfair" not in t


def test_apply_with_no_map_uses_the_marks_alone():
    d, rep = breed.apply(_targets(), {}, [])
    assert rep["dropped"][breed.R_HARNESS] == 4 and rep["dropped"][breed.R_HARNESS_FILE] == 0
    assert "Trotter" in set(d["track"]) and rep["spellings_not_in_the_map"] == "no map file"


def test_the_proposals_file_names_each_spelling_once_and_only_unmarked_tracks_as_targets():
    rows = breed.read_csv(breed.PROPOSED_FILE)
    names = [r["betfair_track"] for r in rows]
    assert len(names) == len(set(names)) == 208
    for r in rows:
        if r["proposed_canonical"] != r["betfair_track"]:
            assert breed.marker(r["betfair_track"]) is None and breed.marker(r["proposed_canonical"]) is None
            assert r["proposed_canonical"] in names               # a canonical name is one Betfair itself writes


DISTANCE_FILE_HELD = False       # the per-spelling file is written by the next evidence run


def test_the_committed_map_is_the_evidence_runs_and_merges_only_into_unmarked_names():
    canon = breed.load_canon()
    assert len(canon) == 208 and "us-breed.yml run 47337862244" in breed.CANON_FILE.read_text().splitlines()[2]
    merged = {s: r for s, r in canon.items() if r["merged"] == "yes"}
    assert len(merged) == 97
    for s, r in merged.items():
        assert breed.marker(s) is None and breed.marker(r["canonical"]) is None and not r["breed"]
        assert r["canonical"] in canon and canon[r["canonical"]]["merged"] == "no"      # no chain of merges
        assert "unambiguous abbreviation" in r["basis"] or "shared runners" in r["basis"]
    assert merged["Charlt"]["canonical"] == "Charles Town" and merged["Parx"]["canonical"] == "Philadelphia"
    assert merged["Keenl"]["canonical"] == "Keeneland"
    for s in ("Sunp", "Sunrp", "Turf", "Indiana"):                    # proposed, not proved: left as Betfair wrote them
        assert canon[s]["merged"] == "no" and canon[s]["basis"].startswith("UNMERGED")
    proved = sorted(s for s, r in canon.items() if r["breed"] == "harness" and not r["mark"])
    assert proved == ["Dover (Us) Downs", "Doverd", "Harrahs", "Harrahs (Us) Philadelphia", "Mohawk", "Plain",
                      "Plain Park", "Plainridge", "Plainridge (Us) Park"]
    assert canon["Meadow"]["breed"] == ""                             # a mixed spelling: kept, and said so
    cells = breed.load_distance_bands()
    assert DISTANCE_FILE_HELD == breed.DISTANCE_FILE.exists()
    assert (cells or not DISTANCE_FILE_HELD) and all(c[3] == "quarter horse" and c[2] <= breed.BAND_TOP_M and c[0] in canon for c in cells)
    assert not [c for c in cells if c[0].startswith("Mountaineer") or c[0] == "Mountp"]      # no quarter horses there

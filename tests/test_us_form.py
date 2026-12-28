"""us/form_history.py, us/form_features.py and us/form_read.py. Every horse, trainer, track, price, result and
speed figure here is a FIXTURE written by hand (or dealt by a seeded generator) for the test: none is a real race, a
real HRN figure or a real Betfair price."""

import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us import benter, config, form_features as ff, form_history as fh, form_read as fr

SLUG = "fixture-park"
TMAP = {"fixture park": SLUG, "no slug downs": ""}
FIELD = ["Alpha Fixture", "Bravo Fixture", "Charlie Fixture", "Delta Fixture", "Echo Fixture", "Foxtrot Fixture"]
TRAINERS = ["T One", "T One", "T Two", "T Two", "T Three", "T Three"]
JOCKEYS = ["J One", "J Two", "J Three", "J One", "J Two", "J Three"]


def results_rows(day, race=1, order=FIELD, speeds=(100, 95, 90, 85), slug=SLUG):
    """FIXTURE results of one race: the first four placed with a figure, the rest on the also-rans line."""
    rows = []
    for i, h in enumerate(order):
        placed = i < len(speeds)
        rows.append({"slug": slug, "race_date": day, "race": race, "finish": str(i + 1) if placed else "also-ran",
                     "program": str(i + 1) if placed else "", "horse": h, "speed": str(speeds[i]) if placed else ""})
    return rows


def entries_rows(day, race=1, field=FIELD, kind="evening", slug=SLUG, trainers=TRAINERS, jockeys=JOCKEYS):
    return [{"slug": slug, "race_date": day, "kind": kind, "race": race, "program": str(i + 1), "pp": str(i + 1),
             "horse": h, "sire": "Sire Fixture", "trainer": trainers[i % len(trainers)],
             "jockey": jockeys[i % len(jockeys)], "scratched": 0, "also_eligible": 0} for i, h in enumerate(field)]


def header_rows(day, race=1, distance_m=1207.0, surface="dirt", slug=SLUG, kind="evening"):
    return [{"slug": slug, "race_date": day, "race": race, "kind": kind, "distance_m": distance_m,
             "surface": surface, "race_class": "claiming", "claim_price_usd": 5000.0, "purse_usd": 10000.0}]


def archive(days=("2026-03-01", "2026-03-10", "2026-03-20"), orders=None, **kw):
    """FIXTURE archive: the same six horses run on each day; ``orders`` gives each day's finishing order."""
    res, ent, hd = [], [], []
    for i, day in enumerate(days):
        order = (orders or {}).get(day, FIELD[i:] + FIELD[:i])
        res += results_rows(day, order=order)
        ent += entries_rows(day)
        hd += header_rows(day, **(kw.get(day, {})))
    return pd.DataFrame(res), pd.DataFrame(ent), pd.DataFrame(hd)


def feats_for(res, ent, hd, day):
    _, f, _ = fr.build(res, ent, hd)
    return ff.block(f[f["race_date"] == day], fh.KEY).set_index("horse")


# ----------------------------------------------------------------------------------------------------- the history

def test_history_is_one_row_a_starter_with_the_field_and_the_position_share():
    res, ent, hd = archive(days=("2026-03-01",))
    h, rep = fh.history(res, ent, hd)
    assert len(h) == 6 and rep["starters_out"] == 6 and rep["rows_in_minus_out_equals_dropped"]
    h = h.set_index("horse")
    assert (h["field"] == 6).all()
    assert h.loc["Alpha Fixture", "fin_share"] == pytest.approx(1 / 6) and h.loc["Alpha Fixture", "won"] == 1
    assert h.loc["Delta Fixture", "fin_share"] == pytest.approx(4 / 6)
    # an also-ran's position is not printed: both sit in the middle of fifth and sixth
    assert h.loc["Echo Fixture", "fin_share"] == h.loc["Foxtrot Fixture", "fin_share"] == pytest.approx(5.5 / 6)
    assert np.isnan(h.loc["Echo Fixture", "finish_pos"]) and np.isnan(h.loc["Echo Fixture", "speed"])
    assert h.loc["Alpha Fixture", "speed"] == 100 and h.loc["Alpha Fixture", "trainer"] == "t one"
    assert h.loc["Alpha Fixture", "sire"] == "Sire Fixture" and h.loc["Alpha Fixture", "surface"] == "dirt"
    assert h.loc["Alpha Fixture", "distance_m"] == 1207.0 and h.loc["Alpha Fixture", "race_class"] == "claiming"
    assert rep["with"]["a speed figure"] == 4 and rep["placed_rows"] == 4 and rep["dates"] == ["2026-03-01"] * 2


def test_a_name_twice_in_a_race_and_a_blank_name_are_dropped_and_counted():
    res, ent, hd = archive(days=("2026-03-01",))
    extra = pd.DataFrame([{"slug": SLUG, "race_date": "2026-03-01", "race": 1, "finish": "also-ran", "program": "",
                           "horse": "Alpha Fixture", "speed": ""},
                          {"slug": SLUG, "race_date": "2026-03-01", "race": 1, "finish": "also-ran", "program": "",
                           "horse": " ", "speed": ""}])
    h, rep = fh.history(pd.concat([extra, res], ignore_index=True), ent, hd)
    assert rep["dropped"] == {"no horse name, race or date": 1, "the name twice in one race": 1}
    assert rep["rows_in_minus_out_equals_dropped"] and len(h) == 6
    assert h.set_index("horse").loc["Alpha Fixture", "finish_pos"] == 1          # the placed row is the one kept


def test_a_starter_missing_from_the_card_keeps_its_row_with_no_connections():
    res, ent, hd = archive(days=("2026-03-01",))
    h, rep = fh.history(res, ent[ent["horse"] != "Bravo Fixture"], hd.iloc[:0])
    h = h.set_index("horse")
    assert h.loc["Bravo Fixture", "trainer"] == "" and rep["with"]["a trainer"] == 5
    assert h["surface"].isna().all() and rep["with"]["a surface"] == 0


def test_the_card_reads_the_morning_page_first_and_the_history_the_evening_page():
    res, ent, hd = archive(days=("2026-03-01",))
    morning = pd.DataFrame(entries_rows("2026-03-01", kind="morning", jockeys=["J Morning"]))
    both = pd.concat([ent, morning], ignore_index=True)
    assert set(fh.card(both, "morning")["jockey"]) == {"j morning"}
    assert "j morning" not in set(fh.history(res, both, hd)[0]["jockey"])
    hd2 = pd.concat([hd, pd.DataFrame(header_rows("2026-03-01", surface="turf", kind="morning"))], ignore_index=True)
    assert set(fh.today(both, hd2)["surface"]) == {"turf"}                        # what the morning page printed
    assert set(fh.history(res, both, hd2)[0]["surface"]) == {"dirt"}              # what it was run on


PAGE = """<html><body>
<a class="race-header" id="race-1"> Fixture Park Race # 1, <time class="race-time" datetime="2026-03-01T18:00:00Z">1:00 PM</time></a>
<div class="col race-distance"> 6F, Dirt, $5,000 Claiming </div>
<div class="col race-restrictions"> Fillies | 3 Year Olds </div>
<div class="col race-purse"> Purse: $10,000 </div>
<table class="table-entries"><tr><td>1</td><td>1</td><td><div class="race-distance">1M, Turf, Allowance</div></td></tr></table>
<a class="race-header" id="race-2"> Fixture Park Race # 2, <time class="race-time" datetime="2026-03-01T18:30:00Z">1:30 PM</time></a>
<div class="col race-distance"> 1 1/16M, Turf, Allowance </div>
<div class="col race-purse"> Purse: $30,000 </div>
<table class="table-entries"><tr><td>1</td></tr></table>
</body></html>"""


def test_the_readers_open_the_database_read_only_and_the_cut_page_gives_the_same_headers(tmp_path):
    from us import hrn_feed, hrn_header
    db = tmp_path / "fixture.sqlite"
    con = sqlite3.connect(db)
    con.executescript(hrn_feed.SCHEMA)
    con.execute(f"insert into pages {hrn_feed.PAGE_COLS} values (?,?,?,?,?,?,?,?)",
                (SLUG, "2026-03-01", "evening", "2026-03-02T05:00:00Z", "fixture", 200, zlib.compress(PAGE.encode()), 1))
    con.execute(f"insert into pages {hrn_feed.PAGE_COLS} values (?,?,?,?,?,?,?,?)",
                (SLUG, "2026-03-02", "evening", "2026-03-03T05:00:00Z", "fixture", 404, b"", 1))
    for r in results_rows("2026-03-01"):
        con.execute("insert into results values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r["slug"], "FXT", r["race_date"], r["race"], r["finish"], r["program"], r["horse"], r["speed"],
                     None, None, None, "2026-03-02T05:00:00Z", "fixture"))
    con.commit()
    con.close()
    assert hrn_header.parse_headers(fh.trim(PAGE), SLUG, "2026-03-01") == hrn_header.parse_headers(PAGE, SLUG, "2026-03-01")
    hd, rep = fh.read_headers(str(db))
    assert rep == {"pages": 2, "pages_without_a_body": 1, "pages_unreadable": 0, "pages_with_a_header": 1, "header_rows": 2}
    assert list(hd["surface"]) == ["dirt", "turf"] and hd["distance_m"].iloc[0] == pytest.approx(6 * config.FURLONG_M, abs=0.1)
    assert len(fh.read_results(str(db))) == 6 and len(fh.read_entries(str(db))) == 0
    with pytest.raises(sqlite3.OperationalError):                                 # read-only: nothing can be written
        fh._connect(str(db)).execute("delete from results")


# ---------------------------------------------------------------------------------------------------- the features

def test_the_block_is_ten_columns_and_none_is_named_like_an_outcome():
    assert len(ff.COLUMNS) == 10 and len(set(ff.COLUMNS)) == 10
    assert not {c.lower() for c in ff.COLUMNS} & benter.OUTCOME_COLUMNS
    assert fr.COLUMNS == ["p_bsp", *ff.COLUMNS]


def test_a_runner_reads_only_runs_dated_before_its_race():
    res, ent, hd = archive()
    f1 = feats_for(res, ent, hd, "2026-03-01")
    assert (f1["n_runs"] == 0).all() and (f1["spd_none"] == 1).all() and (f1["runs"] == 0).all()
    assert (f1[["spd_last_z", "spd_best3_z", "days_since", "fin_last", "surf_switch", "dist_switch"]] == 0).all().all()
    f2 = feats_for(res, ent, hd, "2026-03-10")
    assert (f2["n_runs"] == 1).all() and (f2["days"] == 9).all()                  # the run of 1 March, not its own
    assert f2.loc["Alpha Fixture", "spd_last"] == 100 and np.isnan(f2.loc["Echo Fixture", "spd_last"])
    assert f2.loc["Echo Fixture", "spd_none"] == 1 and f2.loc["Alpha Fixture", "spd_none"] == 0
    f3 = feats_for(res, ent, hd, "2026-03-20")
    assert (f3["n_runs"] == 2).all() and (f3["days"] == 10).all()
    # 10 March finished Bravo, Charlie, Delta, Echo (figures 100, 95, 90, 85), then Foxtrot and Alpha unplaced
    assert f3.loc["Echo Fixture", "spd_last"] == 85 and f3.loc["Alpha Fixture", "spd_last"] == 100   # Alpha: 1 March's
    assert f3.loc["Alpha Fixture", "spd_best3"] == 100 and f3.loc["Bravo Fixture", "spd_best3"] == 100
    assert np.isnan(f3.loc["Foxtrot Fixture", "spd_last"]) and f3.loc["Foxtrot Fixture", "spd_none"] == 1
    assert f3.loc["Alpha Fixture", "fin_last_raw"] == pytest.approx(5.5 / 6)


def test_the_z_scores_are_within_the_race_over_the_runners_that_have_a_figure():
    res, ent, hd = archive()
    f = feats_for(res, ent, hd, "2026-03-10")
    x = np.array([100.0, 95.0, 90.0, 85.0])
    assert np.allclose(f.loc[FIELD[:4], "spd_last_z"], (x - x.mean()) / x.std())
    assert (f.loc[FIELD[4:], "spd_last_z"] == 0).all()
    assert abs(f["fin_last"].sum()) < 1e-9 and f.loc["Alpha Fixture", "fin_last"] < 0 < f.loc["Echo Fixture", "fin_last"]
    assert (f["days_since"] == 0).all()                                            # every runner 9 days: no spread
    assert np.allclose(f["runs"], np.log(2.0))


def test_the_switch_flags_need_both_races_printed():
    kw = {"2026-03-10": {"surface": "turf", "distance_m": 1207.0 + config.FURLONG_M},
          "2026-03-20": {"surface": "turf", "distance_m": 1207.0 + config.FURLONG_M + 50.0}}
    res, ent, hd = archive(**kw)
    f2 = feats_for(res, ent, hd, "2026-03-10")
    assert (f2["surf_switch"] == 1).all() and (f2["dist_switch"] == 1).all()       # dirt to turf, a furlong further
    f3 = feats_for(res, ent, hd, "2026-03-20")
    assert (f3["surf_switch"] == 0).all() and (f3["dist_switch"] == 0).all()       # turf again, 50 m further
    f2 = feats_for(res, ent, hd[hd["race_date"] != "2026-03-01"], "2026-03-10")    # the last run's header not held
    assert (f2["surf_switch"] == 0).all() and (f2["dist_switch"] == 0).all()


def test_a_trainers_rate_is_day_lagged_and_shrunk_to_the_prior():
    res, ent, hd = archive()
    f1 = feats_for(res, ent, hd, "2026-03-01")
    assert (f1["tr_runs"] == 0).all() and np.allclose(f1["tr_wr"], np.log(ff.PRIOR_WIN))     # no earlier day
    f2 = feats_for(res, ent, hd, "2026-03-10")
    # 1 March: T One trained Alpha (won) and Bravo: 1 win from 2 runs; the 10 March races are not counted
    assert f2.loc["Alpha Fixture", "tr_wins"] == 1 and f2.loc["Alpha Fixture", "tr_runs"] == 2
    assert f2.loc["Alpha Fixture", "tr_wr"] == pytest.approx(np.log((1 + ff.PRIOR_K * ff.PRIOR_WIN) / (2 + ff.PRIOR_K)))
    assert f2.loc["Charlie Fixture", "tr_wins"] == 0 and f2.loc["Charlie Fixture", "tr_runs"] == 2
    assert f2.loc["Alpha Fixture", "jk_wins"] == 1 and f2.loc["Delta Fixture", "jk_wins"] == 1      # J One rode both


def test_two_races_on_a_day_do_not_feed_each_others_connections():
    res, ent, hd = archive(days=("2026-03-01",))
    other = ["Golf Fixture", "Hotel Fixture", "India Fixture", "Juliet Fixture", "Kilo Fixture", "Lima Fixture"]
    res = pd.concat([res, pd.DataFrame(results_rows("2026-03-01", race=2, order=other))], ignore_index=True)
    ent = pd.concat([ent, pd.DataFrame(entries_rows("2026-03-01", race=2, field=other))], ignore_index=True)
    hd = pd.concat([hd, pd.DataFrame(header_rows("2026-03-01", race=2))], ignore_index=True)
    _, f, _ = fr.build(res, ent, hd)
    assert (f["tr_runs"] == 0).all() and (f["jk_runs"] == 0).all()                 # race 1 is the same day as race 2


def test_a_name_twice_on_a_day_never_reads_the_other_row():
    res, ent, hd = archive(days=("2026-03-01",))
    res2 = pd.DataFrame(results_rows("2026-03-01", slug="other-park", order=["Alpha Fixture", "Zulu Fixture"], speeds=(60, 50)))
    ent2 = pd.DataFrame(entries_rows("2026-03-01", slug="other-park", field=["Alpha Fixture", "Zulu Fixture"]))
    _, f, rep = fr.build(pd.concat([res, res2], ignore_index=True), pd.concat([ent, ent2], ignore_index=True), hd)
    assert rep["a_name_twice_on_one_day"] == 1
    assert (f.loc[f["horse"] == "Alpha Fixture", "n_runs"] == 0).all()


# -------------------------------------------------------------------------------------------------- the leak check

def test_scrambling_a_day_moves_nothing_on_that_day_and_something_after():
    res, ent, hd = archive()
    out = fr.leak_check(res, ent, hd, "2026-03-10")
    assert out["result_rows_scrambled"] == 6 and out["card_runners_that_day"] == 6
    assert out["moved_that_day"] == 0 and out["ok"]
    assert out["card_runners_in_the_days_after"] == 6 and out["moved_in_the_days_after"] > 0 and out["scramble_is_live"]


def test_the_leak_check_catches_a_feature_that_reads_its_own_day(monkeypatch):
    res, ent, hd = archive()
    honest = ff.raw

    def leaky(runners, hist):                                   # a same-day read: the day's own figure as 'last'
        out = honest(runners, hist)
        own = hist.set_index(fh.KEY + ["horse_norm"])["speed"]
        out["spd_last"] = out.set_index(fh.KEY + ["horse_norm"]).index.map(own).to_numpy()
        return out

    monkeypatch.setattr(ff, "raw", leaky)
    out = fr.leak_check(res, ent, hd, "2026-03-10")
    assert out["moved_that_day"] > 0 and not out["ok"]


def test_a_day_with_no_card_is_not_a_pass():
    res, ent, hd = archive()
    assert not fr.leak_check(res, ent, hd, "2026-03-05")["ok"]


# -------------------------------------------------------------------------------------------------------- the join

def targets(day="2026-03-10", market=101, field=FIELD, track="Fixture Park", race=1, bsp=4.0, winner=0) -> pd.DataFrame:
    """FIXTURE Betfair targets: the join's columns and, beside them, the result the join must not read."""
    return pd.DataFrame([{"market_id": market, "selection_id": market * 100 + i, "horse": h,
                          "horse_norm": fh.norm(h), "track": track, "meeting_date": day, "race_no": float(race),
                          "bsp": bsp + i, "won": int(i == winner), "ipmin": 1.01} for i, h in enumerate(field)])


def test_the_join_keeps_whole_races_and_says_why_a_race_is_dropped():
    res, ent, hd = archive()
    _, feats, _ = fr.build(res, ent, hd)
    t = pd.concat([targets(market=101),                                                      # whole
                   targets(market=102, day="2026-03-20", field=FIELD + ["Stranger Fixture"]),   # a runner not on the card
                   targets(market=103, day="2026-03-11"),                                    # no card that day
                   targets(market=104, track="No Slug Downs"), targets(market=105, track="Unknown Park"),
                   targets(market=106, race=7),                                              # race not on the card
                   targets(market=107, day="2026-03-01"), targets(market=108, day="2026-03-01")],   # doubled
                  ignore_index=True)
    t.loc[(t["market_id"] == 101) & (t["horse"] == "Foxtrot Fixture"), "bsp"] = np.nan       # a non-runner: no BSP
    j, rep = fr.join(t, feats, TMAP)
    assert set(j["market_id"]) == {101} and len(j) == 5 and "won" not in j and "ipmin" not in j
    assert rep["betfair_rows_without_a_bsp_dropped"] == 1 and rep["races_joined_whole"] == 1
    assert rep["races_dropped"] == {"track has no HRN slug": 2, "no HRN card for the track that day": 1,
                                    "more than one Betfair market for the race": 2, "race not on the HRN card": 1,
                                    "a runner not on the HRN card": 1}
    assert rep["races_in_minus_joined_equals_dropped"] and rep["betfair_races"] == 8
    by = {r["betfair_track"]: r for r in rep["by_track"]}
    assert by["Fixture Park"]["races"] == 6 and by["Fixture Park"]["races_joined_whole"] == 1
    assert by["No Slug Downs"]["hrn_slug"] is None and by["No Slug Downs"]["race_join_rate"] == 0
    assert (j["n_runs"] == 1).all()                                                # the history came with the join


def test_december_is_never_joined_and_the_join_reads_no_result():
    res, ent, hd = archive(days=("2026-03-01", "2026-11-30", "2026-12-01"))
    _, feats, _ = fr.build(res, ent, hd)
    t = pd.concat([targets(market=101, day="2026-11-30"), targets(market=102, day="2026-12-01")], ignore_index=True)
    j, rep = fr.join(t, feats, TMAP)
    assert set(j["meeting_date"]) == {"2026-11-30"} and rep["betfair_rows_in_the_window"] == 6
    assert len(fr.cut(res, "race_date")["race_date"].unique()) == 2
    j2, _ = fr.join(t.drop(columns=["won", "ipmin"]), feats, TMAP)                 # the same without any result
    pd.testing.assert_frame_equal(j, j2)
    assert not set(fr.JOIN_COLUMNS) & benter.OUTCOME_COLUMNS
    assert list(fr.fold_of(pd.Series(["2026-04-30", "2026-05-01", "2026-08-31", "2026-09-01", "2026-11-30"]))) == \
        ["history only (before the fit fold)", "fit", "fit", "score", "score"]


# -------------------------------------------------------------------------------------------------------- the read

def dealt_races(n_races: int, gamma: float, seed: int, date: str, first_market: int = 1) -> pd.DataFrame:
    """FIXTURE. Races of 6-12 runners with the ten block columns dealt at random; the winner is drawn from
    p ~ p_bsp * exp(gamma * spd_last_z). No real race, price or figure."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        k = int(rng.integers(6, 13))
        p = rng.dirichlet(np.ones(k) * 2.0)
        x = rng.normal(size=(k, len(ff.COLUMNS)))
        w = p * np.exp(gamma * x[:, 0])
        won = rng.choice(k, p=w / w.sum())
        for i in range(k):
            rows.append({"market_id": first_market + r, "selection_id": i, "meeting_date": date, "bsp": 1.0 / p[i],
                         "won": int(i == won), **dict(zip(ff.COLUMNS, x[i]))})
    return pd.DataFrame(rows)


SPEC = {"fit": fr.FIT, "score": fr.SCORE, "columns": fr.COLUMNS, "min_score_races": 300,
        "history_from": fr.HISTORY_FROM, "untouched_from": fr.UNTOUCHED_FROM, "control_seed": fr.CONTROL_SEED}


def _prepared(gamma, seed):
    rows = pd.concat([dealt_races(1500, gamma, seed, "2026-06-01"),
                      dealt_races(1500, gamma, seed + 1, "2026-10-01", first_market=10_000)], ignore_index=True)
    return benter.prepare_block(rows, fr.COLUMNS)[0]


def test_a_planted_block_passes_and_its_shuffle_gives_no_gain():
    out = fr.evaluate(_prepared(0.4, 3), SPEC)
    assert out["verdict"] == "pass" and out["fit_fold"]["races"] == out["score_fold"]["races"] == 1500
    b = out["stage_b"]
    assert b["ci90"][1] < 0 and b["likelihood_ratio"]["out_of_sample"] > 0
    assert b["coef"]["spd_last_z"] == pytest.approx(0.4, abs=0.1) and abs(out["stage_a"]["beta"] - 1) < 0.15
    c = out["shuffled_control"]
    assert out["control_gives_no_gain"] and c["ci90"][1] >= 0 and abs(c["coef"]["spd_last_z"]) < 0.1


def test_a_block_of_noise_fails_and_too_few_races_is_underpowered():
    d = _prepared(0.0, 5)
    out = fr.evaluate(d, SPEC)
    assert out["verdict"] == "fail" and out["stage_b"]["ci90"][1] >= 0
    assert fr.evaluate(d, {**SPEC, "min_score_races": 2500})["verdict"] == "underpowered"
    assert fr.evaluate(d[d["meeting_date"] == "2026-06-01"], SPEC)["verdict"].startswith("no data found")


def test_the_shuffle_keeps_each_races_rows_and_moves_only_the_block():
    d = _prepared(0.0, 7)
    s = fr.shuffle_block(d)
    assert (s[["market_id", "selection_id", "bsp", "won"]].to_numpy() == d[["market_id", "selection_id", "bsp", "won"]].to_numpy()).all()
    assert not np.allclose(s[list(ff.COLUMNS)].to_numpy(), d[list(ff.COLUMNS)].to_numpy())
    a = d.groupby("market_id")[list(ff.COLUMNS)].sum().to_numpy()
    assert np.allclose(a, s.groupby("market_id")[list(ff.COLUMNS)].sum().to_numpy())


def test_the_read_needs_its_registration_and_the_code_must_match_it(tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text("")
    with pytest.raises(SystemExit, match="not registered"):
        benter.spec_for_read(fr.TAG, led)
    reg = {"when": "2026-12-04T13:00Z", "kind": "preregistration", "tag": fr.TAG, "spec": {**SPEC, "min_score_races": 2500}}
    led.write_text(json.dumps(reg) + "\n")
    fr.spec_check(benter.spec_for_read(fr.TAG, led))
    for k, v in (("score", ["2026-09-01", "2026-12-31"]), ("columns", fr.COLUMNS[:-1]), ("untouched_from", "2027-01-01")):
        with pytest.raises(SystemExit, match=k):
            fr.spec_check({**reg["spec"], k: v})
    led.write_text(json.dumps(reg) + "\n" + json.dumps({"when": "2026-12-04T14:00Z", "kind": "result", "tag": fr.TAG}) + "\n")
    with pytest.raises(SystemExit, match="read once"):
        benter.spec_for_read(fr.TAG, led)


def test_the_ledger_line_of_this_read_says_what_the_code_holds():
    reg, _ = benter.registration(fr.TAG)
    assert reg is not None and reg["n_rules"] == 1 and reg["sport"] == "horse_racing"
    fr.spec_check(reg["spec"])


def test_a_read_from_the_command_line_stops_before_anything_is_loaded(monkeypatch, tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text("")
    monkeypatch.setattr(fr, "_db", lambda arg: pytest.fail("the database was opened before the registration was read"))
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)         # off Actions first: the ledger is what stops it
    with pytest.raises(SystemExit, match="--tag"):
        fr.main(["--read", "--tag", "something-else", "--ledger", str(led)])
    with pytest.raises(SystemExit, match="not registered"):
        fr.main(["--read", "--tag", fr.TAG, "--ledger", str(led)])
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    with pytest.raises(SystemExit, match="only from workflow_dispatch"):
        fr.main(["--read", "--tag", fr.TAG])


def test_counts_end_to_end_on_a_fixture_archive_print_no_result(tmp_path, capsys, monkeypatch):
    from us import hrn_feed
    days = ("2026-03-14", "2026-03-21", "2026-06-13", "2026-10-17")
    res, ent, _ = archive(days=days)
    db = tmp_path / "fixture.sqlite"
    con = sqlite3.connect(db)
    con.executescript(hrn_feed.SCHEMA)
    for r in res.to_dict("records"):
        con.execute("insert into results values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r["slug"], "FXT", r["race_date"], r["race"], r["finish"], r["program"], r["horse"], r["speed"],
                     None, None, None, "fixture", "fixture"))
    for e in ent.to_dict("records"):
        con.execute("insert into entries values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (e["slug"], "FXT", e["race_date"], e["kind"], e["race"], e["program"], e["pp"], e["horse"], e["sire"],
                     e["trainer"], e["jockey"], "5/1", 6.0, 0, 0, "", "", "fixture", "fixture"))
    for day in days:
        con.execute(f"insert into pages {hrn_feed.PAGE_COLS} values (?,?,?,?,?,?,?,?)",
                    (SLUG, day, "evening", "fixture", "fixture", 200, zlib.compress(PAGE.encode()), 1))
    con.commit()
    con.close()
    t = pd.concat([targets(market=100 + i, day=d) for i, d in enumerate(days)], ignore_index=True)
    t.to_parquet(tmp_path / "targets.parquet")
    monkeypatch.setattr("us.hrn_join.load_track_map", lambda *a, **k: TMAP)
    assert fr.main(["--counts", "--db", str(db), "--targets", str(tmp_path / "targets.parquet")]) == 0
    text = capsys.readouterr().out
    rep = json.loads(text)
    assert rep["mode"] == "counts" and "read" not in rep and "prepare" not in rep
    assert rep["join"]["races_joined_whole"] == 4 and rep["history"]["starters_out"] == 24
    assert [c["ok"] for c in rep["leak_check"]] == [True, True, True]
    assert rep["coverage_by_fold"]["fit"]["races"] == 1 and rep["coverage_by_fold"]["score"]["share_with_an_earlier_run"] == 1.0
    for word in ("won", "logloss", "beta", "coef", "winner"):
        assert word not in text


def test_the_read_runs_end_to_end_on_a_dealt_archive_and_leaves_december_alone(tmp_path, capsys, monkeypatch):
    """FIXTURE: 39 Saturdays (14 Mar - 5 Dec 2026), three races a day of six made-up horses each, finishing orders
    dealt by a seeded generator; Betfair prices dealt the same way. No real race."""
    from us import hrn_feed
    rng = np.random.default_rng(21)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-03-14", "2026-12-05", freq="7D")]
    assert set(fr.LEAK_DAYS) <= set(days)
    db = tmp_path / "fixture.sqlite"
    con = sqlite3.connect(db)
    con.executescript(hrn_feed.SCHEMA)
    t = []
    for day in days:
        con.execute(f"insert into pages {hrn_feed.PAGE_COLS} values (?,?,?,?,?,?,?,?)",
                    (SLUG, day, "evening", "fixture", "fixture", 200, zlib.compress(PAGE.encode()), 1))
        for race in (1, 2, 3):
            field = [f"{h} {race}" for h in FIELD]
            order = list(rng.permutation(field))
            for r in results_rows(day, race=race, order=order, speeds=tuple(int(v) for v in rng.integers(60, 120, 4))):
                con.execute("insert into results values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (r["slug"], "FXT", r["race_date"], r["race"], r["finish"], r["program"], r["horse"],
                             r["speed"], None, None, None, "fixture", "fixture"))
            for e in entries_rows(day, race=race, field=field):
                con.execute("insert into entries values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (e["slug"], "FXT", e["race_date"], e["kind"], e["race"], e["program"], e["pp"], e["horse"],
                             e["sire"], e["trainer"], e["jockey"], "5/1", 6.0, 0, 0, "", "", "fixture", "fixture"))
            x = targets(day=day, market=len(t) + 1, field=field, race=race, winner=field.index(order[0]))
            x["bsp"] = 1.0 / rng.dirichlet(np.ones(6) * 2.0)
            t.append(x)
    con.commit()
    con.close()
    pd.concat(t, ignore_index=True).to_parquet(tmp_path / "targets.parquet")
    led = tmp_path / "ledger.jsonl"
    reg, _ = benter.registration(fr.TAG)
    led.write_text(json.dumps(reg) + "\n")
    monkeypatch.setattr("us.hrn_join.load_track_map", lambda *a, **k: TMAP)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert fr.main(["--read", "--tag", fr.TAG, "--db", str(db), "--targets", str(tmp_path / "targets.parquet"),
                    "--ledger", str(led)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["archive"]["result_rows_from_untouched_from"] == 18 and rep["history"]["dates"][1] == "2026-11-28"
    assert rep["join"]["races_joined_whole"] == 38 * 3 and rep["prepare"]["races_out"] == 38 * 3
    r = rep["read"]
    assert r["fit_fold"]["races"] == 18 * 3 and r["score_fold"]["races"] == 13 * 3          # May-Aug, Sep-Nov
    assert r["verdict"] == "underpowered" and set(r["stage_b"]["coef"]) == set(fr.COLUMNS)
    assert len(r["stage_b"]["ci90"]) == 2 and len(r["shuffled_control"]["ci90"]) == 2
    assert all(c["ok"] for c in rep["leak_check"])


# ---------------------------------------------------------------------------------------------------- the workflow

WORKFLOW = Path(benter.HERE).parent / ".github" / "workflows" / "us-hrnform.yml"


def test_the_workflow_reads_only_on_a_dispatch_against_the_tip_ledger():
    text = WORKFLOW.read_text()
    assert "github.event_name == 'workflow_dispatch' && inputs.mode || 'counts'" in text
    read = text[text.index('if [ "$MODE" = "read" ]'):text.index("else")]
    assert '"$EVENT" != "workflow_dispatch"' in read and '"$ATTEMPT" != "1"' in read
    assert "git show FETCH_HEAD:reports/research_ledger.jsonl" in read
    assert read.index("git show FETCH_HEAD") < read.index("python -m us.form_read --read")
    assert "--ledger" in read[read.index("python -m us.form_read --read"):]


def test_the_workflow_reads_only_and_never_logs_in():
    import yaml
    text = WORKFLOW.read_text()
    spec = yaml.safe_load(text)
    assert spec["permissions"] == {"contents": "read"} and "schedule" not in spec[True]
    assert spec[True]["push"]["branches"] == ["claude/us-betfair-model-*"]
    for word in ("BETFAIR", "APP_KEY", "auto_trade", "us.bettor", "us.stream_record", "self-hosted", "drf"):
        assert word not in text

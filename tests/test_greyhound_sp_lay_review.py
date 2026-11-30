"""research/greyhound/sp_lay_review.py: the picks' tiers and bands, the settlement of the win and place lays, the
withdrawal and places-paid reading of the price files, the daily distribution, the fair-price cap and its probe.
Small constructed frames test the arithmetic only."""

import numpy as np
import pandas as pd

from research.greyhound import residual_strategies as rs
from research.greyhound import sp_lay_review as rv

CUTS = {"back_top10": 0.1, "lay_bottom10": -0.1, "lay_bottom5": -0.14, "lay_bottom2": -0.17}


def test_tiers_follow_the_folds_cuts_and_bands_are_half_open():
    t = rv.tier([-0.2, -0.17, -0.15, -0.14, -0.12, -0.1, -0.05], CUTS)
    assert t.tolist() == ["bottom2", "bottom2", "2-5", "2-5", "5-10", "5-10", ""]
    b = rv.band([1.2, 3.0, 3.01, 25.0, np.nan, 0.0], rv.WIN_BANDS)
    assert b.tolist() == ["1-3", "1-3", "3-5", ">20", "no price", "no price"]


def test_a_lay_risks_one_and_a_race_is_netted_before_commission():
    p = pd.DataFrame({"day": ["d"] * 3, "race_id": ["a", "a", "b"], "bsp": [5.0, 3.0, 11.0], "won": [0, 0, 1],
                      "place_bsp": [2.0, 1.5, 3.0], "placed": [1, 0, 0]})
    w = rv.settle(rv.market_rows(p, "win"), "win", 0.02).set_index("race_id")
    assert np.isclose(w.loc["a", "net"], (0.25 + 0.5) * 0.98) and w.loc["b", "net"] == -1.0
    pl = rv.settle(rv.market_rows(p, "place"), "place", 0.0).set_index("race_id")
    assert np.isclose(pl.loc["a", "gross"], -1.0 + 2.0) and np.isclose(pl.loc["b", "gross"], 0.5)
    # weights scale the liability: a lay risking 2 at 5 that lost is a gain of 0.5
    x = rv.settle(p.iloc[:1], "win", 0.0, w=[2.0])
    assert np.isclose(x.gross.sum(), 0.5) and x.risk.sum() == 2.0
    # a place market without a result is not settled
    q = p.assign(placed=[1, np.nan, 0])
    assert len(rv.market_rows(q, "place")) == 2


def _prices():
    # race A: 6 selections, one with no BSP (withdrawn); race B: whole; race C: two traps 3 (a reserve in a trap)
    rows = []
    for key, n, nobsp, ev in (("12:00", 6, 1, 1), ("12:15", 5, 0, 2), ("12:30", 6, 0, 3)):
        for i in range(n):
            trap = i + 1 if not (key == "12:30" and i == 5) else 3
            rows.append({"market": "win", "country": "GB", "event_id": ev, "selection_id": 100 * ev + i,
                         "race_date": "2024-01-01", "race_time": key, "track": "Romford", "trap": trap,
                         "bsp": np.nan if i < nobsp else 4.0 + i, "win_lose": 1 if i == 2 else 0})
            rows.append({"market": "place", "country": "GB", "event_id": 10 + ev, "selection_id": 100 * ev + i,
                         "race_date": "2024-01-01", "race_time": key, "track": "Romford", "trap": trap,
                         "bsp": 1.5 + i, "win_lose": 1 if i in (2, 3) else 0})
    return pd.DataFrame(rows)


def test_the_price_files_name_a_withdrawal_a_shared_trap_and_the_places_paid():
    pr = _prices()
    win, place = rv.market_table(pr, "win"), rv.market_table(pr, "place")
    w = win.set_index("race_time")
    assert w.loc["12:00", "selections"] == 6 and w.loc["12:00", "priced"] == 5
    assert w.loc["12:30", "trap_shared"] and not w.loc["12:15", "trap_shared"]
    assert place.set_index("race_time").winners.tolist() == [2, 2, 2]
    races = pd.DataFrame({"race_id": [1, 2, 3, 4], "race_date": ["2024-01-01"] * 4,
                          "race_time": ["12:00:00", "12:15", "12:30", "13:00"], "track": ["Romford"] * 4})
    f = rv.race_flags(races, win, place).set_index("race_id")
    assert f.withdrawn.loc[1] == 1 and f.withdrawn.loc[2] == 0 and f.withdrawn.loc[3] == 0
    assert np.isnan(f.withdrawn.loc[4]) and np.isnan(f.places_paid.loc[4]) and f.places_paid.loc[1] == 2
    pre = races.assign(kept=[True, True, False, True], priced=[True, True, False, True])
    c = rv.withdrawal_census(pre, f.reset_index())
    assert c["with_a_withdrawn_selection"] == 1 and c["withdrawn_and_in_study_rows"] == 1
    assert c["study_races_with_a_win_market"] == 2 and c["trap_shared_in_market"] == 1
    assert c["trap_shared_and_in_study_rows"] == 0 and c["share_of_study_races_withdrawn"] == 0.5


def test_two_markets_for_one_race_keep_the_one_with_most_prices():
    pr = _prices()
    extra = pr[(pr.race_time == "12:15") & (pr.market == "win")].assign(event_id=99, bsp=np.nan)
    w = rv.market_table(pd.concat([pr, extra]), "win").set_index("race_time")
    assert w.loc["12:15", "markets"] == 2 and w.loc["12:15", "priced"] == 5


def test_the_daily_distribution_and_its_three_day_run():
    d = pd.Series([10.0, -20.0, 5.0, 15.0, -5.0], index=["a", "b", "c", "d", "e"])
    x = rv.distribution(d)
    assert x["days"] == 5 and x["mean"] == 1.0 and x["worst_day"] == -20.0 and x["share_of_days_below_zero"] == 0.4
    assert x["worst_3day"] == -5.0 and np.isclose(x["mean_3day"], (-5 + 0 + 15) / 3, atol=0.01)
    assert x["sd"] == round(float(np.std(d, ddof=1)), 2)
    pr = pd.DataFrame({"day": ["a", "a", "b"], "net": [0.1, 0.2, -1.0]})
    assert np.allclose(rv.daily(pr).tolist(), [15.0, -50.0])
    assert rv.distribution(pd.Series(dtype=float))["note"] == "no data found"


def _folds(n_days=60):
    rng = np.random.default_rng(3)
    base = pd.DataFrame({
        "race_id": ["a"] * 4 + ["b"] * 4, "dog_id": list(range(8)), "trap": [1, 2, 3, 4] * 2,
        "race_date": "x", "race_time": ["12:00"] * 4 + ["12:15"] * 4, "track": "Romford",
        "s": [0.2, 0.0, -0.18, -0.12, 0.3, -0.15, 0.0, -0.11],
        "won": [1, 0, 0, 0, 0, 1, 0, 0], "bsp": [3.0, 4.0, 6.0, 8.0, 5.0, 4.0, 3.0, 12.0],
        "place_bsp": [1.5, 2.0, 2.5, 3.0, 2.0, 1.8, 1.6, 4.0], "placed": [1, 1, 0, 0, 0, 1, 1, 0],
        "morningwap": 5.0, "ppwap": 5.0, "morning_vol": 10.0, "pp_vol": 100.0})
    frames = []
    for i, day in enumerate(pd.date_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")):
        frames.append(base.assign(day=day, race_date=day, race_id=lambda f: f.race_id + str(i),
                                  s=lambda f: f.s + rng.normal(0, 0.005, len(f)),
                                  won=np.roll(base.won.to_numpy(), i % 4)))
    r = pd.concat(frames, ignore_index=True)
    cut = "2024-01-31"
    return [{"_runners": r[r.day < cut].reset_index(drop=True), "cuts": CUTS, "test": ["2024-01-01", "2024-01-30"]},
            {"_runners": r[r.day >= cut].reset_index(drop=True), "cuts": CUTS, "test": ["2024-01-31", "2024-12-31"]}]


FOLDS = (("2024-01-01", "2024-01-30"), ("2024-01-31", "2024-12-31"))


def test_the_review_reads_the_same_lays_as_the_screen_and_every_split():
    folds = _folds()
    p = rv.lay_picks(folds)
    assert set(p.tier) <= {"bottom2", "2-5", "5-10"} and (p.runners == 4).all()
    p = p.assign(withdrawn=np.where(p.race_id.str.startswith("a"), 1.0, 0.0), places_paid=2.0)
    res = rv.review(p, 0.02, 1, folds=FOLDS)
    # the reference lays are the screen's lay_sp and lay_place_sp on the same rows
    scr = rs.screen(folds, 0.02, 1)
    lay_place = next(x for x in scr["rules"] if x["rule"] == "lay_place_sp")["pooled"]
    lay_sp = next(x for x in scr["reference"] if x["rule"].startswith("lay_sp"))["pooled"]
    assert res["reference"]["lay_place_sp (counted before)"]["roi_%"] == lay_place["roi_%"]
    assert res["reference"]["lay_sp (counted before)"]["roi_%"] == lay_sp["roi_%"]
    assert [r["rule"] for r in res["rules"]] == ["lay_sp_withdrawn", "lay_place_withdrawn"]
    wd = res["rules"][0]["pooled"]
    assert wd["lays"] == int((p.withdrawn == 1).sum()) and len(wd["folds"]) == 2
    assert res["withdrawn"]["races_without"]["win"]["lays"] == int((p.withdrawn == 0).sum())
    assert [g["group"] for g in res["splits"]["tier"]] == ["bottom2", "2-5", "5-10"]
    assert sum(g["win"]["lays"] for g in res["splits"]["tier"]) == len(p)
    assert [g["group"] for g in res["splits"]["places_paid"]] == ["2"] and res["places_paid_note"] is None
    assert res["fair_cap"]["status"] == "no data found" and res["fair_cap"]["rules"] == []
    s = res["sizing"]["win"]
    assert s["flat"]["roi_%"] == res["reference"]["lay_sp (counted before)"]["roi_%"] and "roi_%" in s["by_tier"]
    d = res["daily_gbp50"]
    assert d["win_and_place"]["days"] == 60 and d["lays_a_day"]["win"] == round(len(p) / 60, 2)
    md = rv.markdown({"review": res, "withdrawals": {"census": {}, "note": None}, "forecast_probe": [], "coverage": {}})
    assert "| lay_sp_withdrawn |" in md and "Pick strength" in md and "no data found" in md


def test_without_place_results_the_places_split_says_no_data_found():
    p = rv.lay_picks(_folds(10)).assign(withdrawn=np.nan, places_paid=np.nan)
    res = rv.review(p, 0.02, 1, folds=FOLDS)
    assert [g["group"] for g in res["splits"]["places_paid"]] == ["no data found"]
    assert res["places_paid_note"].startswith("no data found")
    assert res["rules"][0]["pooled"]["note"].startswith("no data found") and not res["rules"][0]["pass"]


def test_the_fair_cap_lays_only_at_or_under_k_times_the_forecast():
    p = pd.DataFrame({"bsp": [5.0, 5.5, 6.0, 7.0], "fc_bsp": [5.0, 5.0, 5.0, np.nan]})
    assert rv.fair_cap(p, 1.0).bsp.tolist() == [5.0]
    assert rv.fair_cap(p, 1.1).bsp.tolist() == [5.0, 5.5]
    assert rv.fair_cap(p, 1.25).bsp.tolist() == [5.0, 5.5, 6.0]          # no forecast: never laid
    folds = _folds()
    picks = rv.lay_picks([dict(f, _runners=f["_runners"].assign(fc_bsp=f["_runners"].bsp * 0.95)) for f in folds])
    res = rv.fair_cap_reading(picks, 0.02, 1, FOLDS)
    assert res["status"] == "forecast found" and res["registered"] is False
    assert [r["rule"] for r in res["rules"]] == ["lay_cap_fair_100", "lay_cap_fair_110", "lay_cap_fair_125"]
    assert res["rules"][0]["pooled"]["bets"] == 0 and res["rules"][1]["pooled"]["lays"] == len(picks)
    assert next(g for g in res["ratio_bands"] if g["group"] == "1-1.1")["win"]["lays"] == len(picks)
    thin = picks.assign(fc_bsp=np.where(picks.fold == "2024-01-01 to 2024-01-30", np.nan, picks.fc_bsp))
    assert rv.fair_cap_reading(thin, 0.02, 1, FOLDS)["status"] == "no data found"


def test_a_forecast_joins_by_race_and_dog_or_by_the_race_key_and_trap():
    runners = pd.DataFrame({"race_id": [1, 1], "dog_id": [7, 8], "race_date": ["2024-01-01"] * 2,
                            "race_time": ["12:00", "12:00"], "track": ["Romford"] * 2, "trap": [1, 2]})
    fc = pd.DataFrame({"race_id": [1], "dog_id": [8], "pred_bsp": [4.5]})
    j = rv.attach_forecast(runners, fc)
    assert np.isnan(j.fc_bsp.iloc[0]) and j.fc_bsp.iloc[1] == 4.5
    fc2 = pd.DataFrame({"race_date": ["2024-01-01"], "race_time": ["12:00:00"], "track": ["Romford"], "trap": [1],
                        "pred_bsp": [3.0]})
    j = rv.attach_forecast(runners.drop(columns="dog_id"), fc2)
    assert j.fc_bsp.iloc[0] == 3.0 and np.isnan(j.fc_bsp.iloc[1])
    assert rv.attach_forecast(runners, pd.DataFrame()).fc_bsp.isna().all()


def test_the_probe_counts_each_stores_days_in_the_folds(tmp_path):
    from sources.common import Store
    st = Store(root=tmp_path)
    df = pd.DataFrame({"race_date": ["2026-10-06"], "pred_bsp": [3.0]})
    for d in ("2026-10-06", "2026-10-07"):
        st.put_parquet(f"greyhound/live/oos_prices_stack_m/{d}.parquet", df)
    st.put_parquet("greyhound/research/pred/stack_review.parquet",
                   pd.DataFrame({"race_date": ["2026-05-31", "2026-06-01"], "pred_bsp": [2.0, 3.0]}))
    st.put_parquet("greyhound/live/stack/other.parquet", df)              # not a price store: not probed
    ranges = [("2024-01-01", "2024-12-31"), ("2026-01-01", "2026-05-31")]
    c = {x["source"]: x for x in rv.probe_forecasts(st, ranges)}
    assert set(c) == {"greyhound/live/oos_prices_stack_m", "greyhound/research/pred/stack_review.parquet"}
    assert c["greyhound/live/oos_prices_stack_m"]["days_in_folds"] == 0
    assert c["greyhound/live/oos_prices_stack_m"]["first"] == "2026-10-06"
    f = c["greyhound/research/pred/stack_review.parquet"]
    assert f["days_in_folds"] == 1 and f["has_pred_bsp"]
    got = rv.load_forecast(st, f, ranges)
    assert got.race_date.tolist() == ["2026-05-31"]


def test_assemble_joins_the_price_files_flags_the_withdrawn_race_and_reads_no_forecast(tmp_path):
    import json
    from sources.common import Store
    pr = _prices()
    rows = []
    for rid, key, n in ((1, "12:00", 6), (2, "12:15", 5)):
        for i in range(n):
            trap = i + 1
            sel = pr[(pr.market == "win") & (pr.race_time == key) & (pr.trap == trap)]
            if rid == 1 and i == 0:                    # the withdrawn selection never ran: no GBGB row
                continue
            rows.append({"race_id": rid, "dog_id": 10 * rid + i, "day": "2024-01-01", "race_date": "2024-01-01",
                         "race_time": key, "track": "Romford", "trap": trap, "won": float(sel.win_lose.iloc[0]),
                         "bsp": float(sel.bsp.iloc[0]), "s": -0.2 if i in (2, 3) else 0.0})
    runners = pd.DataFrame(rows)
    folds = [{"_runners": runners, "cuts": CUTS, "test": ["2024-01-01", "2024-12-31"]}]
    pre = pd.DataFrame({"race_id": [1, 2, 3], "race_date": ["2024-01-01"] * 3, "race_time": ["12:00", "12:15", "12:30"],
                        "track": ["Romford"] * 3, "kept": [True, True, False], "priced": [True, True, False]})
    res, p = rv.assemble(Store(root=tmp_path), folds, pre, pr, 0.02, 1, [("2024-01-01", "2024-12-31")])
    c = res["withdrawals"]["census"]
    assert c["with_a_withdrawn_selection"] == 1 and c["withdrawn_and_in_study_rows"] == 1
    assert res["withdrawals"]["note"] is None
    assert c["trap_shared_in_market"] == 1 and c["trap_shared_and_in_study_rows"] == 0
    assert len(p) == 4 and p.groupby("race_id").withdrawn.first().to_dict() == {1: 1.0, 2: 0.0}
    assert (p.places_paid == 2).all() and p.place_bsp.notna().all()
    assert res["forecast_used"] is None and res["review"]["fair_cap"]["status"] == "no data found"
    assert res["review"]["rules"][0]["pooled"]["lays"] == 2 and res["review"]["rules"][1]["pooled"]["lays"] == 2
    assert "lay_place_withdrawn" in json.dumps(res, default=str) and "| lay_sp_withdrawn |" in rv.markdown(res)

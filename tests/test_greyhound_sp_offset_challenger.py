"""research/greyhound/sp_offset_challenger.py: the frozen residual's recipe refitted monthly, served and settled beside
the frozen model without touching a key of it, compared on the same races."""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from research.greyhound import sp_offset as so
from research.greyhound import sp_offset_challenger as ch
from research.greyhound import sp_offset_forward as fw
from sources.common import Store
from tests.test_greyhound_sp_offset import SMALL, _frame

ROOT = Path(__file__).resolve().parents[1]
CUTS = {"back_top10": 0.15, "back_top5": 0.5, "back_top2": 0.9, "lay_bottom10": -0.15, "lay_bottom5": -0.5,
        "lay_bottom2": -0.9}


def test_no_challenger_path_is_a_frozen_one():
    frozen = {fw.MODEL_KEY, fw.META_KEY, fw.DEV_DAILY_KEY, f"{fw.PREFIX}/served/2026-12-01.csv",
              f"{fw.PREFIX}/settled/2026-12-01.csv", f"{fw.PREFIX}/served_dry/2026-12-01.csv"}
    ours = {ch.model_key("2026-12"), ch.meta_key("2026-12"), ch.served_key("2026-12-01"),
            ch.served_key("2026-12-01", dry=True), ch.pin_key("2026-12-01"), ch.settled_key("2026-12-01"),
            ch.paired_key("2026-12-01")}
    assert not ours & frozen
    for k in ours:
        assert k.startswith(f"{ch.CPREFIX}/") and not ch.is_frozen_key(k)
        assert not k.startswith(f"{fw.PREFIX}/served/") and not k.startswith(f"{fw.PREFIX}/settled/")
    for k in frozen:
        assert ch.is_frozen_key(k)
    assert ch.CPREFIX == "greyhound/sp_offset/challenger"


def test_the_redirect_reads_the_months_fits_and_never_writes_a_frozen_key(tmp_path):
    store = Store(root=tmp_path)
    r = ch.Redirect(store, "2026-12")
    assert r.key(fw.MODEL_KEY) == ch.model_key("2026-12") and r.key(fw.META_KEY) == ch.meta_key("2026-12")
    assert r.key(f"{fw.PREFIX}/served/2026-12-01.csv") == ch.served_key("2026-12-01")
    assert r.key(f"{fw.PREFIX}/served_dry/2026-12-01.csv") == ch.served_key("2026-12-01", dry=True)
    assert r.key("gbgb/raw/2026/x.json.gz") == "gbgb/raw/2026/x.json.gz"
    r.put(f"{fw.PREFIX}/served/2026-12-01.csv", b"x")
    assert (tmp_path / ch.served_key("2026-12-01")).read_bytes() == b"x"
    assert not (tmp_path / fw.PREFIX / "served").exists()
    for k in (f"{fw.PREFIX}/settled/2026-12-01.csv", fw.DEV_DAILY_KEY, f"{fw.PREFIX}/anything.json"):
        with pytest.raises(PermissionError):
            r.put(k, b"x")


def test_the_overlay_keeps_every_write_in_memory(tmp_path):
    store = Store(root=tmp_path)
    store.put("gbgb/a.parquet", b"base")
    ov = ch.Overlay(store)
    ov.put("greyhound/feature_cache/h/meta.json", b"{}")
    ov.put("gbgb/b.parquet", b"new")
    assert ov.get("gbgb/a.parquet") == b"base" and ov.get("gbgb/b.parquet") == b"new"
    assert set(ov.listing("gbgb/")) == {"gbgb/a.parquet", "gbgb/b.parquet"}
    assert not (tmp_path / "greyhound").exists() and not (tmp_path / "gbgb" / "b.parquet").exists()


def test_month_boundaries():
    assert ch.fit_cutoff("2026-11") == date(2026, 10, 31)
    assert ch.fit_cutoff("2026-12") == date(2026, 11, 30)
    assert ch.fit_cutoff("2027-01") == date(2026, 12, 31)
    assert ch.fit_cutoff("2027-03") == date(2027, 2, 28) and ch.fit_cutoff("2028-03") == date(2028, 2, 29)
    assert ch.month_of(date(2026, 12, 1)) == "2026-12"
    assert ch.months_back(date(2027, 2, 10), 3) == ["2027-02", "2027-01", "2026-12", "2026-11"]
    metas = {"2026-11": {"fit_to": "2026-10-31"}, "2026-12": {"fit_to": "2026-11-30"}, "2027-01": None}
    assert ch.choose_month(metas, date(2026, 11, 30)) == "2026-11"
    assert ch.choose_month(metas, date(2026, 12, 1)) == "2026-12"
    assert ch.choose_month(metas, date(2027, 1, 15)) == "2026-12"           # January's refit not made: December's
    assert ch.choose_month({"2026-12": {"fit_to": "2026-12-01"}}, date(2026, 12, 1)) is None   # it saw the day
    assert ch.choose_month(metas, date(2026, 10, 31)) is None


def test_the_fit_rows_stop_at_the_cutoff_and_drop_touched_races():
    from greyhound import fastloop as fl
    d = pd.DataFrame({"t": ["2026-10-30 12:00", "2026-10-30 12:00", "2026-10-31 13:00", "2026-10-31 13:00",
                            "2026-10-31 14:00", "2026-10-31 14:00", "2026-11-01 12:00", "2026-11-01 12:00"],
                      "race_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
                      "dog_id": [1, 2, 3, 4, 3, 6, 7, 8], "days_since": 7, "bsp_p_norm": 0.5,
                      "x": 1.0, "gp_bsp_ae_car": 0.0, "won": [1, 0] * 4})
    meta = {"features": {"base": ["x", "gp_bsp_ae_car", "won"]}, "card_unsafe": []}
    assert fl.feature_set(meta, "card_safe") == ["x", "gp_bsp_ae_car", "won"]
    rows, feats, left_out = ch.fit_rows(d, meta, date(2026, 10, 31))
    assert feats == ["x"]                                   # a barred feature and a label are never read
    assert list(rows.race_id.unique()) == ["a"] and left_out == 2   # b, c: dog 3 twice on the 31st; d after the cutoff


def test_the_paired_difference_and_its_running_interval():
    rows = []
    for day, rf, rc in (("2026-12-01", 0.02, 0.05), ("2026-12-02", -0.01, 0.00), ("2026-12-03", 0.00, 0.04)):
        for model, r in (("frozen", rf), ("challenger", rc)):
            rows += [{"model": model, "rule": fw.PRIMARY, "day": day, "race_id": f"{day}-1", "risk": 1.0, "net": 2 * r},
                     {"model": model, "rule": fw.PRIMARY, "day": day, "race_id": f"{day}-2", "risk": 1.0, "net": 0.0}]
    # a day the frozen model made no lay of the rule: left out of the difference
    rows.append({"model": "challenger", "rule": fw.PRIMARY, "day": "2026-12-04", "race_id": "x", "risk": 1.0, "net": 1.0})
    rows.append({"model": "frozen", "rule": "back_top10", "day": "2026-12-04", "race_id": "x", "risk": 1.0, "net": 1.0})
    out = ch.paired_difference(pd.DataFrame(rows))
    assert out.day.tolist() == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert np.allclose(out["diff"], [0.03, 0.01, 0.04]) and out.days.tolist() == [1, 2, 3]
    assert np.allclose(out["mean"], [0.03, 0.02, 0.08 / 3])
    assert np.isnan(out.lo.iloc[0]) and np.isnan(out.hi.iloc[0])            # one day: no interval
    se = np.std([0.03, 0.01, 0.04], ddof=1) / np.sqrt(3)
    assert np.isclose(out.lo.iloc[-1], 0.08 / 3 - 1.6448536 * se) and np.isclose(out.hi.iloc[-1], 0.08 / 3 + 1.6448536 * se)
    assert ch.paired_difference(pd.DataFrame(rows), "lay_bottom2").empty
    res = ch.read(pd.DataFrame(rows), 1)
    prim = next(r for r in res["rules"] if r["rule"] == fw.PRIMARY)
    assert prim["diff"]["days"] == 3 and prim["diff"]["mean_%"] == round(100 * 0.08 / 3, 3)
    assert "| lay_bottom10 |" in ch.markdown(res) and len(res["primary_by_day"]) == 3


def _served(races):
    rows = []
    for race, ss in races.items():
        for i, s in enumerate(ss):
            rows.append({"day": "2026-12-01", "race_id": race, "market_id": race, "selection_id": i + 1, "s": s})
    return pd.DataFrame(rows)


def test_the_two_models_are_compared_on_the_races_both_served_and_both_had_priced():
    frozen = _served({"m1": (0.2, 0.0, 0.0, -0.2), "m2": (0.3, -0.1, -0.1, -0.1), "m3": (0.2, 0.0, 0.0, -0.2)})
    chal = _served({"m1": (-0.2, 0.0, 0.0, 0.2), "m2": (0.3, -0.1, -0.1, -0.1), "m4": (0.2, 0.0, 0.0, -0.2)})
    close = pd.DataFrame({"market_id": ["m1"] * 4 + ["m2"] * 3 + ["m3"] * 4 + ["m4"] * 4,
                          "selection_id": [1, 2, 3, 4, 1, 2, 3] + [1, 2, 3, 4] * 2,
                          "bsp": [3.0, 4.0, 5.0, 6.0, 2.0, 4.0, 4.0] + [3.0, 4.0, 5.0, 6.0] * 2,
                          "won": [1, 0, 0, 0, 1, 0, 0] + [1, 0, 0, 0] * 2})
    assert ch.paired_races(frozen, chal, close) == {"m1"}         # m2: a runner with no SP; m3, m4: one model only
    out, counts = ch.settle_paired(frozen, chal, close, CUTS, CUTS, 0.02)
    assert counts == {"races_frozen": 3, "races_challenger": 3, "races_both_served": 2, "races_paired": 1}
    r = out.set_index(["model", "rule"]).net
    assert np.isclose(r["frozen", "lay_bottom10"], 0.2 * 0.98)          # laid the 6.0 loser
    assert np.isclose(r["challenger", "lay_bottom10"], -1.0)            # laid the 3.0 winner: the liability lost
    assert set(out.race_id) == {"m1"}


def _small_month(store, month, d, feats):
    orig, so.PARAMS = so.PARAMS, SMALL
    try:
        models, meta = fw.freeze_fit(d, feats, seeds=(1, 2))
    finally:
        so.PARAMS = orig
    meta["fit_to"] = str(ch.fit_cutoff(month))
    store.put(ch.model_key(month), json.dumps([m.model_to_string(num_iteration=m.best_iteration) for m in models]).encode())
    store.put(ch.meta_key(month), json.dumps(meta).encode())
    return models, meta


def test_the_challenger_serve_is_the_frozen_serve_on_its_own_fits_and_paths(tmp_path, monkeypatch):
    store = Store(root=tmp_path)
    d = _frame(0.5, races=1500)
    models, meta = _small_month(store, "2026-12", d, ["x", "noise"])
    frozen_served = f"{fw.PREFIX}/served/2026-12-01.csv"
    store.put(frozen_served, b"the frozen file")
    card = pd.DataFrame({"race_id": ["r1"] * 4 + ["r2"] * 4, "trap": [1, 2, 3, 4] * 2,
                         "market_id": ["1.1"] * 4 + ["1.2"] * 4, "selection_id": range(1, 9), "dog_id": range(1, 9),
                         "dog_name": list("abcdefgh"), "track": "Romford", "race_date": "2026-12-01",
                         "race_time": ["18:00"] * 4 + ["11:00"] * 4, "field": 4,
                         "x": [1.0, 0.0, -1.0, 0.5, 0.2, 0.1, 0.0, -0.3], "noise": 0.0})
    monkeypatch.setattr(fw, "card_frame", lambda store, day, s3=None: card)
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    res = ch.serve(store, date(2026, 12, 1), now=now)
    assert res["model_month"] == "2026-12" and res["races_served"] == 1      # r2 was off at 11:00
    assert store.get(frozen_served) == b"the frozen file"
    got = pd.read_csv(tmp_path / ch.served_key("2026-12-01"))
    assert list(got.columns) == fw.SERVED_COLS and set(got.race_id) == {"r1"}
    want = fw.signal(card, fw.score(models, card[["x", "noise"]].to_numpy(np.float32)))
    assert np.allclose(got.s.to_numpy(), want[want.race_id == "r1"].s.to_numpy())
    pin = json.loads(store.get(ch.pin_key("2026-12-01")))
    assert pin["month"] == "2026-12" and pin["cuts"] == meta["cuts"]
    # a newer refit later that day does not change the day's model
    _small_month(store, "2027-01", d, ["x", "noise"])
    assert ch.serve(store, date(2026, 12, 1), now=now)["model_month"] == "2026-12"
    assert not (tmp_path / fw.PREFIX / "served_dry").exists()


def _gbgb_down(monkeypatch):
    """GBGB answering every day with a 503, as on 12-14 Dec 2026."""
    import requests
    from sources import gbgb

    def down(s, d, *a, **k):
        raise requests.HTTPError("503 Server Error: Service Unavailable: Back-end server is at capacity")
    monkeypatch.setattr(gbgb, "fetch_day", down)
    return gbgb


def test_an_outage_reads_the_stored_day_else_leaves_it_out_and_writes_nothing_of_gbgbs(tmp_path, monkeypatch):
    gbgb = _gbgb_down(monkeypatch)
    store = Store(root=tmp_path)
    held = {"date": "2026-12-12", "count": 1, "capped": False, "meetings": [{"meetingId": 7}]}
    store.put(gbgb.raw_key(date(2026, 12, 12)), gbgb.gz(json.dumps(held).encode()))
    with ch.gbgb_outage_tolerant(store) as (guarded, missed):
        assert gbgb.fetch_day(None, date(2026, 12, 12)) == held                       # the stored copy
        got = gbgb.fetch_day(None, date(2026, 12, 13))                                # none held: no runs
        assert got["meetings"] == [] and got["date"] == "2026-12-13"
        guarded.put(gbgb.raw_key(date(2026, 12, 13)), b"stand-in")                    # runs_through's write
        guarded.put(gbgb.raw_key(date(2026, 12, 12)), b"stand-in")
        guarded.put("gbgb/raw/2026/2026-12-11.json.gz", b"a day GBGB served")         # other writes pass
    assert [(m["day"], m["used"]) for m in missed] == [("2026-12-12", "stored copy"), ("2026-12-13", "left out")]
    assert store.get(gbgb.raw_key(date(2026, 12, 13))) is None                        # fetched afresh next time
    assert json.loads(gbgb.gunzip(store.get(gbgb.raw_key(date(2026, 12, 12))))) == held
    assert store.get("gbgb/raw/2026/2026-12-11.json.gz") == b"a day GBGB served"
    import requests
    with pytest.raises(requests.HTTPError):                                           # restored after
        gbgb.fetch_day(None, date(2026, 12, 13))


def test_the_serve_survives_a_gbgb_outage_and_its_pin_says_so(tmp_path, monkeypatch):
    gbgb = _gbgb_down(monkeypatch)
    store = Store(root=tmp_path)
    d = _frame(0.5, races=1500)
    _small_month(store, "2026-12", d, ["x", "noise"])
    card = pd.DataFrame({"race_id": ["r1"] * 4, "trap": [1, 2, 3, 4], "market_id": ["1.1"] * 4,
                         "selection_id": range(1, 5), "dog_id": range(1, 5), "dog_name": list("abcd"),
                         "track": "Romford", "race_date": "2026-12-14", "race_time": ["18:00"] * 4, "field": 4,
                         "x": [1.0, 0.0, -1.0, 0.5], "noise": 0.0})

    def card_frame(store, day, s3=None):                  # the history step as greyhound/track.py runs_through does
        got = gbgb.fetch_day(None, day - pd.Timedelta(days=1))
        store.put(gbgb.raw_key(day - pd.Timedelta(days=1)), gbgb.gz(json.dumps(got).encode()))
        return card
    monkeypatch.setattr(fw, "card_frame", card_frame)
    res = ch.serve(store, date(2026, 12, 14), now=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc))
    assert res["races_served"] == 1 and [m["day"] for m in res["gbgb_unavailable"]] == ["2026-12-13"]
    pin = json.loads(store.get(ch.pin_key("2026-12-14")))
    assert pin["month"] == "2026-12" and pin["gbgb_unavailable"][0]["used"] == "left out"
    assert store.get(gbgb.raw_key(date(2026, 12, 13))) is None
    assert set(pd.read_csv(tmp_path / ch.served_key("2026-12-14")).race_id) == {"r1"}


def test_the_frozen_code_hash_files_are_untouched_by_the_outage_fallback():
    from greyhound import fastloop as fl
    assert "greyhound/track.py" in fl.CODE_FILES and "sources/gbgb.py" in fl.CODE_FILES
    assert "research/greyhound/sp_offset_challenger.py" not in fl.CODE_FILES


def test_a_day_settles_alone_and_paired_and_writes_no_frozen_key(tmp_path, monkeypatch):
    from greyhound import fav_back
    store = Store(root=tmp_path)
    frozen = _served({"m1": (0.2, 0.0, 0.0, -0.2)})
    chal = _served({"m1": (-0.2, 0.0, 0.0, 0.2), "m4": (0.2, 0.0, 0.0, -0.2)})
    for key, df in ((f"{fw.PREFIX}/served/2026-12-01.csv", frozen), (ch.served_key("2026-12-01"), chal)):
        store.put(key, df.to_csv(index=False).encode())
    store.put(fw.META_KEY, json.dumps({"cuts": CUTS}).encode())
    store.put(ch.pin_key("2026-12-01"), json.dumps({"month": "2026-12", "cuts": CUTS}).encode())
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    close = pd.DataFrame({"market_id": ["m1"] * 4 + ["m4"] * 4, "selection_id": [1, 2, 3, 4] * 2,
                          "bsp": [3.0, 4.0, 5.0, 6.0] * 2, "won": [1, 0, 0, 0] * 2})
    monkeypatch.setattr(fav_back, "closing", lambda day, s3=None: close)
    monkeypatch.setenv("GREYHOUND_COMMISSION", "0.02")
    assert ch.settle(store, date(2026, 12, 1), today=date(2026, 12, 1))["note"].startswith("not settled")
    res = ch.settle(store, date(2026, 12, 1), today=date(2026, 12, 2))
    assert res["races_wholly_priced"] == 2 and res["paired"]["races_paired"] == 1
    new = {p for p in tmp_path.rglob("*") if p.is_file()} - before
    assert {str(p.relative_to(tmp_path)) for p in new} == {ch.settled_key("2026-12-01"), ch.paired_key("2026-12-01")}
    paired = ch.load_paired(store, last="2026-12-01")
    assert set(paired.model) == {"frozen", "challenger"} and set(paired.race_id) == {"m1"}


def test_the_challenger_workflow_holds_no_betfair_key_and_never_shares_the_frozen_groups():
    wf_text = (ROOT / ".github" / "workflows" / "greyhound-sp-offset-challenger.yml").read_text()
    src = (ROOT / "research" / "greyhound" / "sp_offset_challenger.py").read_text()
    assert "BETFAIR" not in wf_text and "--live" not in wf_text and "--trade" not in wf_text
    for word in ("place_orders", "placeOrders", "betfair_client", "BetfairClient"):
        assert word not in src, word
    wf = yaml.safe_load(wf_text)
    frozen = yaml.safe_load((ROOT / ".github" / "workflows" / "greyhound-sp-offset.yml").read_text())
    group, fgroup = wf["concurrency"]["group"], frozen["concurrency"]["group"]
    assert group.startswith("greyhound-spo-challenger-") and not group.startswith("greyhound-sp-offset-")
    assert fgroup.startswith("greyhound-sp-offset-") and wf["concurrency"]["cancel-in-progress"] is False
    crons = [c["cron"] for c in wf[True]["schedule"]]
    assert crons == ["13 3 1 * *", "52 7,10,13,16 * * *", "41 12 * * *"]
    assert not set(crons) & {c["cron"] for c in frozen[True]["schedule"]}
    assert "sp_offset_forward" not in wf_text and "sp_offset_challenger" not in str(frozen)


def test_a_refit_reads_to_the_month_before_stores_once_and_refuses_a_month_not_started(tmp_path, monkeypatch):
    store = Store(root=tmp_path)
    d = _frame(0.5, races=1500)
    d = d.assign(t=d.day, days_since=7, dog_id=np.arange(len(d)))
    cmeta = {"hash": "h", "last_day": "2024-12-30", "features": {"base": ["x", "noise"]}, "card_unsafe": []}
    seen = {}

    def fake_load(store_, cutoff, cache):
        seen["cutoff"] = cutoff
        return d.drop(columns="day"), cmeta, "shared"
    monkeypatch.setattr(ch, "load_data", fake_load)
    monkeypatch.setattr(so, "PARAMS", SMALL)
    meta = ch.refit(store, "2024-07", seeds=(1, 2), today=date(2024, 7, 1))
    assert seen["cutoff"] == date(2024, 6, 30) and meta["cutoff"] == "2024-06-30" and meta["fit_to"] <= "2024-06-30"
    assert meta["month"] == "2024-07" and meta["seeds"] == [1, 2] and meta["features_as_frozen"] is None
    assert store.get(ch.model_key("2024-07")) and not (tmp_path / fw.MODEL_KEY).exists()
    models, back = ch.load_month(store, "2024-07")
    assert len(models) == 2 and back["cuts"] == meta["cuts"]
    assert ch.refit(store, "2024-07", seeds=(1, 2), today=date(2024, 7, 1))["note"].startswith("2024-07 already")
    with pytest.raises(SystemExit):
        ch.refit(store, "2024-08", seeds=(1, 2), today=date(2024, 7, 31))


def _recipe_store(tmp_path, monkeypatch):
    store = Store(root=tmp_path)
    d = _frame(0.5, races=1500)
    d = d.assign(t=d.day, days_since=7, dog_id=np.arange(len(d)))
    cmeta = {"hash": "h", "last_day": "2024-12-30", "features": {"base": ["x", "noise"]}, "card_unsafe": []}
    monkeypatch.setattr(ch, "load_data", lambda store_, cutoff, cache: (d.drop(columns="day"), cmeta, "shared"))
    monkeypatch.setattr(so, "PARAMS", SMALL)
    return store, d


def test_the_full_recipe_starts_with_the_january_2027_model():
    assert ch.RECIPE_FROM == "2027-01"
    assert ch.recipe_of("2026-12") == "current" and ch.recipe_of("2027-01") == "full"
    assert ch.recipe_of("2027-02") == "full"


def test_a_full_recipe_refit_fits_every_day_and_reads_its_cuts_off_the_month_just_ended(tmp_path, monkeypatch):
    from research.greyhound import refit_recipe as rr
    store, d = _recipe_store(tmp_path, monkeypatch)
    meta = ch.refit(store, "2024-07", seeds=(1, 2), today=date(2024, 7, 1), recipe="full")
    assert meta["recipe"] == "full" and meta["dry_run"] is False
    assert meta["full_rounds"] == [rr.full_rounds(r) for r in meta["rounds"]]
    # June 2024 was not refitted on the full recipe: a warm-up to 31 May scores June, out of sample
    assert meta["cut_source"].startswith("previous_month_warm_up (2024-06, fitted to 2024-05-31")
    june = d[d.day.str[:7] == "2024-06"]
    assert meta["cut_runners"] == len(june) and meta["cut_races"] == june.race_id.nunique()
    assert set(meta["cuts"]) == set(meta["cuts_early_stop"]) == set(CUTS)
    assert meta["cuts"]["lay_bottom10"] < 0 < meta["cuts"]["back_top10"]
    # the served fits are the full ones: every round, each seed's full rounds
    models, back = ch.load_month(store, "2024-07")
    assert [m.current_iteration() for m in models] == meta["full_rounds"]
    assert back["cuts"] == meta["cuts_early_stop"] != meta["cuts"]           # served with the month's own cuts
    # the next month reads the stored full fits on July, no warm-up
    nxt = ch.refit(store, "2024-08", seeds=(1, 2), today=date(2024, 8, 1), recipe="full")
    assert nxt["cut_source"] == "previous_month_stored (2024-07)"
    july = d[d.day.str[:7] == "2024-07"]
    s = ch.score_rows(models, july, back["features"])
    assert nxt["cuts"] == ch.stage2_cuts(s)


def test_a_dry_run_refit_is_stored_apart_and_never_served(tmp_path, monkeypatch):
    store, d = _recipe_store(tmp_path, monkeypatch)
    meta = ch.refit(store, "2024-07", seeds=(1,), today=date(2024, 7, 1), recipe="full", dry=True)
    assert meta["dry_run"] is True and store.get(ch.meta_key("2024-07", dry=True))
    assert ch.model_key("2024-07", dry=True).startswith(f"{ch.CPREFIX}/refit_dry/")
    assert not store.get(ch.meta_key("2024-07")) and ch.load_month(store, "2024-07") == (None, None)
    # the real refit is not refused by the dry one
    assert "note" not in ch.refit(store, "2024-07", seeds=(1,), today=date(2024, 7, 1), recipe="current")
    assert json.loads(store.get(ch.meta_key("2024-07")))["recipe"] == "current"


def test_a_month_before_the_switch_keeps_the_freezes_own_recipe(tmp_path, monkeypatch):
    store, d = _recipe_store(tmp_path, monkeypatch)
    meta = ch.refit(store, "2024-07", seeds=(1,), today=date(2024, 7, 1))
    assert meta["recipe"] == "current" and "full_rounds" not in meta and "cuts_early_stop" not in meta


def test_the_feature_code_hash_does_not_read_the_challenger():
    from greyhound import fastloop as fl
    assert not any("sp_offset" in f or "research/" in f for f in fl.CODE_FILES)


# The greyhound review, 17 Dec 2026: each serve writes the day's health beside its pin.

def test_serve_health_flags_a_left_out_day_a_thin_copy_and_a_stale_month():
    d = date(2026, 12, 14)
    ok = ch.serve_health([], "2026-12", d)
    assert ok["complete"] and not ok["stale_model"] and ok["why"] == []
    left = ch.serve_health([{"day": "2026-12-13", "used": "left out"}], "2026-12", d)
    assert not left["complete"] and "left out" in left["why"][0]
    thin = ch.serve_health([{"day": "2026-12-13", "used": "stored copy", "races": 40, "usual_races": 60.0}], "2026-12", d)
    assert not thin["complete"] and "40 races" in thin["why"][0]
    full = ch.serve_health([{"day": "2026-12-13", "used": "stored copy", "races": 55, "usual_races": 60.0}], "2026-12", d)
    assert full["complete"]
    unknown = ch.serve_health([{"day": "2026-12-13", "used": "stored copy", "races": 55, "usual_races": None}], "2026-12", d)
    assert not unknown["complete"]
    assert ch.serve_health([], "2026-11", d)["stale_model"]


def test_the_health_stays_broken_for_the_day_once_a_serve_was(tmp_path):
    store = Store(root=tmp_path)
    now = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
    bad = ch.serve_health([{"day": "2026-12-13", "used": "left out"}], "2026-12", date(2026, 12, 14))
    ch.write_health(store, "2026-12-14", bad, now)
    later = ch.write_health(store, "2026-12-14", ch.serve_health([], "2026-12", date(2026, 12, 14)), now)
    assert later["complete"] is False and later["why"] == bad["why"]
    assert json.loads(store.get(ch.health_key("2026-12-14")))["complete"] is False


def test_a_stored_copy_is_measured_against_its_weekdays_usual_races(tmp_path, monkeypatch):
    gbgb = _gbgb_down(monkeypatch)
    store = Store(root=tmp_path)

    def day_file(d, races):
        doc = {"date": f"{d}", "count": 1, "capped": False, "meetings": [{"meetingId": 1, "races": [{}] * races}]}
        store.put(gbgb.raw_key(d), gbgb.gz(json.dumps(doc).encode()))
    day = date(2026, 12, 12)
    for k, n in ((1, 60), (2, 62), (3, 58), (4, 61)):
        day_file(day - timedelta(days=7 * k), n)
    day_file(day, 12)
    with ch.gbgb_outage_tolerant(store) as (guarded, missed):
        gbgb.fetch_day(None, day)
    assert missed[0]["races"] == 12 and missed[0]["usual_races"] == 60.5
    assert not ch.serve_health(missed, "2026-12", date(2026, 12, 13))["complete"]


def test_a_full_recipe_month_is_served_with_its_own_cuts_not_the_previous_months(tmp_path, monkeypatch):
    """Made-up numbers in the shape of January 2027: the borrowed cut is twice the month's own."""
    own, borrowed = {"lay_bottom10": -0.02}, {"lay_bottom10": -0.045}
    assert ch.own_cuts({"cuts": borrowed, "cuts_early_stop": own}) == own
    assert ch.own_cuts({"cuts": borrowed}) == borrowed                        # a month before the full recipe
    store = Store(root=tmp_path)
    store.put(ch.meta_key("2027-01"), json.dumps({"cuts": borrowed, "cuts_early_stop": own, "fit_to": "2026-12-29",
                                                  "month": "2027-01", "cutoff": "2026-12-31"}).encode())
    assert json.loads(ch.Redirect(store, "2027-01").get(fw.META_KEY))["cuts"] == own
    s = np.tile(np.linspace(-0.03, 0.03, 50), 10)

    def fake(redirect, day, now=None, dry=False):
        redirect.put(f"{fw.PREFIX}/served/{day}.csv", pd.DataFrame({"s": s}).to_csv(index=False).encode())
        return {"day": str(day)}
    monkeypatch.setattr(fw, "serve", fake)
    now = datetime(2027, 1, 3, 8, 0, tzinfo=timezone.utc)
    res = ch.serve(store, date(2027, 1, 3), now=now)
    assert json.loads(store.get(ch.pin_key("2027-01-03")))["cuts"] == own and "low_picks" not in res
    # a day already pinned keeps its cut, and a serve that lays almost nothing says so
    store.put(ch.pin_key("2027-01-02"), json.dumps({"month": "2027-01", "cuts": borrowed}).encode())
    assert "picks 0 of 500" in ch.serve(store, date(2027, 1, 2), now=now)["low_picks"]
    assert json.loads(store.get(ch.pin_key("2027-01-02")))["cuts"] == borrowed

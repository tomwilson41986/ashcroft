"""research/greyhound/residual_fade.py on hand-made and generated toy frames: the arms' columns, the held scores' check,
the feature shift, the scores beyond the winner, the paired reading and its two rules, where the loss sits, and the whole
path from the diagnostic to the report. Unit checks only: no figure here is a reading."""

import json

import numpy as np
import pandas as pd
import pytest

from research.greyhound import refit_recipe as rr
from research.greyhound import residual_batch as rb
from research.greyhound import residual_fade as rf
from research.greyhound import sp_offset as so

OTHERS = ["gsr_ewm", "ti_class_down", "ti_dist_up", "days_since", "grade", "field", "trap", "runs_before"]
FEATS = OTHERS + list(rf.TRAINER) + list(rf.ATTRIBUTES)


# --------------------------------------------------------------------------------------------------------------------
# The arms
# --------------------------------------------------------------------------------------------------------------------

def test_the_trainer_list_is_the_30_and_the_attributes_7():
    assert len(rf.TRAINER_NAMED) == 17 and len(rf.TRAINER_MISSED) == 13
    assert len(set(rf.TRAINER)) == 30 and len(set(rf.ATTRIBUTES)) == 7 and not set(rf.TRAINER) & set(rf.ATTRIBUTES)
    assert all("trainer" in f for f in rf.TRAINER_NAMED) and not any("trainer" in f for f in rf.TRAINER_MISSED)


def test_each_arm_drops_its_columns_and_keeps_the_card_flags():
    assert rf.arm_features(FEATS, "full") == FEATS
    a = rf.arm_features(FEATS, "no_trainer")
    assert "ti_class_down" in a and "sire_win" in a and "ti_any" not in a and len(a) == len(FEATS) - 30
    assert rf.arm_features(FEATS, "no_attributes") == OTHERS


def test_a_missing_or_an_unlisted_attribute_column_stops_the_run():
    with pytest.raises(SystemExit, match="ti_any"):
        rf.arm_features([f for f in FEATS if f != "ti_any"], "no_trainer")
    with pytest.raises(SystemExit, match="gp_trainer90_win"):
        rf.arm_features(FEATS + ["gp_trainer90_win"], "no_attributes")


def test_the_engines_own_columns_are_all_named():
    """The engine on the pit tests' made-up runs: the live recipe's columns hold every dropped one and no other column
    that reads an attribute by its name."""
    from greyhound import fastloop as fl
    from greyhound.live import CARD_UNSAFE, CARD_UNSAFE_PREFIXES
    from greyhound.metrics import GreyhoundMetricsEngine
    from greyhound.model import modelling_rows, slim
    from tests.test_greyhound_pit import synth
    runs = synth(days=40)
    prices = runs[["race_date", "race_time", "track", "trap"]].assign(market="win", country="GB", bsp=runs.sp_decimal.to_numpy())
    eng = GreyhoundMetricsEngine(blocks=fl.BLOCKS)
    df = eng.calculate_all(runs.copy(), prices=prices)
    df = modelling_rows(slim(df, eng.features + list(fl.EXTRA_COLS)))
    meta = {"features": eng.block_features, "card_unsafe": sorted(CARD_UNSAFE), "card_unsafe_prefixes": list(CARD_UNSAFE_PREFIXES)}
    feats = rb.base_features(df, meta)
    assert len(feats) - len(rf.arm_features(feats, "no_attributes")) == 37
    assert set(rf.FRAME_COLS) - {"day"} <= set(df.columns)


# --------------------------------------------------------------------------------------------------------------------
# The held scores
# --------------------------------------------------------------------------------------------------------------------

def _frame(days_per_month: int = 4, races_a_day: int = 6, size: int = 6, seed: int = 0, first="2024-01"):
    """Toy races in every month of the study: the BSP is the truth, tilted by a hidden signal ``x``."""
    rng = np.random.default_rng(seed)
    rows, rid = [], 0
    for m in pd.period_range(first, "2026-11", freq="M"):
        for d in range(1, days_per_month + 1):
            for _ in range(races_a_day):
                rid += 1
                u, x = rng.normal(0, 0.6, size), rng.normal(0, 0.3, size)
                p = np.exp(u) / np.exp(u).sum()
                score = np.log(p) + x + rng.gumbel(size=size)
                pos = (-score).argsort().argsort() + 1
                rows.append(pd.DataFrame({"day": f"{m}-{d:02d}", "race_id": rid, "dog_id": rng.choice(5000, size, False),
                                          "track": f"T{rid % 3}", "trap": np.arange(1.0, size + 1), "field": size,
                                          "grade": float(rid % 4), "runs_before": rng.integers(0, 60, size).astype(float),
                                          "position": pos.astype(float), "won": (pos == 1).astype(float), "bsp": 1 / p,
                                          "bsp_p_norm": p, "x": x}))
    return pd.concat(rows, ignore_index=True)


def _scored(f, s):
    return pd.DataFrame({"day": f.day, "race_id": f.race_id, "won": f.won, "bsp": f.bsp, "p": f.bsp_p_norm,
                         "s_current": s, "s_full": s, "month": f.day.str[:7]})


NOW = {"hash": "abc", "last_day": "2026-12-06", "built_utc": "2026-12-07T10:00:00+00:00", "features": 406}


def _write_part(folder, f, s, y, h, stem, meta):
    folder.mkdir(parents=True, exist_ok=True)
    q = rf.part_rows(f, y, h)
    _scored(q, s[q.index]).to_parquet(folder / f"runners_{stem}.parquet", index=False)
    cuts = {m[0][:7]: {"full": -0.2, "current": -0.2} for m in rr.part_months(y, h)}
    (folder / f"cuts_{stem}.json").write_text(json.dumps(cuts))
    (folder / f"meta_{stem}.json").write_text(json.dumps(meta))


def _held(folder, f, s, meta=None):
    meta = meta or {"cache": "abc", "last_day": "2026-12-06", "features": 406, "seeds": [1, 2, 3, 4, 5]}
    for y, h in rf.PARTS:
        _write_part(folder / f"recipe-{y}-{h}", f, s, y, h, rf.part_name(y, h), meta)


def test_the_held_scores_are_used_only_for_the_same_rows_of_the_same_build(tmp_path):
    f = _frame(1, 2)
    _held(tmp_path, f, f.x.to_numpy())
    assert rf.check_held(f, tmp_path, NOW)["refit_parts"] == []
    # a cache built after the held run, another code hash, no file: every part is fitted again
    for now in ({**NOW, "built_utc": "2026-12-24T03:00:00+00:00"}, {**NOW, "hash": "new"}, {**NOW, "features": 405},
                {**NOW, "built_utc": None}):
        assert len(rf.check_held(f, tmp_path, now)["refit_parts"]) == 6
    assert len(rf.check_held(f, None, NOW)["refit_parts"]) == 6
    assert len(rf.check_held(f, tmp_path / "nowhere", NOW)["refit_parts"]) == 6
    # one changed result refits its own half only
    g = f.copy()
    g.loc[g.index[g.day.str.startswith("2025-08")][0], "won"] += 1
    assert rf.check_held(g, tmp_path, NOW)["refit_parts"] == [{"year": 2025, "half": 2}]


def test_rows_match_reads_the_order_too():
    f = _frame(1, 2, first="2026-10")
    r = _scored(f, f.x)
    assert rf.rows_match(f, r)[0]
    swap = r.iloc[np.r_[6:12, 0:6, 12:len(r)]].reset_index(drop=True)
    assert not rf.rows_match(f, swap)[0] and not rf.rows_match(f, r.iloc[1:])[0]
    assert "bsp" in rf.rows_match(f, r.assign(bsp=r.bsp * 1.01))[1]


# --------------------------------------------------------------------------------------------------------------------
# The feature shift
# --------------------------------------------------------------------------------------------------------------------

def test_psi_is_nothing_on_the_same_values_and_sees_a_shift_a_flag_and_a_gap():
    v = np.random.default_rng(0).normal(size=5000)
    assert rf.psi(v, v) == 0
    assert rf.psi(v[:2500], v[2500:]) < 0.02 < 0.2 < rf.psi(v, v + 0.7)
    flag = np.r_[np.zeros(990), np.ones(10)]                # a rare flag has its own bin
    assert rf.psi(flag, np.r_[np.zeros(800), np.ones(200)]) > 0.3
    assert rf.psi(v, np.where(np.arange(5000) < 1500, np.nan, v)) > 0.5          # a missing value is a bin
    # by hand: 3 and 1 of 4 against 1 and 3 of 4, half a count added to each of three bins (the third: missing)
    a, b = np.array([3.5, 1.5, 0.5]) / 5.5, np.array([1.5, 3.5, 0.5]) / 5.5
    assert np.isclose(rf.psi([0, 0, 0, 1], [0, 1, 1, 1]), ((b - a) * np.log(b / a)).sum())


def test_shift_by_hand():
    s = rf.shift([0.0, 2.0, np.nan, np.nan], [3.0, 3.0, 3.0, np.nan])
    assert (s["missing_then"], s["missing_now"], s["mean_shift_sd"]) == (0.5, 0.25, 2.0)
    e = rf.shift([np.nan, np.nan], [1.0, 1.0])
    assert e["mean_shift_sd"] is None and e["missing_now"] == 0


def test_only_an_unusual_move_is_flagged():
    day = pd.date_range("2023-08-01", "2026-10-31").strftime("%Y-%m-%d")
    d = pd.DataFrame({"day": np.repeat(day, 20)})
    rng = np.random.default_rng(0)
    hole = (d.day >= "2026-08-01").to_numpy()
    d["still"] = rng.normal(size=len(d))
    d["gone"] = np.where(hole & (rng.random(len(d)) < 0.3), np.nan, d.still)
    d["moved"] = d.still + hole * 1.0
    d["calendar"] = pd.to_datetime(d.day).dt.year + pd.to_datetime(d.day).dt.day_of_year / 366      # grows every year alike
    x = rf.feature_shifts(d, ["still", "gone", "moved", "calendar"]).set_index("feature").moved
    assert x["still"] == "" and x["calendar"] == ""
    assert "year_on_year: missing" in x["gone"] and "half_on_half: missing" in x["gone"] and "psi" in x["moved"]
    m = rf.feature_months(d, ["gone"], ["2024-08", "2026-09"])
    assert list(m.month) == ["2024-08", "2026-09"] and m.missing_now.iloc[1] > 0.2 and m.missing_then.iloc[1] == 0


def test_coverage_counts_races_once():
    d = pd.DataFrame({"race_id": [1, 1, 1, 2, 2], "month": "2026-08", "track": ["A"] * 3 + ["B"] * 2, "field": [3] * 3 + [2] * 2,
                      "grade": [1.0] * 3 + [np.nan] * 2, "bsp": [2.0, 4.0, 4.0, 3.0, np.nan],
                      "bsp_p_norm": [0.5, 0.25, 0.25, np.nan, np.nan], "touched": [False] * 5, "pp_vol": [10.0, 20, 30, np.nan, np.nan]})
    r = rf.coverage(d, ["month"]).iloc[0]
    assert (r.races, r.runners, r.races_wholly_priced, r.sp_book, r.matched_median, r.races_with_volume) == (2, 5, 0.5, 1.0, 60, 0.5)
    assert r.open_or_ungraded == 0.5 and r.mean_field == 2.5 and len(rf.coverage(d, ["month", "track"])) == 2


# --------------------------------------------------------------------------------------------------------------------
# The scores beyond the winner
# --------------------------------------------------------------------------------------------------------------------

def test_first_two_is_harville_at_one_and_sums_to_two_at_any_power():
    p, race = np.array([0.5, 0.3, 0.2, 0.4, 0.35, 0.25]), np.array([0, 0, 0, 1, 1, 1])
    assert np.allclose(rf.first_two(p, race, 1.0), rb.harville_top2(p, race))
    q = rf.first_two(p, race, 0.6)
    assert np.allclose([q[:3].sum(), q[3:].sum()], 2)
    w = p[:3] ** 0.6
    assert np.isclose(q[0], 0.5 + 0.3 * w[0] / (w[0] + w[2]) + 0.2 * w[0] / (w[0] + w[1]))


def test_the_races_read_beyond_the_winner():
    # a full race of five; a dead heat for second; an unknown position; four runners
    pos = [1, 2, 3, 4, 5] + [1, 2, 2, 4, 5] + [1, 2, 3, 4, np.nan] + [1, 2, 3, 4]
    race = np.repeat([0, 1, 2, 3], [5, 5, 5, 4])
    two, whole, y = rf.beyond_rows(pos, race)
    assert two.tolist() == [True, False, True, False] and whole.tolist() == [True, True, False, True]
    assert np.isclose(y[0], (6 - 2) / (3 * np.sqrt(6 / 12) * 4)) and np.isclose(y[:5].sum(), 0) and (y[10:15] == 0).all()


def test_the_constants_come_from_the_races_given():
    f = _frame(20, 20, seed=3)
    c = rf.constants(f)
    assert 0.7 < c["power"] < 1.15 and c["slope"] > 0 and c["to"] == f.day.max() and c["place_races"] == f.race_id.nunique()


# --------------------------------------------------------------------------------------------------------------------
# The gains and the reading
# --------------------------------------------------------------------------------------------------------------------

def _consts():
    return {rf.part_name(y, h): {"power": 0.9, "slope": 0.4} for y, h in rf.PARTS}


def test_the_win_gain_is_the_recipes_own():
    f = _frame(1, 3)
    s = rr.centre(f.x.to_numpy(), f.race_id.to_numpy())
    g, run = rf.gains(f, s, _consts())
    race = pd.factorize(f.race_id)[0]
    base = np.log(f.bsp_p_norm.to_numpy())
    want = so.race_ll(base, f.won, race)[1] - so.race_ll(base + s, f.won, race)[1]
    assert np.allclose(g.win, want) and np.isclose(run.win_share.sum(), want.sum())
    assert g.place.notna().all() and g.finish.notna().all()
    zero, _ = rf.gains(f, 0 * s, _consts())
    assert np.allclose(zero[["win", "place", "finish"]], 0) and (zero.slope_den == 0).all()
    with pytest.raises(SystemExit, match="without a score"):
        rf.gains(f, np.where(np.arange(len(s)) == 3, np.nan, s), _consts())


def test_the_slope_is_one_for_a_small_true_signal():
    rng = np.random.default_rng(5)
    n, k = 150_000, 6
    u, s = rng.normal(0, 0.5, (n, k)), rng.normal(0, 0.15, (n, k))
    p = np.exp(u) / np.exp(u).sum(1, keepdims=True)
    pos = (-(np.log(p) + s + rng.gumbel(size=(n, k)))).argsort(1).argsort(1) + 1
    f = pd.DataFrame({"race_id": np.repeat(np.arange(n), k), "day": "2024-02-01", "won": (pos == 1).ravel().astype(float),
                      "position": pos.ravel().astype(float), "bsp_p_norm": p.ravel()})
    g, _ = rf.gains(f, s.ravel(), _consts())
    assert abs(g.slope_num.sum() / g.slope_den.sum() - 1) < 0.08
    h, _ = rf.gains(f, rng.permutation(s.ravel()), _consts())
    assert abs(h.slope_num.sum() / h.slope_den.sum()) < 0.08


def _arms(f, full, trainer, attributes):
    return {a: rf.gains(f, rr.centre(v, f.race_id.to_numpy()), _consts())[0]
            for a, v in (("full", full), ("no_trainer", trainer), ("no_attributes", attributes))}


def test_the_paired_reading_is_the_mean_gain_by_period_and_nothing_between_the_same_arm():
    f = _frame()
    races = _arms(f, f.x.to_numpy(), f.x.to_numpy(), f.x.to_numpy() * 0.02)
    r = rf.paired(races, n_boot=200)
    p = r["periods"][rf.BEFORE]
    t = races["full"]
    inside = (t.day >= "2024-01-01") & (t.day <= "2026-06-30")
    assert np.isclose(p["arms"]["full"]["win"]["value"], t.win[inside].mean(), atol=1e-6) and p["races"] == inside.sum()
    assert p["arms"]["no_trainer"]["win"]["less_full"] == {"value": 0.0, "90%": [0.0, 0.0]}
    hole = t.win[(t.day >= "2026-08-01") & (t.day <= "2026-10-31")].mean()
    assert np.isclose(r["fade"]["full"]["win"]["value"], t.win[inside].mean() - hole, atol=2e-6)
    v = rf.rules(r)
    assert v["attributes_inflated"]["passed"] and v["attributes_inflated"]["kept_of_full"] < 0.2
    assert v["trainer_leaves_refit"]["passed"]                   # no change at all is not worse
    assert rf.paired(races, n_boot=200) == r                     # the same seed, the same draws


def test_the_rules_fail_the_other_way():
    f = _frame()
    x = f.x.to_numpy()
    v = rf.rules(rf.paired(_arms(f, x, x * 0.02, x * 0.9), n_boot=200))
    assert not v["attributes_inflated"]["passed"] and not v["trainer_leaves_refit"]["passed"]
    less = lambda lo: {"periods": {rf.BEFORE: {"arms": {"no_attributes": {"win": {"kept_of_full": {"value": 0.5, "90%": [0.4, 0.6]}}}}},
                                   rf.RULE2: {"arms": {"no_trainer": {"win": {"less_full": {"value": 0.0, "90%": [lo, 0.1]}}}}}}}
    assert not rf.rules(less(-0.00005))["trainer_leaves_refit"]["passed"] and rf.rules(less(-0.00004))["trainer_leaves_refit"]["passed"]
    assert not rf.rules(less(0))["attributes_inflated"]["passed"]          # under half, not half


def test_arms_on_other_races_are_refused():
    f = _frame(1, 2)
    r = _arms(f, f.x.to_numpy(), f.x.to_numpy(), f.x.to_numpy())
    r["no_trainer"] = r["no_trainer"].iloc[1:]
    with pytest.raises(ValueError, match="no_trainer"):
        rf.paired(r, n_boot=10)


# --------------------------------------------------------------------------------------------------------------------
# Where the loss sits
# --------------------------------------------------------------------------------------------------------------------

def test_a_hole_at_one_track_is_found_there_and_the_parts_add_up():
    f = _frame(24, 18, seed=7)
    hole = f.day.between("2026-08-01", "2026-10-31") & (f.track == "T1")
    noise = np.random.default_rng(1).normal(0, 0.3, len(f))
    s = rr.centre(np.where(hole, noise, f.x), f.race_id.to_numpy())
    w = rf.where_lost(f, rf.gains(f, s, _consts())[1])
    t = w["dims"]["track"]
    assert t["groups"][0]["group"] == "T1" and t["localised"] and t["groups"][0]["share_of_loss"] > 0.6
    for x in w["dims"].values():
        assert np.isclose(sum(g["lost"] for g in x["groups"]), x["lost"], atol=1e-5)
    assert not w["dims"]["trap"]["localised"] and "track" in w["reading"]


def test_groups_name_the_missing():
    f = _frame(1, 1, first="2026-10").iloc[:6].copy()
    f.loc[f.index[0], ["grade", "runs_before", "trap"]] = np.nan
    f["bsp"] = [1.5, 2.0, 4.9, 5.0, 14.9, 100.0]
    g = rf.groups(f)
    assert g.iloc[0].tolist() == ["T1", "6", "none", "1-2", "none", "none"]
    assert g.price_band.tolist() == ["1-2", "2-3", "3-5", "5-8", "8-15", "15+"]


# --------------------------------------------------------------------------------------------------------------------
# The whole path
# --------------------------------------------------------------------------------------------------------------------

class _Store:
    def listing(self, prefix):
        return []


def _cache(first="2022-06"):
    f = _frame(3, 4, first=first)
    f["t"] = pd.to_datetime(f.day)
    f["race_date"], f["race_time"] = f.day, "12:00"
    rng = np.random.default_rng(2)
    f = pd.concat([f.drop(columns=["day"]), pd.DataFrame({c: rng.normal(size=len(f)) for c in FEATS if c not in f})], axis=1)
    f["dog_id"] = np.arange(len(f))                      # no dog runs twice: nothing is touched
    f["days_since"] = 9.0
    f.loc[f.race_id == f.race_id.max(), "bsp_p_norm"] = np.nan        # one race not wholly priced
    meta = {"hash": "abc", "last_day": "2026-12-06", "built_utc": NOW["built_utc"], "card_unsafe": [], "card_unsafe_prefixes": [],
            "features": {"base": FEATS + ["gp_bsp_ae_car", "gp_bsp_mkt_car"]}}
    return f, meta


def test_from_the_diagnostic_to_the_report(tmp_path, monkeypatch):
    from greyhound import fastloop as fl
    from sources import common
    cache, meta = _cache()
    monkeypatch.setattr(common, "Store", _Store)
    monkeypatch.setattr(fl, "load_cache", lambda store: (cache.copy(), meta))
    monkeypatch.setattr(rf, "N_BOOT", 100)
    f = cache[cache.bsp_p_norm.notna() & (cache.t >= "2024-01-01")].reset_index(drop=True)
    f["day"] = f.t.dt.strftime("%Y-%m-%d")
    s = rr.centre(f.x.to_numpy(), f.race_id.to_numpy())
    _held(tmp_path / "held", f, s, {"cache": "abc", "last_day": "2026-12-06", "features": len(FEATS), "seeds": [1, 2, 3, 4, 5]})
    assert rf.main(["--diagnose", "--held", str(tmp_path / "held"), "--out", str(tmp_path / "diag")]) == 0
    d = json.loads((tmp_path / "diag/report.json").read_text())
    assert d["reuse"]["refit_parts"] == [] and d["data"]["adds_up"] and "dims" in d["where"]
    assert d["data"]["dropped"]["race not wholly priced at the BSP"] == 6 and d["data"]["rows_out"] == len(f)
    assert d["constants"]["2024-1"]["to"] < "2024-01-01" and d["constants"]["2026-2"]["to"] < "2026-07-01"
    assert d["price_files"] == "no data found"
    # the two fitted arms' files, then the reading
    for arm, k in (("no_trainer", 1.0), ("no_attributes", 0.05)):
        note = {"cache": {x: meta[x] for x in ("hash", "last_day", "built_utc")}, "arm": arm, "seeds": [1, 2, 3, 4, 5]}
        for y, h in rf.PARTS:
            _write_part(tmp_path / "arms" / f"{arm}-{y}-{h}", f, s * k, y, h, f"{arm}_{y}-{h}", note)
    args = ["--read", str(tmp_path / "arms"), "--held", str(tmp_path / "held"), "--diagnosis", str(tmp_path / "diag"),
            "--out", str(tmp_path / "study")]
    assert rf.main(args) == 0
    r = json.loads((tmp_path / "study/report.json").read_text())
    assert r["rules"]["attributes_inflated"]["passed"] and r["rules"]["trainer_leaves_refit"]["passed"]
    md = (tmp_path / "study/report.md").read_text()
    assert "attributes_inflated: **passed**" in md and "\u2014" not in md
    # a part from another cache build, then a missing part: no reading
    p = tmp_path / "arms/no_trainer-2025-1/meta_no_trainer_2025-1.json"
    p.write_text(p.read_text().replace("12-07", "12-20"))
    with pytest.raises(SystemExit, match="another cache build"):
        rf.main(args)
    p.unlink()
    with pytest.raises(SystemExit, match="missing"):
        rf.main(args)


def test_a_part_is_fitted_on_the_arms_columns_and_the_rows_before_it(tmp_path, monkeypatch):
    from greyhound import fastloop as fl
    from sources import common
    cache, meta = _cache("2023-06")
    monkeypatch.setattr(common, "Store", _Store)
    monkeypatch.setattr(fl, "load_cache", lambda store: (cache.copy(), meta))
    seen = {}

    def fold(P, lo, hi, seeds=None):
        seen.update(columns=P["A"].shape[1], last=P["day"].max(), seeds=seeds)
        te = (P["day"] >= lo) & (P["day"] <= hi)
        r = pd.DataFrame({"day": P["day"][te], "race_id": P["race_id"][te], "won": P["won"][te], "bsp": P["bsp"][te],
                          "p": P["p"][te], "s_current": 0.0, "s_full": 0.0})
        return {"per_race": r[["race_id", "day"]].drop_duplicates(), "runners": r, "es_cut": -0.1}
    monkeypatch.setattr(rr, "fold", fold)
    assert rf.main(["--arm", "no_attributes", "--year", "2024", "--half", "1", "--out", str(tmp_path)]) == 0
    assert seen == {"columns": len(OTHERS), "last": "2024-06-03", "seeds": rf.SEEDS}
    m = json.loads((tmp_path / "meta_no_attributes_2024-1.json").read_text())
    assert m["cache"]["built_utc"] == NOW["built_utc"] and len(m["dropped"]) == 37
    f = cache[cache.bsp_p_norm.notna()].assign(day=cache.t.dt.strftime("%Y-%m-%d"))
    assert rf.rows_match(rf.part_rows(f, 2024, 1), pd.read_parquet(tmp_path / "runners_no_attributes_2024-1.parquet"))[0]


def test_a_runner_with_no_trap_does_not_lose_the_price_join(tmp_path, monkeypatch):
    """The coverage reads unpriced rows too: one with no trap keeps its row and the others keep their volumes."""
    from greyhound import fastloop as fl
    from research.greyhound import residual_strategies as rs
    from sources import common
    cache, meta = _cache("2022-06")
    last = cache.index[cache.race_id == cache.race_id.max()]
    cache.loc[last[0], "trap"] = np.nan
    cache["race_time"] = "12:" + (cache.race_id % 60).astype(str).str.zfill(2)
    prices = cache.dropna(subset=["trap"])[["race_date", "race_time", "track", "trap", "bsp"]].assign(
        market="win", country="GB", ppwap=lambda x: x.bsp, morningwap=np.nan, morning_vol=np.nan, pp_vol=10.0, win_lose=0.0)
    monkeypatch.setattr(common, "Store", _Store)
    monkeypatch.setattr(fl, "load_cache", lambda store: (cache.copy(), meta))
    monkeypatch.setattr(rs, "load_all_prices", lambda store, years: prices)
    assert rf.main(["--diagnose", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "report.json").read_text())["price_files"].endswith("rows")
    m = pd.read_csv(tmp_path / "coverage_months.csv")
    assert (m.matched_median == 60).all() and (m.races_with_volume == 1).all() and m.races.sum() == cache.t.ge("2023-01-01").groupby(cache.race_id).first().sum()


def test_a_race_without_a_grade_is_its_own_category():
    """The first run stopped here (24 Dec 2026): an open race's missing grade was coded -1 (a unit check, not data)."""
    from research.greyhound import residual_fade as rf
    now, then = rf.SHIFTS["year_on_year"]
    races = pd.DataFrame({"day": [then[0]] * 4 + [now[0]] * 4, "track": ["A", "B"] * 4, "field": [6] * 8,
                          "grade": [3.0, np.nan, 4.0, 3.0, np.nan, np.nan, np.nan, 3.0]})
    out = rf.mix_shift(races)
    assert out["track"]["year_on_year"] == 0 and out["grade"]["year_on_year"] > 0

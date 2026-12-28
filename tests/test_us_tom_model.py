"""The Tom US Model (us/tom_model.py), its third model p_combo, the three-way comparison (us/compare_hrn_cramer_tom.py)
and the workflow us-tom-model.yml.

Every frame here is a hand-built or seeded FIXTURE, never market data: synthetic runners whose prices come from a
seeded random ability, and the block fixtures of tests/test_us_blocks_batch12.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from us import compare_hrn_cramer_tom as C
from us import folds as F
from us import tom_model as T

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"min_data_in_leaf": 5, "min_child_samples": 5, "num_leaves": 7, "verbose": -1}


def synth(start="2015-07-01", end="2016-06-30", races_a_day=3, field=6, seed=3) -> pd.DataFrame:
    """FIXTURE: seeded synthetic starter rows. 40 horses with a fixed ability; the BSP chance is the ability's
    softmax with noise; the winner is drawn from it."""
    rng = np.random.default_rng(seed)
    horses = [f"Horse {i}" for i in range(40)]
    ability = dict(zip(horses, rng.normal(0, 1, len(horses))))
    rows, mid = [], 1000
    for day in pd.date_range(start, end):
        for k in range(races_a_day):
            mid += 1
            runners = rng.choice(horses, field, replace=False)
            z = np.array([ability[h] for h in runners]) + rng.normal(0, 0.3, field)
            p = np.exp(z) / np.exp(z).sum()
            w = rng.choice(field, p=p)
            for j, h in enumerate(runners):
                rows.append({"market_id": str(mid), "selection_id": int(horses.index(h)) + 1,
                             "meeting_date": day.strftime("%Y-%m-%d"), "off_uk": f"{day:%Y-%m-%d} {20 + k}:00",
                             "track": "Fixture Downs" if k % 2 else "Synth Park", "race_no": k + 1, "horse": h,
                             "horse_norm": h.lower().replace(" ", ""), "distance_m": 1207.0 + 200 * (k % 2),
                             "race_family": "claiming", "bsp": round(1.0 / (p[j] * 1.1), 2), "won": float(j == w)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def wf():
    st = synth()
    d, f0, info = T.m0_matrix(st)
    cfg = T.TomConfig(test_from="2016-01", test_to="2016-06", fold_months=2, rounds={m: 15 for m in T.MEMBERS},
                      params_override=SMALL)
    fl = T.tom_folds(cfg, str(d["meeting_date"].min()))
    oos, rep = T.walk_forward(d, f0, [], cfg, fl)
    return st, d, f0, info, cfg, fl, oos, rep


# ------------------------------------------------------------------------------------------------------ walk-forward

def test_members_and_stages_give_race_probabilities(wf):
    _, _, _, _, cfg, fl, oos, rep = wf
    assert [f.name for f in fl] == ["2016-01..2016-02", "2016-03..2016-04", "2016-05..2016-06"]
    for c in ["p_m0", "p_lgb_logit", "p_lgb_xent", "p_lgb_win", "p_ens", "p_tom_blind"]:
        s = oos.groupby("market_id")[c].sum()
        assert np.allclose(s, 1.0), c
    assert not oos.loc[oos["fold"] == fl[0].name, "scored"].any()              # the warm-up fold is not scored
    assert rep["stages"][0]["weights"] == {m: round(1 / 3, 4) for m in T.MEMBERS}
    sc = T.score(oos)
    assert sc["races"] > 0 and set(sc["mae_log_pooled"]) >= {"m0", "tom_blind"}
    assert "tom_blind" in sc["benter_gain_beside_bsp"]


def test_ensemble_weights_calibration_and_benter_see_earlier_folds_only(monkeypatch):
    st = synth(seed=5)
    d, f0, _ = T.m0_matrix(st)
    cfg = T.TomConfig(test_from="2016-01", test_to="2016-06", fold_months=2, rounds={m: 5 for m in T.MEMBERS},
                      params_override=SMALL)
    fl = T.tom_folds(cfg, str(d["meeting_date"].min()))
    seen = []
    orig_w, orig_b = T.fit_weights, T.fit_benter

    def spy_w(prev, members):
        seen.append(("w", str(prev["meeting_date"].max()) if len(prev) else None))
        return orig_w(prev, members)

    def spy_b(prev, *a, **k):
        seen.append(("b", str(prev["meeting_date"].max()) if len(prev) else None))
        return orig_b(prev, *a, **k)

    monkeypatch.setattr(T, "fit_weights", spy_w)
    monkeypatch.setattr(T, "fit_benter", spy_b)
    T.walk_forward(d, f0, [], cfg, fl)
    ws = [x for k, x in seen if k == "w"]
    bs = [x for k, x in seen if k == "b"]
    assert ws[0] is None and bs[0] is None
    for f, last_w, last_b in zip(fl, ws, bs):
        for last in (last_w, last_b):
            assert last is None or last < f.test_from


def test_weights_fit_prefers_the_member_that_matches_the_bsp():
    """FIXTURE: two members, one equal to the BSP chance and one uniform: the weight goes to the first."""
    r = pd.DataFrame({"market_id": np.repeat(["a", "b", "c"], 3), "p_norm": [.6, .3, .1, .5, .25, .25, .7, .2, .1]})
    r["p_lgb_logit"] = r["p_norm"]
    r["p_lgb_win"] = 1 / 3
    w = T.fit_weights(r, ["lgb_logit", "lgb_win"])
    assert w["lgb_logit"] > 0.9 and abs(sum(w.values()) - 1) < 1e-9


# ------------------------------------------------------------------------------------------------------- the lockbox

def test_the_lockbox_guard_refuses_rows_from_2026_12_08_in_a_fit(wf):
    _, d, f0, info, cfg, _, oos, _ = wf
    late = d.iloc[:6].copy()
    late["meeting_date"] = "2026-12-08"
    with pytest.raises(F.LockboxError):
        T.freeze(pd.concat([d, late]), f0, {}, oos, cfg, info["categories"])
    with pytest.raises(F.LockboxError):
        T.freeze(d, f0, {}, pd.concat([oos, late.assign(p_tom_blind=0.2)]), cfg, info["categories"])
    with pytest.raises(F.LockboxError):
        T.walk_forward(pd.concat([d, late]), f0, [], cfg, T.tom_folds(cfg, "2015-07-01"))
    combo = pd.DataFrame({"market_id": ["m"] * 2, "meeting_date": ["2026-12-08"] * 2, "p_tom_blind": [.5, .5],
                          "p_hc": [.5, .5], "has_psr": [1, 1], "won": [1, 0], "p_norm": [.5, .5]})
    with pytest.raises(F.LockboxError):
        T.combo_fit(combo)
    with pytest.raises(F.LockboxError):
        T.TomConfig(freeze_last_day="2026-12-08").check()
    after = d.iloc[:6].copy().assign(meeting_date="2026-12-07")
    assert T.FREEZE_LAST_DAY == "2026-12-07" and T.LOCKBOX_START == "2026-12-08"
    with pytest.raises(F.LockboxError):                     # later than a freeze day set earlier
        T.freeze(pd.concat([d, after]), f0, {}, oos, T.TomConfig(freeze_last_day="2016-06-30",
                                                                 rounds={m: 3 for m in T.MEMBERS},
                                                                 params_override=SMALL), info["categories"])


def test_morningwap_is_refused_as_the_market():
    with pytest.raises(ValueError, match="morningwap"):
        T.TomConfig(market="morningwap").check()


# ---------------------------------------------------------------------------------------- the frozen fit and predict

def test_frozen_fit_saves_loads_and_predicts_the_same(wf, tmp_path):
    st, d, f0, info, cfg, _, oos, _ = wf
    m = T.freeze(d, f0, {}, oos, cfg, info["categories"])
    m.save(tmp_path / "m")
    m2 = T.TomModel.load(tmp_path / "m")
    day = "2016-06-30"
    a = T.predict(day, st, m)
    b = T.predict(day, st, m2)
    assert np.allclose(a["p_tom_blind"], b["p_tom_blind"])
    assert np.allclose(a.groupby("market_id")["p_tom_blind"].sum(), 1.0)
    assert a["p_tom"].isna().all()                          # no pre-off market given: no p_tom
    mk = a[T.KEYS].assign(price=1.0 / a["p_tom_blind"])
    c = T.predict(day, st, m, market=mk)
    assert np.allclose(c.groupby("market_id")["p_tom"].sum(), 1.0)
    with pytest.raises(ValueError):
        T.predict(day, st, m, market=mk.rename(columns={"price": "morningwap"}).assign(price=2.0))


def test_predict_reads_nothing_on_or_after_the_day_but_its_pre_off_columns(wf):
    """Scramble everything not known before the off on D (the day's post_off columns, every later row, a fifth of
    them removed: us.feature_cache.scramble_day): D's prices must not move."""
    from us import feature_cache as FC
    st, d, f0, info, cfg, _, oos, _ = wf
    m = T.freeze(d, f0, {}, oos, cfg, info["categories"])
    day = "2016-05-10"
    base = T.predict(day, st, m).set_index(T.KEYS).sort_index()
    sc, _, rep = FC.scramble_day(st, {}, day, seed=4)
    assert rep["starter_rows_on_day"] > 0 and rep["starter_rows_after"] > 0
    new = T.predict(day, sc, m).set_index(T.KEYS).sort_index()
    cols = [c for c in base.columns if c.startswith("p_")]
    assert np.allclose(base[cols].to_numpy(float), new[cols].to_numpy(float), equal_nan=True)
    # and not vacuous: the day before the scramble day does move when that day itself is changed
    prev = "2016-05-11"
    sc2, _, _ = FC.scramble_day(st, {}, "2016-05-10", seed=4)
    a = T.predict(prev, st, m).set_index(T.KEYS)["p_tom_blind"].sort_index()
    b = T.predict(prev, sc2, m).set_index(T.KEYS)["p_tom_blind"]
    b = b.reindex(a.index)
    assert not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_predict_with_blocks_passes_the_scramble_on_the_block_fixtures():
    """Blocks usdata and pedigree on tests/test_us_blocks_batch12.py's fixture: the day's prices do not move when the
    day's results, later starters and every source row on or after the day are scrambled."""
    from tests.test_us_blocks_batch12 import _pedigree

    from us import feature_cache as FC
    st, src = _pedigree()
    st = st.assign(bsp=st["bsp"].fillna(5.0))
    mat, rep = FC.build_matrix(st, ["usdata", "pedigree"], src)
    f0 = rep["m0_features"]
    blocks = rep["block_columns"]
    feats = f0 + [c for v in blocks.values() for c in v]
    over = {**SMALL, "min_data_in_leaf": 1, "min_child_samples": 1, "min_data_in_bin": 1}
    members = {mname: T.fit_member(mname, mat, feats, 3, over) for mname in T.MEMBERS}
    _, _, info = T.m0_matrix(st)
    model = T.TomModel(feats, f0, blocks, members, {mm: 1 / 3 for mm in T.MEMBERS}, None, None, None,
                       info["categories"], {})
    day = "2016-03-03"
    base = T.predict(day, st, model, src).set_index(T.KEYS).sort_index()
    sc, ssrc, _ = FC.scramble_day(st, src, day, seed=9)
    new = T.predict(day, sc, model, ssrc).set_index(T.KEYS).sort_index()
    assert len(base) == 6
    assert np.allclose(base["p_tom_blind"], new["p_tom_blind"])


# ------------------------------------------------------------------------------------------------------------ p_combo

def _combo_rows(seed=1, races=300):
    """FIXTURE: races where p_hc carries signal p_tom_blind lacks."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(races):
        a, b = rng.normal(0, 1, 6), rng.normal(0, 1, 6)
        p = np.exp(a + b) / np.exp(a + b).sum()
        w = rng.choice(6, p=p)
        pt, ph = np.exp(a) / np.exp(a).sum(), np.exp(b) / np.exp(b).sum()
        for j in range(6):
            rows.append({"market_id": f"r{r}", "selection_id": j, "meeting_date": "2026-12-06", "p_tom_blind": pt[j],
                         "p_hc": ph[j], "has_psr": 1, "won": float(j == w), "p_norm": p[j]})
    return pd.DataFrame(rows)


def test_combo_fits_sums_to_one_and_falls_back_when_hrn_or_cramer_is_missing():
    rows = _combo_rows()
    c = T.combo_fit(rows)
    assert c["races"] == 300 and c["blind"]["coef"][1] > 0.2          # p_hc carries weight
    f = rows.drop(columns=["won", "p_norm"]).assign(p_tom=np.nan, p_market=np.nan)
    f.loc[f["market_id"] == "r0", "p_hc"] = np.nan                    # HRN missing on one runner
    f.loc[f["market_id"] == "r1", "has_psr"] = 0                      # no Cramer file
    T.combo_apply(f, c)
    assert np.allclose(f.groupby("market_id")["p_combo"].sum(), 1.0)
    fb = f.groupby("market_id")["combo_fallback"].max()
    assert fb["r0"] == 1 and fb["r1"] == 1 and fb.drop(["r0", "r1"]).eq(0).all()
    for r in ("r0", "r1"):
        g = f[f["market_id"] == r]
        assert np.allclose(g["p_combo"], g["p_tom_blind"])
    g = f[f["market_id"] == "r2"]
    assert not np.allclose(g["p_combo"], g["p_tom_blind"])


def test_combo_unfitted_falls_back_everywhere():
    f = _combo_rows(races=3).drop(columns=["won"]).assign(p_tom=np.nan)
    T.combo_apply(f, T.combo_fit(_combo_rows(races=1)))
    assert f["combo_fallback"].eq(1).all() and np.allclose(f["p_combo"], f["p_tom_blind"])


def test_combo_market_stage_sums_to_one():
    rows = _combo_rows(seed=2)
    c = T.combo_fit(rows)
    assert "market" in c and len(c["market"]["coef"]) == 3
    f = rows.drop(columns=["won"]).assign(p_tom=np.nan, p_market=rows["p_norm"])
    T.combo_apply(f, c)
    assert np.allclose(f.groupby("market_id")["p_combo_mkt"].sum(), 1.0)


# ------------------------------------------------------------------------------------------------------- the blocks

def test_blocks_fall_back_to_every_built_block_before_the_batch_read(tmp_path):
    led = tmp_path / "l.jsonl"
    led.write_text(json.dumps({"when": "2026-12-08T19:00Z", "kind": "preregistration", "tag": T.BATCH_TAG}) + "\n")
    c = T.choose_blocks(led, ["form", "usdata"])
    assert c["blocks"] == ["form", "usdata"] and "fallback" in c["rule"]
    led.write_text(led.read_text() + json.dumps({"when": "2026-12-10T10:00Z", "kind": "result", "tag": T.BATCH_TAG,
                                                 "result": {"decision": {"void": False,
                                                                         "reads_passed": ["form:m", "speed:benter"]}}}) + "\n")
    c = T.choose_blocks(led, ["form", "usdata", "speed"])
    assert c["blocks"] == ["form", "speed"] and c["source"] == "ledger"
    led.write_text(led.read_text() + json.dumps({"when": "2026-12-11T10:00Z", "kind": "result", "tag": T.BATCH_TAG,
                                                 "result": {"decision": {"void": True, "reads_passed": []}}}) + "\n")
    assert T.choose_blocks(led, ["form"])["blocks"] == []


# --------------------------------------------------------------------------------------------- the comparison maths

def test_paired_holm_and_the_power_figures():
    ll = pd.DataFrame({"a": [1.0, 2.0, 1.5, 1.2] * 50, "b": [1.2, 2.1, 1.6, 1.3] * 50})
    p = C.paired(ll, "a", "b")
    assert p["diff"] == pytest.approx(-0.125) and p["ci90"][1] < 0 and p["p_two_sided"] == 0.0
    h = C.holm2({"x": {"p_two_sided": 0.01}, "y": {"p_two_sided": 0.08}})
    assert h["x"]["pass"] and h["y"]["pass"]                 # 0.01 <= 0.05, then 0.08 <= 0.10
    h = C.holm2({"x": {"p_two_sided": 0.06}, "y": {"p_two_sided": 0.07}})
    assert not h["x"]["pass"] and not h["y"]["pass"]
    pw = C.power(0.6956)                                     # the sd measured on US_Data (sd_proxy)
    assert pw["races_needed"] == 1520 and pw["races_fixed"] == C.N_RACES == 1600
    assert pw["expected_read_date_by_races_a_night"] == {"30": "2027-01-31", "65": "2027-01-02", "100": "2026-12-24"}


def _panel():
    """FIXTURE: two panel races on 2026-12-09, one with a Cramer file."""
    rows = []
    for race, held in ((1, True), (2, False)):
        for j, name in enumerate(["Able Lad", "Bold Kid", "Cool Cat"]):
            rows.append({"date": "2026-12-09", "track_code": "AQU", "race": race, "market_id": f"m{race}",
                         "selection_id": 10 * race + j, "bf_horse": name, "cloth": str(j + 1), "forward": True,
                         "psr_held": held})
    return pd.DataFrame(rows)


def test_join_hc_by_the_panel_name_rules_and_the_common_sample():
    pan = _panel()
    hc = pd.DataFrame([{"date": "2026-12-09", "track": "AQU", "race": r, "program": str(j + 1), "horse": n,
                        "p_hc": p, "has_psr": r == 1}
                       for r in (1, 2) for j, (n, p) in enumerate([("Able Lad", .5), ("Bold Kid", .3), ("Cool Cat", .2)])])
    hc.loc[(hc["race"] == 2) & (hc["program"] == "2"), "horse"] = "Someone Else"      # program finds another horse
    j, rep = C.join_hc(hc, pan)
    assert set(j["market_id"]) == {"m1"} and rep["races_dropped"] == {
        "name disagrees (the program number finds another horse)": 1}
    tom = pan[["market_id", "selection_id"]].assign(p_tom_blind=[.4, .4, .2, .3, .3, .4])
    out = pan[["market_id", "selection_id"]].assign(bsp=[2.0, 4.0, 5.0, 3.0, 3.0, 3.0], won=[1, 0, 0, 0, 1, 0])
    d = C.frame(pan, tom, j, None, out)
    q = C.qualify(d)
    assert set(q["market_id"]) == {"m1"} and np.allclose(q.groupby("market_id")["p_hc"].sum(), 1)
    s = C.fix_sample(q[["market_id", "date"]], 1)
    assert s["due"] and s["sample_to"] == "2026-12-09"
    assert not C.fix_sample(q[["market_id", "date"]], 2)["due"]


def test_stakes_are_settled_at_us_commission_on_market_net():
    from us import config
    r = pd.DataFrame({"market_id": ["m"] * 3, "p_hc": [.5, .3, .2], "p_tom_blind": [.2, .5, .3],
                      "p_combo": [.4, .4, .2], "bsp": [3.0, 2.0, 6.0], "won": [1, 0, 0]})
    s = C.stakes(r)
    assert s["hc"]["top_pick"]["net"] == pytest.approx(2.0 * (1 - config.COMMISSION_US))
    assert s["tom_blind"]["top_pick"]["net"] == pytest.approx(-1.0)
    assert s["hc"]["value"]["bets"] == 2                     # 0.5 x 3 and 0.2 x 6 above 1.10; 0.3 x 2 not
    assert s["hc"]["top_pick_win_rate"] == 1.0


# ------------------------------------------------------------------------------------------- ledger and the workflow

def _ledger_line(tag):
    for raw in (ROOT / "reports/research_ledger.jsonl").read_text().splitlines():
        d = json.loads(raw)
        if d.get("tag") == tag and d.get("kind") == "preregistration":
            return d
    return None


def test_both_reads_are_registered_with_the_code_s_settings():
    t = _ledger_line(T.TAG)
    assert t and t["spec"]["freeze_last_day"] == T.FREEZE_LAST_DAY and t["spec"]["lockbox_start"] == T.LOCKBOX_START
    assert tuple(t["spec"]["members"]) == T.MEMBERS
    c = _ledger_line(C.TAG)
    assert c and c["spec"]["n_races"] == C.N_RACES and c["spec"]["from"] == C.FORWARD_FROM
    assert c["n_rules"] >= 3


def test_workflow_guards_us_tom_model_is_manual_and_touches_no_live_code():
    wf = yaml.safe_load((ROOT / ".github/workflows/us-tom-model.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"}
    text = (ROOT / ".github/workflows/us-tom-model.yml").read_text()
    for bad in ("auto_trade", "betfair_recorder", "trading/", "live-", "US_LIVE", "--live"):
        assert bad not in text, bad
    run = "\n".join(s.get("run", "") for j in wf["jobs"].values() for s in j["steps"])
    assert "--read-tag us-tom-model-1209" in run and "secrets.AWS_ACCESS_KEY_ID" in text
    assert wf["permissions"] == {"contents": "read"}
    assert "python -m pytest" in run and "tests/test_us_tom_model.py" in run

"""us/tom_v2.py and us-tom-v2.yml. Every frame is the seeded FIXTURE of tests/test_us_tom_model.py with a card added,
never market data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.test_us_tom_model import SMALL, synth
from us import feature_cache as FC
from us import folds as F
from us import tom_model as T
from us import tom_v2 as V

ROOT = Path(__file__).resolve().parents[1]


def table() -> pd.DataFrame:
    st = synth()
    rng = np.random.default_rng(2)
    st["hrn_jockey"] = [f"j{k}" for k in rng.integers(0, 6, len(st))]
    st["hrn_trainer"] = "t" + (st["selection_id"] % 5).astype(str)
    st["hrn_ml_decimal"] = (st["bsp"] * np.exp(rng.normal(0, 0.2, len(st)))).clip(lower=1.2)
    st["hrn_pp"] = st.groupby("market_id").cumcount() + 1.0
    return st


def exports(st):
    """Each block's export: the three new blocks built, the older ones empty (as a day they do not cover)."""
    def read(prefix, name):
        assert prefix == (V.NEW_BLOCKS if name in V.NEW else V.OLD_BLOCKS)
        if name in V.NEW:
            return FC.run_block(FC.load_block(name), st, FC.make_ctx(st))
        return st[V.KEYS].assign(**{c: np.nan for c in V.KEEP[name]})
    return read


@pytest.fixture(scope="module")
def run():
    st = table()
    d, cats, cover = V.matrix(st, exports(st))
    fl = T.tom_folds(T.TomConfig(test_from="2016-01", test_to="2016-06", fold_months=2), str(d["meeting_date"].min()))
    oos, rep = V.walk_forward(d, V.features(), fl, max_rounds=25, leaves=(7,), override=SMALL, fit_from="2015-01-01")
    return st, d, cats, cover, fl, oos, rep


def test_the_feature_list_is_pre_off_with_no_bsp_field_and_no_repeat():
    f = V.features()
    assert len(f) == len(set(f)) and "field" not in f and "cd_field" in f and "cd_ml_lp" in f
    from au.features import FORBIDDEN
    assert not set(f) & FORBIDDEN
    assert not [c for c in f if c.startswith(("ud_", "sp_"))]
    from us.blocks import connections, form, intent, pedigree
    cl = FC.load_block("class")
    for b, m in (("connections", connections), ("form", form), ("intent", intent), ("pedigree", pedigree), ("class", cl)):
        assert set(V.KEEP[b]) <= set(m.COLUMNS), b


def test_every_price_is_a_race_probability_and_the_first_fold_is_not_scored(run):
    *_, fl, oos, rep = run
    for c in ("p_lgb_logit", "p_lgb_xent", "p_ens", "p_v2"):
        assert np.allclose(oos.groupby("market_id")[c].sum(), 1.0), c
    assert not oos.loc[oos["fold"] == fl[0].name, "scored"].any() and oos.loc[oos["fold"] == fl[1].name, "scored"].all()
    assert rep[0]["power"] == 1.0 and rep[0]["weights"] == {"lgb_logit": 0.5, "lgb_xent": 0.5}


def test_the_rounds_are_chosen_inside_the_fit_window(run):
    *_, fl, _, rep = run
    for f, r in zip(fl, rep):
        for m in V.MEMBERS:
            i = r["members"][m]
            assert i["inner_from"] < f.fit_before and 1 <= i["rounds"] <= 25
    a, b = V.inner_split(pd.DataFrame({"meeting_date": pd.date_range("2016-01-01", "2016-12-31").strftime("%Y-%m-%d")}))
    assert a["meeting_date"].max() < b["meeting_date"].min() and b["meeting_date"].min() == "2016-10-01"


def test_a_later_result_never_moves_an_earlier_price():
    st = table()
    cut = "2016-03-01"
    fl = T.tom_folds(T.TomConfig(test_from="2016-01", test_to="2016-04", fold_months=2), "2015-07-01")
    kw = dict(max_rounds=8, leaves=(7,), override=SMALL, fit_from="2015-01-01")
    late = st.copy()
    m = late["meeting_date"] >= cut
    late.loc[m, "bsp"] = np.random.default_rng(1).permutation(late.loc[m, "bsp"])
    got = []
    for x in (st, late):
        d, _, _ = V.matrix(x, exports(x))
        o, _ = V.walk_forward(d, V.features(), fl, **kw)
        got.append(o[o["meeting_date"] < cut].set_index(V.KEYS)["p_v2"])
    pd.testing.assert_series_equal(*got)


def test_the_lockbox_is_refused_everywhere(run):
    _, d, cats, _, fl, oos, rep = run
    late = d.iloc[:6].assign(meeting_date="2026-12-08")
    with pytest.raises(F.LockboxError):
        V.walk_forward(pd.concat([d, late]), V.features(), fl)
    with pytest.raises(F.LockboxError):
        V.freeze(pd.concat([d, late]), V.features(), oos, rep, cats)


def test_the_power_flattens_a_forecast_that_is_too_sharp():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(6), 4000)
    win = np.array([rng.choice(6, p=x) for x in p])
    r = pd.DataFrame({"market_id": np.repeat(np.arange(4000), 6), "won": (np.arange(6)[None] == win[:, None]).ravel().astype(float)})
    sharp = p ** 2 / (p ** 2).sum(1, keepdims=True)
    assert abs(V.fit_power(r.assign(p_ens=sharp.ravel())) - 0.5) < 0.03
    assert V.fit_power(r.iloc[:60].assign(p_ens=sharp.ravel()[:60])) == 1.0


def test_paired_and_score_oos(run):
    _, d, _, _, _, oos, _ = run
    same = V.paired(oos.assign(a=oos["p_v2"]), "p_v2", "a")
    assert same["diff"] == 0 and same["ci90"] == [0, 0]
    flat = oos.assign(p_tom_blind=1 / 6)
    s = V.score_oos(oos, flat[V.KEYS + ["p_tom_blind"]])
    assert s["rows"] == s["rows_with_v1"] == int(oos["scored"].sum())
    assert s["v2_less_v1"]["ci90"][1] < 0 and s["weighted_error"]["v2"] < s["weighted_error"]["v1"]
    assert set(s["by_fold"]) == set(oos.loc[oos["scored"], "fold"])


def test_freeze_save_load_and_predict_from_pre_off_columns(run, tmp_path, monkeypatch):
    st, d, cats, _, _, oos, rep = run
    monkeypatch.setattr(V, "KEEP", {})                    # the older blocks need their own sources; not under test here
    feats = [c for c in V.features()]
    m = V.freeze(d, feats, oos, rep, cats, override=SMALL, max_rounds=10, fit_from="2015-01-01")
    V.save(m, tmp_path / "m")
    m2 = V.load(tmp_path / "m")
    day = st["meeting_date"].max()
    a = V.predict(day, st, m2, {})
    assert np.allclose(a.groupby("market_id")["p_v2"].sum(), 1.0) and len(a) == (st["meeting_date"] == day).sum()
    wild = st.copy()
    on = wild["meeting_date"] == day
    wild.loc[on, "bsp"], wild.loc[on, "won"] = 5.0, 0.0
    pd.testing.assert_series_equal(a["p_v2"], V.predict(day, wild, m2, {})["p_v2"])


def test_the_ledger_holds_the_code_s_own_spec():
    reg, _ = V.registered()
    assert reg["tag"] == V.TAG and json.dumps(reg["spec"]["features"]) == json.dumps(V.features())
    assert reg["when"][:10] < V.SCORE_FROM


def test_forward_rows_need_version_1_on_every_runner():
    import io

    class Store:
        def get(self, key):
            day = key[-18:-8]
            if day != "2026-12-26":
                return None
            b = io.BytesIO()
            pd.DataFrame({"market_id": ["1.5", "1.5", "1.6"], "selection_id": [1, 2, 3], "p_tom_blind": [.6, .4, 1.0]}).to_parquet(b)
            return b.getvalue()
    st = pd.DataFrame({"market_id": [5, 5, 6, 6, 7, 7], "selection_id": [1, 2, 3, 4, 5, 6], "bsp": 3.0,
                       "won": [1, 0, 1, 0, 1, 0], "meeting_date": ["2026-12-26"] * 4 + ["2026-12-24"] * 2})
    r = V.forward_rows(Store(), st, None, {}, counting=True)
    assert set(r["market_id"]) == {"5"} and len(r) == 2


def test_the_workflow_is_by_hand_and_names_the_tag():
    wf = yaml.safe_load((ROOT / ".github/workflows/us-tom-v2.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"} and wf["permissions"] == {"contents": "read"}
    run = "\n".join(s.get("run", "") for s in wf["jobs"]["v2"]["steps"])
    assert f"--read-tag {V.TAG}" in run and f"--store-prefix {V.STORE_PREFIX}" in run
    assert "BETFAIR" not in (ROOT / ".github/workflows/us-tom-v2.yml").read_text()

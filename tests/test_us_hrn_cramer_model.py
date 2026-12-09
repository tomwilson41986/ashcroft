"""us/hrn_cramer_model.py. Every horse, line, figure, pick, rating and result here is a FIXTURE dealt by a seeded
generator for the test: none is a real race, a real HRN or Cramer figure or a real result."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from us import hrn_cramer_model as hc

SLUG, CODE = "belmont-park", "BEL"
DAYS = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"]
CRAMER_DAYS = {"2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"}
LEDGER = Path(hc.__file__).resolve().parents[1] / "reports" / "research_ledger.jsonl"


def fixture(seed=7, races_a_day=8, field=7):
    """FIXTURE feed tables: entries (morning and evening pages), results, Power Picks and Cramer rows."""
    rng = np.random.default_rng(seed)
    ent, res, pp, cr = [], [], [], []
    lines = ["6/5", "2/1", "5/2", "7/2", "9/2", "6/1", "8/1", "10/1", "15/1", "20/1"]
    for day in DAYS:
        for race in range(1, races_a_day + 1):
            horses = [f"Fixture {day[-2:]} R{race} H{i}" for i in range(field)]
            ml = rng.choice(lines, field, replace=True)
            figs = rng.integers(60, 100, field)
            psr = rng.integers(40, 95, field)
            for i, h in enumerate(horses):
                for kind, stamp in (("morning", f"{day}T16:18:00Z"), ("evening", f"{day}T23:59:00Z")):
                    ent.append({"slug": SLUG, "race_date": day, "kind": kind, "race": race, "program": str(i + 1),
                                "pp": str(i + 1), "horse": h, "sire": "", "trainer": "", "jockey": "",
                                "ml_text": ml[i], "scratched": 0, "also_eligible": 0,
                                "last_speed": str(figs[i]) if (kind == "morning" and i != 0) else
                                ("" if kind == "morning" else "150"),
                                "fetched_at_utc": stamp})
                if day in CRAMER_DAYS:
                    cr.append({"track": CODE, "date": day, "race": str(race), "program": str(i + 1),
                               "horse": h, "scratched": "0", "psr": "FTS" if i == 0 else str(psr[i])})
            order = rng.permutation(field)
            for pos, i in enumerate(order):
                res.append({"slug": SLUG, "race_date": day, "race": race,
                            "finish": str(pos + 1) if pos < 4 else "also-ran", "program": str(i + 1),
                            "horse": horses[i], "speed": str(figs[i]) if pos < 4 else ""})
            top = rng.permutation(field)[:4]
            for rank, i in enumerate(top, 1):
                pp.append({"date": day, "track_code": CODE, "race": str(race), "program": str(i + 1),
                           "horse": horses[i], "name_truncated": "False", "pick_rank": str(rank),
                           "score": str(50 + 3 * rank + int(rng.integers(0, 3)))})
    return {"entries": pd.DataFrame(ent), "results": pd.DataFrame(res), "pp": pd.DataFrame(pp),
            "cramer": pd.DataFrame(cr)}


def model():
    return hc.load_frozen()


# ---------------------------------------------------------------------------------------------------- the outputs

def test_probabilities_sum_to_one_in_every_race():
    out, rep = hc.predict_frame("2026-12-09", fixture(), model())
    assert list(out.columns) == list(hc.OUT_COLUMNS)
    assert len(out) == 8 * 7 and rep["races_out"] == 8
    s = out.groupby(["date", "track", "race"])["p_hc"].sum()
    assert np.allclose(s.to_numpy(), 1.0, atol=1e-12)
    assert (out["p_hc"] > 0).all() and set(out["has_psr"]) == {1}


def test_a_race_without_cramer_takes_the_hrn_only_chance_and_is_flagged():
    data = fixture()
    data["cramer"] = data["cramer"][~((data["cramer"]["date"] == "2026-12-09") & (data["cramer"]["race"] == "3"))]
    out, _ = hc.predict_frame("2026-12-09", data, model())
    r3 = out[out["race"] == 3]
    assert (r3["has_psr"] == 0).all() and (out[out["race"] != 3]["has_psr"] == 1).all()
    hrn_only = {"hrn": model()["coef"]["hrn"], "psr": dict.fromkeys(hc.PSR_COLUMNS, 0.0)}
    no_psr = dict(data, cramer=data["cramer"].iloc[:0])
    ref, _ = hc.predict_frame("2026-12-09", no_psr, {"coef": hrn_only})
    assert np.allclose(r3["p_hc"].to_numpy(), ref[ref["race"] == 3]["p_hc"].to_numpy(), atol=1e-12)


def test_a_cramer_file_missing_a_priced_runner_is_not_used():
    data = fixture()
    c = data["cramer"]
    data["cramer"] = c[~((c["date"] == "2026-12-09") & (c["race"] == "2") & (c["program"] == "4"))]
    out, rep = hc.predict_frame("2026-12-09", data, model())
    assert (out[out["race"] == 2]["has_psr"] == 0).all()
    assert rep["features"]["psr_races_runner_not_found"] == 1


# ----------------------------------------------------------------------------------------------- point in time

def test_point_in_time_only_the_early_morning_page_figure_is_read():
    data = fixture()
    e = data["entries"]
    base, _ = hc.predict_frame("2026-12-09", data, model())
    # the evening page's figure (here 150 on every runner) and any change to it never moves a prediction
    e2 = e.copy()
    e2.loc[(e2["kind"] == "evening") & (e2["race_date"] == "2026-12-09"), "last_speed"] = "1"
    out, _ = hc.predict_frame("2026-12-09", dict(data, entries=e2), model())
    pd.testing.assert_frame_equal(base, out)
    # a morning page fetched at or after MORNING_BY_UTC gives no figure at all
    e3 = e.copy()
    late = (e3["kind"] == "morning") & (e3["race_date"] == "2026-12-09")
    e3.loc[late, "fetched_at_utc"] = "2026-12-09T16:30:00Z"
    figs = hc.morning_figures(e3.assign(horse_norm=e3["horse"].map(hc_norm)))
    assert figs[figs["race_date"] == "2026-12-09"].empty
    out3, _ = hc.predict_frame("2026-12-09", dict(data, entries=e3), model())
    assert not np.allclose(out3["p_hc"].to_numpy(), base["p_hc"].to_numpy())


def hc_norm(x):
    from us.hrn_join import norm
    return norm(x)


def test_a_card_of_day_d_reads_no_other_day():
    data = fixture()
    base, _ = hc.predict_frame("2026-12-07", data, model())
    others = {k: v for k, v in data.items()}
    for name, col in (("entries", "race_date"), ("pp", "date"), ("cramer", "date")):
        t = data[name]
        others[name] = t[t[col] == "2026-12-07"]
    out, _ = hc.predict_frame("2026-12-07", dict(others, results=data["results"].iloc[:0]), model())
    pd.testing.assert_frame_equal(base, out)


def test_leak_check_scrambled_results_on_or_after_d_do_not_move_day_d():
    data = fixture()
    day = "2026-12-07"
    base, _ = hc.predict_frame(day, data, model())
    r = data["results"].copy()
    late = r["race_date"] >= day
    rng = np.random.default_rng(11)
    r.loc[late, "finish"] = rng.permutation(r.loc[late, "finish"].to_numpy())
    r.loc[late, "speed"] = rng.permutation(r.loc[late, "speed"].to_numpy())
    out, _ = hc.predict_frame(day, dict(data, results=r), model())
    pd.testing.assert_frame_equal(base, out)


# ---------------------------------------------------------------------------------------------------- the fit

def test_the_fit_never_reads_the_lockbox():
    data = fixture()
    m1, d1, rep = hc.fit(data)
    assert d1["race_date"].max() <= hc.TRAIN_CUT and rep["cut_at_lockbox"]["results"]["rows_dropped_on_or_after"] > 0
    r = data["results"].copy()
    late = r["race_date"] >= hc.LOCKBOX
    rng = np.random.default_rng(3)
    r.loc[late, "finish"] = rng.permutation(r.loc[late, "finish"].to_numpy())
    e = data["entries"].copy()
    e.loc[e["race_date"] >= hc.LOCKBOX, "ml_text"] = "1/9"
    m2, _, _ = hc.fit(dict(data, results=r, entries=e))
    assert m1["coef"] == m2["coef"]
    assert m1["converged"] == {"hrn": True, "psr": True}


def test_the_fit_is_reproducible():
    data = fixture()
    assert hc.fit(data)[0]["coef"] == hc.fit(fixture())[0]["coef"]


def test_cramer_terms_are_fitted_on_cramer_races_only():
    data = fixture()
    m, d, _ = hc.fit(data)
    assert m["sample"]["psr_races"] == d[d["has_psr"] == 1].drop_duplicates(hc.KEY).shape[0]
    assert set(d.loc[d["has_psr"] == 1, "race_date"]) <= CRAMER_DAYS
    assert (d.loc[d["has_psr"] == 0, list(hc.PSR_COLUMNS)].to_numpy() == 0).all()


# ----------------------------------------------------------------------------------------------- the frozen file

def test_the_frozen_coefficients_hash():
    got = hashlib.sha256(hc.FROZEN.read_bytes()).hexdigest()
    assert got == hc.FROZEN_SHA256
    reg = [json.loads(ln) for ln in LEDGER.read_text().splitlines()
           if ln.strip() and json.loads(ln).get("tag") == hc.TAG and json.loads(ln).get("kind") == "preregistration"]
    assert len(reg) == 1 and reg[0]["spec"]["frozen_sha256"] == got
    assert reg[0]["spec"]["train_cut"] == hc.TRAIN_CUT and reg[0]["spec"]["score_from"] == hc.SCORE_FROM
    m = hc.load_frozen()
    assert m["train_cut"] == hc.TRAIN_CUT and set(m["coef"]["hrn"]) == set(hc.HRN_COLUMNS)


def test_a_changed_frozen_file_is_refused(tmp_path):
    p = tmp_path / "m.json"
    m = json.loads(hc.FROZEN.read_text())
    m["coef"]["psr"]["psr_z"] += 0.1
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="sha256"):
        hc.load_frozen(p)


@pytest.mark.skipif(not all(os.environ.get(k) for k in ("US_HRN_DB", "US_PP_CSV", "US_CRAMER_CSV")),
                    reason="the local HRN feed, Power Picks and Cramer files are not on this machine")
def test_the_local_files_refit_to_the_frozen_coefficients():
    inputs = hc.read_inputs()
    frozen = hc.load_frozen()
    if {k: v["sha256"] for k, v in inputs["files"].items()} != {k: v["sha256"] for k, v in frozen["inputs"].items()}:
        pytest.skip("the local files are not the registered ones")
    m, _, _ = hc.fit(inputs)
    assert m["coef"] == frozen["coef"]

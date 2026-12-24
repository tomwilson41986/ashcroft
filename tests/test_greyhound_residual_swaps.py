"""research/greyhound/residual_swaps.py: the repaired engine moves the columns its list names and no other, every new
column is blind to its own day, the exact P(best), the constants' and maps' cut, the place discount, the arms' features,
Holm's rule and the reading. Hand-made frames: unit checks of the mechanics, never a result."""

import json

import numpy as np
import pandas as pd
import pytest

from greyhound.data import clean
from greyhound.metrics import GreyhoundMetricsEngine
from research.greyhound import residual_batch as rb
from research.greyhound import residual_swaps as rs


def _runs(n_days=72, start="2022-07-01", step=8, seed=0, tracks=("Romford", "Hove")):
    """Races of six with the faults in them: blank comments, tied sectionals, handicaps, unknown sires."""
    rng = np.random.default_rng(seed)
    rows, race_id = [], 1000
    ability = rng.normal(0, 0.1, 37)
    for day in range(n_days):
        date = (pd.Timestamp(start) + pd.Timedelta(days=step * day)).strftime("%Y-%m-%d")
        for k, track in enumerate(tracks):
            night = rng.normal(0, 0.3)
            for r in range(3):
                g = rng.integers(3)
                field = rng.choice(np.arange(1, 37), 6, replace=False)
                t = 28.5 + 0.3 * g + night + ability[field] + rng.normal(0, 0.15, 6)
                pos = pd.Series(t).rank(method="first").to_numpy()
                sec = np.round(4.6 + rng.integers(0, 5, 6) * 0.02, 2)
                hp = r == 2 and day % 5 == 0
                race_id += 1
                for i in range(6):
                    dog = int(field[i])
                    rows.append({"race_date": date, "race_time": f"1{6 + r}:{10 * k:02d}:00", "meeting_id": day * 10 + k,
                                 "track": track, "race_id": race_id, "race_class": "HP" if hp else f"A{g * 4 + 1}",
                                 "distance_m": 480.0, "going": 0.0, "runners": 6, "trap": i + 1, "dog_id": dog,
                                 "dog_name": f"Dog{dog}", "sire": None if dog % 7 == 0 else f"S{dog % 5}",
                                 "trainer": f"T{dog % 4}", "born": "Jan-2021", "sex": "d", "sp_decimal": 4.0 + 0.5 * i,
                                 "position": float(pos[i]), "beaten": "", "beaten_lengths": 0.0 if pos[i] == 1 else 1.0 + 0.1 * i,
                                 "sectional": float(sec[i]), "run_time": t[i], "adjusted_time": t[i], "weight_kg": 32.0,
                                 "comment": ["QAw,Rls,ALd", "SAw,Crd1,Mid,RanOn", "EP,Wide", "", "Bmp1&2,Fdd,W"][rng.integers(5)]})
    return pd.DataFrame(rows)


def _prices(runs, seed=1):
    rng = np.random.default_rng(seed)
    p = runs[["race_date", "race_time", "track", "trap"]].assign(market="win", country="GB")
    p["race_time"] = p.race_time.str[:5]
    p["bsp"] = np.round(rng.uniform(3, 12, len(p)), 2)
    return p


@pytest.fixture(scope="module")
def engines():
    raw = _runs()
    runs, prices = clean(raw), _prices(raw)
    names = set(rs.REPAIRED) | set(rs.CONTROLS)
    blocks = ("parity", "lib", "times", "ability", "etime")
    old = GreyhoundMetricsEngine(blocks=blocks)
    was = old.calculate_all(runs, prices=prices)
    every = set(old.features)
    df, now = rs.repaired_frame(runs, prices, every)
    return was, df, now, names, every


def test_the_repaired_list_is_exactly_what_the_faults_reach(engines):
    was, df, now, names, every = engines
    assert (df.race_id.to_numpy() == was.race_id.to_numpy()).all() and (df.dog_id.to_numpy() == was.dog_id.to_numpy()).all()
    assert set(rs.REPAIRED) - {"ab_p_best"} <= set(now.columns) and set(rs.DUPLICATES) <= every
    moved = {c for c in now.columns
             if not np.allclose(was[c].to_numpy(float), now[c].to_numpy(float), rtol=1e-5, atol=1e-5, equal_nan=True)}
    # a fault reaches the named columns, and the duplicates dropped in the same arm; nothing else moves
    assert moved - set(rs.REPAIRED) <= set(rs.DUPLICATES)
    assert set(rs.REPAIRED) - moved == {"ab_p_best", *rs.UNMOVED}
    assert not set(rs.CONTROLS) & moved


def test_the_study_leaves_the_engine_as_it_found_it():
    from greyhound import ability, parity, times
    was = times.meeting_variant, ability.p_best, parity.per_run
    with pytest.raises(RuntimeError):
        with rs.fixes({}):
            assert ability.p_best is rs.p_best_exact
            raise RuntimeError
    assert (times.meeting_variant, ability.p_best, parity.per_run) == was


def test_the_dropped_duplicates_are_duplicates(engines):
    was = engines[0]
    same = {"gsr_max1": "gsr_mean1", "gp_gsr_l1": "gsr_mean1", "gp_gsr_m3": "gsr_mean3", "gsr_trouble_adj_max1": "gsr_trouble_adj_mean1",
            "esr_max1": "esr_mean1", "gp_lbw_l1": "lbw_mean1", "gp_lbw_m3": "lbw_mean3", "early_rank": "esr_mean3_rank",
            **{f"rating_vs_par_{r}": f"gsr_trouble_adj_max3_{r}" for r in ("rank", "gap", "z")}}
    assert set(same) == set(rs.DUPLICATES)
    whole = was.grade_par.notna()                   # rating_vs_par is there only where the par is
    for a, b in same.items():
        w = whole if a.startswith("rating") else slice(None)
        np.testing.assert_allclose(was.loc[w, a].astype(float), was.loc[w, b].astype(float), rtol=1e-4, atol=1e-4)
        assert b not in rs.DUPLICATES
        assert b in rs.REPAIRED or not a.startswith(("esr", "early"))       # its twin carries the repair


def test_a_blank_comment_and_a_handicap_sectional_are_missing(engines):
    _, df, *_ = engines
    blank = rs.blank_comment(df.comment)
    assert blank.any() and df.loc[blank, ["trouble", "led", "fin", "gsr_clean"]].isna().all().all()
    assert df.loc[~blank, ["trouble", "led", "fin"]].notna().all().all()
    hp = df.handicap.astype(bool)
    assert hp.any() and df.loc[hp, ["sectional", "esr", "fsr"]].isna().all().all() and df.loc[hp, "gsr"].notna().any()


def test_a_tie_at_the_first_sectional_shares_the_lead():
    n = 4
    df = pd.DataFrame({"race_id": 1, "raceid": "1", "race_date": "2024-01-01", "race_time": "18:00", "track": "Hove",
                       "distance_m": 480.0, "sectional": [4.5, 4.5, 4.6, 4.7], "esr": 0.0, "field": n, "position": [1.0, 2, 3, 4]})
    m = rs.shared_lead(df, pd.DataFrame(index=df.index))
    assert m.lead.tolist() == [0.5, 0.5, 0.0, 0.0]
    m = rs.shared_lead(df.assign(sectional=np.nan), pd.DataFrame(index=df.index))
    assert m.lead.isna().all()


def test_the_sires_record_leaves_the_dog_out_and_an_unknown_sire_missing():
    df = pd.DataFrame({"race_id": [1, 2, 3, 4], "race_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"],
                       "race_time": "18:00", "dog_id": [1, 2, 1, 9], "won": [1.0, 0.0, 1.0, 1.0], "sire": ["S", "S", "S", None]})
    df["raceid"] = df.race_id.astype(str)
    v = rs.sire_win(df, k=2.0)
    assert np.isnan(v[3])
    assert v[1] == pytest.approx((1 + 2 * 1.0) / (1 + 2))                    # dog 2 on day 2: dog 1's win
    assert v[2] == pytest.approx((0 + 2 * 0.5) / (1 + 2))                    # dog 1 on day 3: dog 2's loss, not its own win


def test_the_exact_chance_of_being_best():
    race = np.repeat([5, 6, 7], [6, 2, 1])
    m = np.r_[np.zeros(6), 1.0, 0.0, 3.0]
    p = rs.p_best_exact(m, np.ones(9), race)
    np.testing.assert_allclose(p[:6], 1 / 6, atol=1e-9)                       # equal dogs, equal chances, whatever the place
    from scipy.stats import norm
    assert p[6] == pytest.approx(norm.cdf(1 / np.sqrt(2)), abs=1e-7) and p[8] == 1.0
    q = rs.p_best_exact([0.3, np.nan, -0.2, 0.1], [0.5, 1, 1.5, np.nan], [1, 1, 1, 1])
    assert np.isnan(q[[1, 3]]).all() and q[0] == pytest.approx(norm.cdf(0.5 / np.sqrt(0.25 + 2.25)), abs=1e-7)
    rng = np.random.default_rng(0)
    m, sd = rng.normal(0, 2, 6), rng.uniform(0.3, 3, 6)
    sim = (m + sd * rng.standard_normal((400_000, 6))).argmax(1)
    np.testing.assert_allclose(rs.p_best_exact(m, sd, np.zeros(6)), np.bincount(sim, minlength=6) / 400_000, atol=0.004)


def test_every_new_column_is_blind_to_its_own_day_and_after():
    raw = _runs(seed=3)
    days = sorted(raw.race_date.unique())
    cut = days[-3]                                         # January 2024: after the constants' cut
    assert cut >= rs.CONST_TO
    names = set(rs.REPAIRED)

    def make(r, p):
        df, now = rs.repaired_frame(clean(r), p, names)
        sig, _, fitted = rs.new_signals(df, min_map=200)
        return pd.concat([df[["race_id", "dog_id", "race_date"]], now, sig], axis=1), fitted
    a, fa = make(raw, _prices(raw))
    late = raw.race_date >= cut
    chg, rng = raw.copy(), np.random.default_rng(9)
    chg.loc[late, "position"] = chg[late].groupby("race_id").position.transform(lambda x: x.to_numpy()[::-1])
    chg.loc[late, "beaten_lengths"] = np.where(chg.loc[late, "position"] == 1, 0.0, 4.0)
    chg.loc[late, "comment"] = "Led1,BCrd1,Fdd"
    chg.loc[late, "sectional"] = np.round(4.5 + rng.uniform(0, 0.3, late.sum()), 2)
    for c in ("run_time", "adjusted_time"):
        chg.loc[late, c] = chg.loc[late, "run_time" if c == "adjusted_time" else c] + (0.4 if c == "run_time" else 0.0)
    pr = _prices(raw)
    pr.loc[pr.race_date >= cut, "bsp"] = 5.0
    b, fb = make(chg, pr)
    assert fa["trouble_dog"] == fb["trouble_dog"] and fa["surprise_sire"] == fb["surprise_sire"]
    # the changed days' first is in: its own results are not read. The frame's first days are not: with no earlier run at
    # all the engine falls back on the frame's own mean spread (et_sd_rel), in 2018 on the real runs, before any study row
    on = a.race_date.between(days[8], cut).to_numpy()
    cols = [c for c in a.columns if c != "race_date"]
    pd.testing.assert_frame_equal(a.loc[on, cols], b.loc[on, cols])
    after = (a.race_date > cut).to_numpy()                 # and the change does reach the days after it
    moved = [c for c in (*rs.SIGNAL_COLS, "sire_win", "tn_var_last", "gp_lead_rate")
             if not np.allclose(a.loc[after, c].astype(float), b.loc[after, c].astype(float), equal_nan=True)]
    assert len(moved) == 6
    assert a.loc[on, list(rs.SIGNAL_COLS)].notna().any().all()


def test_the_constants_refuse_a_run_from_2024():
    df = pd.DataFrame({"race_date": ["2023-12-31", "2024-01-01"], "dog_id": [1, 1]})
    with pytest.raises(ValueError, match="before 2024-01-01"):
        rs.choose(df, pd.Series([0.0, 1.0]), rs.dog_sums, (30.0,), (1.0,))


def test_a_level_is_the_decayed_sum_over_its_weight_and_the_sires_leaves_the_dog_out():
    df = pd.DataFrame({"race_date": ["2023-01-01", "2023-01-31", "2023-01-31", "2023-03-02"], "dog_id": [1, 1, 2, 1], "sire": "S"})
    x = pd.Series([2.0, 1.0, 4.0, 9.0])
    s = rs.level(rs.dog_sums(df, x, 30.0), 1.0)
    assert np.isnan(s[0]) and s[1] == pytest.approx(2 * 0.5 / 1.5) and s[3] == pytest.approx((2 * 0.25 + 0.5) / (0.75 + 1))
    q = rs.level(rs.sire_sums(df, x, 30.0), 1.0)
    assert np.isnan(q[0]) and np.isnan(q[1]) and q[2] == pytest.approx(1 / 1.5) and q[3] == pytest.approx(4 * 0.5 / 1.5)
    assert rs.level(rs.sire_sums(df.assign(sire=None), x, 30.0), 1.0).isna().all()


def test_a_years_map_reads_the_years_before_it_and_a_surprise_is_centred():
    rng = np.random.default_rng(0)
    n = 1500
    race = np.repeat(np.arange(n), 6)
    p = rng.dirichlet(np.ones(6) * 3, n).ravel()
    year = np.repeat(2020 + np.arange(n) // 500, 6)
    field = np.full(len(p), 6.0)
    known = np.ones(len(p), bool)
    B = rs.basis(p, field, race, known)
    y = 2.0 * B[:, 0] + np.where(year == 2022, 50.0, 0.0) * B[:, 1]
    maps = rs.fit_maps(year, rs.map_cell(field, np.full(len(p), 480.0)), B, y, 100, 100)
    assert set(maps) == {2021, 2022}
    np.testing.assert_allclose(maps[2022][rs.map_cell([6], [480])[0]], [2, 0, 0], atol=1e-3)          # 2022's own never read
    v = rs.map_value(json.loads(json.dumps(maps)), year, rs.map_cell(field, np.full(len(p), 480.0)), B)
    assert np.isnan(v[year == 2020]).all() and abs(np.add.reduceat(v[year == 2022], np.arange(0, 3000, 6))).max() < 1e-9


def test_the_place_discount_is_found_on_earlier_races_and_one_is_harville():
    rng = np.random.default_rng(2)
    n, lam = 20_000, 0.8
    p = rng.dirichlet(np.ones(6) * 2, n)
    first = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
    e = p ** lam
    e[np.arange(n), first] = 0
    second = ((e / e.sum(1, keepdims=True)).cumsum(1) > rng.random((n, 1))).argmax(1)
    pos = np.full((n, 6), 3.0)
    pos[np.arange(n), first], pos[np.arange(n), second] = 1, 2
    d = pd.DataFrame({"race_id": np.repeat(np.arange(n), 6), "position": pos.ravel(), "bsp_p_norm": p.ravel(), "day": "2023-05-01"})
    late = d.assign(race_id=d.race_id + n, day="2024-01-01", position=7 - d.position)
    f = rs.fit_discount(pd.concat([d, late]), "2024-01-01")
    assert f["lambda"] == pytest.approx(lam, abs=0.03) and f["races"] == n
    q, race = p[:50].ravel(), np.repeat(np.arange(50), 6)
    np.testing.assert_allclose(rs.discounted_top2(q, race, 1.0), rb.harville_top2(q, race))
    np.testing.assert_allclose(np.add.reduceat(rs.discounted_top2(q, race, 0.8), np.arange(0, 300, 6)), 2.0)


def test_the_arms_features():
    base = ["a", *rs.DUPLICATES, *rs.REPAIRED, "lb_fl1_wins"]
    cur = rs.arm_features("current", base)
    assert cur == base
    dd = rs.arm_features("dedup", base)
    assert len(dd) == len(base) - 11 and not set(dd) & set(rs.DUPLICATES)
    rp = rs.arm_features("repair", base)
    assert len(rp) == len(dd) and "lb_fl1_wins" in rp and "rp_sire_win" in rp and not set(rp) & set(rs.REPAIRED)
    tr = rs.arm_features("trouble", base)
    assert "trouble_mean1" in tr and "xs_trouble" in tr and not set(tr) & set(rs.TROUBLE_OUT) and len(tr) == len(base) - 1
    assert rs.arm_features("surprise", base) == base + ["xs_bl_dog", "xs_bl_sire"]
    assert rs.arm_features("both", base) == tr + ["xs_bl_dog", "xs_bl_sire"]
    with pytest.raises(SystemExit, match="does not read"):
        rs.arm_features("dedup", ["a"])


def test_the_rules_not_worse_and_holm():
    rng = np.random.default_rng(0)
    d = lambda mu: rng.normal(mu, 1e-5, 10_000)                                              # noqa: E731
    diffs = {"dedup": d(0.0), "repair": d(-6e-5), "trouble": d(4e-5), "surprise": d(1.8e-5), "both": d(1.7e-5)}
    fold = lambda g: {"arms": {a: {"win_gain": {"less_current": {"value": g}}} for a in rs.SIGNAL}}     # noqa: E731
    v = rs.verdicts({}, {"1": fold(1.0), "2": fold(1.0), "3": fold(1.0), "4": fold(-1.0)}, diffs)
    assert v["dedup"]["passed"] and not v["repair"]["passed"] and v["repair"]["a_gain"] is False
    assert v["trouble"]["passed"] and v["trouble"]["holm_level"] == pytest.approx(0.05 / 3, abs=1e-5)
    # p about 0.036 and 0.045: under 0.05 each, but the second must clear 0.025, and the third falls with it
    assert v["surprise"]["p_one_sided"] < 0.05 and not v["surprise"]["passed"] and not v["both"]["passed"]
    v = rs.verdicts({}, {"1": fold(1.0), "2": fold(1.0), "3": fold(-1.0), "4": fold(-1.0)}, diffs)
    assert v["trouble"]["holm_passed"] and not v["trouble"]["passed"]                        # two folds are not enough


def _fits(tmp_path, better):
    """Fit files of every arm on 30 days a fold: a true signal the BSP lacks, taken up by the arms in ``better``."""
    rng = np.random.default_rng(4)
    rows = []
    for lo, _ in rs.FOLDS:
        for day in range(30):
            for r in range(12):
                p = rng.dirichlet(np.ones(6) * 4)
                x = rng.normal(0, 0.5, 6)
                q = p * np.exp(x)
                o = rng.choice(6, 6, replace=False, p=q / q.sum())
                rows += [{"fold": lo, "day": str(pd.Timestamp(lo).date() + pd.Timedelta(days=day)), "race_id": len(rows) // 6 + 1,
                          "dog_id": len(rows) + i, "trap": i + 1, "race_time": f"{10 + r}:00", "track": "Hove", "bsp_p_norm": p[i],
                          "bsp": 1 / p[i], "x": x[i], "position": float(np.flatnonzero(o == i)[0] + 1)} for i in range(6)]
    d = pd.DataFrame(rows)
    d["race_id"] = np.arange(len(d)) // 6
    d["race_date"] = d.day
    d["won"] = (d.position == 1).astype(float)
    arms = tmp_path / "arms"
    arms.mkdir()
    for a in rs.ARMS:
        z = np.log(d.bsp_p_norm) + (d.x if a in better else 0.0)
        t = d.drop(columns="x").assign(z=z, s=d.x if a in better else rng.normal(0, 1, len(d)))
        for lo, hi in rs.FOLDS:
            t[t.fold == lo].to_parquet(arms / f"runners_{a}_{lo}.parquet", index=False)
            note = {"arm": a, "cache": {"hash": "h", "last_day": "2026-12-01"},
                    "folds": [{"test": [lo, hi], "cuts": {"lay_bottom10": -0.6}, "fit_rows": 9, "test_rows": 2160, "seeds": [1], "es_from": lo}]}
            (arms / f"notes_{a}_{lo}.json").write_text(json.dumps(note))
    beta = [1.0, 0.0, 0.0]
    maps = {str(y): {str(c): beta for c in range(9)} for y in (2024, 2025, 2026)}
    code = d.race_id.to_numpy()
    y = rs._centred(-d.position.to_numpy(), code, np.ones(len(d), bool))
    side = d[["race_id", "dog_id"]].assign(y_lbsc=y, y_nfpz=y, cell=7)
    choice = {"half_life_days": 60.0, "k_runs": 3.0, "corr": 0.1}
    info = {"cache": {"hash": "h", "last_day": "2026-12-01"}, "study_to": rs.STUDY_TO, "controls": {"worst": 1.0, "runners": 5},
            "discounts": {lo: {"lambda": 0.9, "races": 7} for lo, _ in rs.FOLDS},
            "fitted": {"maps": {"lbsc": maps, "nfpz": maps}, "trouble_dog": choice, "surprise_dog": choice, "surprise_sire": choice,
                       "trouble_cell": {"k_runs": 50.0}, "runs_before_const_to": 3},
            "data": {"cache_rows_to_study_end": 1, "dropped_not_wholly_priced": 0, "dropped_twin_touched": 0, "study_rows": 1, "study_races": 1,
                     "first_day": "a", "last_day": "b", "duplicate_keys": 0, "null_keys": 0, "study_rows_matched": 1.0, "faults": {},
                     "runs": {"rows_in": 1, "duplicates_dropped": 0, "dropped_by_clean": 0, "dropped_by_clean_why": "none", "rows_out": 1,
                              "first_day": "a", "last_day": "b"}}}
    cols = tmp_path / "columns"
    cols.mkdir()
    (cols / "columns.json").write_text(json.dumps(info))
    side.to_parquet(cols / "outcomes.parquet", index=False)
    prices = d[["race_date", "race_time", "track", "trap"]].assign(market="place", country="GB", bsp=2.5, win_lose=(d.position <= 2).astype(float))
    return arms, cols, prices


def test_the_reading_end_to_end(tmp_path, monkeypatch):
    from research.greyhound import sp_lay_review
    arms, cols, prices = _fits(tmp_path, better=("trouble", "both"))
    monkeypatch.setattr(sp_lay_review, "load_prices", lambda store, years: prices)
    monkeypatch.setattr(rs, "N_BOOT", 500)
    out = tmp_path / "study"
    assert rs.main(["--read", str(arms), "--columns", str(cols), "--out", str(out)]) == 0
    res = json.loads((out / "report.json").read_text())
    assert res["passed"] == ["dedup", "repair", "trouble", "both"] and res["failed"] == ["surprise"]
    assert res["coverage"]["races"] == 1440 and res["coverage"]["two_place_races"] == 1440
    t = res["pooled"]["arms"]["trouble"]
    assert all(t[s]["less_current"]["value"] > 0 for s in ("win_gain", "place_gain", "lbsc_gain", "nfpz_gain"))
    assert t["ae_win"]["value"] < 0.8
    assert res["pooled"]["arms"]["current"]["win_gain"]["value"] == 0.0                    # the BSP itself gains nothing
    md = (out / "report.md").read_text()
    assert "Passed: dedup, repair, trouble, both. Failed: surprise." in md and "\u2014" not in md
    (arms / "notes_both_2025-01-01.json").unlink()
    with pytest.raises(SystemExit, match="folds missing"):
        rs.read_dir(arms)


def test_a_small_build_and_fit_from_a_local_store_writes_nothing_to_it(tmp_path, monkeypatch):
    """The columns job and one arm's fit on a toy store: the rows, the joins and the files, no figure read."""
    import sources.common as sc
    from greyhound import fastloop as fl
    from research.greyhound import sp_offset as so
    raw = _runs(seed=5)
    prices = _prices(raw)
    monkeypatch.setattr(rs, "FOLDS", (("2024-01-01", "2024-01-10"), ("2024-01-11", "2024-01-31")))
    monkeypatch.setattr(rs, "STUDY_TO", "2024-01-31")
    monkeypatch.setattr(rs, "MAP_MIN", 200)
    monkeypatch.setattr(rs.load_study_runs, "__defaults__", ("2024-01-31",))
    monkeypatch.setattr(rs.new_signals, "__defaults__", (200,))
    store = sc.Store(tmp_path / "s3")
    for y in (2022, 2023, 2024):
        store.put_parquet(f"gbgb/runs_{y}.parquet", raw[raw.race_date.str[:4] == str(y)])
        store.put_parquet(f"greyhound_prices/prices_{y}.parquet", prices[prices.race_date.str[:4] == str(y)].assign(trap=lambda t: t.trap.astype(float)))
    blocks = ("parity", "lib", "times", "ability", "etime")
    eng = GreyhoundMetricsEngine(blocks=blocks)
    cache = eng.calculate_all(clean(raw), prices=prices)
    cache = cache[list(dict.fromkeys(["t", *rb.KEEP_COLS[1:], *eng.features, "sp_p_norm", "field"]))]
    meta = {"hash": "toy", "last_day": "2024-01-31", "features": eng.block_features, "card_unsafe": ["weight_change", "weight_vs_mean"],
            "card_unsafe_prefixes": []}
    monkeypatch.setattr(fl, "load_cache", lambda s: (cache.copy(), meta))
    monkeypatch.setattr(type(store), "put", lambda *a: pytest.fail("a write to the store"))
    monkeypatch.setattr(sc, "Store", lambda *a, **k: store)
    # the toy's dogs run every few days: the short-gap rule would leave no race
    monkeypatch.setattr(so, "study_rows", lambda df, drop: (df.bsp_p_norm.notna().to_numpy(), 0))
    cols = tmp_path / "columns"
    assert rs.main(["--build", "--out", str(cols)]) == 0
    info = json.loads((cols / "columns.json").read_text())
    c = pd.read_parquet(cols / "columns.parquet")
    assert info["controls"]["worst"] == 1.0 and info["data"]["study_rows_matched"] == 1.0
    assert set(c.columns) == {"race_id", "dog_id", *(rs.NEW + x for x in rs.REPAIRED), *rs.SIGNAL_COLS}
    assert info["data"]["faults"]["races_led_by_a_tie"] > 0
    assert not {"y_lbsc", "y_nfpz", "cell"} & set(c.columns)
    small = dict(so.PARAMS, min_child_samples=20, num_threads=1)
    monkeypatch.setattr(so.fit, "__defaults__", (None, 20, 5))
    monkeypatch.setattr(so, "PARAMS", small)
    fits = {}
    for a in ("current", "both", "repair"):
        assert rs.fit_arm(a, rs.FOLDS, (1,), cols, tmp_path / a) == 0
        fits[a] = json.loads(next((tmp_path / a).glob("notes_*.json")).read_text())
    assert fits["both"]["new_features"] == ["xs_trouble", "xs_bl_dog", "xs_bl_sire"] and len(fits["repair"]["new_features"]) == len(rs.REPAIRED)
    assert fits["current"]["features"] == fits["repair"]["features"] + 11
    r = pd.read_parquet(tmp_path / "both" / "runners_both_2024-01-11.parquet")
    q = pd.read_parquet(tmp_path / "current" / "runners_current_2024-01-11.parquet")
    assert r[["race_id", "dog_id"]].equals(q[["race_id", "dog_id"]]) and r.day.min() >= "2024-01-11"

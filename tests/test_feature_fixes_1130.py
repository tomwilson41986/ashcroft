"""The 30 Nov 2026 feature fixes (model/feature_fixes.py): off by default and then bit for bit as before; on, the
corrected values. One test pair per defect of the 24 Nov audit (reports/model_audit_1124.md): FA-01, FA-02, PED-1,
BF-1/MT-1, FS-1/CONN-1, CMB-3, CMB-1; then the research loop's switched arm.

Toy frames test mechanics only; nothing here is trained or evaluated for use.
"""
import json

import numpy as np
import pandas as pd
import pytest

from model import feature_fixes
from model.feature_fixes import FLAG, VALUE


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(FLAG, VALUE)


@pytest.fixture()
def off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)


# ---------------------------------------------------------------------------
# the switch
# ---------------------------------------------------------------------------

def test_the_switch_is_off_unless_set_to_its_value(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert not feature_fixes.active() and feature_fixes.key_extra() == ""
    for v in ("", "0", " "):
        monkeypatch.setenv(FLAG, v)
        assert not feature_fixes.active() and feature_fixes.key_extra() == ""
    monkeypatch.setenv(FLAG, VALUE)
    assert feature_fixes.active() and feature_fixes.key_extra() == f"{FLAG}={VALUE}"
    for bad in ("1", "yes", "1129"):
        monkeypatch.setenv(FLAG, bad)
        with pytest.raises(ValueError):
            feature_fixes.active()


def test_the_cache_key_is_unchanged_off_and_apart_on(tmp_path, monkeypatch):
    from model import feature_cache
    db = str(tmp_path / "absent.db")
    monkeypatch.delenv(FLAG, raising=False)
    off_key = feature_cache.cache_key(db, "2018-01-01")
    import hashlib
    parts = [feature_cache.feature_code_hash(), feature_cache.database_fingerprint(db), "2018-01-01", ""]
    assert off_key == hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]      # the key's old formula
    monkeypatch.setenv(FLAG, VALUE)
    assert feature_cache.cache_key(db, "2018-01-01") != off_key


# ---------------------------------------------------------------------------
# FA-01, FA-02: hca_wt_vs_mark
# ---------------------------------------------------------------------------

def _hcap(ors, wts, claims, card=None, rid="R1"):
    n = len(ors)
    df = pd.DataFrame({
        "raceid": rid, "race_date": pd.Timestamp("2025-01-01"), "race_time": "2.00", "track": "York",
        "horse_name": [f"h{i}{rid}" for i in range(n)], "race_type": "Handicap", "race_name": "A Handicap",
        "official_rating": ors, "pounds": wts, "placing_numerical": np.arange(1, n + 1, dtype=float),
        "total_dst_bt": ["0"] + ["1"] * (n - 1), "dist_furlongs": 6.0, "jockeys_claim": claims})
    if card is not None:
        df[feature_fixes.CARD_ROW] = card
    return df


def _wvm(df):
    from model.blocks import handicap_angles
    return handicap_angles.build(df)["hca_wt_vs_mark"].round(6).tolist()


ORS = [90, 85, 80, 75]
AT_MARK = [o + 40 for o in ORS]                  # every runner on its mark


def test_hca_off_is_the_old_reference(off):
    # the table's weight is after the claim: the top-rated runner's 7 lb claim moves the whole field (the audit's toy)
    assert _wvm(_hcap(ORS, [AT_MARK[0] - 7] + AT_MARK[1:], [7, 0, 0, 0])) == [-2.0, 5.0, 5.0, 5.0]
    # a 6 lb penalty on the second-rated (now the top weight) moves the other three by -1
    assert _wvm(_hcap(ORS, [AT_MARK[0], AT_MARK[1] + 6] + AT_MARK[2:], [0] * 4)) == [-1.0, 5.0, -1.0, -1.0]


def test_hca_on_reads_the_mode_and_the_weight_before_the_claim(on):
    # FA-02: the table's weight after a claim gets the claim back: the claim is not a weight against the mark
    assert _wvm(_hcap(ORS, [AT_MARK[0] - 7] + AT_MARK[1:], [7, 0, 0, 0])) == [0.0, 0.0, 0.0, 0.0]
    # the card's rows are read as printed (before the claim): the same answer from the card
    assert _wvm(_hcap(ORS, AT_MARK, [7, 0, 0, 0], card=1.0)) == [0.0, 0.0, 0.0, 0.0]
    # FA-01: a 6 lb penalty on the second-rated reads +6 on that runner alone
    assert _wvm(_hcap(ORS, [AT_MARK[0], AT_MARK[1] + 6] + AT_MARK[2:], [0] * 4)) == [0.0, 6.0, 0.0, 0.0]
    # weight-for-age: the top-rated 3yo carrying 8 lb less reads -8, the rest 0
    assert _wvm(_hcap(ORS, [AT_MARK[0] - 8] + AT_MARK[1:], [0] * 4)) == [-8.0, 0.0, 0.0, 0.0]
    # a tie for most goes to the value the top-rated runner holds
    assert _wvm(_hcap(ORS, [AT_MARK[0], AT_MARK[1], AT_MARK[2] + 3, AT_MARK[3] + 3], [0] * 4)) == [0.0, 0.0, 3.0, 3.0]
    # no value shared by two runners: the median
    assert _wvm(_hcap([90, 85, 80], [130, 126, 122], [0] * 3)) == [-1.0, 0.0, 1.0]


def test_hca_card_flag_reaches_the_block_only_under_the_switch(monkeypatch):
    from model import blocks
    df = _hcap(ORS, AT_MARK, [7, 0, 0, 0])
    df["bfsp"] = 5.0
    df[feature_fixes.CARD_ROW] = 1.0
    seen = {}
    real = blocks.load("handicap_angles").build

    def spy(sub):
        seen["cols"] = list(sub.columns)
        return real(sub)
    monkeypatch.setattr(blocks.load("handicap_angles"), "build", spy)
    monkeypatch.delenv(FLAG, raising=False)
    blocks.attach_as_trained(df.copy(), ["handicap_angles"], card=np.ones(len(df), bool))
    assert feature_fixes.CARD_ROW not in seen["cols"]
    monkeypatch.setenv(FLAG, VALUE)
    out, _ = blocks.attach_as_trained(df.copy(), ["handicap_angles"], card=np.ones(len(df), bool))
    assert feature_fixes.CARD_ROW in seen["cols"]
    assert out["hca_wt_vs_mark"].tolist() == [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# PED-1: the prior strength
# ---------------------------------------------------------------------------

def _groups(sizes, k_true, seed):
    rng = np.random.default_rng(seed)
    within = 1.0
    tau = np.sqrt(within / k_true)
    key, val = [], []
    for g, n in enumerate(sizes):
        mu = rng.normal(0, tau)
        key += [g] * n
        val += list(mu + rng.normal(0, np.sqrt(within), n))
    return np.asarray(key), np.asarray(val)


def _skewed(seed):
    rng = np.random.default_rng(seed)
    return np.r_[rng.integers(2000, 4000, 8), rng.integers(2, 12, 1500)]


def test_fit_k_off_is_pinned_to_its_bound_on_skewed_sizes(off):
    from model.blocks.pedigree_bayes import K_BOUNDS, _fit_k
    for seed in range(3):
        key, val = _groups(_skewed(seed), 36.0, seed)
        k, _ = _fit_k(key, val, np.ones(len(key), bool), 30.0)
        assert k == K_BOUNDS[1]


def test_fit_k_on_recovers_the_truth_and_agrees_at_equal_sizes(monkeypatch):
    from model.blocks.pedigree_bayes import _fit_k
    monkeypatch.setenv(FLAG, VALUE)
    for seed in range(3):
        key, val = _groups(_skewed(seed), 36.0, seed)
        k, _ = _fit_k(key, val, np.ones(len(key), bool), 30.0)
        assert 20.0 < k < 60.0, k
    key, val = _groups([20] * 400, 9.0, 7)                       # equal sizes: both estimators are the same one
    k_on, s_on = _fit_k(key, val, np.ones(len(key), bool), 30.0)
    monkeypatch.delenv(FLAG)
    k_off, s_off = _fit_k(key, val, np.ones(len(key), bool), 30.0)
    assert s_on == s_off and abs(k_on - k_off) / k_off < 0.01 and 5.0 < k_on < 15.0


# ---------------------------------------------------------------------------
# FS-1 / CONN-1: asof_decayed_mean past 1,000 half-lives
# ---------------------------------------------------------------------------

def _brute(key, day, v, qk, qd, h):
    m, n = np.full(len(qk), np.nan), np.zeros(len(qk))
    for i, (k, d) in enumerate(zip(qk, qd)):
        sel = (key == k) & (day < d)
        if sel.any():
            w = 2.0 ** (-(d - day[sel]) / h)
            if w.sum() > 0:
                m[i], n[i] = (w * v[sel]).sum() / w.sum(), w.sum()
    return m, n


def _one_key(span):
    day = np.arange(span)
    return np.zeros(span, int), day, day.astype(float)


def test_asof_off_keeps_the_old_cap(off):
    from model.race_shape import asof_decayed_mean
    k, d, v = _one_key(1100)
    m, _ = asof_decayed_mean(k, d, v, np.array([0]), np.array([1100]), halflife_days=1.0)
    assert m[0] == pytest.approx(1049.0, abs=0.01)        # the audit's toy: the flat mean since day 1,000


def test_asof_on_is_exact_past_the_cap_and_bit_identical_inside_it(monkeypatch):
    from model.race_shape import asof_decayed_mean
    monkeypatch.setenv(FLAG, VALUE)
    k, d, v = _one_key(3000)
    m, n = asof_decayed_mean(k, d, v, np.array([0, 0]), np.array([1100, 3000]), halflife_days=1.0)
    np.testing.assert_allclose(m, [1098.0, 2998.0], atol=1e-9)
    np.testing.assert_allclose(n, [1.0, 1.0], rtol=1e-12)
    rng = np.random.default_rng(1)
    key, day = rng.integers(0, 5, 800), np.sort(rng.integers(0, 3200, 800))
    val = rng.normal(size=800)
    qk, qd = rng.integers(-1, 5, 300), rng.integers(0, 3300, 300)
    for h in (0.5, 1.0, 2.0):
        m, n = asof_decayed_mean(key, day, val, qk, qd, halflife_days=h)
        bm, bn = _brute(key, day, val, qk, qd, h)
        np.testing.assert_allclose(m, bm, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(n, bn, rtol=1e-12, atol=1e-300)
    for h in (10.0, 365.0, np.inf):                          # inside the cap: the same bits as the switch off
        m1, n1 = asof_decayed_mean(key, day, val, qk, qd, halflife_days=h)
        monkeypatch.delenv(FLAG)
        m0, n0 = asof_decayed_mean(key, day, val, qk, qd, halflife_days=h)
        monkeypatch.setenv(FLAG, VALUE)
        np.testing.assert_array_equal(m1, m0)
        np.testing.assert_array_equal(n1, n0)


# ---------------------------------------------------------------------------
# CMB-3: the going; CMB-1: DSLR in days
# ---------------------------------------------------------------------------

GOINGS = ["Good", "Good To Soft", "Soft", "Good to Firm", "Firm", "Heavy", "Standard", "Standard to Slow",
          "Yielding", "Good to Yielding", "Good to Soft, Soft in places", "", None]


def _going_frame():
    n = len(GOINGS)
    return pd.DataFrame({"horse_name": "h", "race_date": pd.date_range("2024-01-01", periods=n, freq="7D"),
                         "race_time": "2.00", "going_description": GOINGS, "NFP": 0.5})


def _going_codes():
    from model.custom_metrics import CustomMetricsEngine
    out = CustomMetricsEngine()._calc_going_preference(_going_frame())
    # the first run's code is unknown to going_change_lr: rebuild each code from the changes
    ch = out["going_change_lr"].to_numpy(float)
    return ch


def test_going_off_reads_by_substring_order(off):
    ch = _going_codes()
    # Good 4 -> Good To Soft read as Soft 2 (-2); Good to Firm read as Good 4 after Soft 2 (+2)
    assert ch[1] == -2.0 and ch[3] == 2.0


def test_going_on_reads_by_exact_name(on):
    from model.feature_fixes import going_code
    assert [going_code(g) for g in GOINGS] == [4.0, 3.0, 2.0, 5.0, 6.0, 1.0, 4.0, 3.0, 2.5, 3.25, 3.0, 4.0, 4.0]
    ch = _going_codes()
    assert ch[1] == -1.0 and ch[3] == 3.0                    # 4 -> 3, then 2 -> 5


def test_going_numeric_in_the_context_features_follows_the_switch(monkeypatch):
    from model.bfsp_features import build_context_features
    from tests.test_feature_blocks import _history
    df = _history(n_days=5).head(4).copy()
    df["going_description"] = GOINGS[:4]
    monkeypatch.delenv(FLAG, raising=False)
    off_codes = build_context_features(df.copy())["going_numeric"].tolist()
    monkeypatch.setenv(FLAG, VALUE)
    on_codes = build_context_features(df.copy())["going_numeric"].tolist()
    assert off_codes[:4] == [4.0, 2.0, 2.0, 4.0] and on_codes[:4] == [4.0, 3.0, 2.0, 5.0]


def _dslr():
    from model.custom_metrics import CustomMetricsEngine
    df = pd.DataFrame({"horse_name": "h", "race_time": "2.00",
                       "race_date": pd.to_datetime(pd.Series(["2024-01-01", "2024-01-15", "2024-03-01"]))})
    assert str(df["race_date"].dtype) == "datetime64[us]"    # as the database path reads it under pandas 3
    return CustomMetricsEngine()._calc_dslr(df)["DSLR1"].tolist()


def test_dslr_off_is_the_old_value(off):
    assert _dslr()[1:] == [0.0, 0.0]


def test_dslr_on_is_days(on):
    assert _dslr()[1:] == [14.0, 46.0]


# ---------------------------------------------------------------------------
# BF-1 / MT-1: the category codes fitted are the stored vocabulary's
# ---------------------------------------------------------------------------

def _two_eras(days=240, per_day=6, seed=0):
    from model.bfsp_features import categorical_vocab, encode_categoricals
    from tests.test_fast_train import _matrix
    df = _matrix(days=days, per_day=per_day, seed=seed)
    tracks = np.where(np.arange(len(df)) < 120 * per_day, "Towcester", "York")
    df["track"] = np.where(np.arange(len(df)) % 2 == 0, tracks, "Wolverhampton")
    # the matrix's codes: build_context_features with no vocabulary encodes against the whole frame's levels
    df["track_cat"] = encode_categoricals(df, categorical_vocab(df))["track_cat"].to_numpy()
    return df


def test_encode_categoricals_is_the_context_features_encoding():
    from model.bfsp_features import build_context_features, categorical_vocab, encode_categoricals
    from tests.test_feature_blocks import _history
    h = _history(n_days=20)
    full = build_context_features(h.copy())
    enc = encode_categoricals(h, categorical_vocab(h))
    for col, codes in enc.items():
        np.testing.assert_array_equal(codes.to_numpy(), full[col].to_numpy())
    df = _two_eras()
    later = df[df["race_date"] >= df["race_date"].iloc[len(df) // 2]]
    vocab = categorical_vocab(later)
    ref = encode_categoricals(later, vocab)["track_cat"]
    # the defect: the history's codes (Towcester in it) are not the stored list's (Towcester gone)
    assert (later["track_cat"].to_numpy() != ref.to_numpy()).any()


def test_trainer_fits_the_stored_vocabularys_codes_only_under_the_switch(tmp_path, monkeypatch):
    import train_bfsp
    from model.bfsp_features import categorical_vocab, encode_categoricals
    from model.bfsp_model import TrainConfig
    from scripts import verify_model
    from tests.test_fast_train import SMALL
    df = train_bfsp.keep_rows_from(_two_eras(), "2024-05-01")     # Towcester's era trimmed away, as --train-from
    stored = encode_categoricals(df, categorical_vocab(df))["track_cat"].to_numpy()
    assert not np.array_equal(df["track_cat"].to_numpy(), stored)
    seen = {}
    real = train_bfsp.fit_bfsp

    def spy(frame, cols, cfg):
        seen["codes"] = frame["track_cat"].to_numpy().copy()
        return real(frame, cols, cfg)
    monkeypatch.setattr(train_bfsp, "fit_bfsp", spy)
    for on_ in (False, True):
        if on_:
            monkeypatch.setenv(FLAG, VALUE)
        else:
            monkeypatch.delenv(FLAG, raising=False)
        out = tmp_path / ("on" if on_ else "off")
        t = train_bfsp.BFSPTrainer(cfg=TrainConfig(fixed_rounds=15, params=SMALL), prob_model=False)
        t.train(df.copy(), output_dir=str(out), prepared=True)
        assert "track_cat" in t.feature_cols
        assert np.array_equal(np.sort(seen["codes"]), np.sort(stored)) == on_
        meta = json.loads((out / "bfsp_model_meta.json").read_text())
        assert meta["categorical_vocab"]["track"] == ["Wolverhampton", "York"]
        problems, notes, _ = verify_model.check_vocab(t.model, meta, None, on_)
        if on_:
            assert not problems and "every fitted code" in notes[-1]
        else:
            assert not problems and any("WARNING" in n and "track_cat" in n for n in notes)
        problems, _, _ = verify_model.check_vocab(t.model, meta, None, True)
        assert bool(problems) != on_          # the model fitted off fails the gate's switched reading


def test_a_walk_forward_fold_under_the_switch_fits_its_own_vocabulary(monkeypatch):
    from types import SimpleNamespace

    import evaluate_oos
    from model.bfsp_features import categorical_vocab, encode_categoricals
    from tests.test_parallel_loop import SCHEDULE, _frame, _stub
    _stub(monkeypatch)
    seen = []

    def fit(train_df, feature_cols, cfg):
        seen.append(train_df["track_cat"].to_numpy().copy())
        return SimpleNamespace(booster=None, best_iteration=1, early_stopped=True, n_holdout=0,
                               holdout_start=train_df["race_date"].max(), holdout_metrics={"mae": 0.0},
                               init_offset=0.0, n_train=len(train_df))
    monkeypatch.setattr(evaluate_oos, "fit_bfsp", fit)
    df = _frame()
    df["track"] = np.where(df["race_date"] < "2023-03-01", "Towcester", np.where(df.index % 2, "York", "Ascot"))
    df.loc[df["race_date"] >= "2025-09-05", "track"] = "Newmarket"          # in no fold's training rows
    df["track_cat"] = encode_categoricals(df, categorical_vocab(df))["track_cat"].to_numpy()
    sched = {**SCHEDULE, "train_from": "2023-06-01"}                         # Towcester's era not fitted
    monkeypatch.delenv(FLAG, raising=False)
    off_ = evaluate_oos.walk_forward_predict(df.copy(), ["a", "track_cat"], **sched)
    off_train = list(seen)
    seen.clear()
    monkeypatch.setenv(FLAG, VALUE)
    on_ = evaluate_oos.walk_forward_predict(df.copy(), ["a", "track_cat"], **sched)
    # the history's codes: Ascot 0, Newmarket 1, Towcester 2, York 3; the fits saw Ascot and York only
    assert set(np.concatenate(off_train)) == {0, 3}
    assert all(set(c) == {0, 1} for c in seen)                            # their own list: Ascot 0, York 1
    assert (on_["track"] == "Newmarket").sum() > 0 and len(seen) >= 3
    assert (on_.loc[on_["track"] == "Newmarket", "track_cat"] == -1).all()   # unseen by the fit: -1, as on the card
    np.testing.assert_array_equal(on_["predicted_bfsp"].to_numpy(), off_["predicted_bfsp"].to_numpy())
    assert (off_.loc[off_["track"] == "Newmarket", "track_cat"] == 1).all()


# ---------------------------------------------------------------------------
# the research loop's switched arm
# ---------------------------------------------------------------------------

LOOP = {"tag": "t", "bfsp": True, "recipe": "served", "bfsp_base_blocks": "handicap_angles",
        "variants": [{"name": "stn", "blocks": "pedigree_bayes"},
                     {"name": "fx_stn", "blocks": "pedigree_bayes", "env": {FLAG: VALUE}}],
        "ensembles": [{"name": "gate_a", "arms": ["stn", "fx_stn"]}]}


def test_a_variant_can_ask_for_the_switch_and_nothing_else():
    from scripts import research_loop as rl
    assert rl.arm_env(LOOP, "base") == {} and rl.arm_env(LOOP, "stn") == {}
    assert rl.arm_env(LOOP, "fx_stn") == {FLAG: VALUE} and rl.switched_env(LOOP) == {FLAG: VALUE}
    assert rl.switched_env({**LOOP, "variants": LOOP["variants"][:1]}) == {}
    # the arguments are the variant's as before: the switch is the environment, not an argument
    assert rl.arm_args(LOOP, "fx_stn") == rl.arm_args(LOOP, "stn")
    for bad in ({"PATH": "/x"}, {FLAG: 1130}, "1130"):
        with pytest.raises(SystemExit):
            rl.variants({**LOOP, "variants": [{"name": "x", "env": bad}]})
    with pytest.raises(SystemExit):                 # one value of the switch in a config
        rl.variants({**LOOP, "variants": [{"name": "x", "env": {FLAG: VALUE}}, {"name": "y", "env": {FLAG: "0"}}]})


def test_a_fit_runs_with_exactly_its_arms_switch(monkeypatch):
    from types import SimpleNamespace

    from scripts import research_loop as rl
    ran = []
    monkeypatch.setattr(rl, "load_config", lambda path=None: LOOP)
    monkeypatch.setattr(rl.subprocess, "run",
                        lambda cmd, cwd=None, env=None: ran.append(env) or SimpleNamespace(returncode=0))
    monkeypatch.setenv(FLAG, VALUE)                 # left over in the job: the base must not inherit it
    for arm in ("base", "fx_stn"):
        with pytest.raises(SystemExit):
            rl.cmd_fit(SimpleNamespace(config="x", arm=arm, fold=0, db="h.db"))
    assert FLAG not in ran[0] and ran[1][FLAG] == VALUE


def test_the_switch_step_output(monkeypatch, capsys):
    from types import SimpleNamespace

    from scripts import research_loop as rl
    monkeypatch.setattr(rl, "load_config", lambda path=None: LOOP)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    rl.cmd_switch(SimpleNamespace(config="x", arm=""))
    rl.cmd_switch(SimpleNamespace(config="x", arm="stn"))
    rl.cmd_switch(SimpleNamespace(config="x", arm="fx_stn"))
    assert capsys.readouterr().out.split() == [f"fixes={VALUE}", "fixes=", f"fixes={VALUE}"]


def test_an_ensemble_can_be_read_against_another():
    from scripts import research_loop as rl
    cfg = {**LOOP, "ensembles": [{"name": "gate_a", "arms": ["stn", "fx_stn"]},
                                 {"name": "gate_b", "arms": ["fx_stn", "stn"], "against": "gate_a"}]}
    es = rl.ensembles(cfg)
    assert es[1]["against"] == "gate_a" and "against" not in es[0]


def test_the_registered_loop_config_reads():
    """research/loop.json as committed: the switched members against the same members off, the gates paired."""
    from scripts import research_loop as rl
    cfg = rl.load_config()
    if cfg.get("tag") != "feature-fixes-1130":
        pytest.skip("research/loop.json holds another iteration")
    names = [v["name"] for v in rl.variants(cfg)]
    on_ = [n for n in names if rl.arm_env(cfg, n)]
    assert on_ and all(rl.arm_env(cfg, n) == {FLAG: VALUE} for n in on_)
    assert len(on_) == len(names) - len(on_)
    for n in on_:                                    # each switched member is its twin but for the switch
        twin = n.replace("fx_", "", 1)
        assert rl.arm_args(cfg, n) == rl.arm_args(cfg, twin) and not rl.arm_env(cfg, twin)
    es = {e["name"]: e for e in rl.ensembles(cfg)}
    assert es["gate_fx"]["against"] == "gate_stn"
    assert es["gate_fx"]["gate"] == {**es["gate_stn"]["gate"], "arm": "fx_" + es["gate_stn"]["gate"]["arm"]}
    assert es["gate_fx"]["arms"] == ["fx_" + a for a in es["gate_stn"]["arms"]]


# ---------------------------------------------------------------------------
# the ratings block's weight, and the switch travelling with the model (22 Dec 2026)
# ---------------------------------------------------------------------------

def _hm(df, monkeypatch):
    from model.blocks import hrb_machine
    df = df.copy()
    for c in hrb_machine.READS:
        if c not in df.columns:
            df[c] = np.nan
    monkeypatch.setattr(hrb_machine._tf, "figures", lambda d: {"fig": np.full(len(d), np.nan)})
    return hrb_machine.build(df)["hm_wt_vs_top"].tolist()


def test_hrb_machine_reads_the_same_weight_from_the_table_and_the_card_under_the_switch(monkeypatch):
    table = _hcap(ORS, [AT_MARK[0] - 7] + AT_MARK[1:], [7, 0, 0, 0])
    card = _hcap(ORS, AT_MARK, [7, 0, 0, 0], card=1.0)
    monkeypatch.setenv(FLAG, VALUE)
    assert _hm(table, monkeypatch) == _hm(card, monkeypatch) == [0.0, -5.0, -10.0, -15.0]
    monkeypatch.delenv(FLAG)
    assert _hm(table, monkeypatch) == [-2.0, 0.0, -5.0, -10.0]        # as it was: the weight after the claim


def test_the_served_model_sets_the_switch_it_was_trained_under(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert feature_fixes.adopt([{"feature_fixes": VALUE}, {"feature_fixes": VALUE}]) == VALUE
    assert feature_fixes.active()
    assert feature_fixes.adopt([{}, {}]) == "" and not feature_fixes.active()      # a roll back turns it off again
    with pytest.raises(ValueError, match="different"):
        feature_fixes.adopt([{"feature_fixes": VALUE}, {}])
    with pytest.raises(ValueError, match="does not have"):
        feature_fixes.adopt([{"feature_fixes": "9999"}])


def test_loading_the_served_model_adopts_its_switch(monkeypatch, tmp_path):
    import predict_bfsp_today as p
    (tmp_path / "rx").mkdir()
    for d in (tmp_path, tmp_path / "rx"):
        (d / "bfsp_model_meta.json").write_text(json.dumps({"feature_fixes": VALUE}))
    (tmp_path / p.ENSEMBLE_MANIFEST).write_text(json.dumps({"members": [{"dir": "."}, {"dir": "rx"}]}))
    monkeypatch.setattr(p, "load_averaged_model", lambda *a: ("m", [], {}))
    monkeypatch.delenv(FLAG, raising=False)
    assert p.load_bfsp_model(str(tmp_path)) == ("m", [], {})
    assert feature_fixes.active()
    monkeypatch.delenv(FLAG)

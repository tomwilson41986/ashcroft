"""residual-member-1224 (ledger, registered before its run; read-only): what does our own price leave on the table?

second-stage-gbm-1224 passed: beside the market, trees on plain form facts (last finishing position, last price, days since
the last run) moved the closing forecast a long way, and feature-audit-1224 found the same facts in our own misses. Our
price has had all of them in training, so it under-uses them. Here the market is left out: a small LightGBM fitted by the
race cross-entropy to the BSP book FROM our own price as its offset (no trees = our price), walk-forward by month, the
number of trees (0 allowed) chosen on the last two months before the scored one.

    none    our out-of-sample price
    mem     our price with the miss memory layer (model/miss_memory.py, coefficients frozen)
    R       none + trees        RM      mem + trees (both by the race cross-entropy: the betting loss)
    RH      mem + trees fitted by the absolute log error instead, on the race-centred miss (the owner's price error)
Inputs: our price's shape in the race, second-stage-gbm-1224's card and history facts, the 50 served features with the
most gain, and LEFT, the 70 served features our price leaves most signal in (feature-audit-1224, one a cluster).

Sample B is THE TEST: iteration 124b's stack_b, scored March to 27 Dec 2024: LEFT was picked and the memory's coefficients
fitted on Dec 2024 to Mar 2026, so no choice here saw 2024 (its base is a weaker, one-model price: discount the size).
Sample A, the served recipe (gate_fxhm), scored May 2025 to 27 Mar 2026, is beside: LEFT saw those months.

READING (n_rules 2: RM and RH, each less mem), on sample B: the owner's price rule (error at least 0.0007 lower, 90% race interval below
zero, Brier skill and concordance not resolved worse) AND the 3% rule's net CLV beside that year's morning price, GBP a
day at equal stakes, 90% day interval above zero; AND the same signs on sample A. A pass earns a test on the live record.
The locked holdout (from 2026-03-28) is dropped unread.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
import traceback

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
from model import miss_memory as mm  # noqa: E402
from model import race_book as rb  # noqa: E402
from research.strat100 import data_a  # noqa: E402
from scripts import clv_betfair as cb  # noqa: E402

DB, HOLDOUT, OUT = "horse_racing.db", "2026-03-28", "out/residual_member_1224"
KEY = ["race_date", "track", "race_time", "horse_name"]
A = ("A", "oos_gate_fxhm.csv", [(50990998426, "research-iter135")], HOLDOUT)
B = ("B", "oos_stack_b.csv", [(43713746163, "research-iter124b")], "2024-12-28")
COEF = {"own": 0.8099451107914821, "riv": 0.7722498338740942, "jky": 0.766751139624226}
N_TOP, MIN_MONTHS, MAX_TREES, STEP = 50, 4, int(os.environ.get("RM_TREES", "1200")), 50
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, min_sum_hessian_in_leaf=1.0, lambda_l2=20.0,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=7, num_threads=4)
RR = ["id", "race_date", "track", "race_time", "horse_name", "race_name", "race_type", "race_code", "race_class",
      "horse_age", "official_rating", "jockeys_claim", "trainer", "jockey_name", "headgear", "placing_numerical",
      "dist_furlongs", "pounds", "stall", "bfsp"]
LEFT = ["mr_n", "CIL10", "race_type_cat", "dm_race_unexposed_share", "mr_read_share", "hm_h_n_dist", "days_since_lr_num", "RACE_Wins",
        "it_runs_for_yard", "kr_sd", "median_or_num", "going_experience", "fr_gap_rel_race", "sc_runs", "ff_l5_n5_nfp", "gr_runs_at",
        "unexposure_score", "ff_l3_n5_nfp", "LR10_ORR2", "LR5COUNT", "course_experience", "ff_l5_n5_wr", "surface_runs", "im_level",
        "ff_l3_n5_wr", "cd_experience", "rw_preracehorsecareerRSR_gap", "hm_h_plc_hcap", "ex_perf_best3", "h2h_meetings",
        "pred_pace_spread", "hm_fig_avg_going", "LR_RACE_Wins", "hm_h_win_hcap", "first_at_distance", "hca_lr_handicap", "fv_lbw_l1",
        "mm_l_bayes", "course_front_edge", "rRSR", "fl_l1_wins", "rw_preracehorsecareerLB_gap", "pl_first_trip", "fv_lbw_d365", "cl_rivals",
        "fv_lbpp_l1", "tf_w5_rel", "preracehorsecareerWins", "mm_m_bayes", "ex_headroom_w5", "is_debut", "pb_ped_unexp_m", "hm_h_plc_code",
        "fr_gap_vs_usual", "pb_sire_trip_m", "draw_x_style", "ff_l1_n5_nfp", "fv_lbpp_w5", "mr_share", "fl_l3_plc", "fw_rsr_w10",
        "first_at_going", "hm_h_plc_going", "rw_preracehorsecareerRSR_z", "first_on_surface", "cl_lbs", "hm_h_win_going", "hm_h_win_code",
        "fr_days_since_code", "rWinDensity30d"]
T0 = time.time()
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def head(t):
    print(f"\n{'=' * 100}\n{t}\n{'=' * 100}", flush=True)


def facts() -> pd.DataFrame:
    """One row a runner from 2018: what the card says and what earlier DAYS say. Nothing of the race's own result."""
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    h = pd.read_sql_query(f"SELECT {', '.join(c for c in RR if c in have)} FROM race_results WHERE race_date >= '2017-01-01' "
                          "AND race_date < ?", con, params=(HOLDOUT,))
    p = pd.read_sql_query("SELECT race_results_id AS id, country, bsp AS b_bsp, morningwap AS b_wap FROM betfair_prices "
                          "WHERE market_type = 'win' AND race_results_id IS NOT NULL AND race_date < ?", con,
                          params=(HOLDOUT,)).drop_duplicates("id")
    con.close()
    h = h.merge(p, on="id", how="left")
    for c in RR:
        if c not in h.columns:
            h[c] = np.nan
    for c in ("horse_age", "official_rating", "jockeys_claim", "placing_numerical", "dist_furlongs", "pounds", "stall",
              "bfsp", "b_bsp", "b_wap"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h["race_date"] = h["race_date"].astype(str).str[:10]
    h["date"] = pd.to_datetime(h["race_date"])
    h["rk"] = h["race_date"] + "|" + h["track"].astype(str) + "|" + h["race_time"].astype(str)
    h = h.sort_values(["date", "rk"], kind="stable").reset_index(drop=True)
    # the morning-to-close move as a share of the book, over races priced whole: above zero = it shortened
    ok = (h["b_bsp"] > 1) & (h["b_wap"] > 1)
    whole = ok.groupby(h["rk"]).transform("all")
    qb = (1 / h["b_bsp"]).where(whole)
    qm = (1 / h["b_wap"]).where(whole)
    h["mv"] = np.log(qb / qb.groupby(h["rk"]).transform("sum")) - np.log(qm / qm.groupby(h["rk"]).transform("sum"))
    h["has"] = h["mv"].notna().astype(float)
    h["mv0"] = h["mv"].fillna(0.0).clip(-1.5, 1.5)
    field = h.groupby("rk")["horse_name"].transform("size")
    h["fpos"] = (h["placing_numerical"] / field).fillna(1.2)
    h["lbsp"] = np.log(h["bfsp"].where(h["bfsp"] > 1))
    h["ran"] = 1.0
    # one row a horse a day (a second row on a day would be a duplicate): strictly earlier days by shift
    g = h.drop_duplicates(["horse_name", "race_date"]).groupby("horse_name", sort=False)
    prev = {"p_date": "date", "p_fpos": "fpos", "p_lbsp": "lbsp", "p_mv": "mv", "p_tr": "trainer", "p_jk": "jockey_name",
            "p_hg": "headgear"}
    for k, s in prev.items():
        h[k] = g[s].shift(1)
    h["runs_held"] = g.cumcount()
    out = pd.DataFrame(index=h.index)
    out["dslr"] = (h["date"] - h["p_date"]).dt.days.clip(upper=400)
    out["p_fpos"], out["p_lbsp"], out["p_mv"] = h["p_fpos"], h["p_lbsp"], h["p_mv"]
    out["runs_held"] = h["runs_held"]
    out["tr_change"] = (h["trainer"] != h["p_tr"]).where(h["p_tr"].notna()).astype(float)
    out["jk_change"] = (h["jockey_name"] != h["p_jk"]).where(h["p_jk"].notna()).astype(float)
    hg, phg = h["headgear"].fillna("").astype(str), h["p_hg"].fillna("").astype(str)
    out["hg_on"], out["hg_off"] = ((hg != "") & (phg == "")).astype(float), ((hg == "") & (phg != "")).astype(float)
    for key, nm in (("horse_name", "ho"), ("trainer", "tr"), ("jockey_name", "jk")):
        k = [h[key], h["date"]]
        day = h[["has", "mv0"]].groupby(k, sort=False).sum()
        cum = day.groupby(level=0).cumsum() - day               # earlier days only
        pos = pd.MultiIndex.from_arrays(k)
        c = cum.reindex(pos)
        out[f"{nm}_mv"] = c["mv0"].to_numpy() / (c["has"].to_numpy() + (3.0 if nm == "ho" else 30.0))
        out[f"{nm}_mv_n"] = np.log1p(c["has"].to_numpy())
    rt = h["race_type"].fillna("").astype(str).str.lower()
    aw = h["race_code"].fillna("").astype(str).str.lower().str.contains("all weather")
    out["code"] = np.select([rt.str.contains("chase"), rt.str.contains("hurdle"), rt.str.contains("nh flat|bumper"), aw],
                            [3, 2, 4, 1], 0)
    nm = h["race_name"].fillna("").astype(str).str.lower() + " " + rt
    out["hcap"] = nm.str.contains("handicap|nursery").astype(float)
    out["green"] = nm.str.contains("novice|maiden|beginner|juvenile|bumper|nh flat").astype(float)
    out["cls"] = pd.to_numeric(h["race_class"].astype(str).str.extract(r"(\d)")[0], errors="coerce")
    out["ire"] = h["country"].astype(str).str.lower().str.startswith("ir").astype(float)
    out["age"], out["claim"] = h["horse_age"], h["jockeys_claim"]
    orr = h["official_rating"].where(h["official_rating"] > 0)
    out["or"], out["or_gap"] = orr, orr - orr.groupby(h["rk"]).transform("max")
    out["month_no"] = h["date"].dt.month
    out["dist"] = h["dist_furlongs"]
    out[KEY] = h[KEY]
    say(f"facts: {len(h):,} runners 2017 to {h['race_date'].max()}; a whole-race morning move on {int(h['has'].sum()):,}; by "
        f"year {h.groupby(h['race_date'].str[:4])['has'].mean().round(2).to_dict()}")
    return out.drop_duplicates(KEY)


def matrix_top(first_date: str) -> tuple[pd.DataFrame, list[str]]:
    """The N_TOP served features with the most gain, built as training built them (feature_audit_1224's own route). Gain is
    in-sample for a model fitted to November 2026: it picks which columns are offered, never a weight."""
    import json
    from model import blocks, feature_cache
    served = list(json.load(open("data/models/bfsp_model_meta.json"))["feature_cols"])
    names = list(json.load(open("data/models/bfsp_model_meta.json"))["drop_in_blocks"])
    a = pd.read_csv("outputs/horse_v0_20261118/phase2_feature_audit.csv").sort_values("gain_share", ascending=False)
    top = list(dict.fromkeys([c for c in a["feature"] if c in served][:N_TOP] + LEFT))
    # the matrix is built in a process of its own and only the columns the blocks or the top read are loaded: the whole
    # matrix with every block in one process killed the runner this morning (run 51540960587)
    path = feature_cache._paths(".feature_cache", feature_cache.cache_key(DB, "2018-01-01"))[0]
    if not path.exists():
        r = subprocess.run([sys.executable, "evaluate_oos.py", "--db", DB, "--start-date", "2018-01-01", "--feature-cache",
                            ".feature_cache", "--build-cache-only"], capture_output=True, text=True)
        if not path.exists():
            raise RuntimeError(f"no matrix: {r.stderr[-1500:]}")
    import pyarrow.parquet as pq
    names = [b for b in names if set(blocks.load(b).FEATURES) & set(top)]       # only the blocks a top feature comes from
    say(f"blocks needed: {names}")
    reads = blocks.reads_of(names)
    have = set(pq.ParquetFile(path).schema_arrow.names)
    mat = feature_cache._read_parquet(path, columns=[c for c in dict.fromkeys(KEY + sorted(reads) + top) if c in have])
    say(f"matrix: {len(mat):,} rows, {mat.shape[1]} columns read")
    mat = mat.loc[pd.to_datetime(mat["race_date"]) < pd.Timestamp(HOLDOUT)].reset_index(drop=True)
    feature_cache.release_memory()
    mat, _ = blocks.attach(mat, names, single_unless=reads)
    lacking = [c for c in top if c not in mat.columns]
    if lacking:
        raise RuntimeError(f"no data found: {lacking}")
    d = pd.to_datetime(mat["race_date"])
    m = mat.loc[d >= pd.Timestamp(first_date), KEY + top].copy()
    del mat
    feature_cache.release_memory()
    m["race_date"] = pd.to_datetime(m["race_date"]).dt.strftime("%Y-%m-%d")
    for c in top:
        m[c] = pd.to_numeric(m[c], errors="coerce").astype(np.float32)
    say(f"top {len(top)}: {top}")
    return m.drop_duplicates(KEY), top



MATRIX = os.path.abspath(f"{OUT}/top.parquet")
if sys.argv[1:2] == ["matrix"]:
    M, top = matrix_top("2023-09-30")
    M.to_parquet(MATRIX, index=False)
    raise SystemExit(0)


def load(tag, file, src, until):
    """Every out-of-sample runner (no morning price is needed), with the memory layer's price beside it."""
    o, where = data_a._oos_frame(file, src, {})
    o["race_date"] = o["race_date"].astype(str).str[:10]
    assert (o["race_date"] < HOLDOUT).all()
    o = o[o["race_date"] < until]
    for c in ("predicted_bfsp", "bfsp", "fold_idx"):
        o[c] = pd.to_numeric(o[c], errors="coerce")
    o = o[(o["predicted_bfsp"] > 1) & (o["bfsp"] > 1)].drop_duplicates(KEY).reset_index(drop=True)
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, track, race_time, horse_name, jockey_name, trainer, race_type AS rt, race_code AS rc, dist_furlongs AS df "
                          "FROM race_results WHERE race_date >= ? AND race_date < ?", con, params=(o["race_date"].min(), until))
    con.close()
    h["race_date"] = h["race_date"].astype(str).str[:10]
    o = o.merge(h.drop_duplicates(KEY), on=KEY, how="left", validate="one_to_one")
    rk = o["track"].astype(str) + "|" + o["race_time"].astype(str)
    f = pd.DataFrame({"date": o["race_date"], "race": rk, "horse": o["horse_name"], "track": o["track"], "race_type": o["rt"], "code": o["rc"],
                      "dist": o["df"], "price": o["predicted_bfsp"], "bsp": o["bfsp"], "jockey": o["jockey_name"], "trainer": o["trainer"]})
    o["race"] = o["race_date"] + "|" + rk
    size = o.groupby("race")["bfsp"].transform("size")
    keep = size > 1
    s = mm.backtest(f, COEF).reindex(o.index).fillna(0.0)
    norm = lambda x: x - np.log(np.exp(x).groupby(o["race"]).transform("sum"))  # noqa: E731
    o["l_none"] = norm(-np.log(o["predicted_bfsp"]))
    o["l_mem"] = norm(-np.log(o["predicted_bfsp"]) - s)
    o["shift"] = s
    o["q"] = np.exp(norm(-np.log(o["bfsp"])))
    o = o[keep].sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True)
    o["month"] = o["race_date"].str[:7]
    say(f"{tag}: {where}; {len(o):,} runners in {o['race'].nunique():,} races, {o['race_date'].min()} to {o['race_date'].max()}; jockeys "
        f"{o['jockey_name'].notna().mean():.3f}")
    return o


def shape(w, l):
    r, x = w["race"], pd.DataFrame(index=w.index)
    x["lf"], x["n"] = w[l], r.groupby(r).transform("size")
    x["rk"], x["fav"] = w[l].groupby(r).rank(ascending=False), w[l].groupby(r).transform("max")
    x["second"] = w[l].where(x["rk"] == 2).groupby(r).transform("max")
    x["ent"] = -(np.exp(w[l]) * w[l]).groupby(r).transform("sum")
    return x


def trees(X, off, q, g, rounds, valid=None):
    import lightgbm as lgb

    def obj(score, data):
        p = np.exp(rb.group_log_softmax(off + score, g))
        return p - q, np.maximum(p * (1 - p), 1e-6)

    b = lgb.train({**PARAMS, "objective": obj}, lgb.Dataset(X, label=q, free_raw_data=False), num_boost_round=rounds)
    if valid is None:
        return b
    Xv, ov, qv, gv = valid
    ce = {}
    for k in range(0, rounds + 1, STEP):
        z = b.predict(Xv, num_iteration=k, raw_score=True) if k else 0.0
        ce[k] = -float(np.sum(qv * rb.group_log_softmax(ov + z, gv))) / (gv.max() + 1)
    return min(ce, key=ce.get)


def price_trees(X, y, rounds, valid=None):
    import lightgbm as lgb
    b = lgb.train({**PARAMS, "objective": "regression_l1"}, lgb.Dataset(X, label=y, free_raw_data=False), num_boost_round=rounds)
    if valid is None:
        return b
    er = {k: float(np.abs(valid[1] - (b.predict(valid[0], num_iteration=k) if k else 0.0)).mean()) for k in range(0, rounds + 1, STEP)}
    return min(er, key=er.get)


def codes(w, i):
    return rb.race_codes(w["race"].to_numpy()[i])


def run(w, feats, tag):
    months, mo, q, out, n_, imp = sorted(w["month"].unique()), w["month"].to_numpy(), w["q"].to_numpy(), [], {}, {}
    y = np.log(w["bfsp"]) + w["l_mem"]                                          # the memory price's miss, race-centred
    y = (y - y.groupby(w["race"]).transform("mean")).to_numpy()
    for k, m in enumerate(months):
        if k < MIN_MONTHS:
            continue
        tr, te, inner = np.flatnonzero(mo < m), np.flatnonzero(mo == m), mo < months[k - 2]
        iin, iva = np.flatnonzero(inner), np.flatnonzero((mo < m) & ~inner)
        block = w.iloc[te].copy()
        for name, base in (("R", "l_none"), ("RM", "l_mem")):
            X, off = pd.concat([shape(w, base), w[feats]], axis=1), w[base].to_numpy()
            n = trees(X.iloc[iin], off[iin], q[iin], codes(w, iin), MAX_TREES, (X.iloc[iva], off[iva], q[iva], codes(w, iva)))
            u = off[te]
            if n:
                b = trees(X.iloc[tr], off[tr], q[tr], codes(w, tr), n)
                u = u + b.predict(X.iloc[te], raw_score=True)
                s = pd.Series(b.feature_importance("gain"), index=X.columns)
                imp[name] = imp.get(name, 0) + s / s.sum()
            block["l_" + name] = rb.group_log_softmax(u, codes(w, te))
            n_[(name, m)] = n
        X = pd.concat([shape(w, "l_mem"), w[feats]], axis=1)
        n, z = n_.setdefault(("RH", m), price_trees(X.iloc[iin], y[iin], MAX_TREES, (X.iloc[iva], y[iva]))), 0.0
        if n:
            b = price_trees(X.iloc[tr], y[tr], n)
            z, s = b.predict(X.iloc[te]), pd.Series(b.feature_importance("gain"), index=X.columns)
            imp["RH"] = imp.get("RH", 0) + s / s.sum()
        block["l_RH"] = rb.group_log_softmax(w["l_mem"].to_numpy()[te] - z, codes(w, te))
        out.append(block)
        say(f"{tag} {m}: {block['race'].nunique():,} races; trees {[n_[(a, m)] for a in ('R', 'RM', 'RH')]}")
    for a, v in imp.items():
        say(f"{a} gain share: " + ", ".join(f"{k} {x:.3f}" for k, x in (v / v.sum()).sort_values(ascending=False).head(25).items()))
    return pd.concat(out)


def boot(x, g, n=1000):
    a = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(g)}).groupby("g")["x"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(7).integers(0, len(a), (n, len(a)))
    b = a[i, 0].sum(1) / a[i, 1].sum(1)
    return a[:, 0].sum() / a[:, 1].sum(), *np.quantile(b, [.05, .95])


def price_readings(s, tag):
    lb = np.log(s["bfsp"])
    for a, b in (("mem", "none"), ("R", "none"), ("RM", "mem"), ("RH", "mem"), ("RH", "none")):
        d = np.abs(-s["l_" + a] - lb) - np.abs(-s["l_" + b] - lb)
        ce = (s["q"] * (s["l_" + b] - s["l_" + a])).groupby(s["race"]).sum() * 1000
        r, c = boot(d, s["race"]), boot(ce, ce.index)
        say(f"{tag} {a} less {b}: error {np.abs(-s['l_' + b] - lb).mean():.4f} -> {np.abs(-s['l_' + a] - lb).mean():.4f}, {r[0]:+.4f} "
            f"({r[1]:+.4f} to {r[2]:+.4f}); cross-entropy x1000 {c[0]:+.2f} ({c[1]:+.2f} to {c[2]:+.2f}); months lower "
            f"{int((d.groupby(s['month']).mean() < 0).sum())} of {s['month'].nunique()}")
    cols = [c for c in KEY + ["bfsp", "won", "placing_numerical", "race_type", "race_code"] if c in s.columns]
    files = {}
    for a in ("none", "mem", "R", "RM", "RH"):
        files[a] = f"{OUT}/{tag}_{a}.csv"
        fold = pd.factorize(s["month"].str[:4] + "Q" + ((s["month"].str[5:7].astype(int) - 1) // 3).astype(str))[0]
        s[cols].assign(predicted_bfsp=np.exp(-s["l_" + a]), fold_idx=fold).to_csv(files[a], index=False)
    jobs = {(a, b): subprocess.Popen([sys.executable, "scripts/compare_oos_runs.py", "--base", files[b], "--variant", files[a]], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True) for a, b in (("RM", "mem"), ("RH", "mem"))}
    for (a, b), j in jobs.items():
        txt = j.communicate()[0]
        print(f"\n--- {tag}: {a} against {b}\n" + "\n".join(x for x in txt.splitlines() if x.strip() and "holds the two fitted" not in x)[:3200], flush=True)
    return files


def money(files, until, tag):
    res = {}
    for n in ("none", "mem", "R", "RM", "RH"):
        x = cb.load(files[n], DB, None, until=until)
        w = rb.whole_races(x, field=x.groupby("race")["field"].first()).sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True)
        w = w.assign(real=w["morning_vol"], morning_vol=0.0)
        s = rb.expected_clv_walk_forward(w)
        s["morning_vol"] = s["real"]
        b = rb.to_win_selection(s, bar=0.03)
        res[n] = b.groupby("race_date")[["clv", "staked"]].sum()
        say(f"{tag} {n}: {s['race'].nunique():,} races, {int(b['bets'].sum()):,} bets, GBP{b['staked'].sum():,.0f}, net CLV {100 * b['clv'].sum() / b['staked'].sum():+.2f}%")
    for a, b in (("RM", "mem"), ("RH", "mem"), ("R", "none"), ("RM", "none"), ("mem", "none")):
        days = sorted(set(res[a].index) | set(res[b].index))
        P_, Q_ = (res[z].reindex(days, fill_value=0.0) for z in (a, b))
        d, e = P_["clv"] - Q_["clv"], P_["clv"] * Q_["staked"].sum() / P_["staked"].sum() - Q_["clv"]
        r, t = boot(d, d.index, 4000), boot(e, e.index, 4000)
        say(f"{tag} {a} less {b}: GBP a day {r[0]:+.2f} ({r[1]:+.2f} to {r[2]:+.2f}); at equal stakes {t[0]:+.2f} ({t[1]:+.2f} to {t[2]:+.2f}); {len(days)} days")


head("1. data")
if not os.path.exists(MATRIX):                            # the features in a process of their own: memory
    done = subprocess.run([sys.executable, __file__, "matrix"], capture_output=True, text=True)
    print(done.stdout[-3000:], flush=True)
    if done.returncode:
        say(f"!! the feature process failed ({done.returncode}): {done.stderr[-2500:]}")
        raise SystemExit(1)
M = pd.read_parquet(MATRIX)
F = facts()
for tag, file, src, until in (B, A):
    head(f"2. sample {tag}" + (" - THE TEST" if tag == "B" else " - beside"))
    w = load(tag, file, src, until)
    n = len(w)
    w = w.merge(F, on=KEY, how="left", suffixes=("", "_f"), validate="one_to_one").merge(M, on=KEY, how="left", suffixes=("", "_m"), validate="one_to_one")
    assert len(w) == n
    feats = [c for c in [c for c in F.columns if c not in KEY] + [c for c in M.columns if c not in KEY]]
    feats = [c if c not in ("horse_name",) else None for c in feats]
    feats = [c for c in dict.fromkeys(feats) if c and c in w.columns and pd.api.types.is_numeric_dtype(w[c])]
    say(f"{len(feats)} inputs beside the price's shape; facts missing on {w['runs_held'].isna().mean():.4f}, features on {w[[c for c in M.columns if c not in KEY]].isna().all(axis=1).mean():.4f}")
    s = run(w, feats, tag)
    files = price_readings(s, tag)
    try:
        money(files, until, tag)
    except Exception:  # noqa: BLE001
        say(f"!! money failed\n{traceback.format_exc()}")
say("done")

"""residual-live-1224 (ledger, registered before its run; read-only): the residual member of residual-member-1224 on the live record.

residual-member-1224 passed: trees fitted by the absolute log error to the race-centred miss of our own price with the miss memory,
no market input, cut the error by 0.0084 on 2024 (the test year) and 0.0065 on the served recipe's own folds, and were worth money
beside the morning price in both. Here they are fitted once on the served recipe's folds (28 Dec 2024 to 27 Mar 2026), frozen, and
read on the prices really served.

    served      the served price
    layer       with the miss memory (model/miss_memory.py, coefficients frozen)
    resid       layer x exp(f), f on the 144 inputs that passed (card and history facts, the 120 served features)
    resid_srv   the same on the 120 served features and the price's shape only: what the 03:00 run already has in hand
    control     the same on the price's shape only: how much is a refitted curve
    placebo     resid with the inputs shuffled between the race's runners (the price reading only)

Features of the live days come from the results table's rows, built as training builds them, not from the morning card: riders and
runners are the final ones. A runner without features (withdrawn) keeps its price. Trees chosen on Feb-Mar 2026.

n_rules 2 (resid and resid_srv, each less layer), 29 Oct - 21 Dec 2026 (1-28 Oct warm the memory), 90% intervals by resampling days, seed 7:
READING 1 (price): error at least 0.0007 lower, day interval below zero, Brier skill against the BSP not resolved worse; less the control,
   day interval below zero (information, not a refitted curve); the placebo less the control not below zero.
READING 2 (the morning): the served closing model's race cross-entropy against the BSP book at the first read from 05:16 UK, day interval below zero.
READING 3 (money): the live rule through the trader's Session, ladder fills level by level, closed at the BSP after cuts: GBP a day, day
   interval above zero and the last 20 days of the same sign. Deflated Sharpe printed; 0.95 stands for adoption.
1 alone: a price change for the owner (his rule of 18 Nov). Nothing here changes the trader. The locked holdout's rows (28 Mar to 30 Sep 2026)
are a horse's history only: no price or bet of those days is scored. Days from 22 Dec 2026 are never opened.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"          # the matrix the served model was trained on
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
import betfair_prices as bp  # noqa: E402
from desk import trials  # noqa: E402
from model import race_book as rb  # noqa: E402
from research import miss_memory as mm  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, LAST, WARM = date(2026, 10, 1), date(2026, 12, 21), 28
assert LAST < date(2026, 12, 22), "days from 22 Dec 2026 belong to a registered forward test"
READS = ("05:16", "06:00", "08:00")
DB, MODEL, OUT, HOLDOUT, N_TOP = "horse_racing.db", "data/models/closing_model_novol.json", "out/residual_live_1224", "2026-03-28", 50
OOS = ("oos_gate_fxhm.csv", [(50990998426, "research-iter135")])
COEF = {"own": 0.8099451107914821, "riv": 0.7722498338740942, "jky": 0.766751139624226}          # run 51552774592, frozen
KEY = ["race_date", "track", "race_time", "horse_name"]
MAX_TREES, STEP = int(os.environ.get("RL_TREES", "1200")), 50
PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, min_sum_hessian_in_leaf=1.0,
              lambda_l2=20.0, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=7)
SHAPE = ["lf", "n", "rk", "fav", "second", "ent"]
ARMS = {"served": "p", "layer": "p_mem", "resid": "p_full", "resid_srv": "p_srv", "control": "p_ctl", "placebo": "p_pla"}
MATRIX = os.path.abspath("residual_live_tmp/top.parquet")            # never under out/: artifacts are public, features are not
pd.set_option("display.width", 220)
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


def say(*a):
    print(*a, flush=True)


class LevelExchange(ac.ReplayExchange):
    """ReplayExchange with each level of a ladder fill taken out at its own price (the harness books it all at the limit)."""

    def back(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0):
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        levels = list(q.back) if q is not None else []
        key = (market_id, int(selection_id), round(float(price), 2))
        before = self.data.taken.get(key, 0.0)
        f = super().back(market_id, selection_id, price, size, ref, min_fill)
        if f.status == "SUCCESS":
            self.data.taken[key], left = before, f.matched
            for p, s in levels:
                if p + 1e-9 < price or left <= 1e-9:
                    break
                take = min(s, left)
                self.data.taken[(market_id, int(selection_id), round(float(p), 2))] += take
                left -= take
        return f


def load(day):
    with data_b._memo_s3():
        written = data_b._modified(f"predictions/{day}.csv")
        if written is None or written > data_b.uk_time(day, data_b.PRED_LATEST_UK):
            return None, None, None
        return data_b.load_replay_day(day), data_b.removals_of(data_b.read_raw(day)), written


def prices(day):
    """Stage 1: the served price and the BSP of every runner of the day's WIN markets."""
    try:
        D, _, _ = load(day)
        if D is None:
            return day, None, "no data found: books, price file or a predictions file written in time"
        name = {(m.market_id, int(s)): bp.normalise_horse(n) for m in D.markets for s, n in m.runners.items()}
        p = D.preds[["market_id", "selection_id", "predicted_bfsp"]].drop_duplicates(["market_id", "selection_id"])
        rows = [(day, str(m), int(s), name.get((str(m), int(s))), float(x), *D.settled.get((str(m), int(s)), (np.nan, "")))
                for m, s, x in p.itertuples(index=False) if pd.notna(x) and x > 1]
        return day, pd.DataFrame(rows, columns=["day", "market", "sel", "horse", "p", "bsp", "result"]), ""
    except Exception:  # noqa: BLE001
        return day, None, traceback.format_exc(limit=3)


def results(first, last):
    """race_results' facts a runner: jockey, trainer, race type, code, distance, course; one row a horse a day."""
    con = sqlite3.connect("file:" + os.path.abspath("horse_racing.db") + "?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, track, race_time, horse_name, jockey_name, trainer, race_type, race_code, dist_furlongs "
                          "FROM race_results WHERE race_date >= ? AND race_date <= ?", con, params=(first, last))
    con.close()
    h["day"], h["k"] = h["race_date"].astype(str).str[:10], h["horse_name"].map(mm.horse_key)
    return h.drop_duplicates(["day", "k"])


def frame(day, race, horse, h, price, bsp):
    return pd.DataFrame({"date": day, "race": race, "horse": horse, "track": h["track"], "race_type": h["race_type"], "code": h["race_code"],
                         "dist": h["dist_furlongs"], "price": price, "bsp": bsp, "jockey": h["jockey_name"], "trainer": h["trainer"]})


def with_memory(d, coef):
    """Each day priced by the layer as live would: the whole card, misses of earlier days only."""
    d = d.reset_index(drop=True)
    h = results(d["day"].min(), d["day"].max())
    d["k"] = d["horse"].map(mm.horse_key)
    j = d[["day", "k"]].merge(h, on=["day", "k"], how="left")
    f = frame(d["day"], d["market"], d["horse"], j, d["p"], d["bsp"])
    print(f"live runners found in race_results: {j['jockey_name'].notna().mean():.3f}")
    d["mem"], d["runs"], bad = 0.0, 0, {}
    for day in sorted(d["day"].unique()):
        t = f[(f["date"] == day) & f["horse"].notna() & f["horse"].astype(str).ne("")]
        t = t[~t.assign(k=d.loc[t.index, "k"]).duplicated(["race", "k"])]
        got = mm.safe_apply(t.drop(columns="bsp"), f[f["date"] < day], coef=coef)
        if got["mem_status"].iloc[0] != "ok":
            bad[day] = got["mem_status"].iloc[0]
            continue
        d.loc[got.index, "mem"], d.loc[got.index, "runs"] = got["mem_shift"], got["mem_runs"]
    print(f"days the layer did not apply: {bad or 'none'}")
    x = d["p"] * np.exp(d["mem"] - d.groupby("market")["mem"].transform("mean"))
    book = lambda c: (1 / c).groupby(d["market"]).transform("sum")  # noqa: E731
    d["p_mem"] = np.maximum(x * book(x) / book(d["p"]), 1.01)
    return d


def facts() -> pd.DataFrame:
    """residual-member-1224's facts: what the card says and what earlier DAYS say. Nothing of the race's own result."""
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    have = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    h = pd.read_sql_query(f"SELECT {', '.join(c for c in RR if c in have)} FROM race_results WHERE race_date >= '2017-01-01' "
                          "AND race_date <= ?", con, params=(LAST.isoformat(),))
    p = pd.read_sql_query("SELECT race_results_id AS id, country, bsp AS b_bsp, morningwap AS b_wap FROM betfair_prices "
                          "WHERE market_type = 'win' AND race_results_id IS NOT NULL AND race_date <= ?", con,
                          params=(LAST.isoformat(),)).drop_duplicates("id")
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
    mat = mat.loc[pd.to_datetime(mat["race_date"]) <= pd.Timestamp(LAST)].reset_index(drop=True)
    feature_cache.release_memory()
    mat, _ = blocks.attach(mat, names, single_unless=reads)
    lacking = [c for c in top if c not in mat.columns]
    if lacking:
        raise RuntimeError(f"no data found: {lacking}")
    d = pd.to_datetime(mat["race_date"])
    keep = ((d >= pd.Timestamp(first_date)) & (d < pd.Timestamp(HOLDOUT))) | (d >= pd.Timestamp(FIRST))    # the holdout fed the history only
    m = mat.loc[keep, KEY + top].copy()
    del mat
    feature_cache.release_memory()
    m["race_date"] = pd.to_datetime(m["race_date"]).dt.strftime("%Y-%m-%d")
    for c in top:
        m[c] = pd.to_numeric(m[c], errors="coerce").astype(np.float32)
    say(f"top {len(top)}: {top}")
    return m.drop_duplicates(KEY), top


# ---------------------------------------------------------------------------------------------- the member
def shape(g, price):
    """The race's shape from our price alone (residual-member-1224's): race codes g."""
    r = pd.Series(np.asarray(g))
    lf = pd.Series(np.log(rb.normalise_within(1 / np.asarray(price, float), np.asarray(g))))
    x = pd.DataFrame({"lf": lf, "n": r.groupby(r).transform("size"), "rk": lf.groupby(r).rank(ascending=False), "fav": lf.groupby(r).transform("max")})
    x["second"] = lf.where(x["rk"] == 2).groupby(r).transform("max")
    x["ent"] = -(np.exp(lf) * lf).groupby(r).transform("sum")
    return x[SHAPE]


def trees(X, y, rounds, valid=None):
    import lightgbm as lgb
    b = lgb.train({**PARAMS, "num_threads": os.cpu_count() or 2}, lgb.Dataset(X, label=y, free_raw_data=False), num_boost_round=rounds)
    if valid is None:
        return b
    er = {k: float(np.abs(valid[1] - (b.predict(valid[0], num_iteration=k) if k else 0.0)).mean()) for k in range(0, rounds + 1, STEP)}
    k = min(er, key=er.get)
    return k, er[k] - er[0]


def fit(F, M):
    """The member's three forms on the served recipe's out-of-sample prices, before the holdout; {arm: (booster, columns)}."""
    from research.strat100 import data_a
    o, src = data_a._oos_frame(OOS[0], OOS[1], {})
    o["race_date"] = o["race_date"].astype(str).str[:10]
    assert (o["race_date"] < HOLDOUT).all()
    o = o[(o["predicted_bfsp"] > 1) & (o["bfsp"] > 1)].drop_duplicates(KEY).reset_index(drop=True)
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, track, race_time, horse_name, jockey_name, trainer, race_type AS rt, race_code AS rc, dist_furlongs AS df "
                          "FROM race_results WHERE race_date >= ? AND race_date < ?", con, params=(o["race_date"].min(), HOLDOUT))
    con.close()
    h["race_date"] = h["race_date"].astype(str).str[:10]
    o = o[KEY + ["predicted_bfsp", "bfsp"]].merge(h.drop_duplicates(KEY), on=KEY, how="left", validate="one_to_one")
    rk = o["track"].astype(str) + "|" + o["race_time"].astype(str)
    m = mm.backtest(pd.DataFrame({"date": o["race_date"], "race": rk, "horse": o["horse_name"], "track": o["track"], "race_type": o["rt"], "code": o["rc"],
                                  "dist": o["df"], "price": o["predicted_bfsp"], "bsp": o["bfsp"], "jockey": o["jockey_name"], "trainer": o["trainer"]}), COEF)
    o["p_mem"], o["race"] = o["predicted_bfsp"] * np.exp(m.reindex(o.index).fillna(0.0)), o["race_date"] + "|" + rk
    o = o[o.groupby("race")["bfsp"].transform("size") > 1].sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True)
    y = np.log(o["bfsp"] / o["p_mem"])
    y = (y - y.groupby(o["race"]).transform("mean")).to_numpy()
    w = o.merge(F, on=KEY, how="left", suffixes=("", "_f"), validate="one_to_one").merge(M, on=KEY, how="left", suffixes=("", "_m"), validate="one_to_one")
    S = shape(rb.race_codes(w["race"]), w["p_mem"])
    num = lambda z: [c for c in z.columns if c not in KEY and c in w.columns and pd.api.types.is_numeric_dtype(w[c])]  # noqa: E731
    cols = {"resid": list(dict.fromkeys(num(F) + num(M))), "resid_srv": num(M), "control": []}
    a, b, out = np.flatnonzero(w["race_date"] < "2026-02-01"), np.flatnonzero(w["race_date"] >= "2026-02-01"), {}
    say(f"fit: {src}; {len(w):,} runners in {w['race'].nunique():,} races, {w['race_date'].min()} to {w['race_date'].max()}; features missing on "
        f"{w[num(M)].isna().all(axis=1).mean():.4f}")
    for arm, c in cols.items():
        X = pd.concat([S, w[c]], axis=1)
        n, gain = trees(X.iloc[a], y[a], MAX_TREES, (X.iloc[b], y[b]))
        if not n:
            say(f"{arm}: no trees chosen, it is the layer")
            out[arm] = (None, c)
            continue
        m = trees(X, y, n)
        s = pd.Series(m.feature_importance("gain"), index=X.columns)
        say(f"{arm}: {len(X.columns)} inputs, {n} trees by the last two months' error ({gain:+.4f}); gain " + ", ".join(
            f"{k} {v:.3f}" for k, v in (s / s.sum()).sort_values(ascending=False).head(15).items()))
        out[arm] = (m, c)
    return out


def with_member(d, F, M, fits):
    """The live days' prices with each form of the member; the race's book kept, a runner without features left where it was."""
    f = F[F["race_date"] >= FIRST.isoformat()].merge(M[M["race_date"] >= FIRST.isoformat()], on=KEY, how="inner", suffixes=("", "_m"))
    f = f.assign(day=f["race_date"], k=f["horse_name"].map(mm.horse_key)).drop_duplicates(["day", "k"]).drop(columns=KEY)
    d = d.sort_values(["day", "market", "sel"], kind="stable").reset_index(drop=True)
    x = d[["day", "k"]].merge(f, on=["day", "k"], how="left", indicator=True)
    known = x.pop("_merge").eq("both").to_numpy()
    say(f"live: features on {known.mean():.3f} of {len(d):,} priced runners, {known[(d['bsp'] > 1).to_numpy()].mean():.3f} of those with a BSP")
    g = rb.race_codes(d["market"])
    S = shape(g, d["p_mem"])
    book = lambda v: (1 / v).groupby(d["market"]).transform("sum")  # noqa: E731
    rng = np.random.default_rng(1224)
    order = np.arange(len(d))
    for _, i in d.groupby("market").indices.items():
        i = i[known[i]]
        order[i] = rng.permutation(i)
    for arm, (m, c) in fits.items():
        for col, xx in ((ARMS[arm], x),) + (((ARMS["placebo"], x.iloc[order].reset_index(drop=True)),) if arm == "resid" else ()):
            z = pd.Series(0.0 if m is None else m.predict(pd.concat([S, xx[c]], axis=1)), index=d.index).where(known | (len(c) == 0))
            z = (z - z.groupby(d["market"]).transform("mean")).fillna(0.0)
            p = d["p_mem"] * np.exp(z)
            d[col] = np.maximum(p * book(p) / book(d["p_mem"]), 1.01)
    return d


def day_job(job):
    """The closing forecast at the reads, by arm, and the live rule for the layer and the two forms."""
    day, new = job
    try:
        D, rem, written = load(day)
        if D is None:
            return day, None, None, "no data found"
        price = {a: {(m, int(s)): float(p) for m, s, p in new[["market", "sel", c]].itertuples(index=False)} for a, c in ARMS.items()}
        model, rows = rb.load_closing_model(MODEL), []
        for m in D.markets:
            polls = [(t, b) for t, b in (D.polls.get(m.market_id) or []) if b.status != "CLOSED"]
            for hh in READS:
                hr, mi = map(int, hh.split(":"))
                at = datetime(D.day.year, D.day.month, D.day.day, hr, mi, tzinfo=UK).astimezone(timezone.utc)
                z = [b for t, b in polls if at <= t <= at + timedelta(minutes=12)]
                if not z:
                    continue
                r = [(s, v) for s, v in z[0].runners.items() if v.status == "ACTIVE"]        # the whole card as the trader saw it
                if len(r) < 2 or any(not v.back or (m.market_id, s) not in price["served"] for s, v in r):
                    continue
                now = rb.market_now([v.back[0][0] for _, v in r], [v.lay[0][0] if v.lay else np.nan for _, v in r])
                bsp = np.array([D.settled.get((m.market_id, s), (np.nan,))[0] for s, _ in r], float)
                ran = bsp > 1
                if ran.sum() < 2:
                    continue
                tgt, out = (1 / bsp[ran]) / (1 / bsp[ran]).sum(), []
                for a in ARMS:
                    f = pd.DataFrame({"race": 0, "morningwap": now, "predicted_bfsp": [price[a][(m.market_id, s)] for s, _ in r], "morning_vol": 0.0})
                    e = model.predict(rb.closing_inputs(f), np.zeros(len(r), int))[ran]              # given the horses that ran
                    out.append(float(-(tgt * np.log(e / e.sum())).sum()))
                rows.append((day, m.market_id, hh, len(r), *out))
        bets, old = [], ac.ReplayExchange
        try:
            ac.ReplayExchange = LevelExchange
            for arm in ("layer", "resid", "resid_srv"):
                ps = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
                ps["predicted_bfsp"] = [price[arm].get((str(m), int(s)), p) for m, s, p in ps[["market_id", "selection_id", "predicted_bfsp"]].itertuples(index=False)]
                X = SimpleNamespace(**vars(D))
                X.preds = ps
                bets.append(data_b.replay_day(X, {arm: {}}, 20000, removals=rem, t_start=written))
        finally:
            ac.ReplayExchange = old
        bets = [b for b in bets if len(b)]
        return day, pd.DataFrame(rows, columns=["day", "market", "read", "n", *ARMS]), pd.concat(bets, ignore_index=True) if bets else None, ""
    except Exception:  # noqa: BLE001
        return day, None, None, traceback.format_exc(limit=5)


def ratio(num, den, days, n=10_000):
    g = pd.DataFrame({"a": np.asarray(num, float), "b": np.asarray(den, float), "d": np.asarray(days)}).groupby("d").sum()
    i = np.random.default_rng(7).integers(0, len(g), (n, len(g)))
    r = g["a"].to_numpy()[i].sum(1) / g["b"].to_numpy()[i].sum(1)
    return g["a"].sum() / g["b"].sum(), *np.quantile(r, [.05, .95])


PAIRS = (("resid", "layer"), ("resid_srv", "layer"), ("control", "layer"), ("resid", "control"), ("resid_srv", "control"),
         ("placebo", "control"), ("layer", "served"), ("resid", "served"), ("resid_srv", "served"))


def the_price(d, start):
    s = d[(d["day"] >= start) & (d["bsp"] > 1)].copy()
    won, one = s["result"].eq("WINNER").astype(float), np.ones(len(s))
    g = lambda c: 1 / c / (1 / c).groupby(s["market"]).transform("sum")  # noqa: E731
    err = {a: np.abs(np.log(s[c] / s["bsp"])) for a, c in ARMS.items()}
    say(f"\n1. THE PRICE: {len(s):,} runners, {s['market'].nunique():,} races, {s['day'].nunique()} days; error {({a: round(float(e.mean()), 4) for a, e in err.items()})}")
    res = {}
    for a, b in PAIRS:
        r = res[(a, b)] = ratio(err[a] - err[b], one, s["day"])
        k = ratio(-((g(s[ARMS[a]]) - won) ** 2 - (g(s[ARMS[b]]) - won) ** 2), (g(s["bsp"]) - won) ** 2, s["day"])
        res[(a, b, "brier")] = k
        say(f"   {a} less {b}: {r[0]:+.4f} ({r[1]:+.4f} to {r[2]:+.4f}); Brier skill {k[0]:+.5f} ({k[1]:+.5f} to {k[2]:+.5f})")
    ok = {}
    for a in ("resid", "resid_srv"):
        r, k = res[(a, "layer")], res[(a, "layer", "brier")]
        ok[a] = r[0] <= -.0007 and r[2] < 0 and k[2] >= 0 and res[(a, "control")][2] < 0 and res[("placebo", "control")][2] >= 0
        say(f"   READING 1, {a}: {'PASS' if ok[a] else 'FAIL'}")
        for lab, z in (("our price", pd.cut(s["p"], [1, 4, 8, 16, 32, 1e9])), ("month", s["day"].str[:7])):
            say(f"      by {lab}: {({str(i): float(v) for i, v in (err[a] - err['layer']).groupby(z, observed=True).mean().round(4).items()})}")
    return ok


def main():
    tic, os.environ["OMP_NUM_THREADS"] = time.time(), "1"
    if not os.path.exists(MATRIX):                            # the features in a process of their own: memory
        done = subprocess.run([sys.executable, __file__, "matrix"], capture_output=True, text=True)
        say(done.stdout[-3000:])
        if done.returncode:
            say(f"!! the feature process failed ({done.returncode}): {done.stderr[-2500:]}")
            raise SystemExit(1)
    M, F = pd.read_parquet(MATRIX), facts()
    F = F[(F["race_date"] < HOLDOUT) | (F["race_date"] >= FIRST.isoformat())].reset_index(drop=True)        # the holdout was history only
    fits = fit(F, M)
    days = [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    w = min(3, max(1, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=w) as ex:
        got = list(ex.map(prices, days))
    for d, _, n in got:
        if n:
            say(f"-- {d}: {n}")
    d = with_member(with_memory(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True), COEF), F, M, fits)
    d.to_csv(f"{OUT}/prices.csv.gz", index=False)
    start = (FIRST + timedelta(WARM)).isoformat()
    ok1 = the_price(d, start)
    del M, F, fits
    with ProcessPoolExecutor(max_workers=w) as ex:
        res = list(ex.map(day_job, [(x, d[d["day"] == x]) for x in sorted(d["day"].unique()) if x >= start]))
    for x, _, _, n in res:
        if n:
            say(f"-- {x}: {n}")
    R = pd.concat([a for _, a, _, _ in res if a is not None], ignore_index=True)
    R.to_csv(f"{OUT}/reads.csv.gz", index=False)
    say("\n2. THE MORNING: the served closing model's race cross-entropy against the BSP book x 1000")
    ok2 = {}
    for a, b in PAIRS:
        for hh, x in R.groupby("read"):
            q = np.array(ratio(x[a] - x[b], np.ones(len(x)), x["day"])) * 1e3
            say(f"   {a} less {b} at {hh}: {len(x):,} races, {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})")
            if b == "layer" and hh == READS[0]:
                ok2[a] = q[2] < 0
    ok = [x for x, a, _, n in res if not n]
    bets = pd.concat([b for _, _, b, _ in res if b is not None], ignore_index=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    daily = {}
    say("\n3. THE LIVE RULE, closed at the BSP after cuts")
    for a, b in bets.groupby("id"):
        daily[a] = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)["pnl"]
        v = b[~b["void"].astype(bool)]
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        say(f"   {a}: {len(v):,} fills, GBP{v['stake'].sum() / len(ok):,.0f} a day, expected {np.average(v['edge'], weights=v['stake']):+.2%}, "
            f"CLV {gbp.sum() / v['stake'].sum():+.2%}, GBP{daily[a].mean():+.2f} a day (sd {daily[a].std(ddof=1):.0f})")
    f = lambda z: tuple(round(float(v), 2) for v in sc.day_bootstrap(z, None, 10_000, 7, 0.90))  # noqa: E731
    nt = trials.count_rules(trials.parse(trials.LEDGER.read_text())[0], "horse_racing")
    for p, q in (("resid", "layer"), ("resid_srv", "layer"), ("resid", "resid_srv")):
        x = (daily[p] - daily[q]).to_numpy(float)
        a, last = f(x), f(x[-20:])
        say(f"   {p} less {q}, GBP a day {a}; last 20 days {last}; ahead {int((x > 0).sum())} of {len(x)}; DSR {overfit.dsr_check(x, nt, None)['dsr']}")
        if q == "layer":
            say(f"   {p}: READING 1 {'PASS' if ok1[p] else 'FAIL'}, READING 2 {'PASS' if ok2.get(p) else 'FAIL'}, READING 3 {'PASS' if a[1] > 0 and last[0] > 0 else 'FAIL'}")
    pd.DataFrame(daily).to_csv(f"{OUT}/daily.csv")
    say(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.dirname(MATRIX), exist_ok=True)
    if sys.argv[1:2] == ["matrix"]:
        matrix_top("2024-12-28")[0].to_parquet(MATRIX, index=False)
    else:
        main()

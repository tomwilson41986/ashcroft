"""second-stage-gbm-1224 (register in the ledger BEFORE its run; read-only; nothing is traded or served).

The owner, 24 Dec 2026: "perform a detailed review of our approach to this problem ... Blending with market a la Benter?"
Would one learned second stage that sees the early market price, our price AND the fundamentals forecast the close better
than the two-weight closing model? The price files hold a morning WAP and a BSP, so the sample is large.

Not the same as what is closed: drift-stage2 (linear, 3 months), move-model-1021 (LightGBM, 7 days of live reads),
open-close-horses-1101 (LightGBM on the opening book and an older forecast: R2 0.325 against 0.170 for its conditional
logit, development rows; no fundamentals, not scored on the owner's rule), strat_i steamers (fundamentals without our
price), second-stage-1221 and benter-by-time-1224 (the spread and the clock on the recorded books).

Form: a conditional logit book. log q = log softmax(two-weight logit + f(x)), f a small LightGBM fitted by the race
cross-entropy to the Betfair SP book FROM the two-weight model as its offset, so no trees = the two-weight model. The
number of trees (0 allowed) is chosen on the last two months BEFORE the scored month, then refitted on all earlier months.
Walk-forward by month. Morning volume is never an input (the live feed has none).

    L2       market + ours, two weights, refitted each month (race_book.fit_closing_model, volume read as none)
    served   data/models/closing_model_novol.json, fixed (its fit months are January-March 2026: read it to Dec 2025)
    G0       L2 + trees on the two prices and the race's shape alone (does curvature carry it?)
    G1       G0 + card and history facts, and the horse's, trainer's and jockey's earlier morning-to-close moves
    G2       G1 + the 50 served features with the most gain (outputs/horse_v0_20261118/phase2_feature_audit.csv)
    L2m,G2m  L2 and G2 on our price with the horse miss memory (constants frozen as in miss-memory-live-1224)

Samples. A (the reading): the served recipe, oos_gate_fxhm.csv, run 50990998426, 28 Dec 2024 to 27 Mar 2026.
B (the replicate): oos_stack_b.csv, run 43713746163 (quick recipe, one model), scored to 27 Dec 2024 only.
The locked holdout (from 2026-03-28) is dropped before anything is computed.

PRIMARY (one rule): G2 less L2 on sample A. PASS needs all five:
  1 race cross-entropy to the BSP book lower, 90% day-bootstrap interval below zero;
  2 the owner's rule (3% bar, never under our price, at most 200, GBP400 to win at GBP15-200, GBP4,000 a day, 2%)
    entered ONE TICK WORSE than the morning WAP: more GBP a day, 90% day interval above zero;
  3 the same sign on the last five scored months, and at equal money staked a 90% day interval above zero;
  4 sample B's cross-entropy difference below zero;
  5 the deflated Sharpe of the daily difference at least 0.95 with every trial counted (the owner's rule).
Against it: combo-replay-1021 put a LightGBM veto through the trader's code and it lost (2 of 6 days ahead).
Everything else is descriptive. A pass is NOT a live change: the WAP is an average nobody was offered and the books at
05:16 are wider. It would earn a fit of the same form on the recorded books and a forward test after 1 Mar 2027
(closing_spread.json stays frozen). A fail closes "fundamentals in the second stage" on the largest sample we hold.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
import traceback

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"          # the matrix the served model was trained on
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
from model import race_book as rb  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import data_a  # noqa: E402
from scripts import clv_betfair as cb  # noqa: E402
from trading.exchange import tick_down  # noqa: E402

DB, HOLDOUT, OUT = "horse_racing.db", "2026-03-28", os.environ.get("SS_OUT", "out/second_stage_gbm_1224")
KEY = ["race_date", "track", "race_time", "horse_name"]
A = ("A", "oos_gate_fxhm.csv", [(50990998426, "research-iter135")], None)
B = ("B", "oos_stack_b.csv", [(43713746163, "research-iter124b")], "2024-12-28")
N_TOP, WARM_RACES, MIN_MONTHS = 50, 1500, 4
BAR, TO_WIN, FLOOR, CAP, DAY, COMM, MAX_PRICE, MIN_VOL = 0.03, 400.0, 15.0, 200.0, 4000.0, 0.02, 200.0, 100.0
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, min_sum_hessian_in_leaf=1.0, lambda_l2=20.0,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=7,
              num_threads=int(os.environ.get("SS_THREADS", "4")))
MAX_TREES, STEP = 400, 25
T0 = time.time()
rng = np.random.default_rng(1224)
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def head(t):
    print(f"\n{'=' * 100}\n{t}\n{'=' * 100}", flush=True)


# ------------------------------------------------------------------------------------------------ the inputs
def day_num(s):
    return (pd.to_datetime(s) - pd.Timestamp("2015-01-01")).dt.days.to_numpy()


def miss_memory(o: pd.DataFrame) -> np.ndarray:
    """miss-memory-live-1224's memory: 0.8 a run, 120 days, K 3, earlier days only; race-centred misses."""
    miss = np.log(o["bfsp"] / o["predicted_bfsp"])
    miss = (miss - miss.groupby(o["race"]).transform("mean")).to_numpy()
    day, name, out, st = day_num(o["race_date"]), o["horse_name"].to_numpy(), np.zeros(len(o)), {}
    order = np.argsort(day, kind="stable")
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and day[order[j]] == day[order[i]]:
            j += 1
        t = day[order[i]]
        for r in order[i:j]:
            s = st.get(name[r])
            if s is not None:
                g = np.exp(-(t - s[2]) / 120.0)
                out[r] = s[0] * g / (s[1] * g + 3.0)
        for r in order[i:j]:
            a, w, t0 = st.get(name[r], (0.0, 0.0, t))
            g = 0.8 * np.exp(-(t - t0) / 120.0)
            st[name[r]] = (a * g + miss[r], w * g + 1.0, t)
        i = j
    return out


def load_sample(file, sources, tag):
    o, src = data_a._oos_frame(file, sources, {})
    o["race_date"] = o["race_date"].astype(str).str[:10]
    assert (o["race_date"] < HOLDOUT).all()
    for c in ("predicted_bfsp", "bfsp"):
        o[c] = pd.to_numeric(o[c], errors="coerce")
    n0 = len(o)
    o = o[(o["predicted_bfsp"] > 1) & (o["bfsp"] > 1)].drop_duplicates(KEY).reset_index(drop=True)
    o["race"] = o["race_date"] + "|" + o["track"].astype(str) + "|" + o["race_time"].astype(str)
    mem = pd.Series(miss_memory(o), index=o.index)
    mem -= mem.groupby(o["race"]).transform("mean")
    ip = np.exp(-(np.log(o["predicted_bfsp"]) + 0.747 * mem))
    o["predicted_mem"] = 1.0 / (ip / ip.groupby(o["race"]).transform("sum"))
    path = f"{OUT}/oos_{tag}.csv"
    o.drop(columns=["race"]).to_csv(path, index=False)
    d = cb.load(path, DB, None, until=HOLDOUT)
    w = rb.whole_races(d, field=d.groupby("race")["field"].first())
    twice = w.duplicated(KEY, keep=False).groupby(w["race"]).transform("any")
    w = w[~twice].sort_values(["race_date", "race", "horse_name"], kind="stable").reset_index(drop=True)
    w["month"] = w["race_date"].astype(str).str[:7]
    say(f"{tag}: {src}; {n0:,} rows, {len(o):,} priced and unique, {len(d):,} with a morning WAP and a BSP, whole races "
        f"{w['race'].nunique():,} ({len(w):,} runners), {w['race_date'].min()} to {w['race_date'].max()}")
    return w


RR = ["id", "race_date", "track", "race_time", "horse_name", "race_name", "race_type", "race_code", "race_class",
      "horse_age", "official_rating", "jockeys_claim", "trainer", "jockey_name", "headgear", "placing_numerical",
      "dist_furlongs", "pounds", "stall", "bfsp"]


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
    top = [c for c in a["feature"] if c in served][:N_TOP]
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


def shape(w: pd.DataFrame, price: str) -> pd.DataFrame:
    """The two prices and the race's shape: G0's inputs (no volume)."""
    r = w["race"]
    x = pd.DataFrame(index=w.index)
    im, io = 1 / w["morningwap"], 1 / w[price]
    x["lm"] = np.log(im / im.groupby(r).transform("sum"))
    x["lf"] = np.log(io / io.groupby(r).transform("sum"))
    x["gap"] = x["lf"] - x["lm"]
    x["n"] = r.groupby(r).transform("size")
    x["over"] = im.groupby(r).transform("sum")
    x["rk_m"], x["rk_f"] = x["lm"].groupby(r).rank(ascending=False), x["lf"].groupby(r).rank(ascending=False)
    x["fav_m"], x["fav_f"] = x["lm"].groupby(r).transform("max"), x["lf"].groupby(r).transform("max")
    x["disagree"] = x["gap"].abs().groupby(r).transform("mean")
    x["gap_fav"] = x["gap"].where(x["rk_m"] == 1).groupby(r).transform("max")
    return x


# ------------------------------------------------------------------------------------------------ the models
def fit_logit(inp, w, tr):
    i = np.flatnonzero(tr)
    return rb.fit_closing_model(inp.iloc[i], w["bsp"].to_numpy()[i], rb.race_codes(w["race"].to_numpy()[i]))


def linear_score(m, inp):
    return m.design(inp) @ m.beta


def trees(X, off, q, g, rounds, valid=None):
    """LightGBM from the offset by race cross-entropy. ``valid`` = (X, off, q, g): returns the best number of trees by the
    validation months' cross-entropy, 0 among them; else the fitted booster."""
    import lightgbm as lgb

    def obj(score, data):
        p = np.exp(rb.group_log_softmax(off + score, g))
        return p - q, np.maximum(p * (1 - p), 1e-6)

    ds = lgb.Dataset(X, label=q, free_raw_data=False)
    b = lgb.train({**PARAMS, "objective": obj}, ds, num_boost_round=rounds)
    if valid is None:
        return b
    Xv, ov, qv, gv = valid
    ce = {}
    for k in range(0, rounds + 1, STEP):
        s = b.predict(Xv, num_iteration=k, raw_score=True) if k else 0.0
        ce[k] = -float(np.sum(qv * rb.group_log_softmax(ov + s, gv))) / (gv.max() + 1)
    return min(ce, key=ce.get)


def codes(w, i):
    return rb.race_codes(w["race"].to_numpy()[i])


def run(w: pd.DataFrame, arms: dict, score_to: str | None, tag: str):
    """arms: {name: (price column, feature frame or None)}. Adds lq_<name> and book_<name> to the scored months' rows."""
    q = rb.normalise_within(1 / w["bsp"].to_numpy(float), rb.race_codes(w["race"]))
    months, scored, ntrees, imp = sorted(w["month"].unique()), [], {}, {}
    mo = w["month"].to_numpy()
    inputs = {p: rb.closing_inputs(w.assign(morning_vol=0.0), model_col=p) for p in {a[0] for a in arms.values()}}
    for k, m in enumerate(months):
        if k < MIN_MONTHS or (score_to and m >= score_to[:7]):
            continue
        tr, te = mo < m, mo == m
        if w.loc[tr, "race"].nunique() < WARM_RACES:
            continue
        inner = mo < months[k - 2]
        block = w.loc[te].copy()
        for name, (price, X) in arms.items():
            inp = inputs[price]
            ite, itr = np.flatnonzero(te), np.flatnonzero(tr)
            lin = fit_logit(inp, w, tr)
            u = linear_score(lin, inp.iloc[ite])
            if X is not None:
                iin, iva = np.flatnonzero(inner), np.flatnonzero(tr & ~inner)
                l0 = fit_logit(inp, w, inner)
                n = trees(X.iloc[iin], linear_score(l0, inp.iloc[iin]), q[iin], codes(w, iin), MAX_TREES,
                          (X.iloc[iva], linear_score(l0, inp.iloc[iva]), q[iva], codes(w, iva)))
                ntrees.setdefault(name, {})[m] = n
                if n:
                    b = trees(X.iloc[itr], linear_score(lin, inp.iloc[itr]), q[itr], codes(w, itr), n)
                    u = u + b.predict(X.iloc[ite], raw_score=True)
                    s = pd.Series(b.feature_importance("gain"), index=X.columns)
                    imp[name] = imp.get(name, 0) + s / s.sum()
            block["lq_" + name] = rb.group_log_softmax(u, codes(w, ite))
            block["book_" + name] = lin.book
        scored.append(block)
        say(f"{tag} {m}: {block['race'].nunique():,} races; trees " + str({a: v.get(m) for a, v in ntrees.items()}))
    s = pd.concat(scored)
    s["q"] = q[s.index]
    return s, ntrees, imp


def served_lq(s):
    m = rb.load_closing_model("data/models/closing_model_novol.json")
    return np.log(m.predict(rb.closing_inputs(s.assign(morning_vol=0.0)), rb.race_codes(s["race"]))), m.book


# ------------------------------------------------------------------------------------------------ the readings
def boot(x, n=4000):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.quantile(b, .05), np.quantile(b, .95)


def ratio_boot(num, den, n=4000):
    num, den = np.asarray(num, float), np.asarray(den, float)
    i = rng.integers(0, len(num), (n, len(num)))
    b = num[i].sum(1) / den[i].sum(1)
    return num.sum() / den.sum(), np.quantile(b, .05), np.quantile(b, .95)


def bets(s, name, entry_col, bar=BAR, price="predicted_bfsp", cap=True):
    """The live rule's shape at one entry price. The expected CLV is entry x book x q (no draws; the same for every arm: ev-draws-replay-1224 reads the draws)."""
    e = s[entry_col].to_numpy(float)
    ev = e * s["book_" + name].to_numpy() * np.exp(s["lq_" + name].to_numpy()) - 1
    ok = (ev >= bar) & (e >= s[price].to_numpy()) & (e <= MAX_PRICE) & (s["morning_vol"].fillna(0).to_numpy() >= MIN_VOL)
    b = s.loc[ok, ["race_date", "month", "race", "horse_name", "bsp"]].assign(ev=ev[ok], e=e[ok])
    b["stake"] = np.clip(TO_WIN / (b["e"] - 1), FLOOR, CAP)
    if cap:                                             # the day limit, shared pro rata (the order of entry is not known)
        b["stake"] *= (DAY / b.groupby("race_date")["stake"].transform("sum")).clip(upper=1)
    c = b["e"] / b["bsp"] - 1
    b["net"] = b["stake"] * np.where(c > 0, c * (1 - COMM), c)
    return b


def equal_money(s, name, entry_col, target, price):
    """The arm's bar that stakes the same money as the comparison over the sample, no day limit in either."""
    lo, hi = -0.05, 0.40
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bets(s, name, entry_col, mid, price, False)["stake"].sum() > target else (lo, mid)
    return (lo + hi) / 2


def read(s, arm, base, prices, label):
    days = np.array(sorted(s["race_date"].unique()))
    out = {}
    print(f"\n--- {label}: {arm} less {base}", flush=True)
    ce = lambda a: -(s["q"] * s["lq_" + a]).groupby(s["race"]).sum()  # noqa: E731
    d = (ce(arm) - ce(base)) * 1000
    rd = s.drop_duplicates("race").set_index("race")["race_date"]
    g = d.groupby(rd.reindex(d.index)).agg(["sum", "size"])
    out["ce"] = ratio_boot(g["sum"], g["size"])
    print("race cross-entropy to the BSP book x1000: %+.2f (90%% day %+.2f to %+.2f)" % out["ce"])
    mm = d.groupby(rd.reindex(d.index).str[:7]).mean()
    print("   by month: " + " ".join(f"{k}:{v:+.1f}" for k, v in mm.items()) + f"; below zero in {(mm < 0).sum()} of {len(mm)}")
    lb = np.log(s["q"])
    ae = (s["lq_" + arm] - lb).abs() - (s["lq_" + base] - lb).abs()
    g = ae.groupby(s["race_date"]).agg(["sum", "size"])
    print("mean |log share error|: %+.4f (%+.4f to %+.4f)" % ratio_boot(g["sum"], g["size"]))
    for lo, hi in ((1, 4), (4, 8), (8, 16), (16, 32), (32, 1001)):
        z = s["morningwap"].between(lo, hi, inclusive="left")
        kl = (s["q"] * (s["lq_" + base] - s["lq_" + arm]))[z].sum() / s["race"].nunique() * 1000
        print(f"   morning {lo}-{hi}: error {ae[z].mean():+.4f} on {int(z.sum()):,}; its part of the cross-entropy {kl:+.2f}")
    for col, lab in (("tick", "one tick worse than the WAP (the reading)"), ("morningwap", "at the WAP")):
        x, y = bets(s, arm, col, price=prices[arm]), bets(s, base, col, price=prices[base])
        dx = (x.groupby("race_date")["net"].sum().reindex(days, fill_value=0)
              - y.groupby("race_date")["net"].sum().reindex(days, fill_value=0))
        r = boot(dx)
        for nm, z in ((arm, x), (base, y)):
            t = z["stake"].sum()
            print(f"   {lab} {nm:4s}: {len(z):,} bets, GBP{t / len(days):,.0f} a day, net CLV {100 * z['net'].sum() / max(t, 1):+.2f}% "
                  f"(expected {100 * (z['ev'] * z['stake']).sum() / max(t, 1):+.2f}%), GBP{z['net'].sum() / len(days):+.2f} a day")
        last5 = dx[[k[:7] in sorted(s["month"].unique())[-5:] for k in dx.index]]
        y = bets(s, base, col, price=prices[base], cap=False)
        bar = equal_money(s, arm, col, y["stake"].sum(), prices[arm])
        e = bets(s, arm, col, bar, prices[arm], cap=False)
        de = (e.groupby("race_date")["net"].sum().reindex(days, fill_value=0)
              - y.groupby("race_date")["net"].sum().reindex(days, fill_value=0))
        re = boot(de)
        print(f"   difference GBP{r[0]:+.2f} a day (90% {r[1]:+.2f} to {r[2]:+.2f}), last five months {last5.mean():+.2f}; at equal "
              f"money (bar {100 * bar:.1f}%) {re[0]:+.2f} ({re[1]:+.2f} to {re[2]:+.2f}); {len(days)} days", flush=True)
        out[col] = dict(diff=r, last5=float(last5.mean()), equal=re, series=dx.to_numpy())
    return out


def tests(w):
    """Hard checks before anything is believed."""
    assert (w["race_date"].astype(str) < HOLDOUT).all()
    assert not w.duplicated(KEY).any()
    s = w.groupby("race").size()
    assert (s >= 3).all()


# the features in a process of their own, handed over as a parquet: with the samples beside them the runner died of
# memory at 52 minutes (run 51552779804, 24 Dec), nothing read
MATRIX = os.path.abspath(f"{OUT}/top.parquet")
if sys.argv[1:2] == ["matrix"]:
    M, top = matrix_top(sys.argv[2])
    M.to_parquet(MATRIX, index=False)
    raise SystemExit(0)
head("1. data")
if not os.environ.get("SS_MATRIX"):
    done = subprocess.run([sys.executable, __file__, "matrix", "2023-09-30"], capture_output=True, text=True)
    print(done.stdout[-3000:], flush=True)
    if done.returncode == 0:
        os.environ["SS_MATRIX"] = MATRIX
    else:
        say(f"!! the feature process failed ({done.returncode}): {done.stderr[-2000:]}")
SA = load_sample(A[1], A[2], "A")
try:
    SB = load_sample(B[1], B[2], "B")
except data_a.NoData as exc:
    say(f"sample B: {exc}")
    SB = None
F = facts()
fact_cols = [c for c in F.columns if c not in KEY]
try:
    if os.environ.get("SS_MATRIX"):                      # a parquet of KEY + features, for a plumbing run only
        M = pd.read_parquet(os.environ["SS_MATRIX"])
        top = [c for c in M.columns if c not in KEY]
    else:
        raise RuntimeError("no features were made")
except Exception:  # noqa: BLE001
    say(f"!! no matrix: G2 cannot be read, so the primary cannot either\n{traceback.format_exc()}")
    M, top = None, []

results = {}
for w, (tag, _, _, to) in ((SA, A), (SB, B)):
    if w is None:
        continue
    head(f"2. sample {tag}" + (f", scored before {to}" if to else ""))
    tests(w)
    n = len(w)
    w = w.merge(F, on=KEY, how="left", suffixes=("", "_f"), validate="one_to_one")
    if M is not None:
        w = w.merge(M, on=KEY, how="left", suffixes=("", "_m"), validate="one_to_one")
    assert len(w) == n
    miss = float(w["runs_held"].isna().mean())
    say(f"facts missing on {miss:.4f} of runners" + (f"; matrix missing on {w[top].isna().all(axis=1).mean():.4f}" if top else ""))
    w["tick"] = [tick_down(p * 0.9999) for p in w["morningwap"]]
    fx = w[[c + "_f" if c + "_f" in w.columns else c for c in fact_cols]].astype(float)
    tx = w[[c + "_m" if c + "_m" in w.columns else c for c in top]].astype(float) if top else None
    s0, s0m = shape(w, "predicted_bfsp"), shape(w, "predicted_mem")
    arms = {"L2": ("predicted_bfsp", None), "G0": ("predicted_bfsp", s0), "G1": ("predicted_bfsp", pd.concat([s0, fx], axis=1)),
            "L2m": ("predicted_mem", None)}
    if tx is not None:
        arms["G2"] = ("predicted_bfsp", pd.concat([s0, fx, tx], axis=1))
        arms["G2m"] = ("predicted_mem", pd.concat([s0m, fx, tx], axis=1))
    prices = {a: v[0] for a, v in arms.items()}
    s, ntrees, imp = run(w, arms, to, tag)
    s["lq_served"], s["book_served"] = served_lq(s)
    prices["served"] = "predicted_bfsp"
    for a, v in imp.items():
        say(f"{a} gain share: " + ", ".join(f"{k} {x:.3f}" for k, x in (v / v.sum()).sort_values(ascending=False).head(20).items()))
    pairs = [("G2", "L2"), ("G1", "L2"), ("G0", "L2"), ("G2", "G1"), ("L2m", "L2"), ("G2m", "L2m"), ("L2", "served")]
    for a, b in pairs:
        if a in prices and b in prices:
            results[(tag, a, b)] = read(s, a, b, prices, f"sample {tag}")
    s[[c for c in s.columns if c.startswith("lq_")] + KEY + ["morningwap", "bsp", "predicted_bfsp"]].to_csv(
        f"{OUT}/scored_{tag}.csv.gz", index=False)

head("3. the registered reading: G2 less L2")
r, rep = results.get(("A", "G2", "L2")), results.get(("B", "G2", "L2"))
if r is None or rep is None:
    print("NOT READ: G2 or sample B is missing (see above).")
else:
    t = r["tick"]
    c = {"1 cross-entropy": r["ce"][2] < 0, "2 GBP a day a tick worse": t["diff"][1] > 0,
         "3 last five months and equal money": t["last5"] > 0 and t["equal"][1] > 0, "4 sample B": rep["ce"][0] < 0}
    try:
        from desk import trials
        n_trials = trials.count_trials(trials.parse(trials.LEDGER.read_text())[0])
    except Exception:  # noqa: BLE001
        n_trials = 1000
    dsr = overfit.dsr_check(t["series"], n_trials=n_trials)
    c["5 deflated Sharpe"] = float(dsr.get("dsr") or 0) >= 0.95
    print({k: bool(v) for k, v in c.items()}, "deflated Sharpe of the daily difference", dsr.get("dsr"), f"({n_trials:,} trials)")
    print("VERDICT:", "PASS (a fit on the recorded books and a forward test after 1 Mar 2027; no live change)" if all(c.values())
          else "FAIL" + (": all but the deflated Sharpe" if all(v for k, v in c.items() if k[0] != "5") else ""))
say("done")

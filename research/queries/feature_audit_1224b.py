"""feature-audit-1224 (read-only, descriptive; no model fitted): every served feature measured on real data.

The owner, 24 Dec 2026: "Review every single feature - calculation, data. Can we improve the statistical robustness of
that feature? Can we combine features?" For each of the served model's features (data/models/bfsp_model_meta.json), on
the matrix as the served model was trained (ASHCROFT_FEATURE_FIXES=1130, the served blocks built as training builds
them), race dates 2021-01-01 to 2026-03-27 only (the locked holdout, from 2026-03-28, is dropped before anything is
computed):

    data          missing by race code, distinct values, share at the mode, tail stretch, share of races it is constant in
    signal        within-race rank correlation with race-centred pounds beaten (lbsc, the owner's rule of 18 Nov), and
                  beside it the normalised finishing position and the BSP; lbsc by year and by race code
    reliability   the slope on lbsc by the horse's, jockey's and trainer's earlier runs (few against many): a rate that is
                  not shrunk has a flatter slope where runs are few
    left over     the race-clustered t of the feature against log(BSP / our out-of-sample price) (gate_fxhm, run
                  50990998426, 28 Dec 2024 on): signal the served blend leaves; and against lbsc beyond the BSP: what
                  the closing market leaves
    redundancy    the nearest other served feature by rank correlation, the number above 0.95, the cluster at 0.95
    use           split gain share in each of the three served members (in-sample, descriptive)

Writes out/feature_audit_1224.csv (one row a feature) and prints family summaries and flags. No rule is tested.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
FROM, HOLDOUT, DB, START = "2021-01-01", "2026-03-28", "horse_racing.db", "2018-01-01"
OUT = "out/feature_audit_1224.csv"
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 400)
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


from model import bfsp_features, blocks, feature_cache  # noqa: E402
from model.form_windows import run_measures  # noqa: E402

meta = json.load(open("data/models/bfsp_model_meta.json"))
served, served_blocks = list(meta["feature_cols"]), list(meta["drop_in_blocks"])
family = {}
for name in served_blocks:
    for c in blocks.load(name).FEATURES:
        family.setdefault(c, f"block:{name}")
lists = [(k, v) for k, v in vars(bfsp_features).items()
         if k.endswith("_FEATURES") and isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v)]
for k, v in sorted(lists, key=lambda kv: len(kv[1])):
    for c in v:
        family.setdefault(c, k.replace("_FEATURES", "").lower())
fam = {c: family.get(c, "other") for c in served}
say(f"served: {len(served)} features, {len(served_blocks)} blocks, {len(set(fam.values()))} families")

# Three small processes, not one: the first run (51540960587, 24 Dec) held the matrix and every block at once and the
# runner died of memory after an hour. matrix -> the cached parquet; blocks -> the block features and outcomes of the
# rows kept, on the columns the blocks read alone; stats (this one) reads forty features at a time.
STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"
WORK = os.environ.get("FA_WORK", ".fa_work")
key_cols = ["race_date", "race_time", "track", "horse_name"]
CACHE = feature_cache._paths(".feature_cache", feature_cache.cache_key(DB, START))[0]


def stage_blocks():
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(CACHE).schema_arrow.names)
    reads = blocks.reads_of(served_blocks)
    want = [c for c in dict.fromkeys(key_cols + ["raceid", "race_type", "surface_type", "going_description", "bfsp", "LB", "RSR",
                                                 "total_dst_bt", "placing_numerical", "dist_furlongs", "official_rating",
                                                 "number_of_runners"] + sorted(reads)) if c in have]
    mat = feature_cache._read_parquet(CACHE, columns=want)
    d = pd.to_datetime(mat["race_date"])
    n0 = len(mat)
    mat = mat.loc[d < pd.Timestamp(HOLDOUT)].reset_index(drop=True)
    say(f"matrix: {n0:,} rows; dropped unread at the locked holdout (>= {HOLDOUT}) {n0 - len(mat):,}; kept {len(mat):,}; {len(want)} columns read")
    feature_cache.release_memory()
    M = run_measures(mat)
    out = mat[[c for c in key_cols + ["race_type", "surface_type", "going_description", "bfsp"] if c in mat.columns]].copy()
    out["lbsc_"], out["nfp_"] = M["lbsc"], M["nfp"]
    del M
    mat, added = blocks.attach(mat, served_blocks, single_unless=reads)
    say(f"blocks built: {len(added)} features")
    keep = (pd.to_datetime(mat["race_date"]) >= pd.Timestamp(FROM)).to_numpy()
    out.loc[keep].to_parquet(f"{WORK}/keys.parquet", index=False)
    own = [c for c in served if c in set(added)]
    names = [own[k:k + 60] for k in range(0, len(own), 60)]
    for k, cs in enumerate(names):
        pd.DataFrame({c: pd.to_numeric(mat[c], errors="coerce").to_numpy(np.float32)[keep] for c in cs}).to_parquet(f"{WORK}/b{k}.parquet", index=False)
        for c in cs:
            del mat[c]
    json.dump(names, open(f"{WORK}/blocks.json", "w"))
    say("block features written")


if STAGE == "blocks":
    stage_blocks()
    raise SystemExit(0)
os.makedirs(WORK, exist_ok=True)
if STAGE == "all":
    import subprocess
    if not CACHE.exists():
        r = subprocess.run([sys.executable, "evaluate_oos.py", "--db", DB, "--start-date", START, "--feature-cache",
                            ".feature_cache", "--build-cache-only"], capture_output=True, text=True)
        say("matrix built" if CACHE.exists() else f"no matrix: {r.stderr[-1500:]}")
    r = subprocess.run([sys.executable, __file__, "blocks"], capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.returncode:
        say(f"the blocks stage failed ({r.returncode}): {r.stderr[-3000:]}")
        raise SystemExit(1)

import pyarrow.parquet as pq  # noqa: E402

K = pd.read_parquet(f"{WORK}/keys.parquet")
K["race_date"] = pd.to_datetime(K["race_date"]).dt.strftime("%Y-%m-%d")
groups = json.load(open(f"{WORK}/blocks.json"))
in_block = {c: k for k, cs in enumerate(groups) for c in cs}
pf = pq.ParquetFile(CACHE)
allday = pd.to_datetime(pf.read(columns=["race_date"]).to_pandas()["race_date"])
rowmask = ((allday >= pd.Timestamp(FROM)) & (allday < pd.Timestamp(HOLDOUT))).to_numpy()
assert rowmask.sum() == len(K), (int(rowmask.sum()), len(K))
engine = [c for c in served if c not in in_block and c in pf.schema_arrow.names]
absent = [c for c in served if c not in in_block and c not in engine]
say(f"{len(in_block)} block features, {len(engine)} engine features, absent {absent[:10]}")


def engine_cols(cs):
    t = pf.read(columns=cs).to_pandas()
    return {c: pd.to_numeric(t[c], errors="coerce").to_numpy(np.float32)[rowmask] for c in cs}


def feature_stream():
    for k, cs in enumerate(groups):
        t = pd.read_parquet(f"{WORK}/b{k}.parquet")
        yield from ((c, t[c].to_numpy()) for c in cs)
    for k in range(0, len(engine), 40):
        t = engine_cols(engine[k:k + 40])
        yield from t.items()


bsp = pd.to_numeric(K["bfsp"], errors="coerce").to_numpy(float)
lbsc, nfp = K["lbsc_"].to_numpy(float), K["nfp_"].to_numpy(float)
cn = [c for c in ("preracehorsecareerRuns", "preracejockeycareerRuns", "preracetrainercareerRuns") if c in engine]
cnt_ = engine_cols(cn)
runs_h, runs_j, runs_t = (cnt_[c].astype(float) if c in cnt_ else np.full(len(K), np.nan)
                          for c in ("preracehorsecareerRuns", "preracejockeycareerRuns", "preracetrainercareerRuns"))
say("counters:", cn)
X = {c: None for c in list(in_block) + engine}
n = len(K)
race = pd.factorize(K["race_date"] + "|" + K["track"].astype(str) + "|" + K["race_time"].astype(str))[0].astype(np.int64)
R = race.max() + 1
year = K["race_date"].str[:4].astype(int).to_numpy()
from research import surface as srf  # noqa: E402
rt = K["race_type"].astype(str).str.lower()
code = np.select([rt.str.contains("chase"), rt.str.contains("hurdle"), rt.str.contains("nh flat|nhf|bumper|national hunt flat")],
                 ["chase", "hurdle", "nhflat"], "flat")
aw = srf.classify(K).eq("aw").to_numpy()
code = np.where((code == "flat") & aw, "aw", np.where(code == "flat", "turf", code))
say(f"rows {n:,}, races {R:,}; years {dict(zip(*np.unique(year, return_counts=True)))}; codes {dict(zip(*np.unique(code, return_counts=True)))}")

# ---- the outcomes, race-centred
nr = np.bincount(race, minlength=R)


def centre(v):
    ok = np.isfinite(v)
    s = np.bincount(race[ok], v[ok], minlength=R)
    m = np.bincount(race[ok], minlength=R)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v - (s / m)[race]


lbsc = np.clip(centre(lbsc), -40, 40)
nfpc = centre(nfp)
lb = np.where(bsp > 1, np.log(np.where(bsp > 1, bsp, np.nan)), np.nan)
strength = -centre(lb)                                             # above zero: shorter than the race's average
# pounds beyond the closing price: lbsc less its mean at that relative price (40 bins of strength, by field-size half)
big = nr[race] >= 9
beyond = np.full(n, np.nan)
for half in (False, True):
    ok = np.isfinite(lbsc) & np.isfinite(strength) & (big == half)
    q = pd.qcut(strength[ok], 40, labels=False, duplicates="drop")
    beyond[ok] = lbsc[ok] - pd.Series(lbsc[ok]).groupby(q).transform("mean").to_numpy()
beyond = centre(beyond)

# ---- our out-of-sample price
from research.strat100 import data_a  # noqa: E402

left = np.full(n, np.nan)
try:
    oos, src = data_a._oos_frame("oos_gate_fxhm.csv", [(50990998426, "research-iter135-fx-hrb-machine")], {})
    oos["race_date"] = oos["race_date"].astype(str).str[:10]
    assert (oos["race_date"] < HOLDOUT).all()
    oos["left"] = np.log(pd.to_numeric(oos["bfsp"], errors="coerce") / pd.to_numeric(oos["predicted_bfsp"], errors="coerce"))
    j = K[key_cols].merge(oos[key_cols + ["left"]].drop_duplicates(key_cols), on=key_cols, how="left")
    left = j["left"].to_numpy(float)
    say(f"our price: {src}; joined {np.isfinite(left).sum():,} of {len(oos):,} rows")
except Exception as exc:  # noqa: BLE001
    say(f"no data found: our out-of-sample price ({type(exc).__name__}: {exc})")
leftc = centre(left)

yrs = sorted(np.unique(year))
codes = ["turf", "aw", "hurdle", "chase", "nhflat"]


def corr_by(xc, y, grp, k):
    ok = np.isfinite(xc) & np.isfinite(y)
    g, a, b = grp[ok], xc[ok], y[ok]
    sxy, sxx, syy = (np.bincount(g, v, minlength=k) for v in (a * b, a * a, b * b))
    m = np.bincount(g, minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sxy / np.sqrt(sxx * syy)
        slope = sxy / sxx
    r[m < 500] = np.nan
    slope[m < 500] = np.nan
    return r, slope


def t_race(xc, y):
    ok = np.isfinite(xc) & np.isfinite(y)
    if ok.sum() < 2000:
        return np.nan, np.nan
    g, a, b = race[ok], xc[ok], y[ok]
    s = np.bincount(g, a * b, minlength=R)
    s = s[np.bincount(g, minlength=R) > 0]
    r = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
    return r, float(s.sum() / np.sqrt((s * s).sum() + 1e-12))


zero = np.zeros(n, dtype=np.int64)
ycode = year - yrs[0]
ccode = np.array([codes.index(c) for c in code])


def bands(v, edges):
    return np.where(np.isfinite(v), np.digitize(v, edges), len(edges) + 1).astype(np.int64)


bh = bands(runs_h, [1, 4, 11])                                     # 0 | 1-3 | 4-10 | 11+
qj = np.nanquantile(runs_j, [0.1, 0.4]) if np.isfinite(runs_j).any() else [1, 2]
qt = np.nanquantile(runs_t, [0.1, 0.4]) if np.isfinite(runs_t).any() else [1, 2]
bj, bt = bands(runs_j, list(qj)), bands(runs_t, list(qt))
say(f"jockey run cuts {np.round(qj)}, trainer run cuts {np.round(qt)}")

gains = {}
try:
    import lzma

    import lightgbm as lgb
    for tag, path in (("main", "data/models"), ("dml", "data/models/members/dml"), ("rx", "data/models/members/rx")):
        bst = lgb.Booster(model_str=lzma.open(f"{path}/bfsp_model.lgb.xz", "rt").read())
        s = pd.Series(bst.feature_importance("gain"), index=bst.feature_name())
        sp = pd.Series(bst.feature_importance("split"), index=bst.feature_name())
        if set(s.index) != set(served):                            # names cleaned on the way in: take the order
            s.index = sp.index = json.load(open(f"{path}/bfsp_model_meta.json"))["feature_cols"]
        gains[tag], gains[f"{tag}_splits"] = s / s.sum(), sp
        del bst
        say(f"gain read: {tag}")
except Exception as exc:  # noqa: BLE001
    say(f"gain not read ({type(exc).__name__}: {exc})")

rng = np.random.default_rng(7)
samp_races = rng.choice(R, size=min(R, 9000), replace=False)
smask = np.isin(race, samp_races)
S = np.full((int(smask.sum()), len(X)), 0.0, dtype=np.float32)
rows = []
for i, (c, v) in enumerate(feature_stream()):
    v = v.astype(float)
    ok = np.isfinite(v)
    row = {"feature": c, "family": fam[c]}
    for t in ("main", "dml", "rx"):
        if t in gains:
            row[f"gain_{t}"] = float(gains[t].get(c, 0.0))
    row["splits_main"] = float(gains["main_splits"].get(c, 0)) if "main_splits" in gains else np.nan
    row["missing"] = 1 - ok.mean()
    for k, cd in enumerate(codes):
        m = ccode == k
        row[f"missing_{cd}"] = 1 - ok[m].mean() if m.any() else np.nan
    if ok.sum() < 2000:
        rows.append(row)
        continue
    vo = v[ok]
    u, cnt = np.unique(vo, return_counts=True)
    p = np.quantile(vo, [0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999])
    iqr = max(p[4] - p[2], 1e-9)
    row.update(distinct=len(u), mode=float(u[cnt.argmax()]), mode_share=float(cnt.max() / len(vo)), zero_share=float((vo == 0).mean()),
               p001=p[0], p01=p[1], p50=p[3], p99=p[5], p999=p[6], tail=float(max(p[6] - p[3], p[3] - p[0]) / iqr) if iqr > 1e-8 else np.nan)
    r = np.full(n, np.nan)
    r[ok] = (pd.Series(vo).rank(method="average").to_numpy() - 0.5) / len(vo) - 0.5
    S[:, i] = np.nan_to_num(r[smask], nan=0.0)
    rc = centre(r)
    hi = np.full(R, -np.inf)
    lo = np.full(R, np.inf)
    np.maximum.at(hi, race[ok], vo)
    np.minimum.at(lo, race[ok], vo)
    has = np.isfinite(hi)
    row["constant_races"] = float((hi[has] == lo[has]).mean())
    flat = row["constant_races"] > 0.98
    row["r_lbsc"], row["t_lbsc"] = t_race(rc, lbsc)
    row["r_nfp"], _ = t_race(rc, nfpc)
    row["r_bsp"], _ = t_race(rc, strength)
    ry, _ = corr_by(rc, lbsc, ycode, len(yrs))
    row.update({f"r_{y}": ry[k] for k, y in enumerate(yrs)})
    ryb, _ = corr_by(rc, strength, ycode, len(yrs))
    row["r_bsp_min_year"], row["r_bsp_max_year"] = np.nanmin(ryb) if np.isfinite(ryb).any() else np.nan, np.nanmax(ryb) if np.isfinite(ryb).any() else np.nan
    rcod, _ = corr_by(rc, lbsc, ccode, len(codes))
    row.update({f"r_{cd}": rcod[k] for k, cd in enumerate(codes)})
    for nm, b, k in (("h", bh, 5), ("j", bj, 4), ("t", bt, 4)):
        rb, sl = corr_by(rc, lbsc, b, k)
        row.update({f"slope_{nm}{z}": sl[z] for z in range(k - 1)})
        row.update({f"r_{nm}{z}": rb[z] for z in range(k - 1)})
        _, slb = corr_by(rc, strength, b, k)
        row.update({f"slopebsp_{nm}{z}": slb[z] for z in range(k - 1)})
    row["r_left"], row["t_left"] = t_race(rc, leftc)                # above zero: high values close LONGER than we say
    ro = r - np.nanmean(r[np.isfinite(left)]) if np.isfinite(left).any() else r
    lm = left - np.nanmean(left)
    row["r_left_level"], row["t_left_level"] = t_race(ro, lm)       # not centred: race-level features and level faults
    row["r_beyond"], row["t_beyond"] = t_race(rc, beyond)           # pounds the BSP misses
    okl = ok & np.isfinite(left)
    if okl.sum() > 5000 and row["distinct"] > 5:
        q = pd.qcut(v[okl], 10, labels=False, duplicates="drop")
        g = pd.Series(lm[okl]).groupby(q).mean()
        row["left_by_decile"] = " ".join(f"{x:+.3f}" for x in g)
        g2 = pd.Series(lbsc[okl]).groupby(q).mean()
        row["lbsc_by_decile"] = " ".join(f"{x:+.2f}" for x in g2)
    nm_miss = ~ok & np.isfinite(left)
    row["left_when_missing"] = float(np.mean(lm[nm_miss])) if nm_miss.sum() > 200 else np.nan
    row["race_level"] = flat
    rows.append(row)
    if (i + 1) % 150 == 0:
        say(f"{i + 1} of {len(X)} measured")

a = pd.DataFrame(rows)
say("redundancy")
S -= S.mean(0)
sd = S.std(0)
S /= np.where(sd > 0, sd, 1)
C = (S.T @ S) / len(S)
np.fill_diagonal(C, 0)
names = list(X)
near = np.abs(C).argmax(1)
red = pd.DataFrame({"feature": names, "nearest": [names[k] for k in near], "rho_nearest": C[np.arange(len(names)), near],
                    "n_over_95": (np.abs(C) > 0.95).sum(1), "n_over_80": (np.abs(C) > 0.80).sum(1)})
try:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    D = 1 - np.abs(C)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(np.clip((D + D.T) / 2, 0, None), checks=False), "average")
    red["cluster_95"], red["cluster_80"] = fcluster(Z, 0.05, "distance"), fcluster(Z, 0.20, "distance")
    say(f"clusters: {red.cluster_95.nunique()} at |rho| 0.95, {red.cluster_80.nunique()} at 0.80, of {len(red)} features")
    ev = np.linalg.eigvalsh(C + np.eye(len(C)))[::-1]
    say("principal components for 80/90/95/99% of the rank variance: "
        + str([int(np.searchsorted(np.cumsum(ev) / ev.sum(), t) + 1) for t in (0.8, 0.9, 0.95, 0.99)]))
except Exception as exc:  # noqa: BLE001
    say(f"clusters not made ({type(exc).__name__}: {exc})")
a = a.merge(red, on="feature", how="left")
yc = [f"r_{y}" for y in yrs]
a["years_same_sign"] = (np.sign(a[yc]).eq(np.sign(a["r_lbsc"]), axis=0)).sum(axis=1)
os.makedirs("out", exist_ok=True)
a.to_csv(OUT, index=False, float_format="%.5g")
say(f"written {OUT}: {len(a)} features")

g = a.groupby("family").agg(n=("feature", "size"), gain_main=("gain_main", "sum"), gain_rx=("gain_rx", "sum"), missing=("missing", "mean"),
                            best_r_lbsc=("r_lbsc", lambda s: s.abs().max()), best_r_bsp=("r_bsp", lambda s: s.abs().max()),
                            max_t_left=("t_left", lambda s: s.abs().max()), max_t_level=("t_left_level", lambda s: s.abs().max()),
                            max_t_beyond=("t_beyond", lambda s: s.abs().max()), clusters95=("cluster_95", "nunique"))
say("\n== families\n" + g.sort_values("gain_main", ascending=False).round(4).to_string())
show = ["feature", "family", "gain_main", "r_lbsc", "r_bsp", "r_left", "t_left", "t_left_level", "r_beyond", "t_beyond", "left_by_decile"]
for t in ("t_left", "t_left_level", "t_beyond"):
    s = a.reindex(a[t].abs().sort_values(ascending=False).index)
    say(f"\n== the 40 largest |{t}| (of {a[t].notna().sum()}; under no signal the largest is about 3.3)\n"
        + s[show].head(40).round(4).to_string(index=False))
    z = a[t].dropna()
    say(f"   |t| over 2: {(z.abs() > 2).mean():.1%} (4.6% expected by chance); over 4: {(z.abs() > 4).sum()}")
say(f"\n== flags: |rho| >= 0.999 with another {int((a.rho_nearest.abs() >= 0.999).sum())}; >= 0.95 {int((a.rho_nearest.abs() >= 0.95).sum())}; "
    f"gain under 1e-5 in all three members {int(((a[['gain_main', 'gain_dml', 'gain_rx']] < 1e-5).all(axis=1)).sum())}; "
    f"missing over 50% {int((a.missing > 0.5).sum())}; sign differs in a year {int((a.years_same_sign < len(yrs)).sum())}")
say("done")

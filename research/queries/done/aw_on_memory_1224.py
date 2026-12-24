"""aw-on-memory-1224 (ledger, registered before its run; read-only): aw_confirm_1222.py unchanged except its price: folds
1-4 carry the miss memory layer (the walk-forward prices of memory-layer-1224, run 51552774592, dev_layer.csv), fold 0
the served blend. Does the served all-weather correction still bring the price closer once the memory is in? The reading
is aw-confirm-1207's: error at least 0.0007 lower, the race and the fold intervals below zero, Brier skill and
concordance not resolved worse. If it fails, the memory would be served without the correction or with a refit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"      # as the new model is served
FILE = "oos_gate_fxhm.csv"
from model import price_level as pl  # noqa: E402
from research.aw_features import HOLDOUT_FROM, KEY, build  # noqa: E402

PASS_DELTA = -0.0007
OUT = "out/aw_on_memory_1224"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


os.makedirs(OUT, exist_ok=True)
head("0. the history frame and the out-of-sample prices")
h, INTENT = build(say=say)
from research.strat100 import data_a  # noqa: E402

try:
    oos, src = data_a._oos_frame(FILE, [(50990998426, "research-iter135")], {})
except data_a.NoData as exc:
    say(str(exc))
    raise SystemExit(0)
oos["race_date"] = oos["race_date"].astype(str).str[:10]
import io  # noqa: E402

layer = None
for _, zf in data_a._artifact_zips(51552774592, "research-query", {}):
    for n in zf.namelist():
        if n.endswith("memory_layer_1224/dev_layer.csv"):
            layer = pd.read_csv(io.BytesIO(zf.read(n)), usecols=KEY + ["predicted_bfsp"])
if layer is None:
    say("no data found: dev_layer.csv of run 51552774592")
    raise SystemExit(0)
layer["race_date"] = layer["race_date"].astype(str).str[:10]
assert (layer["race_date"] < HOLDOUT_FROM).all()
oos = oos.merge(layer.rename(columns={"predicted_bfsp": "with_memory"}).drop_duplicates(KEY), on=KEY, how="left")
say(f"prices with the memory on {int(oos['with_memory'].notna().sum()):,} of {len(oos):,} rows")
oos["predicted_bfsp"] = oos["with_memory"].fillna(pd.to_numeric(oos["predicted_bfsp"], errors="coerce"))
assert (oos["race_date"] < HOLDOUT_FROM).all()
for c in ("predicted_bfsp", "bfsp", "fold_idx", "won"):
    if c not in oos.columns:
        say(f"no data found: the file has no {c} column")
        raise SystemExit(0)
    oos[c] = pd.to_numeric(oos[c], errors="coerce")
n0 = len(oos)
d = oos[(oos["predicted_bfsp"] > 1) & (oos["bfsp"] > 1) & oos["fold_idx"].notna()].copy().reset_index(drop=True)
d["fold_idx"] = d["fold_idx"].astype(int)
say(f"{src}: rows {n0:,}; kept {len(d):,} (both prices above 1 and a fold); duplicate keys "
    f"{int(d.duplicated(KEY).sum())}")
feat = ["code", "trk", "class", "kind", "last surface", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders",
        "lead_rank", "aw_before", "dsl", "official_rating", "month", "dist_furlongs"] + INTENT
hh = h[KEY + [c for c in feat if c in h.columns]].drop_duplicates(KEY)
d = d.drop(columns=[c for c in feat if c in d.columns]).merge(hh, on=KEY, how="left")
say(f"joined to a history row: {int(d['code'].notna().sum()):,} of {len(d):,}; by code: "
    f"{d['code'].value_counts(dropna=False).to_dict()}")

head("1. the base: the served price levelled (const), walk-forward by fold")
lv, coef = pl.walk_forward(d, mode="const")
say(coef.round(4).to_string(index=False))
d["levelled"] = lv
d = d[d["levelled"].notna()].copy()
say(f"levelled folds {sorted(d['fold_idx'].unique())}, {len(d):,} runners")

head("2. the all-weather member on the levelled price, walk-forward (fold k on levelled folds before k)")
import lightgbm as lgb  # noqa: E402

NUM = ["lp", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders", "lead_rank", "aw_before", "dsl", "nrun",
       "official_rating", "month", "dist"] + INTENT
CAT = ["trk", "class", "kind", "last surface"]
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)
d["lp"] = np.log(d["levelled"])
d["nrun"] = d.groupby(["race_date", "track", "race_time"])["horse_name"].transform("size")
d["dist"] = pd.to_numeric(d.get("dist_furlongs"), errors="coerce")
d["y"] = np.log(d["bfsp"] / d["levelled"])
for c in CAT:
    d[c] = d[c].astype(str).astype("category")
for c in NUM:
    d[c] = pd.to_numeric(d[c], errors="coerce")
X = NUM + CAT


def member(code):
    s = d[d["code"] == code].copy()
    folds = sorted(s["fold_idx"].unique())
    s["corr"] = np.nan
    for k in folds[1:]:
        tr, te = s[s["fold_idx"] < k], s[s["fold_idx"] == k]
        if len(tr) < 3000 or te.empty:
            say(f"   {code} fold {k}: {len(tr):,} training rows, skipped")
            continue
        mdl = lgb.train(PARAMS, lgb.Dataset(tr[X], tr["y"], categorical_feature=CAT), num_boost_round=300)
        s.loc[te.index, "corr"] = mdl.predict(te[X])
        say(f"   {code} fold {k}: trained on {len(tr):,} runners (folds {int(tr['fold_idx'].min())}-"
            f"{int(tr['fold_idx'].max())}), scored {len(te):,}")
        if k == folds[-1]:
            imp = pd.Series(mdl.feature_importance("gain"), index=X).sort_values(ascending=False)
            say("   last fold's member, gain: " + ", ".join(f"{i} {v:.0f}" for i, v in imp.head(12).items()))
    return s[s["corr"].notna()].copy()


def compare(s, tag):
    keep = KEY + ["bfsp", "fold_idx", "won"]
    b = s[keep].assign(predicted_bfsp=s["levelled"].to_numpy())
    v = s[keep].assign(predicted_bfsp=(s["levelled"] * np.exp(s["corr"])).to_numpy())
    pb, pv = f"{OUT}/{tag}_base.csv", f"{OUT}/{tag}_variant.csv"
    b.to_csv(pb, index=False)
    v.to_csv(pv, index=False)
    r = subprocess.run([sys.executable, "scripts/compare_oos_runs.py", "--base", pb, "--variant", pv,
                        "--json-out", f"{OUT}/{tag}.json"], capture_output=True, text=True)
    say(r.stdout.strip() or r.stderr[-3000:])
    try:
        return json.load(open(f"{OUT}/{tag}.json"))
    except Exception:  # noqa: BLE001
        return None


res = {}
for code in ("aw", "flat"):
    head(f"3{'a' if code == 'aw' else 'b'}. {'THE TEST' if code == 'aw' else 'BESIDE (the control)'}: {code}, "
         f"levelled + member against levelled")
    try:
        s = member(code)
        say(f"   scored: {len(s):,} runners, {s[['race_date', 'track', 'race_time']].drop_duplicates().shape[0]:,} "
            f"races, folds {sorted(s['fold_idx'].unique())}")
        res[code] = compare(s, code)
        s["delta"] = (np.abs(np.log(s["levelled"] * np.exp(s["corr"]) / s["bfsp"]))
                      - np.abs(np.log(s["levelled"] / s["bfsp"])))
        for seg in ("trk", "class"):
            say(f"\n   paired change by {seg}:\n" + s.groupby(seg, observed=True)["delta"].agg(["size", "mean"])
                .round(4).to_string())
    except Exception:  # noqa: BLE001
        say(f"!! {code} failed:\n{traceback.format_exc()}")

head("4. THE REGISTERED READING (aw-confirm-1222)")
j = res.get("aw")
if not j:
    say("no data found: the all-weather comparison did not run")
else:
    dl, (lo, hi) = j["delta"], j["delta_ci"]
    flo, fhi = (j.get("fold_delta_ci") or [np.nan, np.nan])
    c = [dl <= PASS_DELTA, hi < 0, fhi < 0, j["brier_skill_ci"][1] >= 0, j["concordance_ci"][1] >= 0]
    say(f"   paired error {j['err_base']:.4f} -> {j['err_variant']:.4f}, difference {dl:+.4f} (bar {PASS_DELTA}: "
        f"{'yes' if c[0] else 'no'}); race 90% {lo:+.4f} to {hi:+.4f}; fold-clustered {flo:+.4f} to {fhi:+.4f}")
    say(f"   Brier skill {j['brier_skill']:+.5f} ({j['brier_skill_ci'][0]:+.5f} to {j['brier_skill_ci'][1]:+.5f}); "
        f"concordance {j['concordance']:+.5f} ({j['concordance_ci'][0]:+.5f} to {j['concordance_ci'][1]:+.5f})")
    say(f"\n   READING: {'PASS' if all(c) else 'FAIL'}")
    k = res.get("flat")
    if k:
        say(f"   beside (turf flat, the control): difference {k['delta']:+.4f} ({k['delta_ci'][0]:+.4f} to "
            f"{k['delta_ci'][1]:+.4f}); Brier skill {k['brier_skill']:+.5f} ({k['brier_skill_ci'][0]:+.5f} to "
            f"{k['brier_skill_ci'][1]:+.5f})")
say("\ndone")

"""aw-confirm-1207 (ledger, registered before its run): the all-weather correction confirmed against the levelled price.

The owner, 7 Dec 2026: "Confirm the all-weather correction against the bias-corrected price, with Brier skill
checked. If it holds, fit it through the research loop." aw-review-1207 passed its reading (-0.0099 on the
all-weather) against the RAW served price; its top input was the price itself, and the price's known level bias
(price-level-1130: one factor, -0.0052 on every code) is part of that gain, and Brier skill was not read.

BASE     gate_stn's out-of-sample price (iteration 131 run 44715810929, else iteration 130 run 44473514515; the
         holdout dropped unread) levelled by model/price_level.py mode const (one factor), fitted walk-forward: fold k
         on folds before k; fold 0 unlevelled and unscored.
VARIANT  the levelled price times exp(f), f an all-weather correction member: LightGBM L1 regression of
         log(BSP / levelled price) on the inputs of aw-review-1207 (track, class, kind, the last run's surface, the
         levelled log price, draw_pct, p_lead, pred_epf, shape_exp_leaders, lead_rank, all-weather runs before, days
         since, runners, official rating, month, trip, intent flags), the same settings (300 rounds, learning rate
         0.03, 15 leaves, 300 a leaf), fitted walk-forward on all-weather runners of levelled folds before k only;
         the first levelled fold trains it and is unscored.
Scored on the all-weather runners of the folds both arms price, by scripts/compare_oos_runs.py (paired error with
the race-bootstrap and fold-clustered intervals, Brier skill against the market, concordance).

Reading (registered): PASS if the paired mean |log(price / BSP)| falls by at least 0.0007, its race-bootstrap and
fold-clustered 90% intervals are both below zero, and neither Brier skill against the market nor concordance is
resolved worse (each interval's upper end at or above zero; compare_oos_runs.decide). Else FAIL. Beside it,
descriptive: the same member on turf flat (the control), and the paired change by track and class.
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
from model import price_level as pl  # noqa: E402
from research.aw_features import HOLDOUT_FROM, KEY, build  # noqa: E402

PASS_DELTA = -0.0007
OUT = "out/aw_confirm_1207"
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
    oos, src = data_a._oos_frame("oos_gate_stn.csv", [(data_a.OOS_RUN, data_a.OOS_PREFIX),
                                                      (data_a.OOS_RUN_ST, data_a.OOS_PREFIX_ST)], {})
except data_a.NoData as exc:
    say(str(exc))
    raise SystemExit(0)
oos["race_date"] = oos["race_date"].astype(str).str[:10]
assert (oos["race_date"] < HOLDOUT_FROM).all()
for c in ("predicted_bfsp", "bfsp", "fold_idx", "won"):
    if c not in oos.columns:
        say(f"no data found: oos_gate_stn.csv has no {c} column")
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

head("4. THE REGISTERED READING (aw-confirm-1207)")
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

"""aw-member-pace-1207 (ledger, registered before its run): the early-pace forecast as an input to the all-weather
member.

The owner, 7 Dec 2026: "run the pace forecast in the all-weather member test". aw-confirm-1207 PASSED (the member on
the levelled price, -0.0023 on the all-weather); aw-pace-1207 PASSED (who leads early: cross-entropy -0.1490, top
pick 36.1% -> 40.6%) and its clear leaders are priced by the SP already, so its use is as an input to the price.

BASE     the levelled price (model/price_level.py const, walk-forward) x exp(member A): aw-confirm-1207's member,
         unchanged (inputs, settings, seed, folds).
VARIANTS the levelled price x exp(member X), each with member A's inputs plus pace inputs from research/aw_pace.py
         (walk-forward by year: a runner of year Y is forecast by models of years before Y):
           B  the led chance: q_new (normalised in the race), p_new, its rank by q_new, the best q_new of the others
           C  the early position normalised by field size (the owner, 7 Dec: "try a normalised early position / pace
              based on field size"): e_new (forecast rs_epf, 0 led .. 1 last), e_new less the race's mean, its rank,
              the lowest e_new of the others
           D  B and C together
         Same settings, seed and folds as A.
And a second reading: the forecast early position e_new against the current projection pred_epf, on every
all-weather runner 2021 to 27 Mar 2026 with a parsed early position (EPF READING).
Scored on the all-weather runners both arms price (folds 2-4, 2025-06-28 to 2026-03-27) by
scripts/compare_oos_runs.py, B against A.

Readings (registered, n_rules 4): each of B, C, D against A PASSES if the paired mean |log(price / BSP)| has its
race-bootstrap and fold-clustered 90% intervals both below zero and neither Brier skill against the market nor
concordance is resolved worse (compare_oos_runs.decide); else FAIL. EPF READING: PASS if the paired mean
|forecast - actual early position| has its race-day 90% interval below zero and the mean within-race Spearman
with the actual early position is higher with its interval above zero; else FAIL. Beside it, descriptive: A against the levelled price (aw-confirm-1207
again, a check that the base is the one that passed) and the paired change by track.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from model import price_level as pl  # noqa: E402
from research.aw_features import HOLDOUT_FROM, KEY, build  # noqa: E402
from research.aw_pace import forecast  # noqa: E402

OUT = "out/aw_member_pace_1207"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


head("0. the frame, the pace forecast, the out-of-sample prices")
h, INTENT = build(say=say)
pace = forecast(h, say=say)
pace["race_date"] = pace["race_date"].astype(str).str[:10]
pace["rank_qnew"] = pace.groupby("race")["q_new"].rank(ascending=False, method="min")
mx = pace.groupby("race")["q_new"].transform("max")
second = pace.groupby("race")["q_new"].transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else np.nan)
pace["others_best_q"] = np.where(pace["q_new"] >= mx, second, mx)
pace["rank_enew"] = pace.groupby("race")["e_new"].rank(method="min")
pace["e_rel"] = pace["e_new"] - pace.groupby("race")["e_new"].transform("mean")
pace["others_min_e"] = pace.groupby("race")["e_new"].transform(lambda s: s.nsmallest(2).iloc[-1] if len(s) > 1 else np.nan)
pace["others_min_e"] = np.where(pace["e_new"] > pace.groupby("race")["e_new"].transform("min"),
                                pace.groupby("race")["e_new"].transform("min"), pace["others_min_e"])
LED = ["q_new", "p_new", "rank_qnew", "others_best_q"]
EPF = ["e_new", "e_rel", "rank_enew", "others_min_e"]
PACE = LED + EPF

head("0b. THE EPF READING (registered): the forecast early position against the current projection (pred_epf)")
ev = pace[pace["e_new"].notna() & pace["epf"].notna() & pace["pred_epf"].notna()].copy()
ev["d_abs"] = (ev["e_new"] - ev["epf"]).abs() - (pd.to_numeric(ev["pred_epf"], errors="coerce") - ev["epf"]).abs()
rng = np.random.default_rng(20261207)


def day_ci(x, dayv, draws=4000):
    x = np.asarray(x, float)
    days, inv = np.unique(np.asarray(dayv), return_inverse=True)
    sn, sd = np.bincount(inv, x, len(days)), np.bincount(inv, np.ones_like(x), len(days))
    idx = rng.integers(0, len(days), size=(draws, len(days)))
    bs = sn[idx].sum(1) / sd[idx].sum(1)
    return x.mean(), float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


def rho(g, col):
    return g[col].corr(g["epf"], method="spearman") if len(g) > 3 and g["epf"].nunique() > 1 else np.nan


rr = ev.groupby("race").apply(lambda g: pd.Series({"new": rho(g, "e_new"), "old": rho(g, "pred_epf"),
                                                   "day": g["race_date"].iloc[0]}), include_groups=False).dropna()
rr["d"] = rr["new"] - rr["old"]
m, lo, hi = day_ci(ev["d_abs"], ev["race_date"])
sm, slo, shi = day_ci(rr["d"], rr["day"])
say(f"   {len(ev):,} runners, {len(rr):,} races, {ev['race_date'].min()} to {ev['race_date'].max()}")
say(f"   mean |forecast - actual early position|: current {(ev['pred_epf'] - ev['epf']).abs().mean():.4f}, new "
    f"{(ev['e_new'] - ev['epf']).abs().mean():.4f}, paired {m:+.4f} ({lo:+.4f} to {hi:+.4f})")
say(f"   within-race Spearman with the actual early position: current {rr['old'].mean():.4f}, new {rr['new'].mean():.4f},"
    f" paired {sm:+.4f} ({slo:+.4f} to {shi:+.4f})")
say(f"   EPF READING: {'PASS' if (hi < 0 and slo > 0) else 'FAIL'}")
by = ev.assign(trkc=ev["trk"].astype(str)).groupby("trkc").agg(n=("d_abs", "size"), d_abs=("d_abs", "mean")).round(4)
say("   paired |error| change by track:\n" + by.to_string())

from research.strat100 import data_a  # noqa: E402

oos, src = data_a._oos_frame("oos_gate_stn.csv", [(data_a.OOS_RUN, data_a.OOS_PREFIX),
                                                  (data_a.OOS_RUN_ST, data_a.OOS_PREFIX_ST)], {})
oos["race_date"] = oos["race_date"].astype(str).str[:10]
assert (oos["race_date"] < HOLDOUT_FROM).all()
for c in ("predicted_bfsp", "bfsp", "fold_idx", "won"):
    oos[c] = pd.to_numeric(oos[c], errors="coerce")
d = oos[(oos["predicted_bfsp"] > 1) & (oos["bfsp"] > 1) & oos["fold_idx"].notna()].copy().reset_index(drop=True)
d["fold_idx"] = d["fold_idx"].astype(int)
feat = ["code", "trk", "class", "kind", "last surface", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders",
        "lead_rank", "aw_before", "dsl", "official_rating", "month", "dist_furlongs"] + INTENT
hh = h[KEY + [c for c in feat if c in h.columns]].drop_duplicates(KEY)
d = d.drop(columns=[c for c in feat + PACE if c in d.columns]).merge(hh, on=KEY, how="left")
d = d.merge(pace[KEY + PACE].drop_duplicates(KEY), on=KEY, how="left")
say(f"{src}: {len(d):,} runners; all-weather {int((d['code'] == 'aw').sum()):,}, with a pace forecast "
    f"{int(((d['code'] == 'aw') & d['q_new'].notna()).sum()):,}")

lv, _ = pl.walk_forward(d, mode="const")
d["levelled"] = lv
d = d[d["levelled"].notna() & (d["code"] == "aw")].copy()

import lightgbm as lgb  # noqa: E402

NUM_A = ["lp", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders", "lead_rank", "aw_before", "dsl", "nrun",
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
for c in NUM_A + PACE:
    d[c] = pd.to_numeric(d[c], errors="coerce")

head("1. members A (aw-confirm-1207) and B (A + the pace forecast), walk-forward on the same folds")
folds = sorted(d["fold_idx"].unique())
ARMS = (("A", NUM_A), ("B", NUM_A + LED), ("C", NUM_A + EPF), ("D", NUM_A + PACE))
for arm, num in ARMS:
    X = num + CAT
    d[f"corr_{arm}"] = np.nan
    for k in folds[1:]:
        tr, te = d[d["fold_idx"] < k], d[d["fold_idx"] == k]
        if len(tr) < 3000 or te.empty:
            continue
        mdl = lgb.train(PARAMS, lgb.Dataset(tr[X], tr["y"], categorical_feature=CAT), num_boost_round=300)
        d.loc[te.index, f"corr_{arm}"] = mdl.predict(te[X])
        if k == folds[-1]:
            imp = pd.Series(mdl.feature_importance("gain"), index=X).sort_values(ascending=False)
            say(f"   {arm}, last fold, gain: " + ", ".join(f"{i} {v:.0f}" for i, v in imp.head(14).items()))
s = d[d[[f"corr_{a}" for a, _ in ARMS]].notna().all(axis=1)].copy()
say(f"   scored: {len(s):,} runners, folds {sorted(s['fold_idx'].unique())}")


def compare(base_price, var_price, tag):
    keep = KEY + ["bfsp", "fold_idx", "won"]
    pb, pv = f"{OUT}/{tag}_base.csv", f"{OUT}/{tag}_variant.csv"
    s[keep].assign(predicted_bfsp=base_price.to_numpy()).to_csv(pb, index=False)
    s[keep].assign(predicted_bfsp=var_price.to_numpy()).to_csv(pv, index=False)
    r = subprocess.run([sys.executable, "scripts/compare_oos_runs.py", "--base", pb, "--variant", pv,
                        "--json-out", f"{OUT}/{tag}.json"], capture_output=True, text=True)
    say(r.stdout.strip() or r.stderr[-3000:])
    try:
        return json.load(open(f"{OUT}/{tag}.json"))
    except Exception:  # noqa: BLE001
        return None


pA = s["levelled"] * np.exp(s["corr_A"])
head("2. beside (the check): A against the levelled price")
jA = compare(s["levelled"], pA, "A_vs_level")
res = {}
for arm, label in (("B", "the led chance"), ("C", "the early position by field size"), ("D", "both")):
    head(f"3{arm}. THE TEST, arm {arm} ({label}) against A")
    pX = s["levelled"] * np.exp(s[f"corr_{arm}"])
    res[arm] = compare(pA, pX, f"{arm}_vs_A")
    s["delta"] = np.abs(np.log(pX / s["bfsp"])) - np.abs(np.log(pA / s["bfsp"]))
    say(f"\n   paired change {arm} less A by track:\n" + s.groupby("trk", observed=True)["delta"].agg(["size", "mean"])
        .round(4).to_string())

head("4. THE REGISTERED READINGS (aw-member-pace-1207): each arm against A")
for arm, j in res.items():
    if not j:
        say(f"   {arm}: no data found (the comparison did not run)")
        continue
    (lo, hi), (flo, fhi) = j["delta_ci"], (j.get("fold_delta_ci") or [np.nan, np.nan])
    c = [hi < 0, fhi < 0, j["brier_skill_ci"][1] >= 0, j["concordance_ci"][1] >= 0]
    say(f"   {arm}: error {j['err_base']:.4f} -> {j['err_variant']:.4f}, paired {j['delta']:+.4f} (race {lo:+.4f} to "
        f"{hi:+.4f}; fold {flo:+.4f} to {fhi:+.4f}); Brier skill {j['brier_skill']:+.5f} ({j['brier_skill_ci'][0]:+.5f} "
        f"to {j['brier_skill_ci'][1]:+.5f}); concordance {j['concordance']:+.5f} ({j['concordance_ci'][0]:+.5f} to "
        f"{j['concordance_ci'][1]:+.5f}) -> {'PASS' if all(c) else 'FAIL'}")
if jA:
    say(f"   beside: A against the levelled price {jA['delta']:+.4f} ({jA['delta_ci'][0]:+.4f} to {jA['delta_ci'][1]:+.4f})")
say("\ndone")

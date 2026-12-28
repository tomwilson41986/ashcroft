"""aw-member-fit-1207 (ledger): the all-weather correction member, fitted once on every development fold.

The owner, 7 Dec 2026: "Confirm the all-weather correction against the bias-corrected price ... If it holds, fit it
through the research loop." aw-confirm-1207 PASSED (-0.0023, race 90% -0.0032 to -0.0014; Brier skill and
concordance not resolved worse). The research loop (research-loop.yml) fits the served LightGBM members; this member
is a second stage on their price, like model/price_level.py, so it is fitted here on the served blend's
out-of-sample file, exactly as aw-confirm-1207 fitted it, now on every development fold (2024-12-28 to 2026-03-27;
the holdout dropped unread). A fit, not a test: nothing is read and nothing is served. Written to
out/aw_member_fit_1207/ (the run's artifact): the LightGBM model text, the level, the inputs and their categories.
Serving needs the owner's word and the inputs built on the morning card (p_lead, pred_epf, shape_exp_leaders and
lead_rank come from model/race_shape.py, built but not served today).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from model import price_level as pl  # noqa: E402
from research.aw_features import HOLDOUT_FROM, KEY, build  # noqa: E402

OUT = "out/aw_member_fit_1207"
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(*a, flush=True)


h, INTENT = build(say=say)
from research.strat100 import data_a  # noqa: E402

oos, src = data_a._oos_frame("oos_gate_stn.csv", [(data_a.OOS_RUN, data_a.OOS_PREFIX),
                                                  (data_a.OOS_RUN_ST, data_a.OOS_PREFIX_ST)], {})
oos["race_date"] = oos["race_date"].astype(str).str[:10]
assert (oos["race_date"] < HOLDOUT_FROM).all()
for c in ("predicted_bfsp", "bfsp"):
    oos[c] = pd.to_numeric(oos[c], errors="coerce")
d = oos[(oos["predicted_bfsp"] > 1) & (oos["bfsp"] > 1)].copy().reset_index(drop=True)
feat = ["code", "trk", "class", "kind", "last surface", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders",
        "lead_rank", "aw_before", "dsl", "official_rating", "month", "dist_furlongs"] + INTENT
d = d.drop(columns=[c for c in feat if c in d.columns]).merge(h[KEY + [c for c in feat if c in h.columns]]
                                                              .drop_duplicates(KEY), on=KEY, how="left")
cal = pl.fit(d["predicted_bfsp"], d["bfsp"], mode="const")
pl.save(cal, f"{OUT}/price_level_const.json", source=src, tag="aw-member-fit-1207")
d["levelled"] = pl.apply(d["predicted_bfsp"], cal)
say(f"{src}; {len(d):,} runners; level (const) a {cal['a']:+.4f} (factor {np.exp(cal['a']):.4f})")

import lightgbm as lgb  # noqa: E402

NUM = ["lp", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders", "lead_rank", "aw_before", "dsl", "nrun",
       "official_rating", "month", "dist"] + INTENT
CAT = ["trk", "class", "kind", "last surface"]
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)
d["lp"] = np.log(d["levelled"])
d["nrun"] = d.groupby(["race_date", "track", "race_time"])["horse_name"].transform("size")
d["dist"] = pd.to_numeric(d.get("dist_furlongs"), errors="coerce")
a = d[d["code"] == "aw"].copy()
a["y"] = np.log(a["bfsp"] / a["levelled"])
cats = {}
for c in CAT:
    a[c] = a[c].astype(str).astype("category")
    cats[c] = [str(x) for x in a[c].cat.categories]
for c in NUM:
    a[c] = pd.to_numeric(a[c], errors="coerce")
mdl = lgb.train(PARAMS, lgb.Dataset(a[NUM + CAT], a["y"], categorical_feature=CAT), num_boost_round=300)
mdl.save_model(f"{OUT}/aw_member.txt")
fit = mdl.predict(a[NUM + CAT])
e0 = np.abs(np.log(a["levelled"] / a["bfsp"])).mean()
e1 = np.abs(np.log(a["levelled"] * np.exp(fit) / a["bfsp"])).mean()
meta = {"tag": "aw-member-fit-1207", "source": src, "rows": int(len(a)), "races": int(a[["race_date", "track", "race_time"]]
        .drop_duplicates().shape[0]), "date_from": str(a["race_date"].min()), "date_to": str(a["race_date"].max()),
        "level_const_a": float(cal["a"]), "params": PARAMS, "rounds": 300, "numeric": NUM, "categorical": CAT,
        "categories": cats, "target": "log(BSP / (served price x level factor))",
        "apply": "price = served price x exp(level a) x exp(member prediction), all-weather races only",
        "in_sample_error": {"levelled": float(e0), "with_member": float(e1)}}
json.dump(meta, open(f"{OUT}/aw_member_meta.json", "w"), indent=2)
imp = pd.Series(mdl.feature_importance("gain"), index=NUM + CAT).sort_values(ascending=False)
say(f"fitted on {meta['rows']:,} all-weather runners in {meta['races']:,} races ({meta['date_from']} to "
    f"{meta['date_to']}); in-sample error {e0:.4f} -> {e1:.4f} (in-sample: not a result)")
say("gain: " + ", ".join(f"{i} {v:.0f}" for i, v in imp.items()))
say(f"written: {sorted(os.listdir(OUT))}")

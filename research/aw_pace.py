"""The early-pace forecast of aw-pace-1207 (PASSED, ledger): who leads early on the all-weather, every input from
earlier days only, a LightGBM binary model walk-forward by calendar year (test year Y trained on every earlier year).
Moved here unchanged from research/queries/done/aw_pace_1207b.py so the all-weather member can read it.

    forecast(h) -> the all-weather rows of h with p_new (the raw chance of leading), q_new (normalised within the
    race) and e_new (the forecast early position normalised by field size, 0 led .. 1 last: rs_epf, regression on
    the same inputs; added 7 Dec for aw-member-pace-1207)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from model import race_shape as rs


def forecast(h: pd.DataFrame, say=print, years=range(2021, 2027)) -> pd.DataFrame:
    day = rs.day_index(h)
    h["led"] = np.where(np.isfinite(h["rs_class"]), (h["rs_class"] == 0).astype(float), np.nan)
    h["epf"] = pd.to_numeric(h["rs_epf"], errors="coerce")
    aw_mask = (h["code"] == "aw").to_numpy()

    def asof(parts, value, hl):
        k = rs._codes(*parts)
        return rs.asof_decayed_mean(k, day, value, k, day, hl)

    for hl in (2.0, 6.0):
        s, c, _ = rs.horse_decayed_prior(h["horse_name"], day, {"led": h["led"], "epf": h["epf"],
                                                                 "led_aw": np.where(aw_mask, h["led"], np.nan),
                                                                 "epf_aw": np.where(aw_mask, h["epf"], np.nan)}, hl)
        for k in ("led", "epf", "led_aw", "epf_aw"):
            with np.errstate(invalid="ignore", divide="ignore"):
                h[f"h_{k}_{int(hl)}"] = np.where(c[k] > 0, s[k] / c[k], np.nan)
        h[f"h_n_{int(hl)}"] = c["led"]
    o = h.sort_values(["horse_name", "_d", "race_time"], kind="stable")
    gg = o.groupby("horse_name", sort=False)
    h.loc[o.index, "last_led"] = gg["led"].shift(1).to_numpy()
    h.loc[o.index, "last_epf"] = gg["epf"].shift(1).to_numpy()
    same_day = (o["_d"] == gg["_d"].shift(1))
    h.loc[o.index[same_day.to_numpy()], ["last_led", "last_epf"]] = np.nan     # an earlier DAY only




    h["h_led_trk"], h["h_n_trk"] = asof([h["horse_name"], h["trk"]], h["led"], np.inf)
    for who in ("jockey_name", "trainer"):
        if who in h.columns:
            short = "j" if who == "jockey_name" else "t"
            h[f"{short}_led"], h[f"{short}_n"] = asof([h[who]], h["led"], 365.0)
            h[f"{short}_led_aw"], _ = asof([h[who]], np.where(aw_mask, h["led"], np.nan), 365.0)
    if "jockey_name" in h.columns:
        h["j_led_trk"], _ = asof([h["jockey_name"], h["trk"]], h["led"], 730.0)

    aw = h[h["code"] == "aw"].copy()
    rk = aw["race"]
    aw["nrun"] = aw.groupby("race")["horse_name"].transform("size")
    aw["rank_led6"] = aw.groupby("race")["h_led_6"].rank(ascending=False, method="min")
    aw["rank_plead"] = aw.groupby("race")["p_lead"].rank(ascending=False, method="min")
    mx = aw.groupby("race")["h_led_6"].transform("max")
    second = aw.groupby("race")["h_led_6"].transform(lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() > 1 else np.nan)
    aw["others_best_led6"] = np.where(aw["h_led_6"] >= mx, second, mx)
    aw["others_n_leaders"] = aw.groupby("race")["h_led_6"].transform(lambda s: (s >= 0.3).sum()) - (aw["h_led_6"] >= 0.3)
    aw["dist"] = pd.to_numeric(aw.get("dist_furlongs"), errors="coerce")
    aw["year"] = aw["_d"].dt.year
    NUM = ["h_led_2", "h_epf_2", "h_led_aw_2", "h_epf_aw_2", "h_n_2", "h_led_6", "h_epf_6", "h_led_aw_6", "h_epf_aw_6",
           "h_n_6", "last_led", "last_epf", "h_led_trk", "h_n_trk", "j_led", "j_n", "j_led_aw", "t_led", "t_n",
           "t_led_aw", "j_led_trk", "draw_pct", "nrun", "dist", "dsl", "official_rating", "p_lead", "pred_epf",
           "rank_led6", "rank_plead", "others_best_led6", "others_n_leaders", "month"] + \
          [c for c in ("it_ft_headgear",) if c in aw.columns]
    NUM = [c for c in NUM if c in aw.columns]
    CAT = ["trk", "class", "kind"]
    for c in NUM:
        aw[c] = pd.to_numeric(aw[c], errors="coerce")
    for c in CAT:
        aw[c] = aw[c].astype(str).astype("category")
    say(f"all-weather runners {len(aw):,}; inputs {len(NUM) + len(CAT)}: {NUM + CAT}")


    PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
    lab = aw[aw["led"].notna()]
    labe = aw[aw["epf"].notna()]
    aw["p_new"] = np.nan
    aw["e_new"] = np.nan
    EPARAMS = {**PARAMS, "objective": "l2"}
    for y in years:
        tr, te = lab[lab["year"] < y], aw[aw["year"] == y]
        if te.empty or len(tr) < 20000:
            continue
        mdl = lgb.train(PARAMS, lgb.Dataset(tr[NUM + CAT], tr["led"], categorical_feature=CAT), num_boost_round=400)
        aw.loc[te.index, "p_new"] = mdl.predict(te[NUM + CAT])
        # the early position normalised by field size (rs_epf: 0 led .. 1 last), regression on the same inputs
        tre = labe[labe["year"] < y]
        mde = lgb.train(EPARAMS, lgb.Dataset(tre[NUM + CAT], tre["epf"], categorical_feature=CAT), num_boost_round=400)
        aw.loc[te.index, "e_new"] = np.clip(mde.predict(te[NUM + CAT]), 0.0, 1.0)
        say(f"   {y}: trained on {len(tr):,} labelled runners ({int(tr['year'].min())}-{y - 1}), scored {len(te):,}")
        if y == 2026:
            imp = pd.Series(mdl.feature_importance("gain"), index=NUM + CAT).sort_values(ascending=False)
            say("   the 2026 model, gain: " + ", ".join(f"{i} {v:.0f}" for i, v in imp.head(15).items()))
    p = aw["p_new"].clip(lower=1e-4)
    aw["q_new"] = p / p.groupby(aw["race"]).transform("sum")
    return aw

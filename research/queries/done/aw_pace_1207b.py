"""aw-pace-1207 re-run under its amendment (the hit rate's unparsed top picks counted as misses; the ledger line
written before this run). aw-pace-1207 (ledger, registered before its first run): a better forecast of who leads early on the all-weather.

The owner, 7 Dec 2026: "Build a better early-pace forecast. Even partly predicting who leads at Chelmsford, Kempton
and Southwell is where the largest edge left on the all-weather is." aw-review-1207: the ACTUAL early leader beat the
race average by +2.1 lb at Chelmsford and Kempton (SP miss +4.6 and +4.0 points), but the projected leader of
model/race_shape.py showed almost none of it.

The target: led early (rs_class 0, from the run's own comment; post-race, never an input). Inputs, every one from
earlier days only (model/race_shape.horse_decayed_prior and asof_decayed_mean):
  the horse     share of runs led and mean early position (epf) with half-lives of 2 and 6 runs; the same on the
                all-weather only; led and epf on its last run; share led at today's track; runs with a parsed style
  connections   the jockey's and the trainer's share of rides led (half-life 365 days), on the all-weather and
                overall; the jockey's at today's track
  today         draw_pct, runners, trip, track, class, kind, days since, first-time headgear, official rating, and
                the current projection (p_lead, pred_epf) as an input
  the field     the horse's rank in the race by led share (6 runs) and by p_lead, the best of the others' led shares,
                the number of others with a led share of 0.3 or more
A LightGBM binary model on all-weather runners, walk-forward by calendar year: test year Y (2021 to 2026, the last
to 27 Mar) trained on every earlier year. Each race's chances normalised to sum to one.

Reading (registered), on test races with at least one parsed leader: PASS if the race-level cross-entropy of the
leader(s) under the new forecast is lower than under the current projection (p_lead normalised the same way), with
the race-day bootstrap 90% interval of the paired difference below zero, AND the top-pick hit rate (the race's most
likely leader did lead) is higher with its 90% interval above zero. Else FAIL.
Then, descriptive (the money question, not read): runners the new forecast makes a clear leader (normalised chance
0.5 or more) against the current projection's, lbsc first, nfp_c beside, and the SP's miss (ae, x100) with 90%
intervals, overall and at Chelmsford, Kempton and Southwell.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from model import race_shape as rs  # noqa: E402
from research.aw_features import build  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
rng = np.random.default_rng(20261207)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


head("0. the history frame")
h, INTENT = build(say=say)
day = rs.day_index(h)
h["led"] = np.where(np.isfinite(h["rs_class"]), (h["rs_class"] == 0).astype(float), np.nan)
h["epf"] = pd.to_numeric(h["rs_epf"], errors="coerce")
aw_mask = (h["code"] == "aw").to_numpy()
say(f"runs with a parsed early position: {int(np.isfinite(h['led']).sum()):,} of {len(h):,}; led share "
    f"{np.nanmean(h['led']):.3f}")

head("1. the inputs (earlier days only)")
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


def asof(parts, value, hl):
    k = rs._codes(*parts)
    m, n = rs.asof_decayed_mean(k, day, value, k, day, hl)
    return m, n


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

head("2. walk-forward by year")
import lightgbm as lgb  # noqa: E402

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
lab = aw[aw["led"].notna()]
aw["p_new"] = np.nan
for y in range(2021, 2027):
    tr, te = lab[lab["year"] < y], aw[aw["year"] == y]
    if te.empty or len(tr) < 20000:
        continue
    mdl = lgb.train(PARAMS, lgb.Dataset(tr[NUM + CAT], tr["led"], categorical_feature=CAT), num_boost_round=400)
    aw.loc[te.index, "p_new"] = mdl.predict(te[NUM + CAT])
    say(f"   {y}: trained on {len(tr):,} labelled runners ({int(tr['year'].min())}-{y - 1}), scored {len(te):,}")
    if y == 2026:
        imp = pd.Series(mdl.feature_importance("gain"), index=NUM + CAT).sort_values(ascending=False)
        say("   the 2026 model, gain: " + ", ".join(f"{i} {v:.0f}" for i, v in imp.head(15).items()))

t = aw[aw["p_new"].notna()].copy()
for col, out in (("p_new", "q_new"), ("p_lead", "q_old")):
    p = t[col].clip(lower=1e-4).fillna(t[col].median())
    t[out] = p / p.groupby(t["race"]).transform("sum")
races = t.groupby("race").agg(n_led=("led", lambda s: np.nansum(s)), parsed=("led", lambda s: s.notna().mean()),
                              day=("race_date", "first"), trk=("trk", "first"))
good = races[(races["n_led"] >= 1) & (races["parsed"] >= 0.8)].index
s = t[t["race"].isin(good)].copy()
s["tgt"] = s["led"].fillna(0) / s.groupby("race")["led"].transform(lambda x: np.nansum(x))
ce = s.assign(cn=-s["tgt"] * np.log(s["q_new"]), co=-s["tgt"] * np.log(s["q_old"])).groupby("race")[["cn", "co"]].sum()
top_new = s.loc[s.groupby("race")["q_new"].idxmax(), ["race", "led"]].set_index("race")["led"]
top_old = s.loc[s.groupby("race")["q_old"].idxmax(), ["race", "led"]].set_index("race")["led"]
# amendment (aw-pace-1207, before this re-run): a top pick whose own early position was not parsed is a miss
# (led unknown counts 0) for both forecasts; the first run (47787923124) left it NaN and the interval came out NaN
R = pd.DataFrame({"d_ce": ce["cn"] - ce["co"], "ce_new": ce["cn"], "ce_old": ce["co"], "hit_new": top_new.fillna(0.0),
                  "hit_old": top_old.fillna(0.0)}).join(races[["day", "trk"]])
say(f"top picks with no parsed early position: new {int(top_new.isna().sum())}, current {int(top_old.isna().sum())} "
    f"(counted as misses)")
R["d_hit"] = R["hit_new"] - R["hit_old"]
say(f"\ntest races scored: {len(R):,} of {t['race'].nunique():,} (dropped: no parsed leader, or under 80% of the "
    f"field parsed); runners {len(s):,}; {R['day'].min()} to {R['day'].max()}")


def day_ci(x, dayv, draws=4000):
    x = np.asarray(x, float)
    days, inv = np.unique(np.asarray(dayv), return_inverse=True)
    sn, sd = np.bincount(inv, x, len(days)), np.bincount(inv, np.ones_like(x), len(days))
    idx = rng.integers(0, len(days), size=(draws, len(days)))
    bs = sn[idx].sum(1) / sd[idx].sum(1)
    return x.mean(), float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


dce, lo, hi = day_ci(R["d_ce"], R["day"])
dh, hlo, hhi = day_ci(R["d_hit"], R["day"])
say(f"race cross-entropy: current {R['ce_old'].mean():.4f}, new {R['ce_new'].mean():.4f}, paired {dce:+.4f} "
    f"({lo:+.4f} to {hi:+.4f})")
say(f"top-pick hit rate: current {100 * R['hit_old'].mean():.2f}%, new {100 * R['hit_new'].mean():.2f}%, paired "
    f"{100 * dh:+.2f} points ({100 * hlo:+.2f} to {100 * hhi:+.2f})")
by = R.groupby("trk").agg(races=("d_ce", "size"), ce_old=("ce_old", "mean"), ce_new=("ce_new", "mean"),
                          hit_old=("hit_old", "mean"), hit_new=("hit_new", "mean")).round(4)
say("\nby track:\n" + by.to_string())
by = R.assign(year=pd.to_datetime(R["day"]).dt.year).groupby("year").agg(
    races=("d_ce", "size"), ce_old=("ce_old", "mean"), ce_new=("ce_new", "mean"), hit_old=("hit_old", "mean"),
    hit_new=("hit_new", "mean")).round(4)
say("\nby test year:\n" + by.to_string())
# calibration of the new chance
s["bin"] = pd.cut(s["q_new"], [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
say("\ncalibration (normalised new chance against the share that led):\n" +
    s.groupby("bin", observed=True).agg(n=("led", "size"), mean_q=("q_new", "mean"), led=("led", "mean")).round(3).to_string())

head("3. THE REGISTERED READING (aw-pace-1207)")
ok = (hi < 0) and (hlo > 0)
say(f"   cross-entropy interval upper {hi:+.4f} (below zero: {'yes' if hi < 0 else 'no'}); hit-rate interval lower "
    f"{100 * hlo:+.2f} points (above zero: {'yes' if hlo > 0 else 'no'})")
say(f"\n   READING: {'PASS' if ok else 'FAIL'}")

head("4. DESCRIPTIVE (not read): the clear leaders each forecast names, what they did and how the SP priced them")


def outcome(g):
    l, llo, lhi = day_ci(g["lbsc"].dropna(), g.loc[g["lbsc"].notna(), "race_date"])
    a, alo, ahi = day_ci(100 * g["ae"].dropna(), g.loc[g["ae"].notna(), "race_date"])
    return pd.Series({"runners": len(g), "led%": 100 * g["led"].mean(), "win%": 100 * g["win"].mean(), "lbsc": l,
                      "lbsc_lo": llo, "lbsc_hi": lhi, "nfp_c": g["nfp_c"].mean(), "ae": a, "ae_lo": alo, "ae_hi": ahi})


t["clear_new"] = t["q_new"] >= 0.5
t["clear_old"] = t["q_old"] >= 0.5
for name, sel in (("new forecast, chance 0.5+", t["clear_new"]), ("current projection, chance 0.5+", t["clear_old"]),
                  ("new only (current under 0.5)", t["clear_new"] & ~t["clear_old"])):
    x = t[sel]
    if len(x) < 100:
        say(f"\n-- {name}: {len(x)} runners, too few")
        continue
    say(f"\n-- {name}")
    say(outcome(x).round(3).to_frame().T.to_string(index=False))
    tr_ = x[x["trk"].isin(["chelmsfordcity", "kempton", "southwell", "wolverhampton", "lingfield", "dundalk", "newcastle"])]
    if len(tr_) >= 100:
        say(tr_.groupby("trk", observed=True).apply(outcome, include_groups=False).round(3).to_string())
say("\ndone")

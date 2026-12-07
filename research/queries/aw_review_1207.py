"""aw-review-1207 (ledger, registered before its run): the all-weather review.

The owner, 7 Dec 2026: "review all weather, do we need an all weather specific model? look in detail into all
weather tracks; pace, race shape, intent, draw, form AW, form Turf to AW. Look at Class by All Weather, are there
specific behaviours or models we can try per class or per track?"

Read-only. Nothing here changes the served model or the trader. The locked holdout (race dates 2026-03-28 on) is
dropped from every research frame before anything is computed; the live record (10 Oct on) is read as the
evening check-ins read it.

A. Behaviour on the all-weather, 2018-01-01 to 2026-03-27, from race_results (no model). The outcome read first is
   race-centred pounds beaten (lbsc, + = beat the race's average runner by that many pounds), the normalised
   finishing position (nfp_c, centred) beside it, and the market's miss against the Betfair SP (ae = won less the
   race-normalised BSP chance, x100: + = won more than the SP said). By track; draw third by track and trip; the
   projected run style by track and the race shape; form (the last run's surface, runs on the all-weather before,
   days since); turf form against all-weather form as a guide to today; the intent angles; class.
B. The served model on the all-weather: gate_stn's out-of-sample prices (iteration 131, run 44715810929, else
   iteration 130's run 44473514515; the holdout dropped unread) joined to Betfair's morning WAP and SP. Per runner
   the model's error |log(price / BSP)|, the morning price's, the gap (model less morning) and the signed bias, with
   90% race-day intervals, by the same segments as A. Where the model misses on the all-weather.
C. THE TEST (registered): an all-weather correction member. A LightGBM regression of log(BSP / price) on
   all-weather-specific inputs (track, trip, class, field, draw, projected style, race shape, the last run's
   surface, runs on the all-weather, days since, intent flags, the price itself), fitted walk-forward on the
   out-of-sample folds (fold k on folds before k only; fold 0 unscored), applied to all-weather runners. Flat turf
   gets the same member beside it, descriptive (a control: is any gain all-weather-specific?).
   Reading: PASS if the paired mean |log(price / BSP)| on the all-weather falls by at least 0.0007 with the
   race-bootstrap 90% interval and the fold-clustered 90% interval both below zero, and the mean within-race
   Spearman of price against the BSP is not lower by more than 0.002. Else FAIL.
D. The live record on the all-weather (live_orders, mode live, 10 Oct on): CLV at the settled price by track and
   price band, with 90% race-day intervals.
"""
from __future__ import annotations

import os
import re
import sqlite3
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from model import race_shape as rs  # noqa: E402
from model.form_windows import run_measures  # noqa: E402

HOLDOUT_FROM = "2026-03-28"
HIST_FROM = "2018-01-01"
KEY = ["race_date", "track", "race_time", "horse_name"]
AW_VENUES = ("southwell", "wolverhampton", "kempton", "lingfield", "newcastle", "chelmsford", "dundalk")
PASS_DELTA = -0.0007
SPEARMAN_TOL = -0.002
OUT = "out/aw_review_1207"
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 40)
rng = np.random.default_rng(20261207)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 110}\n{t}\n{'=' * 110}")


def section(fn):
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except Exception:                                           # one section's failure never hides the rest
            say(f"\n!! section {fn.__name__} failed:\n{traceback.format_exc()}")
            return None
    return run


def ci(x, day, draws=2000):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, day = x[ok], np.asarray(day)[ok]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    days, inv = np.unique(day, return_inverse=True)
    sn, sd = np.bincount(inv, x, len(days)), np.bincount(inv, np.ones_like(x), len(days))
    idx = rng.integers(0, len(days), size=(draws, len(days)))
    bs = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-12)
    return x.mean(), float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


def outcome_table(d, seg, min_n=300):
    """Behaviour: lbsc first, nfp_c beside, the market's miss (ae x100) with its interval."""
    rows = []
    for v, g in d.groupby(seg, observed=True):
        if len(g) < min_n:
            continue
        l, llo, lhi = ci(g["lbsc"], g["race_date"])
        a, alo, ahi = ci(100 * g["ae"], g["race_date"])
        rows.append({seg if isinstance(seg, str) else " x ".join(seg): v, "runners": len(g),
                     "races": g["race"].nunique(), "lbsc": l, "lbsc_lo": llo, "lbsc_hi": lhi,
                     "nfp_c": g["nfp_c"].mean(), "win%": 100 * g["win"].mean(), "ae": a, "ae_lo": alo, "ae_hi": ahi})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["market"] = np.where(t["ae_lo"] > 0, "SP too long", np.where(t["ae_hi"] < 0, "SP too short", "-"))
    return t.round(3)


def model_table(d, seg, min_n=200):
    rows = []
    for v, g in d.groupby(seg, observed=True):
        if len(g) < min_n:
            continue
        gap, lo, hi = ci(g["gap"], g["race_date"])
        b, blo, bhi = ci(g["signed"], g["race_date"])
        rows.append({seg if isinstance(seg, str) else " x ".join(seg): v, "runners": len(g),
                     "model": g["e_model"].mean(), "morning": g["e_morn"].mean(), "gap": gap, "gap_lo": lo,
                     "gap_hi": hi, "bias": b, "bias_lo": blo, "bias_hi": bhi})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["bias reading"] = np.where(t["bias_lo"] > 0, "price too long", np.where(t["bias_hi"] < 0, "price too short", "-"))
    return t.round(4)


def show(t, title):
    say(f"\n-- {title}")
    say("   no segment with enough runners" if t is None or t.empty else t.to_string(index=False))


def norm_track(s: pd.Series) -> pd.Series:
    t = s.fillna("").astype(str).str.lower().str.replace(r"\(.*?\)|\baw\b|all[- ]weather", "", regex=True)
    return t.str.replace(r"[^a-z]", "", regex=True)


def trip_band(f):
    return pd.cut(pd.to_numeric(f, errors="coerce"), [0, 6.25, 8.25, 12.25, 99], labels=["5-6f", "7-8f", "9-12f", "13f+"])


os.makedirs(OUT, exist_ok=True)

# ====================================================================================================== history
head("0. race_results from 2018 (the holdout dropped before anything is computed)")
con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
want = ["race_date", "race_time", "track", "horse_name", "trainer", "jockey_name", "race_type", "race_name",
        "race_class", "surface_type", "number_of_runners", "placing_numerical", "total_dst_bt", "dist_furlongs",
        "comment", "stall", "official_rating", "bfsp", "headgear", "horse_sex", "jockeys_claim", "career_runs",
        "going_description", "horse_age"]
use = [c for c in want if c in cols]
say(f"columns read: {len(use)} of {len(want)}; missing: {[c for c in want if c not in cols]}")
h = pd.read_sql_query(f"SELECT {', '.join(use)} FROM race_results WHERE race_date >= ? AND race_date < ?", con,
                      params=(HIST_FROM, HOLDOUT_FROM))
con.close()
h["race_date"] = h["race_date"].astype(str).str[:10]
assert (h["race_date"] < HOLDOUT_FROM).all()
n_in = len(h)
h = h.drop_duplicates(KEY).reset_index(drop=True)
say(f"rows in {n_in:,}; duplicate runner keys dropped {n_in - len(h):,}; kept {len(h):,} "
    f"({h['race_date'].min()} to {h['race_date'].max()})")
h["code"] = rs.race_code(h).to_numpy()
h["trk"] = norm_track(h["track"])
h["race"] = rs.race_key(h)
h = h.sort_values(["race_date", "race_time", "track"], kind="stable").reset_index(drop=True)
say(h["code"].value_counts().to_string())

# outcomes (post-race; read only as outcomes of the race itself)
m = run_measures(h)
h["lbsc"], h["win"], h["ae"] = m["lbsc"], m["win"], m["ae"]
nfp = m["nfp"]
h["nfp_c"] = nfp - pd.Series(nfp).groupby(h["race"]).transform("mean").to_numpy()

# run style, projection, race shape (lag-safe: earlier days only)
t0 = pd.Timestamp.now()
h = rs.add_run_outcomes(h)
h = rs.add_run_styles(h)
h = rs.add_style_projection(h)
h = rs.add_race_shape(h)
say(f"shape block built in {(pd.Timestamp.now() - t0).total_seconds():.0f}s")
pc = h[["p_lead", "p_prom", "p_mid", "p_rear"]].to_numpy(dtype=float)
h["proj_style"] = np.where(np.isfinite(pc).all(1), np.array(["lead", "prominent", "mid", "rear"])[np.nanargmax(
    np.nan_to_num(pc, nan=-1), axis=1)], "unknown")
h["actual_early"] = pd.Series(h["rs_class"]).map({0: "led", 1: "prominent", 2: "mid", 3: "rear"}).fillna("no comment")
h["shape"] = pd.Series(h["shape_bin"]).map({0: "no natural leader", 1: "one leader", 2: "contested"}).fillna("?")

# draw
from model.draw_curve import draw_position  # noqa: E402
h["draw_pct"], _ = draw_position(h)
h["draw"] = pd.cut(h["draw_pct"], [-0.01, 1 / 3, 2 / 3, 1.01], labels=["low", "middle", "high"])

# intent (lag-safe)
try:
    from model.intent_features import ANGLES, add_intent_features  # noqa: E402
    t0 = pd.Timestamp.now()
    h, _ = add_intent_features(h)
    say(f"intent block built in {(pd.Timestamp.now() - t0).total_seconds():.0f}s")
    INTENT = [f"it_{a}" for a in ANGLES if f"it_{a}" in h.columns]
except Exception:
    say(f"intent block failed:\n{traceback.format_exc()}")
    INTENT = []

# form: the horse's earlier runs (earlier days only)
h["_d"] = pd.to_datetime(h["race_date"])
h = h.sort_values(["horse_name", "_d", "race_time"], kind="stable").reset_index(drop=True)
g = h.groupby("horse_name", sort=False)
h["is_aw"] = (h["code"] == "aw").astype(int)
h["aw_before"] = g["is_aw"].cumsum() - h["is_aw"]
h["runs_before"] = g.cumcount()
h["last_code"] = g["code"].shift(1)
h["last_lbsc"] = g["lbsc"].shift(1)
h["last_nfp_c"] = g["nfp_c"].shift(1)
h["dsl"] = (h["_d"] - g["_d"].shift(1)).dt.days
# the horse's most recent all-weather run and most recent turf flat run before today
for code, name in (("aw", "aw"), ("flat", "turf")):
    v = h["lbsc"].where(h["code"] == code)
    h[f"last_{name}_lbsc"] = v.groupby(h["horse_name"]).shift(1).groupby(h["horse_name"]).ffill()
h["last surface"] = h["last_code"].map({"aw": "all-weather", "flat": "turf flat", "hurdle": "jumps",
                                        "chase": "jumps", "nhflat": "jumps"}).fillna("debut")
h["aw runs before"] = pd.cut(h["aw_before"], [-1, 0, 2, 5, 10, 9999], labels=["0 (first time)", "1-2", "3-5", "6-10", "11+"])
h["days since"] = pd.cut(h["dsl"], [-1, 14, 30, 60, 120, 9999], labels=["0-14", "15-30", "31-60", "61-120", "121+"]
                         ).astype(object).where(h["dsl"].notna(), "debut")
h["trip"] = trip_band(h.get("dist_furlongs"))
h["class"] = h.get("race_class", pd.Series("?", index=h.index)).fillna("?").astype(str).str.extract(r"(\d)")[0].fillna("?")
rt = h["race_type"].fillna("").astype(str).str.lower() + " " + h.get("race_name", pd.Series("", index=h.index)).fillna("").astype(str).str.lower()
h["kind"] = np.where(rt.str.contains(r"handicap|nursery|h'cap|hcap"), "handicap",
                     np.where(rt.str.contains(r"novice|maiden"), "novice/maiden", "other non-handicap"))
h["month"] = h["_d"].dt.month
h["season"] = np.where(h["month"].isin([4, 5, 6, 7, 8, 9]), "Apr-Sep (turf season)", "Oct-Mar (winter)")
h["field"] = pd.cut(rs.field_size(h), [0, 7, 10, 13, 99], labels=["2-7", "8-10", "11-13", "14+"])
h["bsp band"] = pd.cut(pd.to_numeric(h["bfsp"], errors="coerce"), [1, 3, 6, 12, 25, 50, 1e9],
                       labels=["<3", "3-6", "6-12", "12-25", "25-50", "50+"])
h["trk x trip"] = h["trk"] + " " + h["trip"].astype(str)
h["trk x class"] = h["trk"] + " c" + h["class"]

aw = h[h["code"] == "aw"].copy()
say(f"\nall-weather runs: {len(aw):,} in {aw['race'].nunique():,} races; tracks: {aw['trk'].value_counts().to_dict()}")


# ========================================================================================================= A
@section
def part_a():
    head("A. behaviour on the all-weather, 2018 to 27 Mar 2026 (lbsc first, nfp_c beside; ae = won less the "
         "SP's chance, x100)")
    show(outcome_table(h[h["code"].isin(["aw", "flat"])], "code", 1000), "all-weather against turf flat")
    show(outcome_table(aw, "trk", 1000), "by track")
    show(outcome_table(aw, "class", 500), "by class")
    show(outcome_table(aw, "kind", 500), "by kind")
    show(outcome_table(aw, "trk x class", 600), "by track x class")
    show(outcome_table(aw, "season", 1000), "by season (winter against the summer all-weather)")
    show(outcome_table(aw, ["class", "bsp band"], 400), "the SP's calibration by class and price band")

    say("\n### draw")
    show(outcome_table(aw, ["trip", "draw"], 1000), "draw third by trip, all tracks")
    show(outcome_table(aw, ["trk x trip", "draw"], 400), "draw third by track and trip")
    # the draw's spread: low third less high third in lbsc, by track x trip, with an interval
    rows = []
    for k, gg in aw[aw["draw"].isin(["low", "high"])].groupby("trk x trip"):
        lo_, hi_ = gg[gg["draw"] == "low"], gg[gg["draw"] == "high"]
        if min(len(lo_), len(hi_)) < 300:
            continue
        races = gg["race"].unique()
        idx = rng.integers(0, len(races), size=(1000, len(races)))
        by = gg.groupby(["race", "draw"], observed=True)["lbsc"].sum().unstack().reindex(races)
        cn = gg.groupby(["race", "draw"], observed=True)["lbsc"].size().unstack().reindex(races)
        L, H, CL, CH = (by["low"].fillna(0).to_numpy(), by["high"].fillna(0).to_numpy(),
                        cn["low"].fillna(0).to_numpy(), cn["high"].fillna(0).to_numpy())
        bs = L[idx].sum(1) / CL[idx].sum(1) - H[idx].sum(1) / CH[idx].sum(1)
        a_lo, a_hi = 100 * lo_["ae"].mean(), 100 * hi_["ae"].mean()
        rows.append({"track x trip": k, "low n": len(lo_), "high n": len(hi_),
                     "low less high lbsc": lo_["lbsc"].mean() - hi_["lbsc"].mean(),
                     "lo": np.quantile(bs, 0.05), "hi": np.quantile(bs, 0.95), "ae low": a_lo, "ae high": a_hi})
    t = pd.DataFrame(rows)
    if not t.empty:
        t = t.sort_values("low less high lbsc").round(3)
    show(t, "the draw's spread by track and trip: low third less high third in lbsc (+ = low draws better), and "
            "the SP's miss on each")

    say("\n### pace and race shape")
    show(outcome_table(aw, ["trk", "actual_early"], 500), "what the early position was worth, by track (post-race "
         "position: the strength of the track's pace bias, not a forecast)")
    show(outcome_table(aw, ["trk", "proj_style"], 500), "the PROJECTED style by track (known before the off)")
    show(outcome_table(aw, ["trip", "proj_style"], 1000), "the projected style by trip")
    show(outcome_table(aw[aw["proj_style"] == "lead"], ["shape"], 300), "projected leaders by the race shape")
    show(outcome_table(aw[aw["proj_style"] == "lead"], ["trk", "shape"], 300), "projected leaders by track and shape")
    lr = aw[aw["lead_rank"] == 1]
    show(outcome_table(lr, ["trk"], 300), "the field's most likely leader (lead_rank 1), by track")

    say("\n### form: the last run, turf to all-weather")
    show(outcome_table(aw, "last surface", 500), "by the last run's surface")
    show(outcome_table(aw, "aw runs before", 500), "by runs on the all-weather before today")
    show(outcome_table(aw, ["last surface", "aw runs before"], 400), "last run's surface x all-weather experience")
    show(outcome_table(aw, "days since", 500), "by days since the last run")
    # how well each kind of earlier form ranks today's all-weather run: Spearman of the earlier lbsc with today's
    rows = []
    for name, col in (("the last run, whatever its surface", "last_lbsc"), ("the last all-weather run", "last_aw_lbsc"),
                      ("the last turf flat run", "last_turf_lbsc")):
        for sub, sel in (("all", aw.index), ("last run on turf", aw.index[aw["last surface"] == "turf flat"]),
                         ("last run on the all-weather", aw.index[aw["last surface"] == "all-weather"])):
            x = aw.loc[sel, [col, "lbsc"]].dropna()
            if len(x) < 500:
                continue
            rows.append({"form read": name, "runners": sub, "n": len(x),
                         "spearman with today's lbsc": round(x[col].corr(x["lbsc"], method="spearman"), 4)})
    show(pd.DataFrame(rows), "which form ranks today's all-weather run: the earlier run's lbsc against today's")
    both = aw[["last_aw_lbsc", "last_turf_lbsc", "lbsc"]].dropna()
    if len(both) > 1000:
        say(f"   horses with both an all-weather and a turf run before today ({len(both):,}): the all-weather run "
            f"{both['last_aw_lbsc'].corr(both['lbsc'], method='spearman'):.4f}, the turf run "
            f"{both['last_turf_lbsc'].corr(both['lbsc'], method='spearman'):.4f}")

    say("\n### intent")
    for c in INTENT:
        x = aw[aw[c] > 0]
        if len(x) >= 300:
            show(outcome_table(x.assign(angle=c), "angle", 300), f"intent angle {c} on the all-weather")
    if "it_class_change" in aw.columns:
        aw["class move"] = np.sign(pd.to_numeric(aw["it_class_change"], errors="coerce")).map(
            {-1.0: "up in class", 0.0: "same", 1.0: "down in class"}).fillna("?")
        show(outcome_table(aw, "class move", 500), "the class move (it_class_change: + = dropped)")


part_a()


# ========================================================================================================= B
@section
def load_oos():
    head("B. the served model (gate_stn) on the all-weather, out of sample")
    from research.strat100 import data_a  # noqa: E402
    from scripts import clv_betfair as cb  # noqa: E402
    try:
        oos, src = data_a._oos_frame("oos_gate_stn.csv", [(data_a.OOS_RUN, data_a.OOS_PREFIX),
                                                          (data_a.OOS_RUN_ST, data_a.OOS_PREFIX_ST)], {})
    except data_a.NoData as exc:
        say(str(exc))
        return None
    oos = oos[oos["race_date"].astype(str).str[:10] < HOLDOUT_FROM].copy()
    p = f"{OUT}/oos_gate_stn.csv"
    oos.to_csv(p, index=False)
    d = cb.load(p, "horse_racing.db", None, until=HOLDOUT_FROM)
    d["race_date"] = d["race_date"].astype(str).str[:10]
    if "fold_idx" not in d.columns and "fold_idx" in oos.columns:
        f = oos[KEY + ["fold_idx"]].copy()
        f["race_date"] = f["race_date"].astype(str).str[:10]
        d = d.merge(f.drop_duplicates(KEY), on=KEY, how="left")
    feat = ["code", "trk", "trip", "class", "kind", "draw", "draw_pct", "proj_style", "shape", "lead_rank", "p_lead",
            "pred_epf", "shape_exp_leaders", "last surface", "aw runs before", "aw_before", "days since", "dsl",
            "field", "season", "month", "trk x trip", "trk x class", "official_rating", "dist_furlongs"] + INTENT
    feat = [c for c in feat if c in h.columns]
    d = d.drop(columns=[c for c in feat if c in d.columns and c not in KEY]).merge(
        h[KEY + feat].drop_duplicates(KEY), on=KEY, how="left")
    d["e_model"] = np.abs(np.log(d["predicted_bfsp"] / d["bsp"]))
    d["e_morn"] = np.abs(np.log(d["morningwap"] / d["bsp"]))
    d["gap"] = d["e_model"] - d["e_morn"]
    d["signed"] = np.log(d["predicted_bfsp"] / d["bsp"])
    d["bsp band"] = pd.cut(d["bsp"], [1, 3, 6, 12, 25, 50, 1e9], labels=["<3", "3-6", "6-12", "12-25", "25-50", "50+"])
    say(f"{src}\njoined with a morning WAP and a BSP: {len(d):,} runners in {d['race'].nunique():,} races "
        f"({d['race_date'].min()} to {d['race_date'].max()}); with a history row: {int(d['code'].notna().sum()):,}")
    return d


d = load_oos()


@section
def part_b(d):
    show(model_table(d, "code", 500), "by code: the model's error, the morning price's, the gap, the bias "
                                     "(negative: our price shorter than the BSP)")
    a = d[d["code"] == "aw"]
    for seg in ("trk", "class", "trk x class", "trip", "trk x trip", "kind", "field", "bsp band", "draw", "proj_style",
                "shape", "last surface", "aw runs before", "days since", "season"):
        show(model_table(a, seg, 200), f"all-weather by {seg}")
    for c in INTENT:
        x = a[a[c] > 0]
        if len(x) >= 200:
            show(model_table(x.assign(angle=c), "angle", 200), f"all-weather, intent angle {c}")


if d is not None:
    part_b(d)


# ========================================================================================================= C
@section
def part_c(d):
    head("C. THE TEST: an all-weather correction member, walk-forward by fold (registered: aw-review-1207)")
    import lightgbm as lgb
    if "fold_idx" not in d.columns:
        say("no data found: the out-of-sample file has no fold_idx; the test cannot be run walk-forward")
        return
    num = ["lp", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders", "lead_rank", "aw_before", "dsl", "nrun",
           "official_rating", "month", "dist"] + INTENT
    cat = ["trk", "class", "kind", "last surface"]
    d = d.copy()
    d["lp"] = np.log(d["predicted_bfsp"])
    d["nrun"] = d.groupby("race")["horse_name"].transform("size")
    d["dist"] = pd.to_numeric(d["dist_furlongs"], errors="coerce") if "dist_furlongs" in d.columns else np.nan
    d["y"] = np.log(d["bsp"] / d["predicted_bfsp"])
    for c in cat:
        d[c] = d[c].astype("category")
    for c in num:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    X = num + cat
    params = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7)
    results = {}
    for code in ("aw", "flat"):
        s = d[d["code"] == code].copy()
        s["fold_idx"] = pd.to_numeric(s["fold_idx"], errors="coerce")
        s = s[s["fold_idx"].notna()]
        folds = sorted(s["fold_idx"].unique())
        s["new_lp"] = np.nan
        for k in folds[1:]:
            tr, te = s[s["fold_idx"] < k], s[s["fold_idx"] == k]
            if len(tr) < 3000 or te.empty:
                continue
            mdl = lgb.train(params, lgb.Dataset(tr[X], tr["y"], categorical_feature=cat), num_boost_round=300)
            s.loc[te.index, "new_lp"] = te["lp"] + mdl.predict(te[X])
            if code == "aw" and k == folds[-1]:
                imp = pd.Series(mdl.feature_importance("gain"), index=X).sort_values(ascending=False)
                say("   the last fold's member, gain by input: " + ", ".join(f"{i} {v:.0f}" for i, v in imp.head(12).items()))
        s = s[s["new_lp"].notna()].copy()
        s["e_new"] = np.abs(s["new_lp"] - np.log(s["bsp"]))
        s["e_old"] = np.abs(s["lp"] - np.log(s["bsp"]))
        s["delta"] = s["e_new"] - s["e_old"]
        races = s["race"].unique()
        rsum = s.groupby("race")["delta"].sum().reindex(races).to_numpy()
        rcnt = s.groupby("race")["delta"].size().reindex(races).to_numpy()
        idx = rng.integers(0, len(races), size=(2000, len(races)))
        bs = rsum[idx].sum(1) / rcnt[idx].sum(1)
        fm = s.groupby("fold_idx")["delta"].agg(["sum", "size"])
        fidx = rng.integers(0, len(fm), size=(2000, len(fm)))
        fb = fm["sum"].to_numpy()[fidx].sum(1) / fm["size"].to_numpy()[fidx].sum(1)

        def sp(col):
            return s.groupby("race").apply(lambda g: g[col].corr(np.log(g["bsp"]), method="spearman")
                                           if len(g) > 2 else np.nan, include_groups=False).mean()
        sp_old, sp_new = sp("lp"), sp("new_lp")
        res = dict(runners=len(s), races=len(races), folds=len(fm), old=s["e_old"].mean(), new=s["e_new"].mean(),
                   delta=s["delta"].mean(), race_lo=np.quantile(bs, 0.05), race_hi=np.quantile(bs, 0.95),
                   fold_lo=np.quantile(fb, 0.05), fold_hi=np.quantile(fb, 0.95), spearman_old=sp_old,
                   spearman_new=sp_new)
        results[code] = res
        say(f"\n   {code}: {len(s):,} runners in {len(races):,} races over {len(fm)} scored folds; error "
            f"{res['old']:.4f} -> {res['new']:.4f}, paired {res['delta']:+.4f} (race {res['race_lo']:+.4f} to "
            f"{res['race_hi']:+.4f}; fold {res['fold_lo']:+.4f} to {res['fold_hi']:+.4f}); within-race Spearman "
            f"{sp_old:.4f} -> {sp_new:.4f}")
        if code == "aw":
            by = s.groupby("trk").agg(n=("delta", "size"), delta=("delta", "mean")).round(4)
            say("   all-weather paired change by track:\n" + by.to_string())
            by = s.groupby("class").agg(n=("delta", "size"), delta=("delta", "mean")).round(4)
            say("   by class:\n" + by.to_string())
    r = results.get("aw")
    if r:
        ok = (r["delta"] <= PASS_DELTA and r["race_hi"] < 0 and r["fold_hi"] < 0
              and r["spearman_new"] - r["spearman_old"] >= SPEARMAN_TOL)
        say(f"\n   READING (registered): {'PASS' if ok else 'FAIL'} - paired {r['delta']:+.4f} against the bar "
            f"{PASS_DELTA}; race interval upper {r['race_hi']:+.4f}; fold interval upper {r['fold_hi']:+.4f}; "
            f"Spearman change {r['spearman_new'] - r['spearman_old']:+.4f} (tolerance {SPEARMAN_TOL})")
        if "flat" in results:
            say(f"   beside it, descriptive (the control): turf flat paired {results['flat']['delta']:+.4f}")


if d is not None:
    part_c(d)


# ========================================================================================================= D
@section
def part_d():
    head("D. the live record on the all-weather (live_orders, mode live, 10 Oct on; CLV at the settled price)")
    con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
    lo = pd.read_sql_query("SELECT * FROM live_orders WHERE mode = 'live' AND race_date >= '2026-10-10' "
                           "AND event IN ('settle', 'commission')", con)
    card = pd.read_sql_query("SELECT DISTINCT market_id, venue, race_type, market_name FROM betfair_live_markets "
                             "WHERE market_type = 'WIN' AND race_date >= '2026-10-10'", con)
    con.close()
    for c in ("matched", "avg_price", "bsp", "pnl", "commission"):
        lo[c] = pd.to_numeric(lo[c], errors="coerce")
    lo["market_id"], card["market_id"] = lo["market_id"].astype(str), card["market_id"].astype(str)
    card = card.drop_duplicates("market_id")
    rtl = card["race_type"].fillna("").str.lower()
    card["aw"] = (rtl == "flat") & card["venue"].fillna("").str.lower().str.contains("|".join(AW_VENUES))
    lv = lo[(lo["event"] == "settle") & (lo["matched"] > 0) & (lo["bsp"] > 1) & (lo["avg_price"] > 1)].copy()
    lv = lv.merge(card[["market_id", "venue", "aw", "market_name"]], on="market_id", how="left")
    lv["aw"] = lv["aw"].fillna(False)
    lv["clv_v"] = lv["matched"] * (lv["avg_price"] / lv["bsp"] - 1.0)
    lv["band"] = pd.cut(lv["avg_price"], [1, 3, 6, 12, 25, 1e9], labels=["<3", "3-6", "6-12", "12-25", "25+"])
    lv["track"] = lv["venue"].fillna("?")

    def rci(g):
        days, inv = np.unique(g["race_date"], return_inverse=True)
        sn = np.bincount(inv, g["clv_v"], len(days))
        sd = np.bincount(inv, g["matched"], len(days))
        idx = rng.integers(0, len(days), size=(2000, len(days)))
        bs = sn[idx].sum(1) / sd[idx].sum(1)
        return pd.Series({"horses": len(g), "days": len(days), "matched": round(g["matched"].sum()),
                          "clv%": 100 * sn.sum() / sd.sum(), "lo%": 100 * np.quantile(bs, 0.05),
                          "hi%": 100 * np.quantile(bs, 0.95), "settled": round(g["pnl"].sum(), 2)})
    say(lv.groupby("aw").apply(rci, include_groups=False).round(2).to_string())
    a = lv[lv["aw"]]
    say("\nall-weather by track:\n" + a.groupby("track").apply(rci, include_groups=False).round(2).to_string())
    say("\nall-weather by price band:\n" + a.groupby("band", observed=True).apply(rci, include_groups=False).round(2).to_string())
    say("\nall-weather by race kind (market name):\n" + a.assign(k=np.where(
        a["market_name"].fillna("").str.contains("Hcap"), "handicap", np.where(
            a["market_name"].fillna("").str.contains(r"Mdn|Nov"), "novice/maiden", "other"))).groupby("k").apply(
        rci, include_groups=False).round(2).to_string())


part_d()
say("\ndone")

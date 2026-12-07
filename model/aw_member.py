"""The all-weather correction member, served on the card (the owner, 7 Dec 2026: "serve the all-weather correction").

Research: aw-review-1207 (found), aw-confirm-1207 (PASSED against the levelled price: -0.0023, race 90% -0.0032 to
-0.0014; Brier skill and concordance not resolved worse), aw-member-fit-1207 (fitted on every development fold of
gate_stn's out-of-sample prices, 2024-12-28 to 2026-03-27; research-query run 47789257266). The fitted files are in
data/models/aw_member/.

On an all-weather runner (race_code "aw"), the served price becomes

    price x exp(a) x exp(f)

with a the price level's constant (model/price_level.py mode const; fitted with the member) and f the member's
prediction of log(BSP / levelled price) from the runner's inputs, built here as research/aw_features.py built them:
track, class, kind, the last run's surface, the levelled log price, the draw (model/draw_curve), the style
projection and race shape (model/race_shape: p_lead, pred_epf, shape_exp_leaders, lead_rank), runs on the
all-weather before, days since, runners, official rating, month, trip and the intent flags (model/intent_features).
Every input is read from earlier days only. Other codes are left exactly as they were.

OFF unless AW_MEMBER_FILE names the meta file. Any failure leaves every price as it was and says so: the correction
never stops the predictions. The book-1 price is kept in predicted_bfsp_pre_aw and the factor in aw_factor, so a
non-runner update (predict_bfsp_today.without_non_runners) can apply it again; the probability column stays the
book-1 model's, as with the price level.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

AW_MEMBER_ENV = "AW_MEMBER_FILE"
HIST_FROM = "2018-01-01"            # the research frame's history (research/aw_features.HIST_FROM)
#: Venues that race on the all-weather only: a flat race there is all-weather even if the card left the surface empty.
AW_ONLY = ("chelmsfordcity", "kempton", "wolverhampton", "dundalk")
HIST_COLS = ["race_date", "race_time", "track", "horse_name", "trainer", "jockey_name", "race_type", "race_name",
             "race_class", "surface_type", "number_of_runners", "placing_numerical", "total_dst_bt", "dist_furlongs",
             "comment", "stall", "official_rating", "bfsp", "headgear", "horse_sex", "jockeys_claim", "career_runs",
             "going_description", "horse_age"]


def norm_track(s: pd.Series) -> pd.Series:
    t = s.fillna("").astype(str).str.lower().str.replace(r"\(.*?\)|\baw\b|all[- ]weather", "", regex=True)
    return t.str.replace(r"[^a-z]", "", regex=True)


def load(meta_path: str | os.PathLike):
    """(booster, meta) from the meta file and the model text beside it."""
    import lightgbm as lgb
    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text())
    booster = lgb.Booster(model_file=str(meta_path.with_name(meta.get("model_file", "aw_member.txt"))))
    return booster, meta


def code_of(df: pd.DataFrame) -> np.ndarray:
    """race_code, with a flat race at an all-weather-only venue counted all-weather when the surface is missing."""
    from model.race_shape import race_code
    code = race_code(df).to_numpy().astype(object)
    sf = df.get("surface_type", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    fix = (code == "flat") & (sf == "") & norm_track(df["track"]).isin(AW_ONLY).to_numpy()
    code[fix] = "aw"
    return code


def _history(db: str, before: str) -> pd.DataFrame:
    """race_results from HIST_FROM to the day before the frame's first, so the inputs read the history training did."""
    if not db or not os.path.exists(db):
        return pd.DataFrame()
    con = sqlite3.connect(f"file:{os.path.abspath(db)}?mode=ro", uri=True)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
        use = [c for c in HIST_COLS if c in cols]
        return pd.read_sql_query(f"SELECT {', '.join(use)} FROM race_results WHERE race_date >= ? AND race_date < ?",
                                 con, params=(HIST_FROM, before))
    finally:
        con.close()


KEY = ["race_date", "track", "race_time", "horse_name"]


def _keys(df: pd.DataFrame) -> pd.DataFrame:
    k = pd.DataFrame({"race_date": pd.to_datetime(df["race_date"], errors="coerce").dt.strftime("%Y-%m-%d"),
                      "track": df["track"].astype(str).str.strip(), "race_time": df["race_time"].astype(str).str.strip(),
                      "horse_name": df["horse_name"].astype(str).str.strip()}, index=df.index)
    return k


def card_inputs(frame: pd.DataFrame, card_mask, meta: dict, db: str | None = "horse_racing.db") -> pd.DataFrame:
    """The member's inputs for the card's rows of `frame` (the history plus the card, BEFORE the feature engine:
    only the raw columns are read, so the peak memory of the prediction job is not raised), one row per runner
    keyed by KEY. Every input reads earlier days only."""
    from model import race_shape as rs
    from model.draw_curve import draw_position
    card_mask = np.asarray(card_mask, bool)
    cols = [c for c in HIST_COLS if c in frame.columns]
    f = frame[cols].copy()
    f[KEY] = _keys(f)[KEY]
    f["_card"] = card_mask
    first = f["race_date"].min()
    if first and first > HIST_FROM:
        extra = _history(db, first)
        if len(extra):
            extra["race_date"] = extra["race_date"].astype(str).str[:10]
            extra["_card"] = False
            f = pd.concat([extra, f], ignore_index=True)
    f = f.sort_values(["race_date", "race_time", "track"], kind="stable").reset_index(drop=True)
    f["code"] = code_of(f)
    f = rs.add_run_outcomes(f)
    f = rs.add_run_styles(f)
    f = rs.add_style_projection(f)
    f = rs.add_race_shape(f)
    f["draw_pct"], _ = draw_position(f)
    intent = [c for c in meta["numeric"] if c.startswith("it_")]
    if intent:
        from model.intent_features import add_intent_features
        f, _ = add_intent_features(f)
    f["_d"] = pd.to_datetime(f["race_date"])
    f = f.sort_values(["horse_name", "_d", "race_time"], kind="stable").reset_index(drop=True)
    g = f.groupby("horse_name", sort=False)
    is_aw = (f["code"] == "aw").astype(int)
    f["aw_before"] = is_aw.groupby(f["horse_name"]).cumsum() - is_aw
    f["dsl"] = (f["_d"] - g["_d"].shift(1)).dt.days
    f["last surface"] = g["code"].shift(1).map({"aw": "all-weather", "flat": "turf flat", "hurdle": "jumps",
                                                 "chase": "jumps", "nhflat": "jumps"}).fillna("debut")
    f["trk"] = norm_track(f["track"])
    f["class"] = f.get("race_class", pd.Series("?", index=f.index)).fillna("?").astype(str).str.extract(r"(\d)")[0].fillna("?")
    rt = (f["race_type"].fillna("").astype(str).str.lower() + " "
          + f.get("race_name", pd.Series("", index=f.index)).fillna("").astype(str).str.lower())
    f["kind"] = np.where(rt.str.contains(r"handicap|nursery|h'cap|hcap"), "handicap",
                         np.where(rt.str.contains(r"novice|maiden"), "novice/maiden", "other non-handicap"))
    f["month"] = f["_d"].dt.month
    f["dist"] = pd.to_numeric(f.get("dist_furlongs"), errors="coerce")
    keep = ["code", "trk", "class", "kind", "last surface", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders",
            "lead_rank", "aw_before", "dsl", "official_rating", "month", "dist"] + intent
    return f.loc[f["_card"], KEY + keep].drop_duplicates(KEY).reset_index(drop=True)


def factors(inputs: pd.DataFrame, price: pd.Series, booster, meta: dict) -> pd.Series:
    """exp(a) x exp(f) for the all-weather rows; 1.0 elsewhere."""
    a = float(meta["level_const_a"])
    X = inputs.copy()
    X["lp"] = np.log(price.astype(float) * np.exp(a))
    for c in meta["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in meta["categorical"]:
        cats = meta["categories"][c]
        v = X[c].astype(str)
        X[c] = pd.Categorical(v.where(v.isin(cats)), categories=cats)      # a level never seen in training: missing
    aw = (X["code"] == "aw").to_numpy() & np.isfinite(X["lp"].to_numpy())
    fac = pd.Series(1.0, index=X.index)
    if aw.any():
        f = booster.predict(X.loc[aw, meta["numeric"] + meta["categorical"]])
        fac[aw] = np.exp(a) * np.exp(np.asarray(f, float))
    return fac


def prepare(frame: pd.DataFrame, card_mask, meta_path: str | None = None,
            db: str | None = "horse_racing.db"):
    """(booster, meta, inputs) when AW_MEMBER_FILE (or meta_path) names the member, else None. Any failure is logged
    and returns None: the prices are then left as they were."""
    meta_path = meta_path if meta_path is not None else os.environ.get(AW_MEMBER_ENV)
    if not meta_path:
        return None
    try:
        booster, meta = load(meta_path)
        inputs = card_inputs(frame, card_mask, meta, db=db)
        log.info(f"all-weather correction ({meta.get('tag')}): inputs for {len(inputs)} card runners, "
                 f"{int((inputs['code'] == 'aw').sum())} on the all-weather")
        return booster, meta, inputs, meta_path
    except Exception:  # noqa: BLE001
        log.warning(f"all-weather correction NOT prepared (prices will be unchanged):\n{traceback.format_exc()}")
        return None


def maybe_apply(target_df: pd.DataFrame, prepared) -> pd.DataFrame:
    """target_df with the correction applied to its all-weather rows, or unchanged when `prepared` is None or
    anything fails (logged). The rows are matched to the inputs by KEY."""
    if prepared is None:
        return target_df
    booster, meta, inputs, meta_path = prepared
    try:
        k = _keys(target_df)
        inp = k.merge(inputs, on=KEY, how="left")
        inp.index = target_df.index
        race = k["race_date"] + "|" + k["track"] + "|" + k["race_time"]
        inp["nrun"] = race.map(race.value_counts()).to_numpy()
        inp["code"] = inp["code"].fillna("?")
        raw = pd.to_numeric(target_df["predicted_bfsp"], errors="coerce")
        fac = factors(inp, raw, booster, meta)
        out = target_df.copy()
        out["predicted_bfsp_pre_aw"] = raw
        out["aw_factor"] = fac.to_numpy()
        out["predicted_bfsp"] = raw * out["aw_factor"]
        aw = fac.to_numpy() != 1.0
        by = inp.loc[aw].assign(f=fac[aw]).groupby("trk")["f"].agg(["size", "median", "min", "max"])
        log.info(f"all-weather correction applied ({meta.get('tag')}, {meta_path}): {int(aw.sum())} of {len(out)} "
                 f"runners; factor median {float(np.median(fac[aw])) if aw.any() else 1.0:.3f}; by track "
                 f"{by.round(3).to_dict('index')}; unmatched card rows {int(inp['trk'].isna().sum())}")
        return out
    except Exception:  # noqa: BLE001
        log.warning(f"all-weather correction NOT applied (prices unchanged):\n{traceback.format_exc()}")
        return target_df

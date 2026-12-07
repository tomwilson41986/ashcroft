"""The all-weather research frame: race_results from 2018 with outcomes, run styles, the style projection, race
shape, draw, intent and form, every pre-race column built from earlier days only. Shared by the all-weather queries
(research/queries/done/aw_review_1207.py built the same frame inline; aw_confirm_1207, aw_pace_1207 import it).

Read-only. The locked holdout (race dates 2026-03-28 on) is cut in the SQL and asserted.
"""
from __future__ import annotations

import sqlite3
import traceback

import numpy as np
import pandas as pd

from model import race_shape as rs
from model.form_windows import run_measures

HOLDOUT_FROM = "2026-03-28"
HIST_FROM = "2018-01-01"
KEY = ["race_date", "track", "race_time", "horse_name"]
AW_VENUES = ("southwell", "wolverhampton", "kempton", "lingfield", "newcastle", "chelmsford", "dundalk")
WANT = ["race_date", "race_time", "track", "horse_name", "trainer", "jockey_name", "race_type", "race_name",
        "race_class", "surface_type", "number_of_runners", "placing_numerical", "total_dst_bt", "dist_furlongs",
        "comment", "stall", "official_rating", "bfsp", "headgear", "horse_sex", "jockeys_claim", "career_runs",
        "going_description", "horse_age"]


def norm_track(s: pd.Series) -> pd.Series:
    t = s.fillna("").astype(str).str.lower().str.replace(r"\(.*?\)|\baw\b|all[- ]weather", "", regex=True)
    return t.str.replace(r"[^a-z]", "", regex=True)


def trip_band(f):
    return pd.cut(pd.to_numeric(f, errors="coerce"), [0, 6.25, 8.25, 12.25, 99], labels=["5-6f", "7-8f", "9-12f", "13f+"])


def build(db: str = "horse_racing.db", say=print, intent: bool = True) -> tuple[pd.DataFrame, list[str]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
    use = [c for c in WANT if c in cols]
    say(f"columns read: {len(use)} of {len(WANT)}; missing: {[c for c in WANT if c not in cols]}")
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

    m = run_measures(h)                                        # outcomes of the race itself (post-race)
    h["lbsc"], h["win"], h["ae"] = m["lbsc"], m["win"], m["ae"]
    nfp = m["nfp"]
    h["nfp_c"] = nfp - pd.Series(nfp).groupby(h["race"]).transform("mean").to_numpy()

    h = rs.add_run_outcomes(h)
    h = rs.add_run_styles(h)
    h = rs.add_style_projection(h)
    h = rs.add_race_shape(h)
    pc = h[["p_lead", "p_prom", "p_mid", "p_rear"]].to_numpy(dtype=float)
    h["proj_style"] = np.where(np.isfinite(pc).all(1), np.array(["lead", "prominent", "mid", "rear"])[np.nanargmax(
        np.nan_to_num(pc, nan=-1), axis=1)], "unknown")
    h["actual_early"] = pd.Series(h["rs_class"]).map({0: "led", 1: "prominent", 2: "mid", 3: "rear"}).fillna("no comment")
    h["shape"] = pd.Series(h["shape_bin"]).map({0: "no natural leader", 1: "one leader", 2: "contested"}).fillna("?")

    from model.draw_curve import draw_position
    h["draw_pct"], _ = draw_position(h)
    h["draw"] = pd.cut(h["draw_pct"], [-0.01, 1 / 3, 2 / 3, 1.01], labels=["low", "middle", "high"])

    intent_cols: list[str] = []
    if intent:
        try:
            from model.intent_features import ANGLES, add_intent_features
            h, _ = add_intent_features(h)
            intent_cols = [f"it_{a}" for a in ANGLES if f"it_{a}" in h.columns]
        except Exception:  # noqa: BLE001
            say(f"intent block failed:\n{traceback.format_exc()}")

    h["_d"] = pd.to_datetime(h["race_date"])
    h = h.sort_values(["horse_name", "_d", "race_time"], kind="stable").reset_index(drop=True)
    g = h.groupby("horse_name", sort=False)
    h["is_aw"] = (h["code"] == "aw").astype(int)
    h["aw_before"] = g["is_aw"].cumsum() - h["is_aw"]
    h["runs_before"] = g.cumcount()
    h["last_code"] = g["code"].shift(1)
    h["dsl"] = (h["_d"] - g["_d"].shift(1)).dt.days
    h["last surface"] = h["last_code"].map({"aw": "all-weather", "flat": "turf flat", "hurdle": "jumps",
                                            "chase": "jumps", "nhflat": "jumps"}).fillna("debut")
    h["trip"] = trip_band(h.get("dist_furlongs"))
    h["class"] = h.get("race_class", pd.Series("?", index=h.index)).fillna("?").astype(str).str.extract(r"(\d)")[0].fillna("?")
    rt = (h["race_type"].fillna("").astype(str).str.lower() + " "
          + h.get("race_name", pd.Series("", index=h.index)).fillna("").astype(str).str.lower())
    h["kind"] = np.where(rt.str.contains(r"handicap|nursery|h'cap|hcap"), "handicap",
                         np.where(rt.str.contains(r"novice|maiden"), "novice/maiden", "other non-handicap"))
    h["month"] = h["_d"].dt.month
    h = h.sort_values(["race_date", "race_time", "track", "horse_name"], kind="stable").reset_index(drop=True)
    return h, intent_cols

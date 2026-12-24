"""Handicap angles: where the weights and the mark disagree with the form.

A handicap weights each runner by its official rating, so a horse's chance turns on
whether its mark is right. The classic cases where it is not are visible before the
off (model/handicap_features.py, which was only ever tested against the result; the
screen against the best model's errors, research/queries/travel_residuals.py on 27
Sep, found them worth -2.3 x 10^-4 jointly, resolved):

    hca_wt_vs_mark              weight carried less what the mark implies within the
                                handicap (top weight less the rating gap): + for a
                                penalty or running from out of the handicap, - for a claim
    hca_lr_won                  won its last run
    hca_lr_win_margin_lbs       that win's margin in pounds at the trip
    hca_days_since_lr           days since the last run
    hca_lr_handicap             the last run was a handicap
    hca_mark_unchanged_after_win  won last time and runs off the same mark today
    hca_penalty_edge_lbs        in a handicap off an unchanged mark after a win: the
                                win's margin less a typical 6 lb penalty ("well in")
    hca_mark_vs_last_win        today's mark less the mark of its last win
    hca_wins_off_higher_mark    has won off a higher mark than today's

Under the 1130 switch (model/feature_fixes.py, off by default) hca_wt_vs_mark is the runner's weight less its
mark against the race's mode of that (FA-01), on the weight as the card prints it, before the claim (FA-02): the
claim is its own input (jockeys_claim_num), and a penalty or a run from out of the handicap still reads +.

Under the 1224 switch (off by default) as well: the mode of hca_wt_vs_mark is taken within the race's age group (3yo,
4yo and older on the Flat; 3yo, 4yo, 5yo and older over jumps), as a younger horse's weight already has its allowance
for age off it, and a lone runner of its age group has no reference: NaN (D6). A tie goes to the value on most distinct
marks, then the lower: a penalty only ever adds weight. And the mark today is set against the marks of runs in today's
pool only, the Flat with the all-weather or jumps, whose ratings are different scales (D11): the last four features.

"Last run" is the horse's last run on an earlier day, so a day's own results reach
none of its features; the weights and marks are the card's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model import feature_fixes
from model.form_windows import jumps_pool
from model.race_shape import day_index, race_key

FEATURES = ["hca_wt_vs_mark", "hca_lr_won", "hca_lr_win_margin_lbs", "hca_days_since_lr", "hca_lr_handicap",
            "hca_mark_unchanged_after_win", "hca_penalty_edge_lbs", "hca_mark_vs_last_win",
            "hca_wins_off_higher_mark"]
POST_RACE: set[str] = set()
_READS = ["raceid", "race_date", "race_time", "track", "horse_name", "race_type", "race_name", "official_rating",
          "pounds", "placing_numerical", "total_dst_bt", "dist_furlongs", "jockeys_claim"]
ASSUMED_PENALTY_LBS = 6.0
#: under the 1130 switch the live path marks the card's rows (feature_fixes.CARD_ROW), whose weight is as printed;
#: attach_as_trained passes the column to a block that names it here
CARD_FLAG = feature_fixes.CARD_ROW


def __getattr__(name: str):
    """READS, with the age (D6) under the 1224 switch only: a frame without ages still builds as it does today."""
    if name == "READS":
        return _READS + (["horse_age"] if feature_fixes.review() else [])
    raise AttributeError(name)


def _mode_reference(d: np.ndarray, race: np.ndarray, orr: np.ndarray, use: np.ndarray,
                    level: bool = False) -> np.ndarray:
    """FA-01: each race's reference (weight less rating), from the runners in `use`: the value most of them share;
    a tie for most between values goes to the one the top-rated runner holds (the highest rating among the tied
    values' runners); no value shared by two runners, the median. NaN where the race has no such runner.
    `level` (D6): a tie goes to the value held on the most distinct marks, then the lowest."""
    out = np.full(len(d), np.nan)
    if not use.any():
        return out
    t = pd.DataFrame({"race": race[use], "v": np.round(d[use], 1), "orr": orr[use]})
    cell = t.groupby(["race", "v"], sort=True).agg(cnt=("orr", "size"), top=("orr", "nunique" if level else "max"))
    cell = cell.reset_index().sort_values(["race", "cnt", "top", "v"], ascending=[True, False, False, level],
                                          kind="stable")
    best = cell.drop_duplicates("race").set_index("race")
    med = t.groupby("race")["v"].median()
    held = best["cnt"] >= 2
    if level:                               # two runners apart: the lower too, not the point halfway between them
        held |= (t.groupby("race").size() == 2).reindex(best.index)
    ref = best["v"].where(held, med.reindex(best.index))
    out[:] = pd.Series(race).map(ref).to_numpy(float)
    return out


def _name_codes(s: pd.Series) -> np.ndarray:
    t = s.fillna("").astype(str).str.strip().str.lower()
    bad = t.isin(["", "nan", "none"]).to_numpy()
    return np.where(bad, -1, pd.factorize(t, sort=True)[0]).astype(np.int64)


def build(df: pd.DataFrame) -> pd.DataFrame:
    from model.perf_figures import lbs_per_length, winning_margin
    n = len(df)
    day = day_index(df)
    rk = race_key(df)
    race = pd.factorize(rk, sort=True)[0]
    h = _name_codes(df["horse_name"])
    text = (df["race_type"].fillna("").astype(str) + " " + df["race_name"].fillna("").astype(str)).str.lower()
    hcap = feature_fixes.says_handicap(text, "handicap").to_numpy().astype(float)
    orr = pd.to_numeric(df["official_rating"], errors="coerce").where(lambda s: s > 0).to_numpy(float)
    wt = pd.to_numeric(df["pounds"], errors="coerce").where(lambda s: s > 0).to_numpy(float)
    pos = pd.to_numeric(df["placing_numerical"], errors="coerce").to_numpy(float)
    won = np.where(np.isfinite(pos), (pos == 1).astype(float), np.nan)
    dist = pd.to_numeric(df["dist_furlongs"], errors="coerce").fillna(8.0).to_numpy(float)
    src = df[["race_date", "race_time", "track", "placing_numerical", "total_dst_bt"]].copy()
    src["raceid"] = rk.to_numpy()
    margin_lbs = np.where(pos == 1, winning_margin(src).to_numpy(float) * lbs_per_length(dist), np.nan)

    review = feature_fixes.review()
    jumps = jumps_pool(df) if review else np.zeros(n, dtype=np.int64)

    # today's card: weight against mark, within handicaps
    if feature_fixes.active():
        # FA-02 (audit 24 Nov): the weight as the card prints it, before the jockey's claim, in training as live.
        # The results table records the weight after the claim (it differs from the card's by exactly the claim on
        # 21.3% of runners: ledger card-inputs-swap-1110); the 06:00 card prints it before, and serving it after
        # the claim was tested and refused (card-weight-check-1111). So the table's rows get their claim back and
        # the card's rows (feature_fixes.CARD_ROW, set by the live path) are read as printed.
        claim = pd.to_numeric(df["jockeys_claim"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
        on_card = (pd.to_numeric(df[CARD_FLAG], errors="coerce").fillna(0.0).to_numpy(float) > 0
                   if CARD_FLAG in df.columns else np.zeros(n, dtype=bool))
        wt_card = np.where(on_card, wt, wt + claim)
        # FA-01: each runner's (weight - rating) against the race's mode of it over the rated runners, not the top
        # weight less the top rating (two different runners: one claim or penalty on either moved the whole field)
        d = wt_card - orr
        use = (hcap > 0) & np.isfinite(d)
        if review:
            # D6: within the age group; a lone one has no reference (the usual gap between age groups is not known)
            age = pd.to_numeric(df["horse_age"], errors="coerce").fillna(0).to_numpy(float)
            group = race * 10 + np.minimum(age, np.where(jumps == 1, 5, 4)).astype(np.int64)
            use &= pd.Series(use.astype(int)).groupby(group).transform("sum").to_numpy() > 1
            ref = _mode_reference(d, group, orr, use, level=True)
        else:
            ref = _mode_reference(d, race, orr, use)
        wt_vs_mark = np.where(hcap > 0, d - ref, np.nan)
    else:
        top_wt = pd.Series(wt).groupby(race).transform("max").to_numpy(float)
        top_or = pd.Series(orr).groupby(race).transform("max").to_numpy(float)
        wt_vs_mark = np.where(hcap > 0, wt - (top_wt - (top_or - orr)), np.nan)

    def history(key):
        """Each row's last run on an earlier day and the wins up to it, among the runs with the same key."""
        o = np.lexsort((race, day, key))
        hs, ds = key[o], day[o]
        idx = np.arange(n)
        new_h = np.r_[True, hs[1:] != hs[:-1]]
        new_day = new_h | np.r_[True, ds[1:] != ds[:-1]]
        day_start = np.maximum.accumulate(np.where(new_day, idx, 0))
        prev = day_start - 1
        valid = (prev >= 0) & (hs >= 0)
        valid &= np.where(prev >= 0, hs[np.maximum(prev, 0)] == hs, False)
        p = np.maximum(prev, 0)
        won_s, or_s = won[o], orr[o]
        win_or = pd.Series(np.where(won_s == 1, or_s, np.nan))
        grp = pd.Series(hs)
        last_win_or = win_or.groupby(grp).ffill().to_numpy(float)              # up to and including each row
        max_win_or = win_or.groupby(grp).cummax().groupby(grp).ffill().to_numpy(float)

        def at_prev(arr_sorted):
            full = np.full(n, np.nan)
            full[o] = np.where(valid, arr_sorted[p], np.nan)
            return full

        return {"won": at_prev(won_s), "margin": at_prev(margin_lbs[o]), "day": at_prev(ds.astype(float)),
                "hcap": at_prev(hcap[o]), "or": at_prev(or_s), "last_win_or": at_prev(last_win_or),
                "max_win_or": at_prev(max_win_or)}

    last = history(h)
    own = history(np.where(h >= 0, h * 2 + jumps, -1)) if review else last       # D11: the runs in today's pool
    unchanged = np.where(np.isfinite(own["won"]) & np.isfinite(orr) & np.isfinite(own["or"]),
                         ((own["won"] == 1) & (orr == own["or"])).astype(float), np.nan)
    mx = own["max_win_or"]
    cols = {"hca_wt_vs_mark": wt_vs_mark, "hca_lr_won": last["won"], "hca_lr_win_margin_lbs": last["margin"],
            "hca_days_since_lr": day - last["day"], "hca_lr_handicap": last["hcap"],
            "hca_mark_unchanged_after_win": unchanged,
            "hca_penalty_edge_lbs": np.where((unchanged == 1) & (hcap > 0), own["margin"] - ASSUMED_PENALTY_LBS, np.nan),
            "hca_mark_vs_last_win": orr - own["last_win_or"],
            "hca_wins_off_higher_mark": np.where(np.isfinite(mx) & np.isfinite(orr), (mx > orr).astype(float), np.nan)}
    new = pd.DataFrame(cols, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

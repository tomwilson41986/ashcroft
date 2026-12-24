"""The 60 strongest served inputs offered a second time.

All three served members are fitted with extra_trees: at each node LightGBM tries ONE random cut a feature, so an input's
chance of a good cut is fixed at one draw whatever it is worth, and 1,335 inputs share the draws. The feature review of
24 Dec 2026 found that copies are not neutral there: in a small stand-in model on the development rows, giving 21 form
windows twice cut the error by 0.0018 (0.0015 to 0.0021, the same sign at three seeds), and by nothing (-0.0001) with
extra_trees off. A copy is a second random cut on the inputs that matter, half way to an ordinary tree on those alone.

No new information: `dx_<name>` is the column itself. The 60 are the inputs with the most split gain summed over the
served members (feature-audit-1224), the card's categories and context columns left out (a block may not read them).
"""

from __future__ import annotations

import pandas as pd

SOURCES = [
    "db_x", "nb_m3_rel", "mr_share", "rw_PMW5_z", "rr_PMW3_z", "im_level_z", "hca_wt_vs_mark", "cr_sum_m_z",
    "rw_fv_nfp_s8_z", "rr_PMW10_z", "db_pred", "rr_LR_LB_z", "et_win", "nb_l1", "mm_exp_n", "mr_lshare",
    "fw_lbsc_l1", "db_x_vs_mr", "hm_lbs_l1", "rPMW3", "rPMW10", "mm_exp_l", "rr_LRNFP_z", "fv_lbpf_l1",
    "mm_exp_t", "hm_or_vs_top", "rw_fv_nfp_s8_gap", "et_z", "rr_LRNFP_gap", "mr_gap", "db_vs_mr", "mr_z",
    "rw_fv_nfp_e3_gap", "fw_lbs_l1", "fr_days_since_code", "nb_best5_rel", "fv_lbrel_l1", "cl_lbs",
    "fw_lbsc_w3", "cr_sum_m", "rPMW5", "dm_stage_mkt_z", "rr_trainer_track_win_rate_z", "draw_field_weight",
    "rr_horse_age_z", "OFS1", "cw_tr_nfp_l20", "cr_jk_delta_m", "LR_ORR2", "fr_gap_vs_usual", "rw_fv_nfp_e3_z",
    "rr_fr_gap_vs_usual_z", "mm_m_l1", "rr_LR_RACE_RB_z", "rw_preracetrainercareerWIV_z",
    "rw_preracetrainercareerWAX_z", "draw_bias_ev_course", "im_n_trainer", "fw_mkt_l1", "rr_career_runs_z"]
FEATURES = [f"dx_{c}" for c in SOURCES]
POST_RACE: set[str] = set()
READS = ["raceid", "race_date", "race_time", "track", "horse_name"] + SOURCES
AFTER = ("market_rating", "connections_rating", "pedigree_bayes", "debut_market", "market_metrics", "debut", "collateral",
         "connection_windows", "expected_time", "form_variants", "handicap_angles", "hrb_machine", "improvement",
         "nbl_rating", "race_relative", "race_relative_wide")
ENGINE = ("form_windows", "freshness")


def build(df: pd.DataFrame) -> pd.DataFrame:
    new = pd.DataFrame({f"dx_{c}": df[c].to_numpy() for c in SOURCES}, index=df.index)
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)

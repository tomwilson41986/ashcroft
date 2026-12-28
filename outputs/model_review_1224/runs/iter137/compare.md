# iter137-drop-composite-repeats: 12 variant(s) against the base, recipe served

| variant | paired error (90% CI) | rank 1 | Brier skill vs base (90% CI) | concordance | decision |
|---|---|---|---|---|---|
| fxhm_stn | -0.0202 (-0.0209 to -0.0193) | -0.0097 | +0.00270 (+0.00179 to +0.00359) | +0.00371 | **replaces the base** |
| fxhm_drop | -0.0203 (-0.0210 to -0.0194) | -0.0093 | +0.00313 (+0.00223 to +0.00413) | +0.00320 | **replaces the base** |
| fxhm_cx | -0.0324 (-0.0333 to -0.0315) | -0.0145 | +0.00467 (+0.00359 to +0.00583) | +0.00538 | **replaces the base** |
| fxhm_rep | -0.0204 (-0.0211 to -0.0195) | -0.0099 | +0.00258 (+0.00173 to +0.00352) | +0.00266 | **replaces the base** |
| fxhm_stn_s7 | -0.0204 (-0.0211 to -0.0195) | -0.0093 | +0.00250 (+0.00165 to +0.00339) | +0.00309 | **replaces the base** |
| fxhm_drop_s7 | -0.0199 (-0.0206 to -0.0190) | -0.0100 | +0.00242 (+0.00160 to +0.00332) | +0.00243 | **replaces the base** |
| fxhm_cx_s7 | -0.0325 (-0.0334 to -0.0316) | -0.0139 | +0.00455 (+0.00346 to +0.00576) | +0.00557 | **replaces the base** |
| fxhm_rep_s7 | -0.0200 (-0.0208 to -0.0192) | -0.0098 | +0.00256 (+0.00171 to +0.00348) | +0.00233 | **replaces the base** |
| stn2 | -0.0216 (-0.0222 to -0.0207) | -0.0102 | +0.00279 (+0.00193 to +0.00364) | +0.00360 | **replaces the base** |
| drop2 vs stn2 | +0.0002 (-0.0000 to +0.0005) | +0.0000 | +0.00017 (-0.00007 to +0.00044) | -0.00085 | base stands |
| cx2 vs stn2 | -0.0120 (-0.0126 to -0.0114) | -0.0047 | +0.00196 (+0.00123 to +0.00269) | +0.00212 | **replaces the base** |
| rep2 vs stn2 | +0.0001 (-0.0002 to +0.0004) | -0.0004 | -0.00004 (-0.00025 to +0.00023) | -0.00102 | base stands |

# oos_fxhm_stn.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3693**
- paired difference **-0.0202** (90% CI -0.0209 to -0.0193) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0218 to -0.0187; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0884, median -0.0711, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79981, paired -0.00712 (90% CI -0.00747 to -0.00674); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2405       0.2308 -0.0097 -0.0108 -0.0084
   2 15549    0.2973       0.2830 -0.0144 -0.0159 -0.0128
   3 15512    0.3421       0.3242 -0.0178 -0.0197 -0.0160
  8+ 39993    0.4706       0.4456 -0.0250 -0.0266 -0.0232
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3583 -0.0189 -0.0199 -0.0180
  jumps 58582   6575    0.4068       0.3848 -0.0219 -0.0232 -0.0207
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0290 | +0.00270 (+0.00179 to +0.00359) |
| log loss | 0.29466 | 0.29372 | |
| winner-vs-loser concordance | 0.73254 | 0.73625 | +0.00371 (+0.00247 to +0.00497) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -3.09% (-5.38 to -0.79) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_drop.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_drop: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine without sire_runners,damsire_runners,track_draw_bias,EXP_RB10,EXP_RB3,EXP_RB5,LR10COUNT,LR10_ORR2,LR10wsum,LR3COUNT,LR3wsum,LR5COUNT,LR5wsum,LR_RACE_RB,OFS1,OFS10,OFS3,OFS5,RACE_RB,bk_jk_rides_on_horse,cl_links,cl_net,class_change,course_avg_nfp,course_experience,cr_jk_change,cr_tr_m_sd,dist_experience,draw_field_weight,draw_front_advantage,draw_holdup_effect,draw_nr_shift,draw_pref_match,draw_x_pace,et_inputs,ff_l1_n1_adj,ff_l1_n2_adj,ff_l1_n3_adj,ff_l1_n3_ae,ff_l1_n3_wr,ff_l3_n3_wr,fl_l3_ae,fv_lbc_l1,fv_lblog_l1,fv_nfp0_car,fv_nfp0_d365,fv_nfp0_e6,fv_nfp0_m3,fv_nfp0_m5,fw_mkt_l1,fw_nfp_car,fw_nfp_l1,fw_nfp_m3,fw_nfp_m5,fw_rsr_car,fw_rsr_l1,fw_rsr_m3,fw_rsr_m5,going_experience,gr_first_blnk,gr_first_ckpc,gr_first_hood,gr_first_tt,gr_tr_first_f,gr_tr_more_f,gr_tt_off,gr_tt_on,h2h_last_net,h2h_net,hca_days_since_lr,hca_lr_won,headgear_removed,hm_cls_m3,hm_cls_move,hm_dslw,hm_dsr,hm_fig_l1,hm_fig_m3,hm_h_n_dist,hm_h_n_going,hm_h_n_td,hm_h_win_car,hm_lr_fav_rank,hm_pr_l1,hm_pr_w10,hm_runs,horseNFPrank,horseRBrank,horseWOArank,horse_track_runs,horse_track_win_rate,im_n_track,is_declining,is_improving,it_ae_class_drop,it_ae_code_switch,it_debut,jockeyWOArank,jockeys_claim_num,keen_front_risk,lead_competition,or_off_peak,p2_race_n_forward,p2_rivals_ahead,pb_dam_m_sd,pb_dam_s_sd,pb_sire_m_sd,pb_sire_s_sd,pl_mark_d1,pl_prize_vs_last,pl_runs_since_win,pl_tr_prize_up_s,pl_tr_repeat_s,pred_back_pct,pred_n_front,pred_pace_pressure,pred_pace_scenario,preracehorsecareerRB,preracehorsecareerWOA,preracejockeycareerWOA,preracetrainercareerWOA,rConsistency,rDSLR,rDistApt,rDrawAdvComposite,rDrawBiasAlign,rDrawBiasEV,rEPF2_LR,rEXP_RB5,rFCS,rFSS,rGoingDrawAlign,rGoingPref,rHorseDrawPref,rLeadProb,rNFPAccel,rNFPLR5,rOFS10,rOFS3,rOFS5,rPaceAdvantage,rPaceSuit,rPredEarlyPos,rStyleConsistency,rTrackStyleFit,racepacescore,rail_move_yards,rr_OFS1_gap,rr_OFS1_z,rr_OFS3_gap,rr_OFS3_z,rr_OFS5_gap,rr_OFS5_z,rr_career_runs_gap,rw_EXP_RB5_gap,rw_EXP_RB5_z,rw_OFS10_gap,rw_OFS10_z,rw_horse_track_nfp_gap,rw_horse_track_nfp_z,rw_preracehorsecareerRB_gap,rw_preracehorsecareerRB_z,rw_preracehorsecareerRuns_gap,rw_preracehorsecareerWOA_gap,rw_preracehorsecareerWOA_z,rw_preracejockeycareerWOA_gap,rw_preracejockeycareerWOA_z,rw_preracetrainercareerWOA_gap,rw_preracetrainercareerWOA_z,surface_runs,tf_n,totaljockeyrides,trainerWOArank,trainerjockeyWOA,tv_n_meeting with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3691**
- paired difference **-0.0203** (90% CI -0.0210 to -0.0194) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0216 to -0.0192; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0880, median -0.0698, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79988, paired -0.00704 (90% CI -0.00741 to -0.00670); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo  ci_hi
   1 15549    0.2400       0.2307 -0.0093 -0.0105 -0.008
   2 15549    0.2969       0.2823 -0.0146 -0.0161 -0.013
   3 15512    0.3425       0.3246 -0.0179 -0.0198 -0.016
  8+ 39993    0.4704       0.4447 -0.0257 -0.0272 -0.024
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772        0.358 -0.0192 -0.0202 -0.0182
  jumps 58582   6575    0.4068        0.385 -0.0218 -0.0230 -0.0206
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0286 | +0.00313 (+0.00223 to +0.00413) |
| log loss | 0.29466 | 0.29362 | |
| winner-vs-loser concordance | 0.73254 | 0.73574 | +0.00320 (+0.00196 to +0.00455) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -1.89% (-4.27 to +0.19) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_cx.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_cx: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,composite without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3570**
- paired difference **-0.0324** (90% CI -0.0333 to -0.0315) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0338 to -0.0313; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0787, median -0.0625, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79623, paired -0.01070 (90% CI -0.01110 to -0.01028); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2397       0.2253 -0.0145 -0.0161 -0.0130
   2 15549    0.2946       0.2726 -0.0220 -0.0239 -0.0198
   3 15512    0.3401       0.3124 -0.0277 -0.0299 -0.0255
  8+ 39993    0.4714       0.4300 -0.0414 -0.0434 -0.0394
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3461 -0.0311 -0.0322 -0.0300
  jumps 58582   6575    0.4068       0.3725 -0.0343 -0.0358 -0.0329
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0270 | +0.00467 (+0.00359 to +0.00583) |
| log loss | 0.29466 | 0.29309 | |
| winner-vs-loser concordance | 0.73254 | 0.73792 | +0.00538 (+0.00392 to +0.00671) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -1.58% (-3.91 to +0.59) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_rep.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_rep: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,repeats without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3690**
- paired difference **-0.0204** (90% CI -0.0211 to -0.0195) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0213 to -0.0197; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0875, median -0.0700, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79975, paired -0.00718 (90% CI -0.00752 to -0.00680); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2400       0.2302 -0.0099 -0.0111 -0.0086
   2 15549    0.2971       0.2822 -0.0150 -0.0164 -0.0133
   3 15512    0.3423       0.3246 -0.0177 -0.0198 -0.0156
  8+ 39993    0.4705       0.4449 -0.0257 -0.0274 -0.0239
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3576 -0.0196 -0.0206 -0.0186
  jumps 58582   6575    0.4068       0.3853 -0.0215 -0.0228 -0.0203
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0291 | +0.00258 (+0.00173 to +0.00352) |
| log loss | 0.29466 | 0.29375 | |
| winner-vs-loser concordance | 0.73254 | 0.73521 | +0.00266 (+0.00145 to +0.00394) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -3.39% (-5.62 to -1.27) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_stn_s7.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_stn_s7: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 --seed 7 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3690**
- paired difference **-0.0204** (90% CI -0.0211 to -0.0195) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0217 to -0.0194; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0880, median -0.0697, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79987, paired -0.00706 (90% CI -0.00739 to -0.00673); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2408       0.2315 -0.0093 -0.0105 -0.0080
   2 15549    0.2968       0.2832 -0.0137 -0.0153 -0.0121
   3 15512    0.3421       0.3238 -0.0183 -0.0204 -0.0165
  8+ 39993    0.4703       0.4446 -0.0258 -0.0276 -0.0241
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3579 -0.0193 -0.0202 -0.0183
  jumps 58582   6575    0.4068       0.3849 -0.0219 -0.0231 -0.0207
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0292 | +0.00250 (+0.00165 to +0.00339) |
| log loss | 0.29466 | 0.29378 | |
| winner-vs-loser concordance | 0.73254 | 0.73563 | +0.00309 (+0.00184 to +0.00434) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -2.15% (-4.39 to +0.07) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_drop_s7.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_drop_s7: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine without sire_runners,damsire_runners,track_draw_bias,EXP_RB10,EXP_RB3,EXP_RB5,LR10COUNT,LR10_ORR2,LR10wsum,LR3COUNT,LR3wsum,LR5COUNT,LR5wsum,LR_RACE_RB,OFS1,OFS10,OFS3,OFS5,RACE_RB,bk_jk_rides_on_horse,cl_links,cl_net,class_change,course_avg_nfp,course_experience,cr_jk_change,cr_tr_m_sd,dist_experience,draw_field_weight,draw_front_advantage,draw_holdup_effect,draw_nr_shift,draw_pref_match,draw_x_pace,et_inputs,ff_l1_n1_adj,ff_l1_n2_adj,ff_l1_n3_adj,ff_l1_n3_ae,ff_l1_n3_wr,ff_l3_n3_wr,fl_l3_ae,fv_lbc_l1,fv_lblog_l1,fv_nfp0_car,fv_nfp0_d365,fv_nfp0_e6,fv_nfp0_m3,fv_nfp0_m5,fw_mkt_l1,fw_nfp_car,fw_nfp_l1,fw_nfp_m3,fw_nfp_m5,fw_rsr_car,fw_rsr_l1,fw_rsr_m3,fw_rsr_m5,going_experience,gr_first_blnk,gr_first_ckpc,gr_first_hood,gr_first_tt,gr_tr_first_f,gr_tr_more_f,gr_tt_off,gr_tt_on,h2h_last_net,h2h_net,hca_days_since_lr,hca_lr_won,headgear_removed,hm_cls_m3,hm_cls_move,hm_dslw,hm_dsr,hm_fig_l1,hm_fig_m3,hm_h_n_dist,hm_h_n_going,hm_h_n_td,hm_h_win_car,hm_lr_fav_rank,hm_pr_l1,hm_pr_w10,hm_runs,horseNFPrank,horseRBrank,horseWOArank,horse_track_runs,horse_track_win_rate,im_n_track,is_declining,is_improving,it_ae_class_drop,it_ae_code_switch,it_debut,jockeyWOArank,jockeys_claim_num,keen_front_risk,lead_competition,or_off_peak,p2_race_n_forward,p2_rivals_ahead,pb_dam_m_sd,pb_dam_s_sd,pb_sire_m_sd,pb_sire_s_sd,pl_mark_d1,pl_prize_vs_last,pl_runs_since_win,pl_tr_prize_up_s,pl_tr_repeat_s,pred_back_pct,pred_n_front,pred_pace_pressure,pred_pace_scenario,preracehorsecareerRB,preracehorsecareerWOA,preracejockeycareerWOA,preracetrainercareerWOA,rConsistency,rDSLR,rDistApt,rDrawAdvComposite,rDrawBiasAlign,rDrawBiasEV,rEPF2_LR,rEXP_RB5,rFCS,rFSS,rGoingDrawAlign,rGoingPref,rHorseDrawPref,rLeadProb,rNFPAccel,rNFPLR5,rOFS10,rOFS3,rOFS5,rPaceAdvantage,rPaceSuit,rPredEarlyPos,rStyleConsistency,rTrackStyleFit,racepacescore,rail_move_yards,rr_OFS1_gap,rr_OFS1_z,rr_OFS3_gap,rr_OFS3_z,rr_OFS5_gap,rr_OFS5_z,rr_career_runs_gap,rw_EXP_RB5_gap,rw_EXP_RB5_z,rw_OFS10_gap,rw_OFS10_z,rw_horse_track_nfp_gap,rw_horse_track_nfp_z,rw_preracehorsecareerRB_gap,rw_preracehorsecareerRB_z,rw_preracehorsecareerRuns_gap,rw_preracehorsecareerWOA_gap,rw_preracehorsecareerWOA_z,rw_preracejockeycareerWOA_gap,rw_preracejockeycareerWOA_z,rw_preracetrainercareerWOA_gap,rw_preracetrainercareerWOA_z,surface_runs,tf_n,totaljockeyrides,trainerWOArank,trainerjockeyWOA,tv_n_meeting with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 --seed 7 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3696**
- paired difference **-0.0199** (90% CI -0.0206 to -0.0190) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0214 to -0.0185; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0881, median -0.0702, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79997, paired -0.00696 (90% CI -0.00731 to -0.00662); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2406       0.2307 -0.0100 -0.0111 -0.0088
   2 15549    0.2970       0.2828 -0.0142 -0.0157 -0.0126
   3 15512    0.3415       0.3244 -0.0171 -0.0190 -0.0153
  8+ 39993    0.4707       0.4460 -0.0247 -0.0263 -0.0230
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3586 -0.0186 -0.0196 -0.0176
  jumps 58582   6575    0.4068       0.3851 -0.0217 -0.0230 -0.0205
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0293 | +0.00242 (+0.00160 to +0.00332) |
| log loss | 0.29466 | 0.29381 | |
| winner-vs-loser concordance | 0.73254 | 0.73497 | +0.00243 (+0.00117 to +0.00365) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -3.17% (-5.35 to -1.11) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_cx_s7.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_cx_s7: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,composite without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 --seed 7 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3569**
- paired difference **-0.0325** (90% CI -0.0334 to -0.0316) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0336 to -0.0318; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0788, median -0.0636, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79606, paired -0.01086 (90% CI -0.01130 to -0.01044); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2389       0.2250 -0.0139 -0.0154 -0.0125
   2 15549    0.2957       0.2737 -0.0220 -0.0239 -0.0198
   3 15512    0.3404       0.3125 -0.0279 -0.0300 -0.0254
  8+ 39993    0.4711       0.4299 -0.0413 -0.0433 -0.0391
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3458 -0.0314 -0.0327 -0.0302
  jumps 58582   6575    0.4068       0.3727 -0.0341 -0.0356 -0.0328
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0271 | +0.00455 (+0.00346 to +0.00576) |
| log loss | 0.29466 | 0.29307 | |
| winner-vs-loser concordance | 0.73254 | 0.73812 | +0.00557 (+0.00411 to +0.00682) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -1.34% (-3.63 to +0.94) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_fxhm_rep_s7.csv against oos_base.csv

*iter137-drop-composite-repeats / fxhm_rep_s7: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,repeats without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 --seed 7 with ASHCROFT_FEATURE_FIXES=1130; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3694**
- paired difference **-0.0200** (90% CI -0.0208 to -0.0192) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0211 to -0.0193; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0881, median -0.0705, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79987, paired -0.00705 (90% CI -0.00741 to -0.00671); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2396       0.2298 -0.0098 -0.0109 -0.0084
   2 15549    0.2986       0.2847 -0.0138 -0.0153 -0.0122
   3 15512    0.3410       0.3230 -0.0180 -0.0199 -0.0161
  8+ 39993    0.4707       0.4456 -0.0252 -0.0268 -0.0235
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3582 -0.0190 -0.0201 -0.0180
  jumps 58582   6575    0.4068       0.3854 -0.0214 -0.0228 -0.0203
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0291 | +0.00256 (+0.00171 to +0.00348) |
| log loss | 0.29466 | 0.29380 | |
| winner-vs-loser concordance | 0.73254 | 0.73487 | +0.00233 (+0.00120 to +0.00364) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -3.51% (-5.87 to -1.27) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_stn2.csv against oos_base.csv

*iter137-drop-composite-repeats / stn2: the geometric mean of fxhm_stn, fxhm_stn_s7, renormalised per race; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3894**, variant **0.3679**
- paired difference **-0.0216** (90% CI -0.0222 to -0.0207) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0229 to -0.0204; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1008, median -0.0774, book 1.0000; variant mean -0.0887, median -0.0706, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.80692, variant 1.79934, paired -0.00759 (90% CI -0.00793 to -0.00724); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2405       0.2303 -0.0102 -0.0113 -0.0089
   2 15549    0.2972       0.2822 -0.0150 -0.0164 -0.0134
   3 15512    0.3421       0.3227 -0.0194 -0.0213 -0.0175
  8+ 39993    0.4703       0.4436 -0.0267 -0.0283 -0.0250
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3772       0.3568 -0.0204 -0.0214 -0.0194
  jumps 58582   6575    0.4068       0.3836 -0.0232 -0.0244 -0.0220
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0317 | -0.0289 | +0.00279 (+0.00193 to +0.00364) |
| log loss | 0.29466 | 0.29369 | |
| winner-vs-loser concordance | 0.73254 | 0.73614 | +0.00360 (+0.00240 to +0.00484) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.87% (-5.44 to -0.69) on 15,549 bets
- variant -2.40% (-4.63 to -0.27) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_drop2.csv against oos_stn2.csv

*iter137-drop-composite-repeats / drop2: the geometric mean of fxhm_drop, fxhm_drop_s7, renormalised per race; recipe served; read against stn2, not the base*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3679**, variant **0.3681**
- paired difference **+0.0002** (90% CI -0.0000 to +0.0005) — negative favours the variant
- **no difference the data can resolve**
- by fold (folds resampled whole): 90% CI +0.0001 to +0.0004; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0887, median -0.0706, book 1.0000; variant mean -0.0885, median -0.0704, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79934, variant 1.79944, paired +0.00010 (90% CI +0.00000 to +0.00019); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo  ci_hi
   1 15549    0.2296       0.2296  0.0000 -0.0004 0.0005
   2 15549    0.2820       0.2816 -0.0004 -0.0010 0.0002
   3 15512    0.3226       0.3231  0.0005 -0.0002 0.0012
  8+ 39993    0.4432       0.4435  0.0003 -0.0003 0.0008
```

## By code

```
   code     n  races  err_base  err_variant  delta   ci_lo  ci_hi
flat/aw 83285   8974    0.3568       0.3571 0.0002 -0.0001 0.0006
  jumps 58582   6575    0.3836       0.3838 0.0002 -0.0002 0.0006
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0289 | -0.0287 | +0.00017 (-0.00007 to +0.00044) |
| log loss | 0.29369 | 0.29365 | |
| winner-vs-loser concordance | 0.73614 | 0.73529 | -0.00085 (-0.00142 to -0.00020) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.40% (-4.63 to -0.27) on 15,549 bets
- variant -2.71% (-5.20 to -0.56) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **no**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **no**

**The default stands.**



# oos_cx2.csv against oos_stn2.csv

*iter137-drop-composite-repeats / cx2: the geometric mean of fxhm_cx, fxhm_cx_s7, renormalised per race; recipe served; read against stn2, not the base*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3679**, variant **0.3559**
- paired difference **-0.0120** (90% CI -0.0126 to -0.0114) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0125 to -0.0113; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0887, median -0.0706, book 1.0000; variant mean -0.0791, median -0.0631, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79934, variant 1.79576, paired -0.00357 (90% CI -0.00386 to -0.00333); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2286       0.2239 -0.0047 -0.0059 -0.0037
   2 15549    0.2802       0.2723 -0.0079 -0.0094 -0.0066
   3 15512    0.3216       0.3121 -0.0095 -0.0111 -0.0079
  8+ 39993    0.4438       0.4286 -0.0153 -0.0166 -0.0139
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3568       0.3449 -0.0119 -0.0128 -0.0110
  jumps 58582   6575    0.3836       0.3715 -0.0121 -0.0131 -0.0112
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0289 | -0.0269 | +0.00196 (+0.00123 to +0.00269) |
| log loss | 0.29369 | 0.29303 | |
| winner-vs-loser concordance | 0.73614 | 0.73826 | +0.00212 (+0.00100 to +0.00318) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.40% (-4.63 to -0.27) on 15,549 bets
- variant -1.03% (-3.38 to +1.23) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_rep2.csv against oos_stn2.csv

*iter137-drop-composite-repeats / rep2: the geometric mean of fxhm_rep, fxhm_rep_s7, renormalised per race; recipe served; read against stn2, not the base*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3679**, variant **0.3680**
- paired difference **+0.0001** (90% CI -0.0002 to +0.0004) — negative favours the variant
- **no difference the data can resolve**
- by fold (folds resampled whole): 90% CI -0.0005 to +0.0006; 4 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0887, median -0.0706, book 1.0000; variant mean -0.0883, median -0.0707, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79934, variant 1.79932, paired -0.00002 (90% CI -0.00012 to +0.00008); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo  ci_hi
   1 15549    0.2294       0.2290 -0.0004 -0.0008 0.0000
   2 15549    0.2815       0.2812 -0.0003 -0.0009 0.0003
   3 15512    0.3238       0.3240  0.0003 -0.0003 0.0009
  8+ 39993    0.4431       0.4431  0.0000 -0.0005 0.0006
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo  ci_hi
flat/aw 83285   8974    0.3568       0.3567 -0.0001 -0.0004 0.0002
  jumps 58582   6575    0.3836       0.3840  0.0004 -0.0000 0.0008
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0289 | -0.0289 | -0.00004 (-0.00025 to +0.00023) |
| log loss | 0.29369 | 0.29371 | |
| winner-vs-loser concordance | 0.73614 | 0.73512 | -0.00102 (-0.00165 to -0.00039) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.40% (-4.63 to -0.27) on 15,549 bets
- variant -3.23% (-5.57 to -1.06) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **no**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **no**

**The default stands.**



### Early-price trade on Betfair's morning prices: base
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +6.73% (+6.35 to +7.10), n=33,998
  model >=  22% shorter          +8.92% (+8.41 to +9.40), n=23,203
  model >=  35% shorter         +11.61% (+10.96 to +12.25), n=15,125
  model >=  22% LONGER          -14.52% (-14.84 to -14.20), n=29,321

Weight on the model beside the morning price: 0.533 (95% CI 0.525 to 0.542)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4520  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4558  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4462  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4338  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4298  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4311  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4159  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4196  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4215  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4425  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4729  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4496  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4177  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4230  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4437  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting      +7.37% (+6.02 to +8.71), n=3,561
  first 3 races of the day       +7.65% (+6.05 to +9.36), n=2,598
  race 10+ of the day            +9.74% (+9.17 to +10.32), n=16,050

By morning price band: the rule against every runner in the band
    1-4    rule  +3.35% (+2.12 to +4.63), n=1,118   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +6.81% (+6.13 to +7.53), n=5,232   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule  +8.27% (+7.53 to +9.01), n=8,177   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +11.52% (+10.51 to +12.47), n=8,676   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -23.41% (-24.19 to -22.52), n=7,472

The rule month by month
  2024-12  +10.29% (+5.22 to +15.60), n=222
  2025-01   +6.98% (+5.07 to +9.04), n=1,269
  2025-02   +8.64% (+6.71 to +10.61), n=1,192
  2025-03  +13.49% (+11.32 to +15.49), n=1,477
  2025-04   +9.25% (+7.71 to +10.89), n=1,714
  2025-05   +8.49% (+6.98 to +10.04), n=1,936
  2025-06  +11.22% (+9.44 to +13.09), n=1,861
  2025-07   +9.16% (+7.57 to +10.66), n=1,751
  2025-08   +5.63% (+4.08 to +7.23), n=1,418
  2025-09   +6.09% (+4.39 to +7.73), n=1,546
  2025-10   +9.24% (+7.32 to +11.21), n=1,611
  2025-11   +6.99% (+5.08 to +8.90), n=1,415
  2025-12   +7.12% (+5.45 to +8.69), n=1,612
  2026-01   +8.75% (+6.75 to +10.81), n=1,417
  2026-02   +9.14% (+6.87 to +11.75), n=1,418
  2026-03  +12.96% (+10.58 to +15.46), n=1,344

The rule settled three ways
  traded out at BSP      +8.92% (+8.41 to +9.40), n=23,203
  held, morning price    +5.90% (+1.08 to +10.79), n=23,203
  held, BSP              -1.99% (-6.73 to +2.79), n=23,203   every runner at BSP -3.79%

Morning volume on the rule's bets: median £460

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +1.75% (+1.42 to +2.09), n=15,148
    held, morning price    -1.76% (-3.98 to +0.43), n=15,148
    held, BSP              -3.56% (-5.76 to -1.25), n=15,148
  and >= 22% shorter than the morning
    traded out at BSP      +8.46% (+7.57 to +9.37), n=3,509
    held, morning price    +4.32% (-1.49 to +10.38), n=3,509
    held, BSP              -3.01% (-8.65 to +2.84), n=3,509
  and not the morning favourite
    traded out at BSP      +6.37% (+5.63 to +7.14), n=4,429
    held, morning price    +0.31% (-5.15 to +5.43), n=4,429
    held, BSP              -5.54% (-10.85 to -0.53), n=4,429
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 70.8% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 36,979 bets, turnover GBP1,906,143, CLV GBP+87,126 (+4.57%, +4.35 to +4.80), held GBP+39,603 (+2.08%, +0.60 to +3.55)
  expected CLV >= +3%: 26,314 bets, turnover GBP1,164,256, CLV GBP+76,258 (+6.55%, +6.25 to +6.87), held GBP+32,928 (+2.83%, +0.69 to +4.88)
  expected CLV >= +5%: 20,564 bets, turnover GBP807,924, CLV GBP+64,322 (+7.96%, +7.57 to +8.34), held GBP+30,815 (+3.81%, +1.26 to +6.40)

```


### Early-price trade on Betfair's morning prices: fxhm_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +8.96% (+8.57 to +9.31), n=33,520
  model >=  22% shorter         +11.82% (+11.32 to +12.30), n=22,452
  model >=  35% shorter         +15.24% (+14.57 to +15.93), n=14,241
  model >=  22% LONGER          -16.82% (-17.15 to -16.53), n=29,115

Weight on the model beside the morning price: 0.573 (95% CI 0.565 to 0.582)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4411  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4411  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4323  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4227  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4206  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4214  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4035  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4062  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4096  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4290  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4593  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4384  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4055  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4105  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4314  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.32% (+8.94 to +11.72), n=3,460
  first 3 races of the day      +10.55% (+8.83 to +12.36), n=2,515
  race 10+ of the day           +12.54% (+11.97 to +13.12), n=15,568

By morning price band: the rule against every runner in the band
    1-4    rule  +5.11% (+3.96 to +6.31), n=1,111   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.67% (+8.99 to +10.38), n=5,259   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.15% (+10.45 to +11.87), n=7,929   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +14.78% (+13.75 to +15.83), n=8,153   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.27% (-26.05 to -24.51), n=7,810

The rule month by month
  2024-12  +13.73% (+8.70 to +19.30), n=216
  2025-01   +9.85% (+7.71 to +11.80), n=1,243
  2025-02  +11.39% (+9.53 to +13.28), n=1,166
  2025-03  +16.17% (+14.17 to +18.20), n=1,438
  2025-04  +12.12% (+10.55 to +13.79), n=1,714
  2025-05  +11.01% (+9.49 to +12.62), n=1,872
  2025-06  +13.28% (+11.66 to +15.10), n=1,832
  2025-07  +11.18% (+9.56 to +12.94), n=1,662
  2025-08   +8.71% (+7.19 to +10.38), n=1,368
  2025-09   +9.44% (+7.75 to +11.07), n=1,472
  2025-10  +12.72% (+10.72 to +14.74), n=1,545
  2025-11  +10.01% (+8.26 to +11.86), n=1,385
  2025-12   +9.40% (+7.82 to +10.88), n=1,536
  2026-01  +11.98% (+9.95 to +14.14), n=1,339
  2026-02  +13.56% (+10.96 to +16.04), n=1,358
  2026-03  +16.17% (+13.65 to +18.84), n=1,306

The rule settled three ways
  traded out at BSP     +11.82% (+11.32 to +12.30), n=22,452
  held, morning price    +9.42% (+4.40 to +14.48), n=22,452
  held, BSP              -2.29% (-7.02 to +2.50), n=22,452   every runner at BSP -3.79%

Morning volume on the rule's bets: median £470

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.48% (+2.15 to +2.81), n=15,153
    held, morning price    -1.19% (-3.29 to +1.07), n=15,153
    held, BSP              -3.77% (-5.87 to -1.57), n=15,153
  and >= 22% shorter than the morning
    traded out at BSP     +10.98% (+10.08 to +11.87), n=3,473
    held, morning price    +2.94% (-2.94 to +8.91), n=3,473
    held, BSP              -6.33% (-11.79 to -0.71), n=3,473
  and not the morning favourite
    traded out at BSP      +7.97% (+7.16 to +8.77), n=4,254
    held, morning price    -0.22% (-5.42 to +5.11), n=4,254
    held, BSP              -7.51% (-12.44 to -2.24), n=4,254
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.9% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,612 bets, turnover GBP1,965,104, CLV GBP+110,394 (+5.62%, +5.40 to +5.85), held GBP+69,808 (+3.55%, +2.10 to +5.07)
  expected CLV >= +3%: 28,039 bets, turnover GBP1,270,687, CLV GBP+100,232 (+7.89%, +7.59 to +8.18), held GBP+60,116 (+4.73%, +2.74 to +6.77)
  expected CLV >= +5%: 22,619 bets, turnover GBP931,393, CLV GBP+87,291 (+9.37%, +9.01 to +9.70), held GBP+46,517 (+4.99%, +2.46 to +7.41)

```


### Early-price trade on Betfair's morning prices: fxhm_drop
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +8.98% (+8.61 to +9.34), n=33,484
  model >=  22% shorter         +12.18% (+11.70 to +12.66), n=22,385
  model >=  35% shorter         +15.27% (+14.58 to +15.97), n=14,356
  model >=  22% LONGER          -16.81% (-17.12 to -16.50), n=29,178

Weight on the model beside the morning price: 0.572 (95% CI 0.564 to 0.581)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4408  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4415  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4329  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4223  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4207  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4215  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4034  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4064  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4100  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4291  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4601  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4386  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4048  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4112  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4321  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.49% (+9.13 to +11.92), n=3,466
  first 3 races of the day      +10.95% (+9.23 to +12.66), n=2,500
  race 10+ of the day           +12.94% (+12.37 to +13.54), n=15,512

By morning price band: the rule against every runner in the band
    1-4    rule  +4.96% (+3.76 to +6.13), n=1,116   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.81% (+9.09 to +10.57), n=5,252   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.62% (+10.95 to +12.34), n=7,887   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +15.25% (+14.16 to +16.30), n=8,130   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.41% (-26.17 to -24.58), n=7,783

The rule month by month
  2024-12  +14.91% (+10.16 to +20.24), n=219
  2025-01  +10.58% (+8.70 to +12.51), n=1,243
  2025-02  +11.68% (+9.74 to +13.69), n=1,152
  2025-03  +15.58% (+13.42 to +17.61), n=1,442
  2025-04  +12.19% (+10.56 to +13.85), n=1,690
  2025-05  +11.44% (+9.87 to +12.98), n=1,883
  2025-06  +13.09% (+11.42 to +14.85), n=1,834
  2025-07  +11.75% (+10.11 to +13.36), n=1,655
  2025-08   +9.82% (+8.18 to +11.48), n=1,329
  2025-09  +10.31% (+8.56 to +12.07), n=1,462
  2025-10  +13.49% (+11.47 to +15.43), n=1,550
  2025-11  +10.00% (+8.18 to +11.89), n=1,378
  2025-12   +9.61% (+7.98 to +11.31), n=1,543
  2026-01  +12.15% (+10.10 to +14.18), n=1,360
  2026-02  +14.31% (+11.61 to +16.93), n=1,355
  2026-03  +16.47% (+13.81 to +19.00), n=1,290

The rule settled three ways
  traded out at BSP     +12.18% (+11.70 to +12.66), n=22,385
  held, morning price    +9.36% (+4.51 to +14.30), n=22,385
  held, BSP              -1.75% (-6.36 to +2.96), n=22,385   every runner at BSP -3.79%

Morning volume on the rule's bets: median £473

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.51% (+2.19 to +2.82), n=15,157
    held, morning price    -0.40% (-2.69 to +1.84), n=15,157
    held, BSP              -2.79% (-5.11 to -0.53), n=15,157
  and >= 22% shorter than the morning
    traded out at BSP     +10.98% (+10.08 to +11.81), n=3,482
    held, morning price    +9.89% (+3.90 to +15.91), n=3,482
    held, BSP              +0.43% (-5.35 to +6.27), n=3,482
  and not the morning favourite
    traded out at BSP      +8.04% (+7.28 to +8.80), n=4,284
    held, morning price    +2.78% (-2.64 to +8.28), n=4,284
    held, BSP              -4.19% (-9.33 to +1.23), n=4,284
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.7% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,601 bets, turnover GBP1,962,095, CLV GBP+110,016 (+5.61%, +5.39 to +5.82), held GBP+70,776 (+3.61%, +2.13 to +5.08)
  expected CLV >= +3%: 28,087 bets, turnover GBP1,274,490, CLV GBP+100,841 (+7.91%, +7.63 to +8.21), held GBP+56,589 (+4.44%, +2.43 to +6.46)
  expected CLV >= +5%: 22,635 bets, turnover GBP931,853, CLV GBP+87,776 (+9.42%, +9.07 to +9.77), held GBP+46,113 (+4.95%, +2.45 to +7.31)

```


### Early-price trade on Betfair's morning prices: fxhm_cx
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +10.55% (+10.16 to +10.92), n=33,162
  model >=  22% shorter         +13.98% (+13.49 to +14.51), n=22,119
  model >=  35% shorter         +17.72% (+17.04 to +18.40), n=14,014
  model >=  22% LONGER          -18.12% (-18.43 to -17.81), n=29,746

Weight on the model beside the morning price: 0.596 (95% CI 0.589 to 0.605)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4314  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4341  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4235  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4133  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4114  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4113  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3938  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3986  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4015  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4213  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4523  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4321  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3964  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4034  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4208  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +12.59% (+11.21 to +14.08), n=3,360
  first 3 races of the day      +13.06% (+11.30 to +14.84), n=2,444
  race 10+ of the day           +14.72% (+14.14 to +15.28), n=15,407

By morning price band: the rule against every runner in the band
    1-4    rule  +6.77% (+5.70 to +7.95), n=1,303   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +11.41% (+10.70 to +12.13), n=5,171   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +13.54% (+12.81 to +14.25), n=7,707   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +17.27% (+16.20 to +18.41), n=7,938   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -26.05% (-26.80 to -25.26), n=8,103

The rule month by month
  2024-12  +15.11% (+9.33 to +21.63), n=207
  2025-01  +12.55% (+10.44 to +14.48), n=1,239
  2025-02  +13.16% (+11.23 to +15.06), n=1,122
  2025-03  +16.68% (+14.63 to +18.78), n=1,444
  2025-04  +13.89% (+12.22 to +15.51), n=1,675
  2025-05  +13.64% (+12.15 to +15.23), n=1,837
  2025-06  +15.31% (+13.52 to +17.07), n=1,808
  2025-07  +14.19% (+12.55 to +15.83), n=1,645
  2025-08  +12.05% (+10.39 to +13.61), n=1,319
  2025-09  +11.22% (+9.48 to +13.04), n=1,456
  2025-10  +16.03% (+14.08 to +18.08), n=1,504
  2025-11  +11.63% (+9.73 to +13.59), n=1,381
  2025-12  +10.86% (+9.19 to +12.48), n=1,522
  2026-01  +14.13% (+12.01 to +16.25), n=1,357
  2026-02  +15.95% (+13.27 to +18.70), n=1,322
  2026-03  +18.14% (+15.56 to +20.75), n=1,281

The rule settled three ways
  traded out at BSP     +13.98% (+13.49 to +14.51), n=22,119
  held, morning price   +12.84% (+8.17 to +17.99), n=22,119
  held, BSP              -0.22% (-4.75 to +4.62), n=22,119   every runner at BSP -3.79%

Morning volume on the rule's bets: median £486

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +3.03% (+2.71 to +3.35), n=15,163
    held, morning price    +0.73% (-1.55 to +2.80), n=15,163
    held, BSP              -2.56% (-4.88 to -0.53), n=15,163
  and >= 22% shorter than the morning
    traded out at BSP     +12.25% (+11.44 to +13.14), n=3,691
    held, morning price    +9.50% (+3.83 to +15.03), n=3,691
    held, BSP              -1.67% (-7.02 to +3.57), n=3,691
  and not the morning favourite
    traded out at BSP      +9.23% (+8.46 to +10.02), n=4,297
    held, morning price    +3.62% (-1.99 to +9.00), n=4,297
    held, BSP              -5.51% (-10.64 to -0.31), n=4,297
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.7% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,990 bets, turnover GBP1,998,393, CLV GBP+127,364 (+6.37%, +6.16 to +6.60), held GBP+73,036 (+3.65%, +2.19 to +5.07)
  expected CLV >= +3%: 29,003 bets, turnover GBP1,347,036, CLV GBP+115,406 (+8.57%, +8.28 to +8.86), held GBP+68,479 (+5.08%, +3.07 to +7.03)
  expected CLV >= +5%: 23,946 bets, turnover GBP1,014,021, CLV GBP+104,312 (+10.29%, +9.96 to +10.62), held GBP+84,372 (+8.32%, +6.07 to +10.64)

```


### Early-price trade on Betfair's morning prices: fxhm_rep
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.07% (+8.73 to +9.44), n=33,390
  model >=  22% shorter         +11.93% (+11.45 to +12.42), n=22,507
  model >=  35% shorter         +15.50% (+14.81 to +16.18), n=14,292
  model >=  22% LONGER          -16.85% (-17.18 to -16.54), n=29,240

Weight on the model beside the morning price: 0.572 (95% CI 0.565 to 0.581)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4413  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4401  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4327  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4215  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4194  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4203  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4033  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4067  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4094  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4294  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4598  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4393  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4051  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4121  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4319  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.52% (+9.19 to +11.89), n=3,507
  first 3 races of the day      +10.76% (+9.13 to +12.46), n=2,543
  race 10+ of the day           +12.70% (+12.12 to +13.29), n=15,552

By morning price band: the rule against every runner in the band
    1-4    rule  +5.09% (+3.86 to +6.33), n=1,126   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.67% (+8.98 to +10.38), n=5,289   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.34% (+10.60 to +12.04), n=7,940   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +14.93% (+13.88 to +16.00), n=8,152   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.27% (-26.09 to -24.42), n=7,795

The rule month by month
  2024-12  +12.33% (+7.45 to +17.76), n=219
  2025-01  +10.69% (+8.73 to +12.76), n=1,259
  2025-02  +11.38% (+9.58 to +13.31), n=1,164
  2025-03  +16.23% (+14.11 to +18.33), n=1,443
  2025-04  +12.69% (+11.01 to +14.35), n=1,686
  2025-05  +10.89% (+9.41 to +12.36), n=1,861
  2025-06  +13.58% (+11.93 to +15.47), n=1,819
  2025-07  +11.46% (+9.78 to +13.13), n=1,687
  2025-08   +9.37% (+7.77 to +11.05), n=1,380
  2025-09   +9.47% (+7.76 to +11.13), n=1,475
  2025-10  +13.30% (+11.37 to +15.24), n=1,525
  2025-11   +9.10% (+7.19 to +11.04), n=1,407
  2025-12   +9.15% (+7.53 to +10.68), n=1,560
  2026-01  +11.69% (+9.70 to +13.74), n=1,366
  2026-02  +13.53% (+10.91 to +16.17), n=1,362
  2026-03  +16.52% (+13.98 to +19.15), n=1,294

The rule settled three ways
  traded out at BSP     +11.93% (+11.45 to +12.42), n=22,507
  held, morning price   +10.03% (+5.34 to +15.03), n=22,507
  held, BSP              -1.06% (-5.90 to +3.56), n=22,507   every runner at BSP -3.79%

Morning volume on the rule's bets: median £476

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.61% (+2.27 to +2.93), n=15,153
    held, morning price    -1.14% (-3.31 to +1.11), n=15,153
    held, BSP              -3.99% (-6.19 to -1.80), n=15,153
  and >= 22% shorter than the morning
    traded out at BSP     +11.10% (+10.25 to +12.00), n=3,500
    held, morning price    +6.11% (+0.53 to +12.30), n=3,500
    held, BSP              -3.56% (-8.91 to +2.18), n=3,500
  and not the morning favourite
    traded out at BSP      +8.13% (+7.37 to +8.93), n=4,300
    held, morning price    +0.34% (-4.89 to +5.64), n=4,300
    held, BSP              -7.38% (-12.35 to -2.29), n=4,300
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.6% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,657 bets, turnover GBP1,968,975, CLV GBP+110,955 (+5.64%, +5.41 to +5.85), held GBP+58,754 (+2.98%, +1.45 to +4.52)
  expected CLV >= +3%: 28,120 bets, turnover GBP1,274,739, CLV GBP+101,577 (+7.97%, +7.68 to +8.26), held GBP+55,559 (+4.36%, +2.28 to +6.32)
  expected CLV >= +5%: 22,706 bets, turnover GBP933,983, CLV GBP+88,355 (+9.46%, +9.11 to +9.81), held GBP+49,972 (+5.35%, +2.88 to +7.84)

```


### Early-price trade on Betfair's morning prices: fxhm_stn_s7
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +8.98% (+8.62 to +9.33), n=33,606
  model >=  22% shorter         +12.08% (+11.59 to +12.55), n=22,457
  model >=  35% shorter         +15.29% (+14.64 to +15.98), n=14,215
  model >=  22% LONGER          -16.80% (-17.12 to -16.48), n=29,199

Weight on the model beside the morning price: 0.573 (95% CI 0.565 to 0.581)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4411  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4404  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4323  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4215  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4191  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4209  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4030  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4068  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4100  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4289  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4598  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4389  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4054  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4110  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4310  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.63% (+9.27 to +12.04), n=3,488
  first 3 races of the day      +10.82% (+9.11 to +12.51), n=2,530
  race 10+ of the day           +12.84% (+12.25 to +13.45), n=15,565

By morning price band: the rule against every runner in the band
    1-4    rule  +5.17% (+3.97 to +6.32), n=1,124   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.59% (+8.89 to +10.32), n=5,243   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.42% (+10.71 to +12.13), n=7,962   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +15.28% (+14.19 to +16.39), n=8,128   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.19% (-25.99 to -24.36), n=7,804

The rule month by month
  2024-12  +12.26% (+7.35 to +17.52), n=211
  2025-01  +10.55% (+8.36 to +12.66), n=1,241
  2025-02  +10.91% (+9.01 to +12.88), n=1,167
  2025-03  +15.77% (+13.63 to +17.97), n=1,428
  2025-04  +12.48% (+10.75 to +14.12), n=1,699
  2025-05  +11.78% (+10.25 to +13.35), n=1,853
  2025-06  +13.97% (+12.19 to +15.71), n=1,840
  2025-07  +11.80% (+10.23 to +13.45), n=1,682
  2025-08   +9.40% (+7.78 to +11.10), n=1,360
  2025-09   +9.52% (+7.76 to +11.23), n=1,487
  2025-10  +13.38% (+11.45 to +15.37), n=1,546
  2025-11   +9.17% (+7.25 to +11.11), n=1,384
  2025-12  +10.04% (+8.48 to +11.64), n=1,541
  2026-01  +11.80% (+9.77 to +13.84), n=1,362
  2026-02  +13.82% (+11.23 to +16.60), n=1,340
  2026-03  +16.22% (+13.63 to +18.88), n=1,316

The rule settled three ways
  traded out at BSP     +12.08% (+11.59 to +12.55), n=22,457
  held, morning price    +9.03% (+4.13 to +14.05), n=22,457
  held, BSP              -2.76% (-7.33 to +2.09), n=22,457   every runner at BSP -3.79%

Morning volume on the rule's bets: median £473

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.64% (+2.31 to +2.97), n=15,150
    held, morning price    -0.16% (-2.32 to +1.98), n=15,150
    held, BSP              -2.99% (-5.14 to -0.86), n=15,150
  and >= 22% shorter than the morning
    traded out at BSP     +11.12% (+10.25 to +12.01), n=3,505
    held, morning price    +4.27% (-1.48 to +10.27), n=3,505
    held, BSP              -5.41% (-10.81 to +0.13), n=3,505
  and not the morning favourite
    traded out at BSP      +8.06% (+7.30 to +8.80), n=4,294
    held, morning price    +2.10% (-3.26 to +7.17), n=4,294
    held, BSP              -5.87% (-10.88 to -0.98), n=4,294
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.7% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,679 bets, turnover GBP1,963,007, CLV GBP+111,392 (+5.67%, +5.46 to +5.90), held GBP+64,607 (+3.29%, +1.78 to +4.77)
  expected CLV >= +3%: 28,113 bets, turnover GBP1,271,965, CLV GBP+100,578 (+7.91%, +7.62 to +8.20), held GBP+52,451 (+4.12%, +2.15 to +6.12)
  expected CLV >= +5%: 22,615 bets, turnover GBP928,762, CLV GBP+88,616 (+9.54%, +9.20 to +9.90), held GBP+42,292 (+4.55%, +2.03 to +6.88)

```


### Early-price trade on Betfair's morning prices: fxhm_drop_s7
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +8.91% (+8.53 to +9.29), n=33,484
  model >=  22% shorter         +11.92% (+11.41 to +12.40), n=22,436
  model >=  35% shorter         +15.23% (+14.55 to +15.92), n=14,246
  model >=  22% LONGER          -16.75% (-17.08 to -16.42), n=29,155

Weight on the model beside the morning price: 0.571 (95% CI 0.563 to 0.579)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4416  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4404  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4327  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4227  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4206  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4214  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4033  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4067  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4100  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4298  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4607  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4390  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4057  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4112  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4317  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.18% (+8.77 to +11.54), n=3,487
  first 3 races of the day      +10.55% (+8.93 to +12.16), n=2,534
  race 10+ of the day           +12.65% (+12.12 to +13.25), n=15,552

By morning price band: the rule against every runner in the band
    1-4    rule  +5.30% (+4.14 to +6.55), n=1,125   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.65% (+8.91 to +10.33), n=5,238   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.35% (+10.67 to +12.07), n=7,929   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +14.85% (+13.75 to +15.87), n=8,144   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.01% (-25.83 to -24.22), n=7,799

The rule month by month
  2024-12  +13.25% (+8.35 to +18.76), n=208
  2025-01  +10.60% (+8.48 to +12.69), n=1,231
  2025-02  +11.05% (+9.24 to +13.06), n=1,144
  2025-03  +16.04% (+14.00 to +17.96), n=1,440
  2025-04  +12.31% (+10.68 to +14.00), n=1,676
  2025-05  +11.11% (+9.61 to +12.66), n=1,853
  2025-06  +13.09% (+11.41 to +14.81), n=1,830
  2025-07  +11.60% (+9.99 to +13.17), n=1,714
  2025-08   +9.45% (+7.87 to +11.10), n=1,364
  2025-09   +9.58% (+7.77 to +11.34), n=1,470
  2025-10  +12.75% (+10.81 to +14.70), n=1,550
  2025-11  +10.05% (+8.09 to +11.93), n=1,392
  2025-12   +9.26% (+7.59 to +10.83), n=1,547
  2026-01  +12.18% (+10.23 to +14.28), n=1,344
  2026-02  +13.83% (+11.23 to +16.62), n=1,366
  2026-03  +15.72% (+13.10 to +18.30), n=1,307

The rule settled three ways
  traded out at BSP     +11.92% (+11.41 to +12.40), n=22,436
  held, morning price    +9.21% (+4.35 to +14.25), n=22,436
  held, BSP              -2.05% (-6.84 to +2.82), n=22,436   every runner at BSP -3.79%

Morning volume on the rule's bets: median £471

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.48% (+2.15 to +2.81), n=15,154
    held, morning price    -1.03% (-3.28 to +1.17), n=15,154
    held, BSP              -3.55% (-5.76 to -1.39), n=15,154
  and >= 22% shorter than the morning
    traded out at BSP     +10.83% (+10.01 to +11.70), n=3,469
    held, morning price    +6.44% (+0.65 to +12.25), n=3,469
    held, BSP              -2.68% (-8.31 to +3.08), n=3,469
  and not the morning favourite
    traded out at BSP      +7.64% (+6.88 to +8.38), n=4,283
    held, morning price    +0.70% (-4.25 to +6.16), n=4,283
    held, BSP              -6.35% (-11.31 to -1.15), n=4,283
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.7% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,731 bets, turnover GBP1,971,505, CLV GBP+109,929 (+5.58%, +5.36 to +5.81), held GBP+61,422 (+3.12%, +1.65 to +4.57)
  expected CLV >= +3%: 27,962 bets, turnover GBP1,264,652, CLV GBP+99,780 (+7.89%, +7.61 to +8.19), held GBP+42,736 (+3.38%, +1.37 to +5.44)
  expected CLV >= +5%: 22,636 bets, turnover GBP930,069, CLV GBP+86,962 (+9.35%, +9.02 to +9.69), held GBP+45,049 (+4.84%, +2.26 to +7.23)

```


### Early-price trade on Betfair's morning prices: fxhm_cx_s7
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +10.62% (+10.24 to +11.00), n=33,064
  model >=  22% shorter         +13.99% (+13.48 to +14.49), n=22,181
  model >=  35% shorter         +17.53% (+16.89 to +18.22), n=14,029
  model >=  22% LONGER          -18.23% (-18.53 to -17.90), n=29,768

Weight on the model beside the morning price: 0.597 (95% CI 0.590 to 0.606)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4314  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4335  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4229  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4130  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4102  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4109  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3931  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3986  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4015  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4205  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4520  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4321  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3977  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4037  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4216  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +12.75% (+11.30 to +14.17), n=3,380
  first 3 races of the day      +13.02% (+11.30 to +14.84), n=2,458
  race 10+ of the day           +14.74% (+14.17 to +15.32), n=15,473

By morning price band: the rule against every runner in the band
    1-4    rule  +6.50% (+5.38 to +7.60), n=1,301   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +11.49% (+10.80 to +12.20), n=5,194   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +13.68% (+12.97 to +14.42), n=7,749   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +17.15% (+16.07 to +18.22), n=7,937   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -26.22% (-26.98 to -25.43), n=8,113

The rule month by month
  2024-12  +15.29% (+10.46 to +20.21), n=212
  2025-01  +12.30% (+10.34 to +14.33), n=1,231
  2025-02  +13.41% (+11.58 to +15.31), n=1,110
  2025-03  +16.91% (+14.83 to +19.01), n=1,433
  2025-04  +13.71% (+12.09 to +15.20), n=1,673
  2025-05  +13.38% (+11.90 to +14.87), n=1,833
  2025-06  +15.94% (+14.10 to +17.84), n=1,807
  2025-07  +14.46% (+12.88 to +16.11), n=1,651
  2025-08  +11.31% (+9.71 to +12.87), n=1,348
  2025-09  +11.18% (+9.46 to +12.97), n=1,473
  2025-10  +16.01% (+14.10 to +18.07), n=1,518
  2025-11  +12.09% (+10.21 to +13.99), n=1,395
  2025-12  +10.76% (+9.14 to +12.37), n=1,511
  2026-01  +13.35% (+11.30 to +15.42), n=1,352
  2026-02  +16.32% (+13.69 to +19.21), n=1,335
  2026-03  +18.17% (+15.65 to +20.73), n=1,299

The rule settled three ways
  traded out at BSP     +13.99% (+13.48 to +14.49), n=22,181
  held, morning price   +11.20% (+6.36 to +16.08), n=22,181
  held, BSP              -2.00% (-6.75 to +2.59), n=22,181   every runner at BSP -3.79%

Morning volume on the rule's bets: median £483

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.91% (+2.60 to +3.24), n=15,171
    held, morning price    +0.82% (-1.31 to +2.92), n=15,171
    held, BSP              -2.11% (-4.23 to +0.01), n=15,171
  and >= 22% shorter than the morning
    traded out at BSP     +12.02% (+11.17 to +12.85), n=3,689
    held, morning price    +9.83% (+4.36 to +15.46), n=3,689
    held, BSP              -0.85% (-6.07 to +4.52), n=3,689
  and not the morning favourite
    traded out at BSP      +8.82% (+8.00 to +9.57), n=4,278
    held, morning price    +3.64% (-1.52 to +8.60), n=4,278
    held, BSP              -4.55% (-9.47 to +0.26), n=4,278
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.8% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 38,016 bets, turnover GBP1,998,096, CLV GBP+126,457 (+6.33%, +6.10 to +6.54), held GBP+66,481 (+3.33%, +1.82 to +4.78)
  expected CLV >= +3%: 29,051 bets, turnover GBP1,350,953, CLV GBP+116,277 (+8.61%, +8.32 to +8.88), held GBP+69,223 (+5.12%, +3.15 to +7.11)
  expected CLV >= +5%: 23,954 bets, turnover GBP1,010,026, CLV GBP+103,042 (+10.20%, +9.88 to +10.55), held GBP+77,142 (+7.64%, +5.39 to +10.17)

```


### Early-price trade on Betfair's morning prices: fxhm_rep_s7
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.07% (+8.70 to +9.44), n=33,451
  model >=  22% shorter         +12.03% (+11.55 to +12.52), n=22,434
  model >=  35% shorter         +15.51% (+14.84 to +16.21), n=14,343
  model >=  22% LONGER          -16.87% (-17.19 to -16.55), n=29,204

Weight on the model beside the morning price: 0.572 (95% CI 0.564 to 0.580)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4404  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4410  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4327  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4212  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4191  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4211  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4040  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4065  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4100  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4301  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4598  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4393  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4059  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4109  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4323  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.47% (+9.10 to +11.90), n=3,487
  first 3 races of the day      +10.71% (+9.05 to +12.43), n=2,501
  race 10+ of the day           +12.70% (+12.13 to +13.29), n=15,577

By morning price band: the rule against every runner in the band
    1-4    rule  +5.41% (+4.21 to +6.60), n=1,112   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.56% (+8.86 to +10.28), n=5,244   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.57% (+10.82 to +12.29), n=7,918   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +14.96% (+13.91 to +16.02), n=8,160   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.16% (-25.96 to -24.34), n=7,811

The rule month by month
  2024-12  +13.60% (+8.65 to +18.58), n=223
  2025-01  +10.39% (+8.38 to +12.37), n=1,236
  2025-02  +11.78% (+9.88 to +13.78), n=1,156
  2025-03  +16.66% (+14.61 to +18.70), n=1,440
  2025-04  +12.75% (+11.07 to +14.45), n=1,697
  2025-05  +11.06% (+9.60 to +12.63), n=1,857
  2025-06  +12.92% (+11.11 to +14.63), n=1,832
  2025-07  +11.97% (+10.23 to +13.64), n=1,671
  2025-08   +9.06% (+7.54 to +10.61), n=1,381
  2025-09   +9.73% (+7.96 to +11.44), n=1,469
  2025-10  +13.05% (+11.20 to +15.07), n=1,540
  2025-11   +9.85% (+7.91 to +11.65), n=1,384
  2025-12   +9.43% (+7.88 to +11.10), n=1,538
  2026-01  +11.43% (+9.26 to +13.61), n=1,346
  2026-02  +13.22% (+10.64 to +15.78), n=1,367
  2026-03  +16.96% (+14.44 to +19.53), n=1,297

The rule settled three ways
  traded out at BSP     +12.03% (+11.55 to +12.52), n=22,434
  held, morning price   +10.15% (+5.18 to +15.45), n=22,434
  held, BSP              -1.74% (-6.31 to +3.38), n=22,434   every runner at BSP -3.79%

Morning volume on the rule's bets: median £474

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.63% (+2.30 to +2.96), n=15,153
    held, morning price    -1.21% (-3.42 to +0.92), n=15,153
    held, BSP              -3.96% (-6.14 to -1.81), n=15,153
  and >= 22% shorter than the morning
    traded out at BSP     +11.16% (+10.28 to +12.03), n=3,483
    held, morning price    +7.53% (+1.80 to +13.54), n=3,483
    held, BSP              -1.56% (-7.23 to +4.54), n=3,483
  and not the morning favourite
    traded out at BSP      +8.34% (+7.57 to +9.11), n=4,282
    held, morning price    +1.00% (-4.33 to +6.43), n=4,282
    held, BSP              -6.35% (-11.37 to -1.08), n=4,282
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.7% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,747 bets, turnover GBP1,974,982, CLV GBP+111,003 (+5.62%, +5.41 to +5.83), held GBP+60,033 (+3.04%, +1.52 to +4.49)
  expected CLV >= +3%: 28,050 bets, turnover GBP1,269,992, CLV GBP+100,111 (+7.88%, +7.60 to +8.17), held GBP+54,331 (+4.28%, +2.20 to +6.29)
  expected CLV >= +5%: 22,633 bets, turnover GBP928,824, CLV GBP+88,435 (+9.52%, +9.17 to +9.87), held GBP+42,391 (+4.56%, +2.18 to +6.91)

```


### Early-price trade on Betfair's morning prices: stn2
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.05% (+8.67 to +9.42), n=33,516
  model >=  22% shorter         +12.11% (+11.62 to +12.62), n=22,356
  model >=  35% shorter         +15.70% (+15.04 to +16.37), n=14,114
  model >=  22% LONGER          -16.94% (-17.27 to -16.63), n=29,031

Weight on the model beside the morning price: 0.577 (95% CI 0.569 to 0.585)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4404  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4401  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4316  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4215  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4192  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4206  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4025  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4059  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4091  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4282  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4589  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4382  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4049  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4102  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4307  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.71% (+9.34 to +12.09), n=3,447
  first 3 races of the day      +10.80% (+9.05 to +12.51), n=2,523
  race 10+ of the day           +12.81% (+12.23 to +13.39), n=15,490

By morning price band: the rule against every runner in the band
    1-4    rule  +5.18% (+3.94 to +6.39), n=1,113   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.90% (+9.18 to +10.60), n=5,208   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.44% (+10.72 to +12.12), n=7,905   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +15.14% (+14.09 to +16.18), n=8,130   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.19% (-26.01 to -24.35), n=7,797

The rule month by month
  2024-12  +12.42% (+7.42 to +17.91), n=216
  2025-01  +10.08% (+7.95 to +12.10), n=1,242
  2025-02  +11.33% (+9.58 to +13.39), n=1,150
  2025-03  +16.48% (+14.47 to +18.65), n=1,426
  2025-04  +12.75% (+11.15 to +14.42), n=1,676
  2025-05  +11.45% (+9.97 to +13.03), n=1,858
  2025-06  +14.22% (+12.42 to +16.01), n=1,829
  2025-07  +11.56% (+9.88 to +13.28), n=1,685
  2025-08   +9.27% (+7.69 to +10.83), n=1,354
  2025-09   +9.58% (+7.85 to +11.25), n=1,475
  2025-10  +12.88% (+10.94 to +14.74), n=1,539
  2025-11   +9.79% (+7.82 to +11.76), n=1,374
  2025-12  +10.26% (+8.66 to +11.82), n=1,532
  2026-01  +11.97% (+9.85 to +14.05), n=1,350
  2026-02  +13.71% (+11.24 to +16.40), n=1,354
  2026-03  +15.84% (+13.25 to +18.42), n=1,296

The rule settled three ways
  traded out at BSP     +12.11% (+11.62 to +12.62), n=22,356
  held, morning price    +9.55% (+4.53 to +14.54), n=22,356
  held, BSP              -2.53% (-7.32 to +2.37), n=22,356   every runner at BSP -3.79%

Morning volume on the rule's bets: median £472

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.50% (+2.18 to +2.84), n=15,153
    held, morning price    -0.42% (-2.61 to +1.76), n=15,153
    held, BSP              -3.08% (-5.31 to -0.87), n=15,153
  and >= 22% shorter than the morning
    traded out at BSP     +11.33% (+10.47 to +12.19), n=3,448
    held, morning price    +3.93% (-2.00 to +9.87), n=3,448
    held, BSP              -5.77% (-11.55 to -0.27), n=3,448
  and not the morning favourite
    traded out at BSP      +7.94% (+7.16 to +8.70), n=4,243
    held, morning price    +1.99% (-3.34 to +7.16), n=4,243
    held, BSP              -5.46% (-10.75 to -0.48), n=4,243
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 72.0% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,695 bets, turnover GBP1,964,386, CLV GBP+111,222 (+5.66%, +5.44 to +5.88), held GBP+59,666 (+3.04%, +1.51 to +4.49)
  expected CLV >= +3%: 28,113 bets, turnover GBP1,273,008, CLV GBP+101,554 (+7.98%, +7.69 to +8.26), held GBP+55,623 (+4.37%, +2.31 to +6.50)
  expected CLV >= +5%: 22,656 bets, turnover GBP933,630, CLV GBP+88,933 (+9.53%, +9.18 to +9.88), held GBP+45,955 (+4.92%, +2.42 to +7.32)

```


### Early-price trade on Betfair's morning prices: drop2
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.04% (+8.69 to +9.44), n=33,446
  model >=  22% shorter         +12.16% (+11.67 to +12.65), n=22,361
  model >=  35% shorter         +15.41% (+14.74 to +16.06), n=14,191
  model >=  22% LONGER          -16.86% (-17.19 to -16.53), n=29,009

Weight on the model beside the morning price: 0.576 (95% CI 0.568 to 0.584)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4406  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4403  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4322  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4219  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4200  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4208  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4026  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4059  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4093  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4287  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4599  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4383  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4047  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4106  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4314  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.57% (+9.16 to +11.94), n=3,487
  first 3 races of the day      +10.82% (+9.18 to +12.55), n=2,512
  race 10+ of the day           +12.92% (+12.34 to +13.48), n=15,493

By morning price band: the rule against every runner in the band
    1-4    rule  +5.19% (+4.00 to +6.42), n=1,111   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.96% (+9.22 to +10.67), n=5,219   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.35% (+10.62 to +12.11), n=7,884   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +15.30% (+14.21 to +16.39), n=8,147   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.26% (-26.08 to -24.44), n=7,755

The rule month by month
  2024-12  +14.31% (+9.07 to +19.79), n=215
  2025-01  +10.80% (+8.69 to +12.75), n=1,243
  2025-02  +11.30% (+9.46 to +13.15), n=1,146
  2025-03  +15.89% (+13.94 to +17.97), n=1,444
  2025-04  +12.67% (+11.02 to +14.30), n=1,680
  2025-05  +11.18% (+9.65 to +12.73), n=1,861
  2025-06  +13.33% (+11.61 to +15.17), n=1,831
  2025-07  +11.50% (+9.99 to +13.11), n=1,696
  2025-08   +9.38% (+7.78 to +11.00), n=1,340
  2025-09  +10.04% (+8.30 to +11.84), n=1,465
  2025-10  +13.59% (+11.67 to +15.52), n=1,537
  2025-11   +9.82% (+7.96 to +11.62), n=1,377
  2025-12   +9.49% (+7.87 to +11.07), n=1,552
  2026-01  +12.72% (+10.68 to +14.83), n=1,338
  2026-02  +14.18% (+11.54 to +16.80), n=1,342
  2026-03  +16.22% (+13.66 to +18.80), n=1,294

The rule settled three ways
  traded out at BSP     +12.16% (+11.67 to +12.65), n=22,361
  held, morning price    +8.95% (+3.97 to +13.95), n=22,361
  held, BSP              -2.73% (-7.30 to +2.08), n=22,361   every runner at BSP -3.79%

Morning volume on the rule's bets: median £473

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.57% (+2.25 to +2.90), n=15,154
    held, morning price    -0.75% (-2.94 to +1.54), n=15,154
    held, BSP              -3.34% (-5.63 to -1.18), n=15,154
  and >= 22% shorter than the morning
    traded out at BSP     +11.17% (+10.29 to +12.03), n=3,428
    held, morning price    +6.26% (+0.21 to +12.56), n=3,428
    held, BSP              -2.91% (-8.67 to +3.17), n=3,428
  and not the morning favourite
    traded out at BSP      +8.01% (+7.23 to +8.75), n=4,247
    held, morning price    +1.08% (-4.26 to +6.58), n=4,247
    held, BSP              -6.12% (-11.19 to -0.56), n=4,247
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 72.0% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,697 bets, turnover GBP1,966,095, CLV GBP+110,719 (+5.63%, +5.42 to +5.86), held GBP+67,484 (+3.43%, +2.02 to +4.91)
  expected CLV >= +3%: 28,074 bets, turnover GBP1,272,100, CLV GBP+100,856 (+7.93%, +7.64 to +8.22), held GBP+54,537 (+4.29%, +2.25 to +6.30)
  expected CLV >= +5%: 22,643 bets, turnover GBP933,594, CLV GBP+87,188 (+9.34%, +8.99 to +9.70), held GBP+44,953 (+4.82%, +2.24 to +7.22)

```


### Early-price trade on Betfair's morning prices: cx2
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +10.65% (+10.28 to +11.02), n=33,022
  model >=  22% shorter         +14.18% (+13.68 to +14.68), n=22,040
  model >=  35% shorter         +17.78% (+17.09 to +18.48), n=13,974
  model >=  22% LONGER          -18.27% (-18.58 to -17.96), n=29,605

Weight on the model beside the morning price: 0.600 (95% CI 0.593 to 0.608)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4308  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4333  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4226  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4126  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4103  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4105  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3928  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3980  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4008  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4203  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4517  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4316  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3965  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4030  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4207  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +13.06% (+11.66 to +14.53), n=3,363
  first 3 races of the day      +13.30% (+11.62 to +15.20), n=2,450
  race 10+ of the day           +14.93% (+14.34 to +15.49), n=15,327

By morning price band: the rule against every runner in the band
    1-4    rule  +6.84% (+5.66 to +7.97), n=1,278   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +11.53% (+10.79 to +12.25), n=5,122   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +13.90% (+13.15 to +14.63), n=7,700   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +17.34% (+16.25 to +18.45), n=7,940   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -26.26% (-26.97 to -25.49), n=8,094

The rule month by month
  2024-12  +15.67% (+9.99 to +22.08), n=214
  2025-01  +12.55% (+10.54 to +14.56), n=1,224
  2025-02  +13.40% (+11.50 to +15.28), n=1,101
  2025-03  +16.92% (+14.94 to +19.01), n=1,433
  2025-04  +14.16% (+12.51 to +15.74), n=1,650
  2025-05  +14.24% (+12.65 to +15.83), n=1,821
  2025-06  +16.30% (+14.44 to +18.17), n=1,798
  2025-07  +14.21% (+12.54 to +15.82), n=1,650
  2025-08  +11.68% (+10.10 to +13.31), n=1,324
  2025-09  +11.40% (+9.62 to +13.31), n=1,457
  2025-10  +15.87% (+13.96 to +17.93), n=1,515
  2025-11  +11.92% (+10.06 to +13.87), n=1,384
  2025-12  +10.84% (+9.15 to +12.46), n=1,513
  2026-01  +14.31% (+12.24 to +16.35), n=1,341
  2026-02  +15.62% (+12.93 to +18.56), n=1,339
  2026-03  +18.48% (+15.93 to +21.03), n=1,276

The rule settled three ways
  traded out at BSP     +14.18% (+13.68 to +14.68), n=22,040
  held, morning price   +12.00% (+7.23 to +17.09), n=22,040
  held, BSP              -1.94% (-6.41 to +2.74), n=22,040   every runner at BSP -3.79%

Morning volume on the rule's bets: median £483

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.90% (+2.57 to +3.22), n=15,166
    held, morning price    +0.94% (-1.35 to +3.05), n=15,166
    held, BSP              -1.99% (-4.21 to +0.19), n=15,166
  and >= 22% shorter than the morning
    traded out at BSP     +12.14% (+11.29 to +13.00), n=3,641
    held, morning price    +9.65% (+4.28 to +15.24), n=3,641
    held, BSP              -0.67% (-5.98 to +4.45), n=3,641
  and not the morning favourite
    traded out at BSP      +8.84% (+8.09 to +9.60), n=4,271
    held, morning price    +4.74% (-0.19 to +10.20), n=4,271
    held, BSP              -3.36% (-8.13 to +1.96), n=4,271
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.8% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,997 bets, turnover GBP1,996,996, CLV GBP+127,458 (+6.38%, +6.16 to +6.60), held GBP+68,379 (+3.42%, +1.93 to +4.91)
  expected CLV >= +3%: 29,027 bets, turnover GBP1,350,134, CLV GBP+116,440 (+8.62%, +8.34 to +8.91), held GBP+70,181 (+5.20%, +3.21 to +7.25)
  expected CLV >= +5%: 23,985 bets, turnover GBP1,014,776, CLV GBP+104,172 (+10.27%, +9.94 to +10.61), held GBP+81,671 (+8.05%, +5.60 to +10.40)

```


### Early-price trade on Betfair's morning prices: rep2
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.14% (+8.78 to +9.50), n=33,409
  model >=  22% shorter         +12.16% (+11.66 to +12.65), n=22,312
  model >=  35% shorter         +15.72% (+15.06 to +16.42), n=14,197
  model >=  22% LONGER          -16.97% (-17.30 to -16.66), n=29,021

Weight on the model beside the morning price: 0.576 (95% CI 0.569 to 0.585)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4402  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4399  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4320  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4207  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4186  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4201  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4030  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4060  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4090  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4291  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4592  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4389  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4049  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4110  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4316  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +10.62% (+9.28 to +11.97), n=3,478
  first 3 races of the day      +10.86% (+9.26 to +12.51), n=2,510
  race 10+ of the day           +12.88% (+12.30 to +13.47), n=15,461

By morning price band: the rule against every runner in the band
    1-4    rule  +5.31% (+4.11 to +6.55), n=1,091   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  +9.83% (+9.14 to +10.56), n=5,200   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.62% (+10.89 to +12.35), n=7,894   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +15.10% (+14.05 to +16.12), n=8,127   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.28% (-26.07 to -24.51), n=7,783

The rule month by month
  2024-12  +13.58% (+8.82 to +18.84), n=218
  2025-01  +10.59% (+8.58 to +12.68), n=1,249
  2025-02  +11.54% (+9.76 to +13.46), n=1,161
  2025-03  +16.39% (+14.28 to +18.46), n=1,434
  2025-04  +12.82% (+11.15 to +14.52), n=1,674
  2025-05  +11.16% (+9.67 to +12.73), n=1,836
  2025-06  +13.39% (+11.70 to +15.24), n=1,813
  2025-07  +11.82% (+10.14 to +13.56), n=1,663
  2025-08   +9.71% (+7.99 to +11.27), n=1,360
  2025-09   +9.76% (+8.00 to +11.57), n=1,452
  2025-10  +13.10% (+11.26 to +15.04), n=1,523
  2025-11   +9.43% (+7.55 to +11.30), n=1,400
  2025-12   +9.79% (+8.14 to +11.40), n=1,547
  2026-01  +11.78% (+9.71 to +13.79), n=1,354
  2026-02  +13.94% (+11.24 to +16.66), n=1,346
  2026-03  +17.12% (+14.58 to +19.70), n=1,282

The rule settled three ways
  traded out at BSP     +12.16% (+11.66 to +12.65), n=22,312
  held, morning price    +9.74% (+5.08 to +14.67), n=22,312
  held, BSP              -2.01% (-6.44 to +2.69), n=22,312   every runner at BSP -3.79%

Morning volume on the rule's bets: median £473

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.70% (+2.36 to +3.03), n=15,154
    held, morning price    -0.84% (-3.00 to +1.26), n=15,154
    held, BSP              -3.71% (-5.87 to -1.63), n=15,154
  and >= 22% shorter than the morning
    traded out at BSP     +11.40% (+10.56 to +12.29), n=3,432
    held, morning price    +6.01% (+0.19 to +11.95), n=3,432
    held, BSP              -3.26% (-8.85 to +2.36), n=3,432
  and not the morning favourite
    traded out at BSP      +8.49% (+7.71 to +9.25), n=4,262
    held, morning price    +1.05% (-4.30 to +6.26), n=4,262
    held, BSP              -6.73% (-11.97 to -1.60), n=4,262
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.9% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,624 bets, turnover GBP1,970,116, CLV GBP+111,977 (+5.68%, +5.46 to +5.90), held GBP+60,797 (+3.09%, +1.65 to +4.58)
  expected CLV >= +3%: 28,141 bets, turnover GBP1,273,185, CLV GBP+101,338 (+7.96%, +7.67 to +8.27), held GBP+60,994 (+4.79%, +2.74 to +6.79)
  expected CLV >= +5%: 22,724 bets, turnover GBP937,247, CLV GBP+88,698 (+9.46%, +9.12 to +9.81), held GBP+47,744 (+5.09%, +2.72 to +7.59)

```

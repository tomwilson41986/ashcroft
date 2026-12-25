# iter139-repairs-seven-composite: 8 variant(s) against the base, recipe served

| variant | paired error (90% CI) | rank 1 | Brier skill vs base (90% CI) | concordance | decision |
|---|---|---|---|---|---|
| all_rx16_stn | -0.1292 (-0.1307 to -0.1277) | -0.0756 | +0.02166 (+0.01970 to +0.02356) | +0.02012 | **replaces the base** |
| all_dml_stn | -0.1333 (-0.1349 to -0.1316) | -0.0694 | +0.01933 (+0.01758 to +0.02122) | +0.01891 | **replaces the base** |
| all_stn | -0.1341 (-0.1358 to -0.1325) | -0.0633 | +0.01901 (+0.01731 to +0.02083) | +0.01927 | **replaces the base** |
| rob_rx16_stn | -0.1189 (-0.1204 to -0.1174) | -0.0712 | +0.02027 (+0.01846 to +0.02210) | +0.01868 | **replaces the base** |
| rob_dml_stn | -0.1210 (-0.1226 to -0.1194) | -0.0595 | +0.01735 (+0.01559 to +0.01920) | +0.01709 | **replaces the base** |
| rob_stn | -0.1227 (-0.1243 to -0.1211) | -0.0586 | +0.01768 (+0.01614 to +0.01936) | +0.01754 | **replaces the base** |
| gate_rob | -0.1278 (-0.1293 to -0.1262) | -0.0706 | +0.02015 (+0.01831 to +0.02194) | +0.01870 | **replaces the base** |
| gate_all vs gate_rob | -0.0104 (-0.0110 to -0.0098) | -0.0048 | +0.00133 (+0.00062 to +0.00199) | +0.00166 | **replaces the base** |

# oos_all_rx16_stn.csv against oos_base.csv

*iter139-repairs-seven-composite / all_rx16_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,schedule_strength,mm_ratings,closed_form,time_projection,public_r2,sire_season,head_to_head_x,composite without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --param extra_trees=true --train-from 2021-01-01 --float32 --num-boost-round 16000 --target race_xent --param min_child_samples=500 with ASHCROFT_FEATURE_FIXES=1224; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3572**
- paired difference **-0.1292** (90% CI -0.1307 to -0.1277) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1349 to -0.1245; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.1036, median -0.0750, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79059, paired -0.05280 (90% CI -0.05367 to -0.05196); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2872       0.2116 -0.0756 -0.0782 -0.0732
   2 15549    0.3517       0.2627 -0.0890 -0.0921 -0.0860
   3 15512    0.4140       0.3017 -0.1123 -0.1162 -0.1088
  8+ 39993    0.6063       0.4523 -0.1540 -0.1578 -0.1505
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3438 -0.1312 -0.1333 -0.1291
  jumps 58582   6575    0.5027       0.3763 -0.1264 -0.1293 -0.1239
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0244 | +0.02166 (+0.01970 to +0.02356) |
| log loss | 0.29979 | 0.29227 | |
| winner-vs-loser concordance | 0.71919 | 0.73930 | +0.02012 (+0.01790 to +0.02214) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -2.55% (-4.83 to -0.41) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_all_dml_stn.csv against oos_base.csv

*iter139-repairs-seven-composite / all_dml_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,schedule_strength,mm_ratings,closed_form,time_projection,public_r2,sire_season,head_to_head_x,composite without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --param extra_trees=true --train-from 2021-01-01 --float32 --param min_child_samples=500 --num-boost-round 12000 --target demeaned_log with ASHCROFT_FEATURE_FIXES=1224; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3532**
- paired difference **-0.1333** (90% CI -0.1349 to -0.1316) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1406 to -0.1278; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.0769, median -0.0618, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79436, paired -0.04903 (90% CI -0.04980 to -0.04829); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2887       0.2193 -0.0694 -0.0719 -0.0670
   2 15549    0.3512       0.2712 -0.0800 -0.0828 -0.0770
   3 15512    0.4114       0.3066 -0.1048 -0.1086 -0.1009
  8+ 39993    0.6067       0.4296 -0.1771 -0.1811 -0.1735
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3419 -0.1331 -0.1353 -0.1310
  jumps 58582   6575    0.5027       0.3692 -0.1335 -0.1367 -0.1309
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0267 | +0.01933 (+0.01758 to +0.02122) |
| log loss | 0.29979 | 0.29303 | |
| winner-vs-loser concordance | 0.71919 | 0.73809 | +0.01891 (+0.01681 to +0.02086) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -2.33% (-4.75 to -0.18) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_all_stn.csv against oos_base.csv

*iter139-repairs-seven-composite / all_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,schedule_strength,mm_ratings,closed_form,time_projection,public_r2,sire_season,head_to_head_x,composite without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 with ASHCROFT_FEATURE_FIXES=1224; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3523**
- paired difference **-0.1341** (90% CI -0.1358 to -0.1325) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1422 to -0.1281; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.0713, median -0.0575, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79486, paired -0.04854 (90% CI -0.04934 to -0.04779); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2882       0.2249 -0.0633 -0.0658 -0.0610
   2 15549    0.3510       0.2718 -0.0792 -0.0822 -0.0762
   3 15512    0.4134       0.3094 -0.1040 -0.1076 -0.1005
  8+ 39993    0.6063       0.4241 -0.1822 -0.1864 -0.1785
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3423 -0.1327 -0.1349 -0.1305
  jumps 58582   6575    0.5027       0.3665 -0.1362 -0.1392 -0.1335
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0270 | +0.01901 (+0.01731 to +0.02083) |
| log loss | 0.29979 | 0.29303 | |
| winner-vs-loser concordance | 0.71919 | 0.73846 | +0.01927 (+0.01728 to +0.02116) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -1.34% (-3.63 to +0.95) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_rob_rx16_stn.csv against oos_base.csv

*iter139-repairs-seven-composite / rob_rx16_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,schedule_strength,mm_ratings,closed_form,time_projection,public_r2,sire_season,head_to_head_x without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --param extra_trees=true --train-from 2021-01-01 --float32 --num-boost-round 16000 --target race_xent --param min_child_samples=500 with ASHCROFT_FEATURE_FIXES=1224; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3675**
- paired difference **-0.1189** (90% CI -0.1204 to -0.1174) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1250 to -0.1139; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.1086, median -0.0790, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79371, paired -0.04969 (90% CI -0.05045 to -0.04888); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2891       0.2180 -0.0712 -0.0737 -0.0687
   2 15549    0.3527       0.2696 -0.0831 -0.0860 -0.0801
   3 15512    0.4129       0.3085 -0.1044 -0.1081 -0.1007
  8+ 39993    0.6051       0.4668 -0.1383 -0.1419 -0.1348
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3538 -0.1212 -0.1231 -0.1192
  jumps 58582   6575    0.5027       0.3870 -0.1157 -0.1185 -0.1131
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0258 | +0.02027 (+0.01846 to +0.02210) |
| log loss | 0.29979 | 0.29277 | |
| winner-vs-loser concordance | 0.71919 | 0.73787 | +0.01868 (+0.01646 to +0.02070) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -1.80% (-4.18 to +0.16) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_rob_dml_stn.csv against oos_base.csv

*iter139-repairs-seven-composite / rob_dml_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,schedule_strength,mm_ratings,closed_form,time_projection,public_r2,sire_season,head_to_head_x without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --param extra_trees=true --train-from 2021-01-01 --float32 --param min_child_samples=500 --num-boost-round 12000 --target demeaned_log with ASHCROFT_FEATURE_FIXES=1224; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3654**
- paired difference **-0.1210** (90% CI -0.1226 to -0.1194) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1280 to -0.1158; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.0830, median -0.0673, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79860, paired -0.04480 (90% CI -0.04554 to -0.04404); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2887       0.2292 -0.0595 -0.0621 -0.0571
   2 15549    0.3540       0.2784 -0.0755 -0.0783 -0.0725
   3 15512    0.4130       0.3182 -0.0949 -0.0986 -0.0911
  8+ 39993    0.6044       0.4437 -0.1607 -0.1644 -0.1572
```

## By code

```
   code     n  races  err_base  err_variant  delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3540 -0.121 -0.1230 -0.1190
  jumps 58582   6575    0.5027       0.3817 -0.121 -0.1241 -0.1184
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0287 | +0.01735 (+0.01559 to +0.01920) |
| log loss | 0.29979 | 0.29359 | |
| winner-vs-loser concordance | 0.71919 | 0.73627 | +0.01709 (+0.01513 to +0.01908) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -2.53% (-4.87 to -0.46) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_rob_stn.csv against oos_base.csv

*iter139-repairs-seven-composite / rob_stn: production features + race_relative,time_figure,race_relative_wide,exposure,head_to_head,bookings,form_lines,form_variants,connection_windows,debut_market,kalman,handicap_angles,travel,sectionals vs the same + market_rating,connections_rating,pace_v2,expected_time,placement,gear,market_metrics,pedigree_bayes,improvement,debut,collateral,future_form,nbl_rating,hrb_machine,schedule_strength,mm_ratings,closed_form,time_projection,public_r2,sire_season,head_to_head_x without sire_runners,damsire_runners,track_draw_bias with --learning-rate 0.02 --num-boost-round 12000 --param min_child_samples=500 --param extra_trees=true --param objective=huber --train-from 2021-01-01 --float32 with ASHCROFT_FEATURE_FIXES=1224; recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3637**
- paired difference **-0.1227** (90% CI -0.1243 to -0.1211) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1306 to -0.1173; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.0813, median -0.0653, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79823, paired -0.04517 (90% CI -0.04585 to -0.04443); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2882       0.2296 -0.0586 -0.0607 -0.0566
   2 15549    0.3544       0.2802 -0.0743 -0.0768 -0.0716
   3 15512    0.4158       0.3225 -0.0934 -0.0967 -0.0900
  8+ 39993    0.6050       0.4375 -0.1675 -0.1713 -0.1641
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3533 -0.1217 -0.1238 -0.1197
  jumps 58582   6575    0.5027       0.3785 -0.1242 -0.1272 -0.1216
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0284 | +0.01768 (+0.01614 to +0.01936) |
| log loss | 0.29979 | 0.29351 | |
| winner-vs-loser concordance | 0.71919 | 0.73672 | +0.01754 (+0.01556 to +0.01954) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -1.96% (-4.41 to +0.37) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_gate_rob.csv against oos_base.csv

*iter139-repairs-seven-composite / gate_rob: the geometric mean of rob_stn, rob_dml_stn, renormalised per race, gated with rob_rx16_stn (weights by rank [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0]); recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3586**
- paired difference **-0.1278** (90% CI -0.1293 to -0.1262) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1355 to -0.1220; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.0925, median -0.0714, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79411, paired -0.04928 (90% CI -0.05004 to -0.04852); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2891       0.2185 -0.0706 -0.0733 -0.0681
   2 15549    0.3532       0.2703 -0.0828 -0.0857 -0.0797
   3 15512    0.4148       0.3100 -0.1048 -0.1085 -0.1012
  8+ 39993    0.6051       0.4392 -0.1659 -0.1697 -0.1626
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3478 -0.1272 -0.1291 -0.1252
  jumps 58582   6575    0.5027       0.3740 -0.1287 -0.1318 -0.1261
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0259 | +0.02015 (+0.01831 to +0.02194) |
| log loss | 0.29979 | 0.29282 | |
| winner-vs-loser concordance | 0.71919 | 0.73789 | +0.01870 (+0.01655 to +0.02068) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -1.92% (-4.27 to +0.04) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



# oos_gate_all.csv against oos_gate_rob.csv

*iter139-repairs-seven-composite / gate_all: the geometric mean of all_stn, all_dml_stn, renormalised per race, gated with all_rx16_stn (weights by rank [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0]); recipe served; read against gate_rob, not the base*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3586**, variant **0.3483**
- paired difference **-0.0104** (90% CI -0.0110 to -0.0098) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0107 to -0.0101; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0925, median -0.0714, book 1.0000; variant mean -0.0850, median -0.0656, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79411, variant 1.79100, paired -0.00312 (90% CI -0.00337 to -0.00287); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2158       0.2111 -0.0048 -0.0059 -0.0038
   2 15549    0.2691       0.2633 -0.0058 -0.0072 -0.0046
   3 15512    0.3067       0.2988 -0.0079 -0.0094 -0.0063
  8+ 39993    0.4403       0.4254 -0.0149 -0.0163 -0.0136
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3478       0.3376 -0.0102 -0.0110 -0.0094
  jumps 58582   6575    0.3740       0.3634 -0.0106 -0.0116 -0.0097
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0259 | -0.0246 | +0.00133 (+0.00062 to +0.00199) |
| log loss | 0.29282 | 0.29238 | |
| winner-vs-loser concordance | 0.73789 | 0.73955 | +0.00166 (+0.00066 to +0.00259) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.92% (-4.27 to +0.04) on 15,549 bets
- variant -2.70% (-4.99 to -0.53) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**



### Early-price trade on Betfair's morning prices: base
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          -0.56% (-0.93 to -0.20), n=37,259
  model >=  22% shorter          +0.01% (-0.43 to +0.44), n=27,674
  model >=  35% shorter          +1.21% (+0.65 to +1.80), n=19,739
  model >=  22% LONGER           -6.50% (-6.82 to -6.18), n=30,227

Weight on the model beside the morning price: 0.344 (95% CI 0.334 to 0.353)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4959  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4998  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4935  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4735  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4707  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4708  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4594  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4554  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4667  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4885  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.5153  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4806  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4503  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4559  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4763  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting      +0.09% (-1.13 to +1.34), n=4,283
  first 3 races of the day       +0.74% (-0.83 to +2.24), n=3,132
  race 10+ of the day            +0.05% (-0.46 to +0.57), n=19,143

By morning price band: the rule against every runner in the band
    1-4    rule  -2.40% (-3.65 to -1.05), n=918   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule  -0.81% (-1.46 to -0.16), n=5,635   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule  -0.58% (-1.19 to +0.00), n=9,744   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule  +1.12% (+0.24 to +2.03), n=11,377   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -15.20% (-16.28 to -14.12), n=5,638

The rule month by month
  2024-12   -0.32% (-5.08 to +5.12), n=269
  2025-01   -2.46% (-4.14 to -0.69), n=1,523
  2025-02   -0.76% (-2.44 to +0.98), n=1,400
  2025-03   +2.91% (+0.86 to +4.91), n=1,704
  2025-04   +0.12% (-1.35 to +1.53), n=2,103
  2025-05   -1.76% (-3.15 to -0.42), n=2,309
  2025-06   +2.43% (+0.76 to +4.04), n=2,166
  2025-07   +1.02% (-0.32 to +2.45), n=2,016
  2025-08   -2.82% (-4.27 to -1.36), n=1,753
  2025-09   -3.49% (-5.11 to -2.00), n=1,824
  2025-10   -2.24% (-3.95 to -0.57), n=1,935
  2025-11   -2.24% (-3.96 to -0.57), n=1,699
  2025-12   +0.24% (-1.28 to +1.76), n=1,934
  2026-01   +2.64% (+0.43 to +5.16), n=1,701
  2026-02   +2.02% (-0.12 to +4.23), n=1,725
  2026-03   +4.81% (+2.54 to +7.02), n=1,613

The rule settled three ways
  traded out at BSP      +0.01% (-0.43 to +0.44), n=27,674
  held, morning price    -5.27% (-9.28 to -1.06), n=27,674
  held, BSP              -5.23% (-9.62 to -0.82), n=27,674   every runner at BSP -3.79%

Morning volume on the rule's bets: median £423

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      -1.06% (-1.36 to -0.73), n=15,074
    held, morning price    -3.33% (-5.58 to -0.98), n=15,074
    held, BSP              -2.33% (-4.82 to +0.28), n=15,074
  and >= 22% shorter than the morning
    traded out at BSP      -0.22% (-0.97 to +0.55), n=3,753
    held, morning price    -2.27% (-8.20 to +3.95), n=3,753
    held, BSP              -1.09% (-7.68 to +5.63), n=3,753
  and not the morning favourite
    traded out at BSP      -0.59% (-1.26 to +0.08), n=5,142
    held, morning price    -2.82% (-7.65 to +2.21), n=5,142
    held, BSP              -1.67% (-6.92 to +3.72), n=5,142
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 65.9% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 32,315 bets, turnover GBP1,671,205, CLV GBP+32,535 (+1.95%, +1.72 to +2.19), held GBP-20,994 (-1.26%, -2.87 to +0.31)
  expected CLV >= +3%: 17,527 bets, turnover GBP729,676, CLV GBP+23,613 (+3.24%, +2.83 to +3.63), held GBP+5,301 (+0.73%, -1.94 to +3.29)
  expected CLV >= +5%: 11,349 bets, turnover GBP410,668, CLV GBP+18,845 (+4.59%, +4.04 to +5.12), held GBP+8,765 (+2.13%, -1.65 to +5.90)

```


### Early-price trade on Betfair's morning prices: all_rx16_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +12.05% (+11.66 to +12.43), n=32,858
  model >=  22% shorter         +15.86% (+15.33 to +16.38), n=21,812
  model >=  35% shorter         +20.13% (+19.43 to +20.82), n=13,814
  model >=  22% LONGER          -19.45% (-19.74 to -19.14), n=29,268

Weight on the model beside the morning price: 0.620 (95% CI 0.613 to 0.628)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4277  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4312  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4199  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4074  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4082  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4095  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3916  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3971  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.3977  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4172  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4500  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4329  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3993  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4015  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4243  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +14.56% (+13.13 to +16.17), n=3,337
  first 3 races of the day      +14.34% (+12.55 to +16.36), n=2,473
  race 10+ of the day           +16.80% (+16.20 to +17.40), n=15,075

By morning price band: the rule against every runner in the band
    1-4    rule +10.92% (+9.83 to +11.95), n=1,274   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +14.20% (+13.50 to +14.97), n=4,874   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +15.94% (+15.18 to +16.67), n=7,343   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +17.52% (+16.41 to +18.56), n=8,321   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -28.78% (-29.55 to -28.03), n=7,283

The rule month by month
  2024-12  +16.62% (+10.80 to +22.96), n=220
  2025-01  +15.90% (+13.84 to +18.03), n=1,168
  2025-02  +17.09% (+15.04 to +19.14), n=1,089
  2025-03  +20.36% (+18.29 to +22.45), n=1,408
  2025-04  +15.81% (+14.15 to +17.35), n=1,674
  2025-05  +14.25% (+12.75 to +15.85), n=1,815
  2025-06  +17.73% (+15.91 to +19.70), n=1,815
  2025-07  +15.06% (+13.38 to +16.73), n=1,598
  2025-08  +12.16% (+10.47 to +13.87), n=1,311
  2025-09  +13.04% (+11.21 to +15.04), n=1,475
  2025-10  +17.02% (+14.97 to +19.03), n=1,489
  2025-11  +14.00% (+12.13 to +15.93), n=1,328
  2025-12  +13.43% (+11.64 to +15.14), n=1,492
  2026-01  +14.38% (+12.24 to +16.57), n=1,309
  2026-02  +18.11% (+15.59 to +21.02), n=1,313
  2026-03  +19.93% (+17.25 to +22.60), n=1,308

The rule settled three ways
  traded out at BSP     +15.86% (+15.33 to +16.38), n=21,812
  held, morning price   +13.83% (+8.71 to +19.01), n=21,812
  held, BSP              -1.01% (-6.07 to +3.87), n=21,812   every runner at BSP -3.79%

Morning volume on the rule's bets: median £470

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +4.15% (+3.81 to +4.48), n=15,167
    held, morning price    +0.91% (-1.37 to +3.13), n=15,167
    held, BSP              -3.23% (-5.45 to -1.09), n=15,167
  and >= 22% shorter than the morning
    traded out at BSP     +16.58% (+15.73 to +17.44), n=3,623
    held, morning price   +11.23% (+5.70 to +17.12), n=3,623
    held, BSP              -4.66% (-9.64 to +0.52), n=3,623
  and not the morning favourite
    traded out at BSP     +11.74% (+10.96 to +12.51), n=4,326
    held, morning price    +3.98% (-1.44 to +9.42), n=4,326
    held, BSP              -7.09% (-12.07 to -1.99), n=4,326
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.5% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 38,041 bets, turnover GBP2,030,970, CLV GBP+149,004 (+7.34%, +7.11 to +7.55), held GBP+100,780 (+4.96%, +3.47 to +6.45)
  expected CLV >= +3%: 30,056 bets, turnover GBP1,456,634, CLV GBP+139,115 (+9.55%, +9.27 to +9.82), held GBP+106,094 (+7.28%, +5.37 to +9.16)
  expected CLV >= +5%: 25,293 bets, turnover GBP1,119,844, CLV GBP+125,757 (+11.23%, +10.92 to +11.55), held GBP+104,146 (+9.30%, +7.18 to +11.60)

```


### Early-price trade on Betfair's morning prices: all_dml_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +11.39% (+11.01 to +11.77), n=32,680
  model >=  22% shorter         +14.90% (+14.43 to +15.37), n=21,743
  model >=  35% shorter         +19.02% (+18.33 to +19.74), n=13,677
  model >=  22% LONGER          -18.37% (-18.68 to -18.07), n=30,455

Weight on the model beside the morning price: 0.611 (95% CI 0.603 to 0.620)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4286  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4300  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4227  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4076  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4084  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4077  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3919  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3967  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4012  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4170  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4500  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4332  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3962  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4023  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4226  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +13.73% (+12.33 to +15.15), n=3,303
  first 3 races of the day      +13.42% (+11.72 to +15.11), n=2,407
  race 10+ of the day           +15.79% (+15.22 to +16.37), n=15,112

By morning price band: the rule against every runner in the band
    1-4    rule  +9.14% (+8.10 to +10.12), n=1,489   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +12.46% (+11.79 to +13.17), n=5,319   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +14.57% (+13.85 to +15.31), n=7,313   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +18.04% (+16.90 to +19.11), n=7,622   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -26.05% (-26.81 to -25.29), n=8,221

The rule month by month
  2024-12  +15.31% (+9.94 to +21.25), n=206
  2025-01  +13.93% (+12.02 to +15.81), n=1,169
  2025-02  +15.42% (+13.54 to +17.32), n=1,099
  2025-03  +18.56% (+16.51 to +20.64), n=1,421
  2025-04  +14.97% (+13.30 to +16.69), n=1,671
  2025-05  +13.92% (+12.38 to +15.57), n=1,813
  2025-06  +16.14% (+14.36 to +18.04), n=1,817
  2025-07  +14.56% (+12.86 to +16.20), n=1,612
  2025-08  +12.23% (+10.58 to +13.80), n=1,350
  2025-09  +11.90% (+10.09 to +13.74), n=1,478
  2025-10  +17.03% (+15.09 to +19.16), n=1,453
  2025-11  +13.55% (+11.60 to +15.54), n=1,311
  2025-12  +11.83% (+10.25 to +13.64), n=1,481
  2026-01  +14.52% (+12.58 to +16.54), n=1,308
  2026-02  +16.31% (+13.64 to +18.92), n=1,296
  2026-03  +18.97% (+16.43 to +21.56), n=1,258

The rule settled three ways
  traded out at BSP     +14.90% (+14.43 to +15.37), n=21,743
  held, morning price   +11.06% (+6.32 to +15.99), n=21,743
  held, BSP              -3.54% (-8.13 to +1.03), n=21,743   every runner at BSP -3.79%

Morning volume on the rule's bets: median £495

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +3.67% (+3.35 to +4.01), n=15,165
    held, morning price    +0.74% (-1.50 to +2.99), n=15,165
    held, BSP              -2.85% (-5.02 to -0.60), n=15,165
  and >= 22% shorter than the morning
    traded out at BSP     +13.92% (+13.16 to +14.73), n=4,050
    held, morning price    +9.09% (+3.85 to +14.43), n=4,050
    held, BSP              -2.87% (-7.74 to +2.01), n=4,050
  and not the morning favourite
    traded out at BSP     +10.38% (+9.64 to +11.17), n=4,348
    held, morning price    +4.11% (-0.88 to +9.57), n=4,348
    held, BSP              -5.05% (-9.68 to -0.05), n=4,348
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.3% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 38,104 bets, turnover GBP2,023,337, CLV GBP+137,853 (+6.81%, +6.59 to +7.03), held GBP+82,021 (+4.05%, +2.61 to +5.53)
  expected CLV >= +3%: 29,574 bets, turnover GBP1,411,110, CLV GBP+124,862 (+8.85%, +8.57 to +9.13), held GBP+89,618 (+6.35%, +4.39 to +8.34)
  expected CLV >= +5%: 24,514 bets, turnover GBP1,056,958, CLV GBP+111,601 (+10.56%, +10.22 to +10.90), held GBP+74,789 (+7.08%, +4.79 to +9.31)

```


### Early-price trade on Betfair's morning prices: all_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +10.85% (+10.48 to +11.23), n=32,954
  model >=  22% shorter         +14.37% (+13.86 to +14.85), n=21,916
  model >=  35% shorter         +18.48% (+17.79 to +19.16), n=13,742
  model >=  22% LONGER          -18.39% (-18.68 to -18.08), n=30,023

Weight on the model beside the morning price: 0.603 (95% CI 0.596 to 0.612)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4270  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4289  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4199  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4072  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4079  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4087  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3920  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3966  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4011  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4170  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4505  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4315  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3949  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4003  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4205  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +12.94% (+11.54 to +14.37), n=3,340
  first 3 races of the day      +13.14% (+11.41 to +14.91), n=2,459
  race 10+ of the day           +15.21% (+14.62 to +15.80), n=15,213

By morning price band: the rule against every runner in the band
    1-4    rule  +7.13% (+6.01 to +8.19), n=1,345   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +11.41% (+10.73 to +12.11), n=5,214   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +13.82% (+13.09 to +14.54), n=7,679   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +18.19% (+17.09 to +19.24), n=7,678   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -26.19% (-26.98 to -25.41), n=8,364

The rule month by month
  2024-12  +16.31% (+10.94 to +21.88), n=209
  2025-01  +13.54% (+11.59 to +15.53), n=1,196
  2025-02  +14.58% (+12.75 to +16.57), n=1,100
  2025-03  +18.00% (+15.92 to +20.07), n=1,417
  2025-04  +14.42% (+12.88 to +16.09), n=1,677
  2025-05  +13.95% (+12.41 to +15.50), n=1,804
  2025-06  +16.48% (+14.64 to +18.34), n=1,821
  2025-07  +14.00% (+12.31 to +15.71), n=1,636
  2025-08  +11.44% (+9.91 to +13.04), n=1,342
  2025-09  +10.93% (+9.19 to +12.84), n=1,467
  2025-10  +15.96% (+14.12 to +17.90), n=1,499
  2025-11  +12.39% (+10.54 to +14.34), n=1,344
  2025-12  +11.25% (+9.64 to +12.89), n=1,486
  2026-01  +13.77% (+11.69 to +15.92), n=1,312
  2026-02  +16.15% (+13.70 to +18.90), n=1,325
  2026-03  +18.18% (+15.56 to +20.69), n=1,281

The rule settled three ways
  traded out at BSP     +14.37% (+13.86 to +14.85), n=21,916
  held, morning price    +9.07% (+4.33 to +14.04), n=21,916
  held, BSP              -4.38% (-8.73 to +0.41), n=21,916   every runner at BSP -3.79%

Morning volume on the rule's bets: median £490

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +3.21% (+2.87 to +3.54), n=15,162
    held, morning price    +0.82% (-1.43 to +3.16), n=15,162
    held, BSP              -2.22% (-4.44 to +0.03), n=15,162
  and >= 22% shorter than the morning
    traded out at BSP     +12.51% (+11.64 to +13.34), n=3,759
    held, morning price    +8.85% (+3.44 to +14.38), n=3,759
    held, BSP              -1.93% (-6.91 to +3.41), n=3,759
  and not the morning favourite
    traded out at BSP      +9.63% (+8.87 to +10.42), n=4,253
    held, morning price    +4.88% (-0.40 to +10.19), n=4,253
    held, BSP              -3.12% (-8.17 to +2.11), n=4,253
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.9% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 38,111 bets, turnover GBP2,025,109, CLV GBP+130,607 (+6.45%, +6.23 to +6.67), held GBP+72,884 (+3.60%, +2.10 to +5.10)
  expected CLV >= +3%: 29,449 bets, turnover GBP1,387,799, CLV GBP+118,280 (+8.52%, +8.24 to +8.80), held GBP+76,200 (+5.49%, +3.63 to +7.40)
  expected CLV >= +5%: 24,332 bets, turnover GBP1,045,375, CLV GBP+107,826 (+10.31%, +9.98 to +10.65), held GBP+73,409 (+7.02%, +4.65 to +9.29)

```


### Early-price trade on Betfair's morning prices: rob_rx16_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +10.81% (+10.45 to +11.20), n=32,936
  model >=  22% shorter         +14.22% (+13.70 to +14.73), n=21,963
  model >=  35% shorter         +18.39% (+17.70 to +19.11), n=13,850
  model >=  22% LONGER          -18.38% (-18.67 to -18.07), n=29,242

Weight on the model beside the morning price: 0.597 (95% CI 0.589 to 0.605)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4363  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4366  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4270  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4145  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4160  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4157  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4003  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4039  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4061  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4250  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4557  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4399  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4087  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4074  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4320  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +12.87% (+11.43 to +14.33), n=3,450
  first 3 races of the day      +12.15% (+10.40 to +14.01), n=2,535
  race 10+ of the day           +15.20% (+14.60 to +15.83), n=15,161

By morning price band: the rule against every runner in the band
    1-4    rule  +9.64% (+8.59 to +10.65), n=1,301   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +13.28% (+12.53 to +14.02), n=4,789   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +13.69% (+12.91 to +14.48), n=7,339   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +15.91% (+14.86 to +16.98), n=8,534   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -28.17% (-28.94 to -27.39), n=7,067

The rule month by month
  2024-12  +17.60% (+11.82 to +23.95), n=212
  2025-01  +13.00% (+10.95 to +15.04), n=1,160
  2025-02  +14.39% (+12.39 to +16.32), n=1,121
  2025-03  +19.14% (+17.18 to +21.24), n=1,427
  2025-04  +14.49% (+12.76 to +16.20), n=1,672
  2025-05  +12.46% (+10.81 to +14.08), n=1,838
  2025-06  +16.14% (+14.20 to +18.07), n=1,796
  2025-07  +13.44% (+11.73 to +15.16), n=1,618
  2025-08  +11.01% (+9.32 to +12.65), n=1,352
  2025-09  +11.13% (+9.37 to +13.02), n=1,459
  2025-10  +16.00% (+13.98 to +18.06), n=1,511
  2025-11  +13.00% (+11.04 to +14.87), n=1,343
  2025-12  +11.87% (+10.13 to +13.54), n=1,509
  2026-01  +13.67% (+11.45 to +15.92), n=1,300
  2026-02  +15.74% (+13.02 to +18.67), n=1,340
  2026-03  +17.44% (+14.75 to +19.99), n=1,305

The rule settled three ways
  traded out at BSP     +14.22% (+13.70 to +14.73), n=21,963
  held, morning price    +9.93% (+4.60 to +14.84), n=21,963
  held, BSP              -3.50% (-8.49 to +1.15), n=21,963   every runner at BSP -3.79%

Morning volume on the rule's bets: median £463

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +3.82% (+3.46 to +4.13), n=15,154
    held, morning price    +1.71% (-0.60 to +3.95), n=15,154
    held, BSP              -2.32% (-4.54 to -0.22), n=15,154
  and >= 22% shorter than the morning
    traded out at BSP     +15.11% (+14.30 to +15.93), n=3,704
    held, morning price   +11.31% (+5.77 to +17.20), n=3,704
    held, BSP              -3.32% (-8.38 to +1.86), n=3,704
  and not the morning favourite
    traded out at BSP     +11.00% (+10.25 to +11.80), n=4,329
    held, morning price    +6.96% (+1.65 to +12.25), n=4,329
    held, BSP              -4.20% (-9.01 to +0.87), n=4,329
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.4% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,762 bets, turnover GBP2,022,201, CLV GBP+136,874 (+6.77%, +6.54 to +7.00), held GBP+84,941 (+4.20%, +2.68 to +5.65)
  expected CLV >= +3%: 29,303 bets, turnover GBP1,416,365, CLV GBP+125,547 (+8.86%, +8.58 to +9.14), held GBP+86,789 (+6.13%, +4.18 to +8.05)
  expected CLV >= +5%: 24,437 bets, turnover GBP1,077,342, CLV GBP+113,065 (+10.49%, +10.17 to +10.82), held GBP+80,186 (+7.44%, +5.18 to +9.72)

```


### Early-price trade on Betfair's morning prices: rob_dml_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.90% (+9.53 to +10.26), n=32,802
  model >=  22% shorter         +13.14% (+12.64 to +13.63), n=21,766
  model >=  35% shorter         +16.92% (+16.23 to +17.62), n=13,705
  model >=  22% LONGER          -16.95% (-17.26 to -16.63), n=30,466

Weight on the model beside the morning price: 0.588 (95% CI 0.580 to 0.596)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4398  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4373  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4310  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4171  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4176  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4166  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4006  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4039  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4096  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4273  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4581  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4400  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4053  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4086  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4317  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +11.77% (+10.34 to +13.15), n=3,321
  first 3 races of the day      +11.92% (+10.17 to +13.74), n=2,442
  race 10+ of the day           +13.95% (+13.37 to +14.52), n=15,129

By morning price band: the rule against every runner in the band
    1-4    rule  +7.50% (+6.52 to +8.46), n=1,582   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +10.85% (+10.17 to +11.50), n=5,199   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +12.63% (+11.92 to +13.34), n=7,209   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +16.29% (+15.23 to +17.43), n=7,776   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.07% (-25.92 to -24.25), n=7,940

The rule month by month
  2024-12  +14.62% (+9.66 to +19.91), n=216
  2025-01  +12.32% (+10.31 to +14.37), n=1,184
  2025-02  +12.34% (+10.45 to +14.23), n=1,125
  2025-03  +17.98% (+15.94 to +20.23), n=1,413
  2025-04  +13.31% (+11.64 to +15.00), n=1,686
  2025-05  +11.63% (+10.06 to +13.22), n=1,809
  2025-06  +14.49% (+12.79 to +16.23), n=1,818
  2025-07  +13.19% (+11.49 to +14.89), n=1,609
  2025-08   +9.95% (+8.34 to +11.57), n=1,359
  2025-09  +10.22% (+8.67 to +11.89), n=1,484
  2025-10  +14.36% (+12.43 to +16.25), n=1,482
  2025-11  +11.12% (+9.26 to +13.08), n=1,289
  2025-12  +11.16% (+9.56 to +12.81), n=1,476
  2026-01  +13.21% (+11.06 to +15.27), n=1,237
  2026-02  +14.94% (+12.37 to +17.70), n=1,305
  2026-03  +16.75% (+14.12 to +19.40), n=1,274

The rule settled three ways
  traded out at BSP     +13.14% (+12.64 to +13.63), n=21,766
  held, morning price    +8.98% (+4.10 to +14.23), n=21,766
  held, BSP              -2.96% (-7.60 to +2.04), n=21,766   every runner at BSP -3.79%

Morning volume on the rule's bets: median £499

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +3.02% (+2.69 to +3.35), n=15,166
    held, morning price    -0.14% (-2.33 to +1.97), n=15,166
    held, BSP              -3.02% (-5.23 to -0.93), n=15,166
  and >= 22% shorter than the morning
    traded out at BSP     +11.86% (+11.13 to +12.62), n=4,172
    held, morning price    +7.43% (+2.20 to +12.67), n=4,172
    held, BSP              -2.95% (-7.94 to +1.82), n=4,172
  and not the morning favourite
    traded out at BSP      +8.95% (+8.20 to +9.71), n=4,378
    held, morning price    +3.09% (-2.19 to +8.36), n=4,378
    held, BSP              -4.38% (-9.54 to +0.84), n=4,378
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.1% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,746 bets, turnover GBP2,015,750, CLV GBP+123,790 (+6.14%, +5.93 to +6.35), held GBP+71,512 (+3.55%, +2.09 to +5.03)
  expected CLV >= +3%: 28,569 bets, turnover GBP1,362,975, CLV GBP+111,075 (+8.15%, +7.86 to +8.43), held GBP+50,818 (+3.73%, +1.73 to +5.64)
  expected CLV >= +5%: 23,286 bets, turnover GBP997,700, CLV GBP+97,306 (+9.75%, +9.42 to +10.08), held GBP+40,273 (+4.04%, +1.61 to +6.40)

```


### Early-price trade on Betfair's morning prices: rob_stn
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter          +9.39% (+9.02 to +9.74), n=33,259
  model >=  22% shorter         +12.63% (+12.14 to +13.14), n=22,061
  model >=  35% shorter         +16.04% (+15.34 to +16.75), n=13,952
  model >=  22% LONGER          -17.25% (-17.56 to -16.93), n=29,371

Weight on the model beside the morning price: 0.583 (95% CI 0.575 to 0.591)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4370  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4361  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4284  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4154  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4171  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4167  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.4003  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4041  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4082  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4257  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4585  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4391  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4035  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4073  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4299  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +11.61% (+10.16 to +13.04), n=3,378
  first 3 races of the day      +11.79% (+10.09 to +13.53), n=2,468
  race 10+ of the day           +13.32% (+12.77 to +13.87), n=15,318

By morning price band: the rule against every runner in the band
    1-4    rule  +6.11% (+4.91 to +7.23), n=1,189   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +10.45% (+9.75 to +11.18), n=5,190   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +11.65% (+10.94 to +12.35), n=7,799   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +16.01% (+14.95 to +17.12), n=7,883   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -25.26% (-26.07 to -24.42), n=8,041

The rule month by month
  2024-12  +14.01% (+8.96 to +19.41), n=207
  2025-01  +12.45% (+10.38 to +14.53), n=1,170
  2025-02  +12.50% (+10.56 to +14.49), n=1,138
  2025-03  +17.14% (+14.95 to +19.17), n=1,412
  2025-04  +12.93% (+11.37 to +14.52), n=1,710
  2025-05  +11.47% (+9.89 to +13.09), n=1,874
  2025-06  +13.66% (+11.94 to +15.41), n=1,830
  2025-07  +12.41% (+10.82 to +14.06), n=1,621
  2025-08   +9.39% (+7.80 to +10.95), n=1,354
  2025-09   +9.72% (+8.05 to +11.43), n=1,452
  2025-10  +13.93% (+12.08 to +15.77), n=1,503
  2025-11  +10.89% (+9.05 to +12.65), n=1,334
  2025-12   +9.98% (+8.45 to +11.56), n=1,527
  2026-01  +13.27% (+11.11 to +15.48), n=1,308
  2026-02  +14.00% (+11.42 to +16.65), n=1,317
  2026-03  +15.83% (+13.22 to +18.35), n=1,304

The rule settled three ways
  traded out at BSP     +12.63% (+12.14 to +13.14), n=22,061
  held, morning price    +9.60% (+4.74 to +14.63), n=22,061
  held, BSP              -1.81% (-6.59 to +3.03), n=22,061   every runner at BSP -3.79%

Morning volume on the rule's bets: median £480

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +2.59% (+2.28 to +2.92), n=15,153
    held, morning price    +0.39% (-1.78 to +2.70), n=15,153
    held, BSP              -2.39% (-4.57 to +0.01), n=15,153
  and >= 22% shorter than the morning
    traded out at BSP     +11.93% (+11.04 to +12.83), n=3,507
    held, morning price   +12.30% (+5.89 to +18.55), n=3,507
    held, BSP              +1.95% (-4.20 to +8.15), n=3,507
  and not the morning favourite
    traded out at BSP      +8.25% (+7.47 to +9.03), n=4,240
    held, morning price    +5.35% (-0.27 to +10.89), n=4,240
    held, BSP              -2.54% (-8.05 to +2.90), n=4,240
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 72.0% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,748 bets, turnover GBP1,997,860, CLV GBP+114,583 (+5.74%, +5.52 to +5.95), held GBP+62,137 (+3.11%, +1.65 to +4.58)
  expected CLV >= +3%: 28,424 bets, turnover GBP1,306,536, CLV GBP+102,257 (+7.83%, +7.54 to +8.11), held GBP+60,623 (+4.64%, +2.60 to +6.61)
  expected CLV >= +5%: 23,081 bets, turnover GBP971,174, CLV GBP+91,407 (+9.41%, +9.06 to +9.76), held GBP+52,428 (+5.40%, +3.09 to +7.81)

```


### Early-price trade on Betfair's morning prices: gate_rob
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +10.73% (+10.34 to +11.10), n=32,919
  model >=  22% shorter         +14.18% (+13.67 to +14.69), n=21,734
  model >=  35% shorter         +18.16% (+17.47 to +18.88), n=13,589
  model >=  22% LONGER          -18.25% (-18.57 to -17.94), n=29,411

Weight on the model beside the morning price: 0.610 (95% CI 0.602 to 0.618)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4320  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4304  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4234  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4117  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4132  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4117  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3965  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.4005  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.4038  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4209  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4523  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4339  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.4007  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.4031  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4275  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +13.06% (+11.59 to +14.49), n=3,380
  first 3 races of the day      +12.60% (+10.84 to +14.40), n=2,481
  race 10+ of the day           +15.02% (+14.45 to +15.61), n=15,059

By morning price band: the rule against every runner in the band
    1-4    rule  +9.43% (+8.36 to +10.50), n=1,366   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +12.96% (+12.25 to +13.72), n=4,894   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +13.47% (+12.73 to +14.25), n=7,354   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +16.35% (+15.29 to +17.39), n=8,120   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -26.69% (-27.48 to -25.90), n=7,580

The rule month by month
  2024-12  +16.90% (+11.79 to +22.18), n=207
  2025-01  +12.74% (+10.64 to +14.83), n=1,150
  2025-02  +14.13% (+12.27 to +16.11), n=1,113
  2025-03  +19.05% (+17.03 to +21.09), n=1,423
  2025-04  +14.97% (+13.27 to +16.60), n=1,660
  2025-05  +12.41% (+10.78 to +14.01), n=1,826
  2025-06  +15.98% (+14.16 to +17.88), n=1,797
  2025-07  +13.47% (+11.80 to +15.26), n=1,608
  2025-08  +10.32% (+8.72 to +12.00), n=1,344
  2025-09  +11.09% (+9.41 to +12.93), n=1,427
  2025-10  +16.53% (+14.64 to +18.43), n=1,488
  2025-11  +12.12% (+10.29 to +14.01), n=1,329
  2025-12  +11.95% (+10.19 to +13.80), n=1,476
  2026-01  +14.65% (+12.51 to +16.86), n=1,264
  2026-02  +15.50% (+12.85 to +18.29), n=1,315
  2026-03  +17.10% (+14.53 to +19.65), n=1,307

The rule settled three ways
  traded out at BSP     +14.18% (+13.67 to +14.69), n=21,734
  held, morning price   +10.77% (+5.77 to +16.15), n=21,734
  held, BSP              -2.48% (-7.34 to +2.56), n=21,734   every runner at BSP -3.79%

Morning volume on the rule's bets: median £478

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +3.80% (+3.46 to +4.13), n=15,153
    held, morning price    +1.53% (-0.65 to +3.61), n=15,153
    held, BSP              -2.44% (-4.57 to -0.45), n=15,153
  and >= 22% shorter than the morning
    traded out at BSP     +14.85% (+14.04 to +15.69), n=3,822
    held, morning price   +12.16% (+6.60 to +17.95), n=3,822
    held, BSP              -1.85% (-6.92 to +3.54), n=3,822
  and not the morning favourite
    traded out at BSP     +10.97% (+10.21 to +11.76), n=4,328
    held, morning price    +6.43% (+1.17 to +11.59), n=4,328
    held, BSP              -4.51% (-9.37 to +0.60), n=4,328
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.4% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 37,839 bets, turnover GBP2,023,659, CLV GBP+135,352 (+6.69%, +6.47 to +6.90), held GBP+88,964 (+4.40%, +2.92 to +5.83)
  expected CLV >= +3%: 29,240 bets, turnover GBP1,410,654, CLV GBP+123,225 (+8.74%, +8.46 to +9.02), held GBP+78,527 (+5.57%, +3.65 to +7.44)
  expected CLV >= +5%: 24,153 bets, turnover GBP1,062,787, CLV GBP+110,933 (+10.44%, +10.10 to +10.76), held GBP+74,396 (+7.00%, +4.76 to +9.30)

```


### Early-price trade on Betfair's morning prices: gate_all
```
138,669 runners in 15,547 races, 2024-12-28 to 2026-03-27

Net CLV per unit (90% race-bootstrap interval)
  every runner                   -3.14% (-3.29 to -2.99), n=99,688
  model >=  11% shorter         +11.95% (+11.59 to +12.36), n=32,686
  model >=  22% shorter         +15.94% (+15.41 to +16.45), n=21,691
  model >=  35% shorter         +19.92% (+19.23 to +20.63), n=13,661
  model >=  22% LONGER          -19.20% (-19.50 to -18.90), n=29,581

Weight on the model beside the morning price: 0.628 (95% CI 0.620 to 0.636)
  2025-01: RMSE of the BSP forecast, morning price alone 0.5347 -> with the model 0.4222  (n=7,326)
  2025-02: RMSE of the BSP forecast, morning price alone 0.5276 -> with the model 0.4243  (n=6,958)
  2025-03: RMSE of the BSP forecast, morning price alone 0.5302 -> with the model 0.4161  (n=8,305)
  2025-04: RMSE of the BSP forecast, morning price alone 0.5040 -> with the model 0.4035  (n=10,326)
  2025-05: RMSE of the BSP forecast, morning price alone 0.5044 -> with the model 0.4045  (n=11,621)
  2025-06: RMSE of the BSP forecast, morning price alone 0.5087 -> with the model 0.4049  (n=10,406)
  2025-07: RMSE of the BSP forecast, morning price alone 0.4932 -> with the model 0.3882  (n=10,777)
  2025-08: RMSE of the BSP forecast, morning price alone 0.4759 -> with the model 0.3936  (n=10,355)
  2025-09: RMSE of the BSP forecast, morning price alone 0.4955 -> with the model 0.3962  (n=10,768)
  2025-10: RMSE of the BSP forecast, morning price alone 0.5169 -> with the model 0.4128  (n=11,612)
  2025-11: RMSE of the BSP forecast, morning price alone 0.5451 -> with the model 0.4457  (n=9,205)
  2025-12: RMSE of the BSP forecast, morning price alone 0.5054 -> with the model 0.4274  (n=8,701)
  2026-01: RMSE of the BSP forecast, morning price alone 0.4728 -> with the model 0.3920  (n=7,645)
  2026-02: RMSE of the BSP forecast, morning price alone 0.4740 -> with the model 0.3974  (n=6,787)
  2026-03: RMSE of the BSP forecast, morning price alone 0.4996 -> with the model 0.4188  (n=6,527)

The rule, by how many races that day had already been run (same-day-leak test)
  first race at its meeting     +14.60% (+13.12 to +15.99), n=3,283
  first 3 races of the day      +14.65% (+12.93 to +16.39), n=2,428
  race 10+ of the day           +16.73% (+16.15 to +17.30), n=15,053

By morning price band: the rule against every runner in the band
    1-4    rule +10.79% (+9.75 to +11.89), n=1,318   all  -1.66% (-1.90 to -1.40), n=14,408
    4-8    rule +14.02% (+13.34 to +14.73), n=5,015   all  -1.88% (-2.12 to -1.64), n=29,699
    8-16   rule +15.46% (+14.69 to +16.19), n=7,400   all  -3.45% (-3.75 to -3.14), n=31,212
   16-1001 rule +18.45% (+17.32 to +19.54), n=7,958   all  -5.17% (-5.74 to -4.62), n=24,369
  16+ where the model says >= 22% LONGER  -27.09% (-27.87 to -26.31), n=7,897

The rule month by month
  2024-12  +16.57% (+11.25 to +22.26), n=207
  2025-01  +15.96% (+13.87 to +18.06), n=1,175
  2025-02  +16.23% (+14.27 to +18.27), n=1,106
  2025-03  +20.07% (+17.99 to +22.16), n=1,390
  2025-04  +15.86% (+14.29 to +17.49), n=1,689
  2025-05  +14.78% (+13.19 to +16.33), n=1,801
  2025-06  +17.51% (+15.73 to +19.48), n=1,808
  2025-07  +15.21% (+13.52 to +16.95), n=1,589
  2025-08  +12.65% (+11.04 to +14.29), n=1,307
  2025-09  +12.93% (+11.16 to +14.77), n=1,465
  2025-10  +17.39% (+15.51 to +19.46), n=1,495
  2025-11  +14.03% (+12.10 to +15.97), n=1,321
  2025-12  +13.73% (+12.08 to +15.48), n=1,459
  2026-01  +15.31% (+13.11 to +17.47), n=1,293
  2026-02  +18.04% (+15.38 to +20.73), n=1,291
  2026-03  +19.55% (+17.01 to +22.05), n=1,295

The rule settled three ways
  traded out at BSP     +15.94% (+15.41 to +16.45), n=21,691
  held, morning price   +12.67% (+7.80 to +17.55), n=21,691
  held, BSP              -2.26% (-6.77 to +2.39), n=21,691   every runner at BSP -3.79%

Morning volume on the rule's bets: median £480

The model's rank 1 (its highest win probability), settled three ways
  every race
    traded out at BSP      +4.13% (+3.79 to +4.47), n=15,170
    held, morning price    +0.82% (-1.29 to +3.08), n=15,170
    held, BSP              -3.29% (-5.36 to -1.12), n=15,170
  and >= 22% shorter than the morning
    traded out at BSP     +16.27% (+15.40 to +17.12), n=3,734
    held, morning price    +9.80% (+3.98 to +15.16), n=3,734
    held, BSP              -5.43% (-10.49 to -0.57), n=3,734
  and not the morning favourite
    traded out at BSP     +11.67% (+10.90 to +12.51), n=4,328
    held, morning price    +3.75% (-1.48 to +9.00), n=4,328
    held, BSP              -7.20% (-12.13 to -2.17), n=4,328
  the morning favourite (for scale)
    traded out at BSP      -2.16% (-2.47 to -1.86), n=15,267
    held, morning price    -4.21% (-6.31 to -2.16), n=15,267
    held, BSP              -2.25% (-4.47 to -0.05), n=15,267
  rank 1 is the morning favourite in 71.5% of races

The owner's staking: GBP250 to win on every horse whose expected CLV clears the bar (closing model fitted walk-forward by month; at least GBP100 matched in the morning)
  scored 13,322 whole races, 2025-02-01 to 2026-03-27
  expected CLV >= +0%: 38,144 bets, turnover GBP2,038,807, CLV GBP+148,367 (+7.28%, +7.06 to +7.50), held GBP+98,345 (+4.82%, +3.43 to +6.35)
  expected CLV >= +3%: 30,044 bets, turnover GBP1,452,430, CLV GBP+137,785 (+9.49%, +9.22 to +9.78), held GBP+118,063 (+8.13%, +6.30 to +10.03)
  expected CLV >= +5%: 25,246 bets, turnover GBP1,111,144, CLV GBP+124,679 (+11.22%, +10.90 to +11.53), held GBP+99,150 (+8.92%, +6.69 to +11.09)

```

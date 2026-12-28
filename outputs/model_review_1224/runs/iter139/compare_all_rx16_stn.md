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


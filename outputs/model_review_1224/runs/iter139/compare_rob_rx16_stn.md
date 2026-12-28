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


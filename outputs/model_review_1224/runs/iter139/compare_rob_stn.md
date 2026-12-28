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


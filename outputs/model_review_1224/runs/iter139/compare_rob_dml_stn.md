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


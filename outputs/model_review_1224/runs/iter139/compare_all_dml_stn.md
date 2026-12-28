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


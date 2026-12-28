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


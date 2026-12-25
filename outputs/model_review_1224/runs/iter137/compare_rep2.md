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


# oos_fxhm_rob.csv against oos_fxhm_stn.csv

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3690**, variant **0.3644**
- paired difference **-0.0046** (90% CI -0.0050 to -0.0042) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0058 to -0.0037; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0881, median -0.0707, book 1.0000; variant mean -0.0812, median -0.0660, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79972, variant 1.79848, paired -0.00123 (90% CI -0.00140 to -0.00107); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2291       0.2268 -0.0023 -0.0029 -0.0016
   2 15549    0.2820       0.2791 -0.0029 -0.0038 -0.0021
   3 15512    0.3247       0.3227 -0.0020 -0.0032 -0.0009
  8+ 39993    0.4457       0.4390 -0.0067 -0.0076 -0.0057
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3578       0.3542 -0.0036 -0.0043 -0.0031
  jumps 58582   6575    0.3850       0.3790 -0.0060 -0.0068 -0.0052
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0290 | -0.0284 | +0.00058 (+0.00014 to +0.00103) |
| log loss | 0.29374 | 0.29352 | |
| winner-vs-loser concordance | 0.73644 | 0.73692 | +0.00048 (-0.00033 to +0.00142) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.53% (-4.88 to -0.17) on 15,549 bets
- variant -3.46% (-5.81 to -1.14) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**


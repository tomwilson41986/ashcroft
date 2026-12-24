# oos_fxhm_placebo.csv against oos_fxhm_stn.csv

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3690**, variant **0.3691**
- paired difference **+0.0001** (90% CI -0.0003 to +0.0004) — negative favours the variant
- **no difference the data can resolve**
- by fold (folds resampled whole): 90% CI -0.0003 to +0.0005; 2 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0881, median -0.0707, book 1.0000; variant mean -0.0881, median -0.0701, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79972, variant 1.79989, paired +0.00017 (90% CI +0.00002 to +0.00031); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo  ci_hi
   1 15549    0.2301       0.2308  0.0007  0.0002 0.0013
   2 15549    0.2823       0.2824  0.0001 -0.0007 0.0008
   3 15512    0.3237       0.3234 -0.0003 -0.0011 0.0005
  8+ 39993    0.4451       0.4452  0.0000 -0.0008 0.0009
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo  ci_hi
flat/aw 83285   8974    0.3578       0.3577 -0.0001 -0.0006 0.0003
  jumps 58582   6575    0.3850       0.3853  0.0003 -0.0003 0.0009
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0290 | -0.0292 | -0.00014 (-0.00049 to +0.00025) |
| log loss | 0.29374 | 0.29374 | |
| winner-vs-loser concordance | 0.73644 | 0.73557 | -0.00087 (-0.00164 to -0.00015) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.53% (-4.88 to -0.17) on 15,549 bets
- variant -2.90% (-5.25 to -0.61) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **no**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **no**

**The default stands.**


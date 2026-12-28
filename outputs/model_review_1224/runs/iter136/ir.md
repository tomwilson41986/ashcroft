# oos_fxhm_ir.csv against oos_fxhm_stn.csv

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3690**, variant **0.3692**
- paired difference **+0.0002** (90% CI -0.0002 to +0.0005) — negative favours the variant
- **no difference the data can resolve**
- by fold (folds resampled whole): 90% CI -0.0000 to +0.0004; 3 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0881, median -0.0707, book 1.0000; variant mean -0.0879, median -0.0702, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79972, variant 1.79975, paired +0.00003 (90% CI -0.00012 to +0.00016); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant  delta   ci_lo  ci_hi
   1 15549    0.2303       0.2306 0.0003 -0.0003 0.0009
   2 15549    0.2815       0.2816 0.0001 -0.0006 0.0009
   3 15512    0.3241       0.3243 0.0002 -0.0006 0.0012
  8+ 39993    0.4450       0.4450 0.0000 -0.0008 0.0008
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo  ci_hi
flat/aw 83285   8974    0.3578       0.3583  0.0005  0.0001 0.0010
  jumps 58582   6575    0.3850       0.3847 -0.0003 -0.0009 0.0003
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0290 | -0.0292 | -0.00021 (-0.00061 to +0.00016) |
| log loss | 0.29374 | 0.29374 | |
| winner-vs-loser concordance | 0.73644 | 0.73564 | -0.00080 (-0.00148 to -0.00002) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.53% (-4.88 to -0.17) on 15,549 bets
- variant -3.00% (-5.15 to -0.87) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **no**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **no**

**The default stands.**


# oos_fxhm_cond.csv against oos_fxhm_stn.csv

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3690**, variant **0.3682**
- paired difference **-0.0008** (90% CI -0.0012 to -0.0005) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0013 to -0.0003; 4 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0881, median -0.0707, book 1.0000; variant mean -0.0878, median -0.0698, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79972, variant 1.79957, paired -0.00015 (90% CI -0.00031 to -0.00001); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2301       0.2299 -0.0003 -0.0009  0.0004
   2 15549    0.2815       0.2809 -0.0005 -0.0014  0.0003
   3 15512    0.3256       0.3259  0.0003 -0.0006  0.0012
  8+ 39993    0.4453       0.4442 -0.0011 -0.0019 -0.0003
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3578       0.3568 -0.0011 -0.0015 -0.0006
  jumps 58582   6575    0.3850       0.3845 -0.0004 -0.0011  0.0002
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0290 | -0.0289 | +0.00011 (-0.00026 to +0.00049) |
| log loss | 0.29374 | 0.29370 | |
| winner-vs-loser concordance | 0.73644 | 0.73610 | -0.00034 (-0.00118 to +0.00042) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.53% (-4.88 to -0.17) on 15,549 bets
- variant -2.01% (-4.28 to +0.04) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**


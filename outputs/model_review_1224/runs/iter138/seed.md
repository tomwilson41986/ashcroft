# oos_fxhm_stn_s7.csv against oos_fxhm_stn.csv

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3693**, variant **0.3690**
- paired difference **-0.0002** (90% CI -0.0006 to +0.0002) — negative favours the variant
- **no difference the data can resolve**
- by fold (folds resampled whole): 90% CI -0.0011 to +0.0005; 2 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0884, median -0.0711, book 1.0000; variant mean -0.0880, median -0.0697, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79981, variant 1.79987, paired +0.00006 (90% CI -0.00009 to +0.00021); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2304       0.2312  0.0007  0.0001  0.0013
   2 15549    0.2818       0.2823  0.0006 -0.0001  0.0013
   3 15512    0.3251       0.3249 -0.0002 -0.0010  0.0008
  8+ 39993    0.4453       0.4445 -0.0009 -0.0016 -0.0001
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo  ci_hi
flat/aw 83285   8974    0.3583       0.3579 -0.0004 -0.0009 0.0001
  jumps 58582   6575    0.3848       0.3849  0.0000 -0.0005 0.0006
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0290 | -0.0292 | -0.00019 (-0.00059 to +0.00017) |
| log loss | 0.29372 | 0.29378 | |
| winner-vs-loser concordance | 0.73625 | 0.73563 | -0.00062 (-0.00137 to +0.00017) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -3.09% (-5.38 to -0.79) on 15,549 bets
- variant -2.15% (-4.39 to +0.07) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **no**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The default stands.**


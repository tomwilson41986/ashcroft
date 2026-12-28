# oos_rv2.csv against oos_stn2.csv

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3679**, variant **0.3665**
- paired difference **-0.0013** (90% CI -0.0018 to -0.0008) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0019 to -0.0008; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0887, median -0.0706, book 1.0000; variant mean -0.0870, median -0.0697, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79934, variant 1.79885, paired -0.00049 (90% CI -0.00066 to -0.00029); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2298       0.2286 -0.0012 -0.0019 -0.0004
   2 15549    0.2804       0.2788 -0.0016 -0.0025 -0.0007
   3 15512    0.3221       0.3211 -0.0010 -0.0020  0.0001
  8+ 39993    0.4435       0.4419 -0.0016 -0.0025 -0.0006
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3568       0.3555 -0.0013 -0.0019 -0.0008
  jumps 58582   6575    0.3836       0.3822 -0.0014 -0.0021 -0.0006
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0289 | -0.0288 | +0.00016 (-0.00027 to +0.00068) |
| log loss | 0.29369 | 0.29363 | |
| winner-vs-loser concordance | 0.73614 | 0.73594 | -0.00020 (-0.00102 to +0.00067) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.40% (-4.63 to -0.27) on 15,549 bets
- variant -2.29% (-4.53 to -0.16) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**


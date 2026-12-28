# oos_cx2.csv against oos_stn2.csv

*iter137-drop-composite-repeats / cx2: the geometric mean of fxhm_cx, fxhm_cx_s7, renormalised per race; recipe served; read against stn2, not the base*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3679**, variant **0.3559**
- paired difference **-0.0120** (90% CI -0.0126 to -0.0114) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0125 to -0.0113; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0887, median -0.0706, book 1.0000; variant mean -0.0791, median -0.0631, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79934, variant 1.79576, paired -0.00357 (90% CI -0.00386 to -0.00333); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2286       0.2239 -0.0047 -0.0059 -0.0037
   2 15549    0.2802       0.2723 -0.0079 -0.0094 -0.0066
   3 15512    0.3216       0.3121 -0.0095 -0.0111 -0.0079
  8+ 39993    0.4438       0.4286 -0.0153 -0.0166 -0.0139
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3568       0.3449 -0.0119 -0.0128 -0.0110
  jumps 58582   6575    0.3836       0.3715 -0.0121 -0.0131 -0.0112
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0289 | -0.0269 | +0.00196 (+0.00123 to +0.00269) |
| log loss | 0.29369 | 0.29303 | |
| winner-vs-loser concordance | 0.73614 | 0.73826 | +0.00212 (+0.00100 to +0.00318) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -2.40% (-4.63 to -0.27) on 15,549 bets
- variant -1.03% (-3.38 to +1.23) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**


# oos_gate_rob.csv against oos_base.csv

*iter139-repairs-seven-composite / gate_rob: the geometric mean of rob_stn, rob_dml_stn, renormalised per race, gated with rob_rx16_stn (weights by rank [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0]); recipe served*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.4865**, variant **0.3586**
- paired difference **-0.1278** (90% CI -0.1293 to -0.1262) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.1355 to -0.1220; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.1702, median -0.1287, book 1.0000; variant mean -0.0925, median -0.0714, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.84340, variant 1.79411, paired -0.04928 (90% CI -0.05004 to -0.04852); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2891       0.2185 -0.0706 -0.0733 -0.0681
   2 15549    0.3532       0.2703 -0.0828 -0.0857 -0.0797
   3 15512    0.4148       0.3100 -0.1048 -0.1085 -0.1012
  8+ 39993    0.6051       0.4392 -0.1659 -0.1697 -0.1626
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.4750       0.3478 -0.1272 -0.1291 -0.1252
  jumps 58582   6575    0.5027       0.3740 -0.1287 -0.1318 -0.1261
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0460 | -0.0259 | +0.02015 (+0.01831 to +0.02194) |
| log loss | 0.29979 | 0.29282 | |
| winner-vs-loser concordance | 0.71919 | 0.73789 | +0.01870 (+0.01655 to +0.02068) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.44% (-4.11 to +1.10) on 15,549 bets
- variant -1.92% (-4.27 to +0.04) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**


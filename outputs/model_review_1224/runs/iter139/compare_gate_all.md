# oos_gate_all.csv against oos_gate_rob.csv

*iter139-repairs-seven-composite / gate_all: the geometric mean of all_stn, all_dml_stn, renormalised per race, gated with all_rx16_stn (weights by rank [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0]); recipe served; read against gate_rob, not the base*

141,867 paired runners over 15,549 races, 2024-12-28 to 2026-03-27.

## Mean absolute log error, paired

- base **0.3586**, variant **0.3483**
- paired difference **-0.0104** (90% CI -0.0110 to -0.0098) — negative favours the variant
- **the variant wins**
- by fold (folds resampled whole): 90% CI -0.0107 to -0.0101; 5 of 5 folds have the overall sign
- the race interval holds the two fitted models fixed: it does not include fit noise (seed), so a single-member delta inside the measured seed-to-seed spread is not a model gain
- price level, log(predicted / BSP): base mean -0.0925, median -0.0714, book 1.0000; variant mean -0.0850, median -0.0656, book 1.0000 (a level change moves the error and leaves Brier skill and concordance unchanged)
- race cross-entropy of the BSP book against ours (proper score): base 1.79411, variant 1.79100, paired -0.00312 (90% CI -0.00337 to -0.00287); reported, not decisive

## By rank in the race (the mean of the two arms' log prices)

```
rank     n  err_base  err_variant   delta   ci_lo   ci_hi
   1 15549    0.2158       0.2111 -0.0048 -0.0059 -0.0038
   2 15549    0.2691       0.2633 -0.0058 -0.0072 -0.0046
   3 15512    0.3067       0.2988 -0.0079 -0.0094 -0.0063
  8+ 39993    0.4403       0.4254 -0.0149 -0.0163 -0.0136
```

## By code

```
   code     n  races  err_base  err_variant   delta   ci_lo   ci_hi
flat/aw 83285   8974    0.3478       0.3376 -0.0102 -0.0110 -0.0094
  jumps 58582   6575    0.3740       0.3634 -0.0106 -0.0116 -0.0097
```

## Against the market

| | base | variant | variant − base (90% CI) |
|---|---|---|---|
| Brier skill vs market | -0.0259 | -0.0246 | +0.00133 (+0.00062 to +0.00199) |
| log loss | 0.29282 | 0.29238 | |
| winner-vs-loser concordance | 0.73789 | 0.73955 | +0.00166 (+0.00066 to +0.00259) |
| ...the market's | 0.75843 | 0.75843 | |
| implied book (1.0 by construction since Step A) | 1.0000 | 1.0000 |

## Top pick, flat stakes

- base    -1.92% (-4.27 to +0.04) on 15,549 bets
- variant -2.70% (-4.99 to -0.53) on 15,549 bets

Reported, not decisive: at this sample the interval is wider than any difference worth acting on.


## Decision

- paired error interval excludes zero in the variant's favour: **yes**
- Brier skill against the market not resolved worse (its interval reaches zero): **yes**
- concordance not resolved worse (its interval reaches zero): **yes**

**The variant replaces the default.**


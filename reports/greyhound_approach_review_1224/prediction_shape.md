# Prediction shape: the residual on the BSP and the BFSP price stack (24 Dec 2026)

Read-only. No fit was run here; every figure below is computed on downloaded out-of-sample (OOS) scores, or quoted with its source.
Intervals are 90%, clustered by day (sandwich for slopes, ratio by day for means). None of these computations was registered:
they are development reads, roughly 60 looks at the same data. Scripts: scratchpad/review1224/scripts/ps1.py to ps11.py.

## Data
| Name | Source | What | OOS? |
|---|---|---|---|
| FOLDS current / pit | run 50047390916, artifacts 17113973528, 17117135696, 17117593495, 17117269992 / 17126508210, 17151292235, 17133748565, 17126632031 | 748,256 runners, 135,059 races, Jan 2024 - Sep 2026, 20 seeds, single fit a fold | scores OOS |
| MONTHLY full / current | run 50046514508, runners_*.parquet (6 artifacts) | 791,155 runners, 142,789 races, Jan 2024 - Nov 2026, refit each month, 5 seeds | scores OOS |
| STACK | run 44200797892, artifact 14390940262, c_trials_drawbend (the recipe released as stack_mlsitd, ledger line 964) | 110,630 runners of wholly priced races, 1 Jun - 11 Nov 2026 | OOS |
| PLACE | run 44881063856, artifact 14699782596 | 663,243 runners in 2-place races, Jan 2024 - May 2026 | scores OOS |
| LIVE | run 51337007855, artifact 17664403517 | 21 Nov - 21 Dec 2026 | forward |
No grade, distance or class column is in any artifact: calibration by grade - no data found. Dog experience only for Jun-Nov 2026 (STACK join, 20,192 races).

## 1. The residual: shrinkage is right, its strength has gone since July
Model: race softmax, log p = b * log BSP chance + a * s. a = 1 is right, a = 2 would mean over-shrunk.

| Period (FOLDS current) | b on log BSP | a on residual | gain a race over BSP |
|---|---|---|---|
| all | 0.998 (0.990-1.006) | 0.925 (0.826-1.025) | +0.000907 (0.000694-0.001121) |
| 2024 | 0.994 | 0.828 (0.663-0.993) | +0.000672 |
| 2025 | 1.009 | 1.073 (0.915-1.230) | +0.001302 |
| Jan-May 2026 | 0.987 | 1.039 (0.772-1.306) | +0.001134 |
| Jun-Sep 2026 | 0.990 | 0.574 (0.260-0.888) | +0.000141 (-0.000485 to 0.000767) |

A residual r moves the true log-odds by about r, not 2r. (Slope fitted on the OOS scores themselves, so it is a diagnosis.)

**Decay, on the monthly full recipe (the January live recipe):** slope 1.103 (1.001-1.205) to June 2026, change from July -0.711
(-1.043 to -0.378), z -3.5. The break date was picked after looking; a scan of break dates Jun 2024 - Jun 2026 rises steadily to z -3.1 at Jun 2026.

| Period (MONTHLY full) | lays (bottom 10%) | A/E on BSP | return on liability | gain a race |
|---|---|---|---|---|
| H1 2024 | 14,848 | 0.909 (0.882-0.936) | +1.58% | +0.001260 |
| H2 2024 | 14,100 | 0.919 | +1.56% | +0.001200 |
| H1 2025 | 13,751 | 0.900 | +1.82% | +0.001578 |
| H2 2025 | 13,252 | 0.903 | +1.87% | +0.001488 |
| H1 2026 | 12,629 | 0.912 (0.883-0.941) | +1.65% (1.00 to 2.31) | +0.001134 |
| Jul-Nov 2026 | 10,554 | 0.970 (0.934-1.005) | +0.30% (-0.50 to 1.11) | -0.000156 (-0.000613 to 0.000301) |
| Aug-Oct 2026 | 6,348 | 1.009 (0.964-1.055) | -0.62% (-1.67 to 0.42) | -0.000752 (-0.001358 to -0.000146) |
(Cut here = the month's own 10th percentile, a small look-ahead in the cut, not in the scores.)
Monthly slopes 2026 on the current recipe (se): Jan 0.99 (.29), Feb 0.77, Mar 0.41, Apr 1.28, May 1.20, Jun 1.10, Jul 0.80, Aug 0.09 (.39), Sep 0.09 (.43), Oct -0.29 (.40), Nov 2.07 (.59).
November is strong, so "dead" is not shown; "much weaker on average since July" is. Three-month window Aug-Oct against slope 1: z -4.2, the worst of 33 windows (next -2.5, -2.3).
Forward: frozen gain +0.000088 (-0.000847 to 0.001024), challenger (live model) -0.000875 (-0.002074 to 0.000324) (run 51337007855);
slopes approximated from the forward deciles: frozen 0.66 (-0.19 to 1.50), challenger -0.24 (-1.14 to 0.67). Live win A/E 0.934 (0.868-1.000), was 0.887 on 9 Dec (reports/greyhound_edge_search.md:1525).
The BSP itself did not change shape: power 0.987-1.013 in every fold, book 1.000-1.0035 every quarter.
The PIT arm shows the same dip (Aug 0.61, Sep 0.75) and the STACK's weight beside the BSP also drops (section 3): inference - a change in what the BSP already knows, or in our inputs from about August, not one model's fault.

**Slope by band (FOLDS current):**
| BSP | 1-2 | 2-3 | 3-4 | 4-5 | 5-7 | 7-10 | 10-15 | 15-25 | 25-50 | 50+ |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 1.29 | 1.01 | 0.72 | 0.87 | 0.77 | 1.20 | 1.01 | 1.01 | 0.89 | 5.03 (3.06-7.00) |
| BSP A/E | 0.999 | 1.002 | 1.000 | 0.991 | 1.003 | 1.006 | 1.004 | 1.006 | 0.970 (.921-1.020) | 0.867 (.767-.966) |
Sign: negative 1.02, positive 0.85. |s|: 0.02-0.06 1.09, over 0.15 0.79 (0.39-1.18). Field: four 1.62 (1.09-2.16), five 0.76 (0.60-0.92), six 0.98.
Trap: 0.82-1.08. Track: Q 24.7 on 20 df, not different (Harlow 0.50, Star Pelaw 0.04 (se .39), Sheffield 1.44). Hour: Q 6.5 on 12 df.
Months since the fit, frozen folds 2024-25 by quarter: 1.12, 0.92, 0.97, 0.78 (0.56-1.01).
Runs before the race, Jun-Nov 2026 only: 0-2 runs -1.19 (-2.29 to -0.09), 3-9 0.99, 10-29 0.68, 30+ 0.52.
**Residual decile A/E on BSP, then on the model:** 1: 0.928 / 1.007; 2: 0.948 / 0.994; 3: 0.974 / 1.004; 5: 1.003 / 1.011; 8: 1.026 / 1.000; 9: 1.046 / 1.003; 10: 1.066 / 0.988 (0.977-0.999). Calibrated except a slightly overstated top decile (and in the forward decile 10, 0.943 on 2,006 runners, run 51337007855).

**Every reshaping tested walk-forward adds nothing** (fitted on earlier months, scored on the next, MONTHLY full; extra gain a race):
| Reshape | Extra gain |
|---|---|
| one slope | -0.000005 (-0.000018 to 0.000009) |
| slope + power on BSP | -0.000013 (-0.000031 to 0.000005) |
| slope by band <4, 4-10, 10+ | -0.000015 (-0.000049 to 0.000018) |
| cubic in s (refitted 6-monthly) | -0.000046 (-0.000106 to 0.000014) |
| knot-spline on log BSP plus slope (refitted 6-monthly) | -0.000011 (-0.000066 to 0.000044) |
| separate slopes above/below 0 | -0.000004 |
| slope by race spread of s | +0.000006 (-0.000044 to 0.000056) |
| slope by field | +0.000026 (-0.000028 to 0.000079) |
| rolling slope, 2/3/6/12 months, prior sd 0.2/0.4 | -0.000001 to -0.000036, all spanning 0 or below |
| trap constants (folds) | -0.000030 (-0.000089 to 0.000030) |
| BSP power by track, ridge (folds) | +0.000035 (-0.000001 to 0.000070) |
| track x trap constants, ridge (folds) | -0.000060 (-0.000186 to 0.000067) |
| 50+ constant (folds) | +0.000008 (-0.000026 to 0.000042) |
So temperature, power, isotonic-like curves, splines and race-level temper are closed for the residual. In-sample, the only bend in the BSP is at 30+ (kink -0.184, -0.362 to -0.007).

## 2. Place: the registered yardstick was wrong
Plackett-Luce stages, FOLDS current: stage 1 power 0.999, residual 0.927; stage 2 (given the winner) power **0.630** (0.623-0.638), residual **0.212** (0.115-0.308); stage 3 0.438 and 0.171.
Plain Harville (power 1) is badly overconfident for second. research/greyhound/residual_batch.py:249 harville_top2 uses plain Harville for both the BSP and the arms, so any added win spread is punished.
Recomputed top-2 log-loss: stage-2 powers fitted on 2024 only, read on 79,313 races of 2025 - Sep 2026 with 5 or 6 runners (truly OOS):
| | plain Harville (as registered) | discounted stage 2 |
|---|---|---|
| BSP: discount over plain | - | +0.01918 (0.01774-0.02061) |
| current over BSP | -0.00095 (-0.00144 to -0.00046) | +0.00017 (-0.00016 to 0.00050) |
| pit over BSP | -0.00238 (-0.00328 to -0.00148) | +0.00259 (0.00199-0.00320) |
| **pit less current** | -0.00143 (-0.00218 to -0.00069) | **+0.00242 (0.00192-0.00292)** |
The registered "pit is worse on place" (-0.001836, ledger 1655) changes sign. This removes the place objection to the pit arm; it does NOT clear the leak question.
It likewise means top2's place "win" of +0.020569 (ledger 1655) is about the size of the discount alone (+0.0192): inference - the top-2 likelihood mostly learnt to flatten the price, which is also why its win reading fell.

Against the place BSP itself (PLACE, Jan 2024 - May 2026): logit(placed) = 0.007 + 1.013 * logit(place BSP) + 1.108 (0.982-1.235) * s.
Place A/E by s decile: 0.953, 0.976, 0.983, 0.984, 1.001, 1.006, 1.015, 1.026, 1.018, 1.041. Place BSP by band is flat but for 10+ (0.949, 0.913-0.985).
So the place edge was real in the folds; live place A/E is 0.993 (0.935-1.050) (run 51337007855): the same recent weakness as win.

## 3. Benter: the blend's weight is not stable
Three inputs, STACK joined to MONTHLY full (20,192 races):
| | log BSP | residual | stack |
|---|---|---|---|
| Jun-Aug 2026 | 0.794 | 0.791 | 0.214 (0.135-0.293) |
| Sep - 10 Nov 2026 | 1.043 | 0.020 (-0.447 to 0.486) | -0.042 (-0.117 to 0.033) |
Stack weight by month: 0.219, 0.164, 0.217, -0.061, -0.051, 0.028. Weights fitted Jun-Aug lose OOS on Sep-Nov: BSP+stack -0.001326 (-0.002014 to -0.000638), BSP+residual+stack -0.001724 (-0.002455 to -0.000993).
In-sample over Jun-Sep the three-way looked good (+0.000842, 0.000219-0.001465): a trap. A linear blend of the stack is not a fix.
A 20% stack weight that turns to nothing at 1 September deserves a data check (inference: stale static tables, a price-file change or a real market change; none established).

## 4. Gap that can be used: selection ignores the price
Lays are picked on s alone. Equal s is not equal value: a lay's expected return on liability is about -(e^s - 1)/(BSP - 1).
FOLDS bottom 10% by BSP band, return on liability: 1-3 +2.98% (1.09-4.87), 3-5 +1.33%, 5-8 +1.12%, 8-12 +0.80%, 12-20 +0.61%, 20-30 +0.61%, 30-50 +0.62%, 50+ +0.71%.
Same number of lays picked by ev/sd = EV on liability / sqrt(q/(1-q)), with q a price known before the off:
| Data | s | ev/sd | paired difference |
|---|---|---|---|
| Jun - 10 Nov 2026, q = the STACK's OOS forecast (real) | +0.07% | +1.06% (0.24-1.88) | +0.99 points (0.43 to 1.54) t 2.9 |
| ... Jun-Aug | +1.39% | +0.91% | -0.47 (-1.23 to 0.28) |
| ... Sep-Nov | -0.69% | +0.40% (-0.88 to 1.68) | +1.10 (0.11 to 2.08) |
| 4 folds, q = the BSP with SIMULATED error (t6, sd about 0.27) | +1.13% | +1.41% (t 6.8 against 6.8) | +0.28 (0.04 to 0.52) |
The simulated row is a simulation of price error, not a real forecast. Six selection rules were looked at; ev/sd was the best of them. The two halves disagree. It is a candidate, not an edge.
Average BSP of the picks falls from 13.5 to 6.4: fewer pounds of liability on dogs where even a right call earns 0.6%.

## 5. The BFSP price stack
RMSE of log(BSP/forecast) 0.2760, mean +0.0323 (0.0299-0.0346), median +0.0185, slope of log BSP on log forecast 1.0195, race-centred 1.018. Spread (sharpness), race-centred: forecast 0.707, BSP 0.765. Winner log-loss a race: 1.5131 stack, 1.4918 BSP, 1.6952 uniform.
| Forecast | n | mean log error | RMSE | 5% to 95% | win A/E on forecast | share of squared error |
|---|---|---|---|---|---|---|
| 1-2 | 1,758 | +0.004 | 0.129 | -0.18 to +0.23 | 1.008 | 0.3% |
| 2-3 | 9,593 | +0.026 | 0.182 | -0.24 to +0.33 | 0.978 (0.959-0.997) | 3.8% |
| 3-4 | 14,985 | +0.022 | 0.204 | -0.29 to +0.36 | 1.002 | 7.4% |
| 4-5 | 14,968 | +0.024 | 0.229 | -0.32 to +0.40 | 1.009 | 9.3% |
| 5-7 | 22,041 | +0.029 | 0.252 | -0.36 to +0.45 | 1.013 | 16.7% |
| 7-10 | 18,761 | +0.028 | 0.281 | -0.41 to +0.49 | 0.998 | 17.5% |
| 10-15 | 13,235 | +0.034 | 0.321 | -0.45 to +0.57 | 1.003 | 16.1% |
| 15-25 | 8,736 | +0.047 (0.036-0.058) | 0.373 | -0.52 to +0.69 | 1.013 | 14.4% |
| 25+ | 6,553 | +0.096 (0.080-0.111) | 0.430 | -0.57 to +0.78 | 0.898 (0.788-1.008) | 14.4% |
- The price is the right win chance through 25. Gap: 25 and over it is about 10% too short.
- By ACTUAL BSP the biases (-0.12 at 1-2, +0.23 at 15+) are regression to the mean, not a fault to correct (as ledger greyhound-short-odds-research-1113 found).
- First-time runners: n 2,019, RMSE 0.444, mean +0.124 (0.104-0.144), median +0.092: priced too short against the BSP; as a win chance 0.974 (0.906-1.043). Then 1-2 runs +0.041, 20+ runs +0.031.
- Worst tracks by RMSE: Nottingham 0.324, Sheffield 0.310, Star Pelaw 0.302, Newcastle 0.294; best Kinsley 0.236, Romford 0.245.
- Error shape: skew +0.40, excess kurtosis 2.1. Not one width: a small sigma model (price, runs, field) fitted Jun-Aug and scored Sep-Nov takes the Gaussian NLL from -0.798 to -0.872; sigma quintiles show RMSE 0.182 to 0.389; 80% bands cover 80-85%. Student t with 8 df fits better than Gaussian (0.037 against 0.047, standardised).
- Reshaping the point price is closed: ledger greyhound-calibration-shape-1111 (RMSE 0.3092 to 0.3082 at best), greyhound-short-odds-research-1113, greyhound-online-recal-1115.
- A plain tree (base_logbsp, run 47792845343) has RMSE 0.4224 and bias -0.084 on 7 Nov - 6 Dec: not the stack, do not compare the two.

## 6. Proposals, in order
1. Stop reshaping the residual. Register a decay monitor on its slope instead (section 1), and find why August changed.
2. Correct the place yardstick (section 2): stage-2 power about 0.63, fitted on earlier data only; re-read pit only after the leak question is closed.
3. Register ev/sd selection on a price known pre-off (section 4), real stack OOS prices on 2024-25 needed first.
4. Serve a sigma beside the stack's price if any forecast-price rule returns; else leave the stack alone.
5. Dirichlet, quantile and long-price-weighted fits: no evidence here they would help money. The point price is unbiased as a chance to 25 and nothing trades above it.
Seeds: the slope is near 1 with 5 seeds (0.940 pooled, current) and with 20 (0.925): no sign that more seeds change calibration.
Not covered: calibration by grade or distance (no column), Dirichlet/quantile refits (need the cache), place calibration after May 2026 by decile, cause of the August change.

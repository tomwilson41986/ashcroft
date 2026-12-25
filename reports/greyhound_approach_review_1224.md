# racing² - The greyhound approach reviewed, 24 Dec 2026

The owner, 24 Dec 2026: review every feature (calculation, data, robustness, combining), the feature blocks and the big
ones missing, the distribution of the predictions, and execution, blending with the market a la Benter included.

Ten reviewers read the code, the ledger and the held run artifacts. Three more tried to refute each finding, and one
checked coverage. The per-column tables and every verdict are in `reports/greyhound_approach_review_1224/`
(`verdicts.md` first). Figures marked "post hoc" were computed on races already read and prove nothing by themselves.

## 1. Results

1. **A fault with a deadline, fixed here.** The price loader's years were the literal 2018-2026. From 1 Jan 2027 the
   live model would have read no new Betfair SP: 14 of its 406 inputs go stale, and the 1 Feb refit gets no January
   races. Nothing would have raised an error. (`greyhound/fastloop.py`, `tests/test_greyhound_price_years.py`)
2. **The backtested edge was absent from August to October 2026.** July to November together: gain over the BSP -0.000156
   a race (90% -0.000613 to +0.000301), lay return about +0.3% of liability, against 1.4% to 1.9% in each earlier half
   year. November alone was positive (+0.00067). The cause is not known. The break date was picked by looking.
   Artifacts of run 50046514508.
3. **The predictions are the right shape.** On out-of-sample scores the residual moves the true log-odds by 0.925 of
   what it says (0.826 to 1.025) and the weight on log BSP is 0.998 (0.990 to 1.006). Twelve reshapes (slope, power, spline, price
   bands, field, track, trap) added nothing walk-forward. There is no curve to fix.
4. **The Benter stage is already in place.** The live model starts from the BSP and learns a correction to it. Fitted
   freely, the market takes 1.000 (se 0.005) and the residual 1.037 (se 0.058). Adding the price model as a third
   input failed: its weight was 0.21 in Jun-Aug and -0.04 from September.
5. **The biggest lever is a block already built.** The live model reads none of the 37 point-in-time tables. Adding them
   gained +0.0025 a race on 17 Dec, but failed on place and was suspected of a leak. The review found:
   - no look-ahead in the code of the 35 tables run (synthetic data; `irish` and `seq` were read, not run);
   - the place failure came from the yardstick. Plain Harville is wrong for second place (true power about 0.63).
     With that corrected, the tables are +0.0024 a race better on place (post hoc);
   - the forward reading that seemed to contradict it compared a loss a runner with a gain a race.
   The registered fail stands. It needs a clean confirmation.
6. **The best execution idea is to pick by edge.** Lay the bottom 30% and scale liability to the edge less commission,
   in place of a flat GBP50 on the bottom 10%. Daily Sharpe 0.350 against 0.276 (post hoc, development evidence), with
   no gain in Jul-Nov 2026.

## 2. Features

406 columns reach the live model; all are covered, some by family name. No same-race or same-day leak was found.

| What | Where it stands |
|---|---|
| Trouble counts (1st, 2nd and 10th by gain) | Raw overlapping counts. No allowance for trap or track; a blank comment reads as a clean run. Replace with a decayed excess over expected |
| Market surprise | Wins only against the BSP. A beaten-lengths version uses every finishing position |
| Sire rate (top 10) | Includes the dog's own runs, no decay, unknown sires pooled as one |
| Trainer columns | GBGB serves today's trainer on old runs. The 7 Dec drop test missed 13 trainer-dependent columns |
| `times.py` meeting variant | Reads a low-grade card as slow going (fixed in `metrics.py` on 11 Nov, not here). Feeds most of 41 columns |
| `ab_p_best`, `et_p_fastest` | The same random draws in every race: six equal dogs read 0.115 to 0.195, not 0.167 |
| Handicap runs | Enter flat form uncorrected, about 2.6% of 2026 runs |
| Trials | Invisible to the live model, so a dog that trialled last week reads as a long layoff |
| Lightly raced dogs | The residual is worth about half as much under 3 runs (approximate) |
| Duplicates | 11 exact copies |

## 3. Blocks

- **Missing from the live model:** the point-in-time tables (above), trials, corrected figures.
- **Closed on the reviewers' checks:** vacant boxes, race-level temper.
- **Tonight's track bias:** real but small (SD 0.12 to 0.14 in log-odds a night), under the stop line set for it.
- **Price path before the off:** best new data idea, but a traded price 10 minutes out exists on 24.4% of lay picks
  (ledger greyhound-sp-lay-equal-risk-1217). Count coverage first.
- **Nothing to gain on the price model:** its recent rebuilds moved RMSE by under 0.0008.

## 4. Predictions: the gaps

| Gap | Size | Money on it |
|---|---|---|
| BSP 50 and over | A/E 0.867 (0.767 to 0.966) | little |
| Price model at 25 and over | priced about 10% too short, RMSE 0.43 against 0.13 at 1-2 | none |
| Price model, first-time runners | about 12% too short against the BSP | none |
| Place chances | plain Harville used throughout research; needs a power of about 0.63 | place is on paper |

## 5. Execution

- **A stop does not recall a lay already sent.** All four cancels on 21 Dec were refused. The code's text is corrected.
- **Laying nearer the off** (120 to 180 seconds, not 600) leaves less stranded by a stop or a withdrawal. Paper test.
- **Keep** the market-on-close lay with no price cap, and flat liability across prices.
- **Backs at the SP** lost in Jul-Nov 2026: stay on paper.
- **No size step** until the August to October gap is explained. The registered bar for GBP100 compares a price move with
  a return on liability, and needs rewriting.

## 6. The tests

Each is written in the ledger before its run. Nothing here changes the live lay. `critique.md` has the designs.

1. Are the point-in-time tables the same before the race as after it?
2. Why did the live model fail in Aug-Oct 2026?
3. The tables confirmed on 1 Oct to 23 Dec 2026, which the residual has not been read on.
4. Repaired columns, as swaps.
5. Excess trouble and beaten-lengths surprise.
6. Lay by net edge.
7. A place model judged against the place SP.
8. Which table family carries the gain (after 1 and 3).

## 7. Results of the tests

Ledger tags in brackets; every figure is from the run named, on races already looked at (development evidence).

**Test 6, lay by net edge** (`greyhound-lay-net-edge-1224`, run 51558092289): passed. Daily Sharpe 0.334 against 0.274,
1 April 2024 to 30 November 2026. It allows a paper forward test only.

**Test 2, the August to October fade** (`greyhound-residual-fade-1224`, run 51559165167): both rules failed.

- The trainer, sire, sex and age columns do not explain the older gain. Without them the residual keeps 71% of it
  (90% 63 to 79; the bar was under 50).
- The trainer columns stay in the refit. Without them it loses 0.000268 a race on July 2025 to November 2026
  (90% 0.000114 to 0.000419 lost).
- The fade is still there without them: -0.000492 a race in August to October 2026, against -0.000776 with them.
- It is not localised by track, field, grade, price band, runs before or trap. The cause is not found.
- The bottom tenth laid at the win SP, July to November 2026: 0.28% of liability (90% -0.58 to 1.15), 7,702 lays,
  against 1.65% (90% 1.36 to 1.94) on January 2024 to June 2026.

**Test 1, the tables before and after the race** (`greyhound-pit-card-check-1224`, run 51626754269): failed.

- Saved before the race against rebuilt that night (3,452 races, 24 November to 23 December 2026): 276 of 326 columns
  agree, 48 do not, 2 had too few runners. No difference predicts the result.
- Rebuilt with nothing after 2024 against tonight's (53,063 races of 2024): 487 of 503 agree, 13 do not, 3 had too few
  runners. The difference of 10 of them predicts the result: later history is reaching them, or constants fitted on it.
- 54 columns fail in all, most of them in sectional times (22), breeding (12) and trial figures (8). They leave test 3.

**Test 7, a place model against the place SP** (`greyhound-place-residual-1224`, run 51632064903): passed.

- A model trained on placed or not, starting from the place SP, beats the place SP plus the win model by 0.00087 a race
  in place log-loss (90% 0.00055 to 0.00118), on 134,446 races from January 2024 to September 2026.
- It leads in all four periods, but June to September 2026 is not resolved: +0.00029 (90% -0.00054 to 0.00112).
  Against the place SP alone that period is +0.00045 (90% -0.00077 to 0.00168).
- Beside the rule, its bottom tenth laid at the place SP returned 3.15% of liability (90% 2.67 to 3.63; 73,705 lays),
  against 2.32% (90% 1.83 to 2.80; 72,686 lays) for the win model. The report has no lay return by period.
- Shuffled features gave no gain (-0.00011).
- It allows a paper forward test only. Place lays stay on paper.

**Tests 4 and 5, repaired columns and new signals** (`greyhound-residual-swaps-1224`, run 51639166712), 135,059 races,
January 2024 to September 2026:

- Dropping the 11 duplicate columns does no harm: +0.00004 a race (90% -0.0000002 to 0.00007). Passed.
- Repairing the coded faults is no worse, and no better: +0.000004 (90% -0.00004 to 0.00005). Passed as "not worse", not
  adopted: it was worse in both 2026 periods.
- Decayed excess trouble (-0.00004), beaten-lengths surprise (-0.00002) and the two together (-0.00006) all failed.

**The overnight lab, 24 to 25 December** (`greyhound-overnight-lab-1224` and its rounds r1 to r11 in the ledger). The
owner's ask: keep improving the residual model until 07:56 on 25 December. Every idea was written in the ledger before it
ran, and read on 120,038 races from January 2024 to May 2026. June to 6 December 2026 was kept back for one reading.
Gain is the winner's log-loss a race over the Betfair SP.

| Model | Gain over the SP | Lays of the lowest tenth at the SP, % of liability | Run |
|---|---|---|---|
| The live recipe | 0.00096 | +1.20 (90% 0.91 to 1.50; 64,796 lays) | 51662741213 |
| + the point-in-time tables, refitted on every fit day | 0.00222 | not read | 51711656109 |
| + a linear and a neural model averaged beside the trees | 0.00248 | +1.87 (1.60 to 2.13; 63,675) | 51711656109 |
| + the sequence network that starts from the SP (**the frozen blend**) | **0.00273** | **+2.03 (1.74 to 2.32; 63,092)** | 51711656109 |

The last three rows are on seeds 7 to 12, which no choice was made on. The races are the ones searched all night, so the
gains are flattered. Lays risk 1 each, after 2% commission (`greyhound/costs.py`).

What added:

- **The point-in-time tables** (272 columns, less the 54 that failed test 1): +0.00099 a race over the live recipe.
- **Refitting on the last tenth of the days too**, once they have chosen the number of rounds: +0.00031.
- **A second kind of model beside the trees** (the mean of a ridge and a small neural network): +0.00026 to +0.00032.
- **A sequence network that starts from the SP** and learns only what it misses (`research/greyhound/seq_residual.py`):
  +0.0002 to +0.0003 in every place it was put. In the blend with six networks it is above zero in all three years, but
  under the line for the best of several tries (t 1.82 against 2.15, then 1.97 against 1.98 on new seeds).

What did not: every single tree setting on the live features (rate, depth, sampling, constraints, recency weights,
shorter windows, fewer features), targets other than the winner, race-relative forms of the features, three new feature
blocks (`fp`, `rr`, `te`), and older sequence forecasts filled back in time (`sf`). Randomised split points gained on the
tables (+0.00017) and nothing once the network was in.

The network's design was searched on 2020 to 2023 only (173,058 races): six designs, and the widest, with 24 past runs
and three times the weight on finish and lengths, gained 0.00196 a race against 0.00153 for the design in the blend.

**The final test, read once** (`greyhound-overnight-lab-1224-holdout`; runs 51720573645 and 51726861669): passed. 23,408
races on 188 days, 1 June to 5 December 2026, which no choice of the night had used. The live recipe is refitted here to
May 2026 like the rest, so these are its test figures and not the account's.

| Model | Gain over the SP (90%) | Gain over the live recipe (90%) | Lays of the lowest tenth, % of liability (90%) |
|---|---|---|---|
| The live recipe | -0.00004 (-0.00055 to 0.00047) | - | +0.36 (-0.31 to 1.04) |
| Tables, trees and the averaged member | +0.00158 (0.00081 to 0.00236) | +0.00162 (0.00109 to 0.00215) | +1.86 (1.25 to 2.47) |
| **The frozen blend** | **+0.00184 (0.00103 to 0.00265)** | **+0.00187 (0.00128 to 0.00247)** | **+2.09 (1.41 to 2.77)** |

What tempers it:

- **The frozen blend cannot be computed before a race** (corrected 25 December). Its sequence network reads the SP of
  every runner in the race it scores, and the SP is not known until the off. Its lays above could not have been placed.
  The middle row reads no price of the race and can be served; the network's own part was not proven in any case.
- **It was not a clean test of the tables.** The 24 tables were chosen on data to 11 November 2026, inside this window.
  On the days after that (12 November to 5 December, 3,065 races) the blend's lead over the live recipe is +0.00065 (90%
  -0.00096 to 0.00220), and its lays returned +0.50% (90% -1.59 to 2.58): neither is resolved. Test 3 below failed.
- **It weakened after July.** Over the SP the blend gained 0.0038 a race in June and July and 0.0009 from August
  (90% 0.0001 to 0.0019); October alone was 0.0001. The live recipe was below the SP from August (-0.0005, 90% -0.0011 to
  0.0001). The blend's lead over the live recipe held in every month. A fit of the same age did not fade on the search
  years, so its age is not the cause. The split at August was chosen after seeing the months.
- **Its lays from August** returned +1.55% (90% 0.71 to 2.40; 8,343 lays), against -0.05% for the live recipe.
- **The lays fall short of the house line for many tests**: deflated Sharpe 0.755 against 0.95, counting 38,169 trials.
- **The network's own part is not proven**: +0.00025 over the blend without it (90% -0.00010 to 0.00060). Without the
  tables the same blend gains nothing (+0.00019 over the SP).
- These are lays at the final SP of races already run. Whether the residual can be computed in time, and the liability
  taken, is for a paper forward test (below).

**The wider sequence network in the blend** (`greyhound-overnight-lab-1224-wide`, run 51739090656): no verdict. It
was built too late for the final test. On 2024 and 2025 (100,580 races) it adds 0.00019 a race to the frozen blend (90%
0.00005 to 0.00034): 0.00037 in 2024 and 0.00001 in 2025. The 2026 fold was lost with its GitHub runner
twice, about 50 minutes in each time (runs 51739090656 and 51745813900), so the registered rule was not applied. The
frozen blend keeps the smaller network.

**Test 3, the tables on 1 October to 23 December 2026** (`greyhound-pit-confirm-1224`, run 51745211161): failed.

- The 24 tables a card can be built with gained 0.00045 a race over the live recipe (90% -0.00008 to 0.00097; 10,675
  races). The rule needed the lower end above zero. Shuffled tables gained nothing, as they should.
- By month: +0.0009 in October, +0.0011 in November and -0.0010 in December to the 23rd (90% -0.0019 to -0.0001).
- From 12 November, after the tables were chosen, they gained nothing: -0.0001 (90% -0.0008 to 0.0006; 5,353 races).
- They read the finishing order worse than the live recipe did.
- All 37 nightly tables did better (+0.0011, 90% 0.0004 to 0.0018) but could not pass by the rule, and also gained
  nothing from 12 November (+0.0001, 90% -0.0009 to 0.0010).
- This is one fit of the tables with the trees alone, not the overnight blend.

**The paper forward test** (`greyhound-blend-forward-1225`; the owner, 25 December: "Build blend paper test";
`research/greyhound/blend_forward.py`). The middle row, tables, trees and the averaged member, is served before each race
and settled at the SP beside the monthly refit the live lay bets from. No Betfair key and no order.

- After the tables were chosen (12 November to 5 December, 3,065 races) this blend led the live recipe by +0.00183 a race
  (90% 0.00058 to 0.00309) and the SP by +0.00212 (0.00046 to 0.00376); its lays returned +1.59% (-0.30 to 3.48). These
  were read after the fact, beside the primary.
- It is read once, on the first 120 complete days, and must pass four checks: better than the live recipe, better than the
  SP, lays that earn (each with its 90% interval above zero), and a deflated Sharpe of at least 0.95 with the holdout's
  days. One look at 45 days, for futility only. A pass changes nothing live.

### The newest days: the blend is not switched live (25 December 2026)

The owner: "If it looks promising, then switch to it". The bar was set before the figures were opened, and the blend
missed it (ledger `greyhound-blend-newest-1225`, run 51852759714; 6 to 23 December, 2,287 races, 18 days).

| 6 to 23 December | Blend | Live recipe |
|---|---|---|
| Win lays at GBP50, a day | GBP28.10 | GBP41.70 |
| Forecast against the SP, log-loss a race (90%) | -0.00183 (-0.00313 to -0.00051) | -0.00026 (-0.00119 to 0.00068) |

The forecast was worse than the live recipe's by 0.00157 a race (90% 0.00066 to 0.00239). The money difference, -GBP13.60
a day (-94.31 to 66.14), is not resolved. The trees, the ridge and the network all failed, in both halves of the period.
The cause is not found. The paper test goes on as registered.

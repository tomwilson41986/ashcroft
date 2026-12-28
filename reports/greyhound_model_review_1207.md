# racing² - Greyhound model review, 7 Dec 2026

The owner, 7 Dec 2026: "review our model with the data we have. Can we improve it? Should we bring the challenger model
live? Ideate on all aspects of model improvement; data, engineer new data new variables, features, models, execution."

Sources: the calibration check (research/greyhound/sp_lay_calibration.py, greyhound-sp-lay-calibration.yml run
47783371424, 21 Nov to 6 Dec, ledger greyhound-sp-lay-calibration-1207); the live record (reports/greyhound_edge_search.md,
Betfair's settlement); the backtest (ledger greyhound-sp-lay-review-1130, run 46388754526; greyhound-residual-strategies-1121,
run 44881063856; greyhound-sp-offset-1120); the price impact study (greyhound-sp-lay-impact-1130, run 46389202508); the
history of what has been tried (reports/greyhound_*.md, about 210 greyhound ledger entries).

## 1. Verdict

- **The win lay is doing what the backtest said.**
  - The dogs we laid to win won 163 times against the 181.3 their SP implied: A/E 0.899 (90% 0.798 to 1.001, z -1.58).
  - The backtest's +1.2% return implies roughly 0.94 (a fair SP book: return on liability is about (1 - A/E) x the mean
    p / (1 - p); approximate). Live is ahead of it.
- **The place lay is weaker than its backtest but inside its range.**
  - The place lays were placed 345 times against 354.4 implied: A/E 0.974 (90% 0.886 to 1.061, z -0.66).
  - The backtest's +2.35% implies roughly 0.95.
- **The model itself, scored on every runner it priced, adds to the SP as it did in the backtest, but not yet clear of
  zero.**
  - The winner's log-loss gain over the SP was +0.000504 a race (90% -0.000708 to +0.001716, t 0.68; 1,844 races, 16 days).
  - The three backtest folds read +0.000577, +0.00114 and +0.000959.
  - At the backtest's size (about 0.0008 a race) it would read t 1.645 after about 37 racing days and t 2 after about 54
    (this spread, 16 days).
- **No sign of a fault.** Inputs and execution checked:
  - picks 9.1-11.1% of runners a day;
  - the code hash is unchanged since the freeze;
  - the serve path is unchanged since 24 Nov;
  - the live win lays match the paper test to 0.1 point on 9 of 15 days.
- **The losing stretch is in the result, not the model's ranking.**
  - The win lays' running A/E was 0.789 to 1 Dec (98 winners against 124.2).
  - On 2-6 Dec the laid dogs won 65 against 57.1, A/E 1.14.
  - Against the backtest's ~0.94, the first stretch is about 1.8 standard deviations lucky and the second about 1.6
    unlucky.
  - Over 16 days the total sits close to the backtest.

## 2. Should the challenger go live? No, not now

- **On the most informative measure it is not better.**
  - That measure is the winner's log-loss on all 688 races both models scored (1-6 Dec): frozen -0.001239 a race,
    challenger -0.001579.
  - The difference is -0.000340 (90% -0.001411 to +0.000732).
  - The repository's rule is to judge a model on its most predictive measure, not on a return.
- **Its lead on lay return has no edge behind it.**
  - The lead is +2.7 points on about 350 picks over 5 days.
  - Its own lay picks won 79 times against 78.3 implied (A/E 1.009, 504 picks, 6 days).
  - Its top decile (backs) won 64 against 71.2.
- **It differs from the frozen model only by 19 more days of training** (to 30 Nov instead of 11 Nov), on top of about
  six and a half years. Most of the difference between the two is which dogs cross the cut.
- **Switching would end the clean forward test.**
  - The registered 120-day gate (about 21 Mar 2027) reads the frozen model.
  - The live record would no longer match it.

**What would justify a switch:** a backtest of the refit cadence (idea A2 below), with a switch rule registered before
the next monthly refit. For example: switch at the 45-day look (about 5 Jan) only if, on the paired races, the
challenger's log-loss gain over the frozen model has its 90% interval above zero over at least 30 days.

## 3. Calibration detail (run 47783371424)

**Live win lays**

| SP band | n | Winners | Implied | A/E | 90% | Gross a lay |
|---|---|---|---|---|---|---|
| 1-3 | 117 | 45 | 49.62 | 0.907 | 0.796 to 1.018 | +0.0872 |
| 3-5 | 240 | 58 | 61.46 | 0.944 | 0.816 to 1.072 | +0.0179 |
| 5-8 | 258 | 38 | 41.84 | 0.908 | 0.731 to 1.085 | +0.0186 |
| 8-12 | 161 | 14 | 16.52 | 0.848 | 0.463 to 1.232 | +0.0171 |
| 12-20 | 115 | 5 | 7.84 | 0.638 | 0.231 to 1.045 | +0.0263 |
| 20+ | 142 | 3 | 4.04 | 0.744 | 0.100 to 1.388 | +0.0073 |

Pick strength: bottom 2% A/E 0.869 (209), 2-5% 0.919 (319), 5-10% 0.899 (505). Stronger picks read better, but the
intervals overlap.

**Live place lays**

| Place SP band | n | Placed | Implied | A/E | 90% | Gross a lay |
|---|---|---|---|---|---|---|
| 1-1.5 | 35 | 26 | 25.17 | 1.033 | 0.916 to 1.150 | -0.1035 |
| 1.5-2 | 168 | 98 | 95.72 | 1.024 | 0.902 to 1.145 | -0.0383 |
| 2-3 | 327 | 129 | 134.95 | 0.956 | 0.841 to 1.071 | +0.0307 |
| 3-5 | 268 | 65 | 72.50 | 0.897 | 0.715 to 1.078 | +0.0364 |
| 5+ | 207 | 27 | 26.03 | 1.037 | 0.712 to 1.362 | -0.0046 |

The place lays at a place SP under 2 have lost so far (203 lays). The backtest had every band positive. This is a
split of 16 days, descriptive, not a finding.

**The frozen residual by decile of its score** (all runners):
- Bottom decile (the lay picks): A/E 0.904 against the SP. The model's own chances say 0.952: it moves the right way,
  but only about half as far as the result.
- Deciles 2-6: 0.94 to 1.04.
- Top decile: 1.044.

## 4. Improvement ideas

Ranked by value for the cost, each with the data it needs and how it is tested. Every test goes in the ledger before
its run, and a rule passes only with a deflated Sharpe of at least 0.95 at every greyhound trial counted (about t 5.8).
A price model is judged on its error against the SP (log-loss, RMSE of log BSP), not on a return.

### A. Integrity first (cheap, and they decide how much to trust the rest)

1. **The trainer look-ahead.**
   - GBGB serves every past result with the dog's trainer today. Good dogs move to strong yards, so in training a
     past run can carry its future yard.
   - The residual's signal is carried partly by `trainer_ae` and `gp_trainer30_ae` (reports/greyhound_discovery_1120.md
     244).
   - The leak checks run so far cannot see this (ledger greyhound-sp-offset-stage2-1120).
   - Test: rerun the residual study with the 23 trainer features dropped (`research/greyhound/sp_offset.py
     --drop-features`, already built) and compare the gain and the lay return on the same folds.
   - Then rebuild the trainer features on the trainer of the day, from GreyhoundAPI's `trainer_id` (2013 on; feature
     review D1).
   - The forward record is clean of this leak either way: it serves today's trainer for today's race. What is at stake
     is how far the backtest flattered the expected return.
2. **Refit cadence, on history.**
   - Over the 2024-2026 folds, a single fit against monthly refits of the same recipe, scored on the winner's log-loss
     a race. Five seeds a fit is enough for the comparison.
   - This answers the challenger question with two years instead of five days.
   - Earlier evidence points both ways:
     - the 5 Oct model fell further behind the BSP each year from 2021 (reports/greyhound_model.md 4);
     - more old history hurt the price model (+0.0034 RMSE);
     - the residual's folds rose from 2024 to 2026.

### B. Data

3. **Trials into the dog's history.** `data.clean` drops trials (no off time), so they never reach ability, life or
   breeding (feature review B2). Trials improved the price model by 0.0099 RMSE.
4. **Withdrawals and reserves, forward.**
   - Picks in a race with a withdrawn runner are skipped: 5 of 94 on 5 Dec, 4 of 49 on 6 Dec.
   - The price files list almost no withdrawals (2 of 120,092 races), so no backtest can price those races.
   - The live recorder holds them from 6 Oct, so a forward-only read is possible.
5. **Same-night data.** Tonight's track bias (traps and early pace in the meeting's earlier races) and the kennel's form
   tonight (discovery ideas info-06, info-10). Never tested. It needs the results feed through the evening, and
   GreyhoundAPI has GB results.
6. **Weather.** NOAA stops in Aug 2025; ERA5 would restore it. Low priority: going features failed before (+0.0006).

### C. Features for the residual

7. **The residual has never seen the newer feature tables. This is the biggest untested lever.**
   - It reads only the engine's card-safe set (406 features).
   - None of the 39 point-in-time tables are in it. Those that improved the price model:
     - trials -0.0099;
     - xtime -0.0067;
     - speed and sequence -0.0062;
     - decay memory -0.0048;
     - league -0.0030;
     - Irish form -0.0016.
   - Test them as residual inputs on the cached matrix (the fast loop's blocks, no rebuild).
8. **One input that carries the price model.** The stack model's own card-time chance, as a single residual feature,
   brings its 747 features in at once. It needs out-of-sample stack prices over the folds: they exist only from 1 Jun
   2026, so the stack must be refitted per fold first.
9. **Vacant traps, field-size changes, a reserve in, grade moves** (discovery info-07, info-08, info-09). They are known
   on the card and are not prices of the race, so the residual's design allows them.

### D. Models

10. **A place residual of its own.**
    - The place lay uses the win model's picks.
    - A residual trained on the place result, starting from the place SP's chance (or Harville on the win SP), would
      choose dogs for the place market.
    - The place leg is the weaker one live (A/E 0.974), and the backtest's place-market splits (field size, places paid)
      show it behaves differently.
11. **The residual's scale.**
    - In the bottom decile the model moves the SP's chance only about half way to the result (section 3).
    - One multiplier on the score, fitted on the folds, would calibrate it.
    - It does not change which dogs are picked (the order in a race is the same). It matters for sizing by edge, and
      for any rule that compares the model's price with a market price.
12. **Other learners and regularisation.**
    - CatBoost or XGBoost on the same offset.
    - Monotone constraints on the form features.
    - Pruning to about 300 features (feature review).
    - Single fits are unstable (2 to 199 rounds); the 20-seed mean already helps.
13. **A hierarchical ability model** (dog, trainer, track and distance effects shrunk to their groups) as one residual
    input. It is listed in the roadmap and has never been built.

### E. Execution

14. **Lay before the SP.**
    - Our picks drift out on the exchange after the lay time by +0.097 in log price against comparable runners (90%
      +0.023 to +0.158; 31 lays with a book, 9 days; ledger greyhound-sp-lay-impact-1130). For a layer, a price before
      that drift is a better price than the SP.
    - Test on the recorded live-key books and the Exchange Stream (held from 3 and 5 Nov): lay at the best price at
      T-10, T-5 and T-2 minutes with the trusted fill model, against the SP, on the same picks.
    - Two cautions:
      - only 31 of 592 lays had a book within 120 s of the lay;
      - the earlier early-lay trader, on different picks, lost its paper edge once fills were realistic.
15. **Skip place markets that pay 3 places.** The backtest lost 25.6% there (184 lays; descriptive). It is nearly free,
    but it changes the live trader, so it is the owner's decision.
16. **Watch the short place prices.** Place lays at a place SP under 2 have lost live (above). Read it at 45 days
    before acting.

### F. Staking and risk

17. **The day loss limit has a cost.** It held 39 lays on 4 Dec and 75 hold rows on 5 Dec. With a positive edge a lay,
    every held lay gives up expected profit for a smaller worst day. The backtest's day distribution (SD GBP484, 5th
    percentile -GBP611) can price the trade-off; the limit itself is the owner's call.
18. **The win stake step** to GBP100 is registered (greyhound-sp-lay-size-step-1201). The win SP pool has room: the SP
    backs are a median GBP704 against GBP97 of lays. The place pool does not: our GBP50 is a median 92% of the place SP
    lay money.

### G. Monitoring

19. **The place lay has no registered test or stop rule.** It went live on development evidence (21 Nov). Register its
    forward read now: A/E and return at the 45-day look, with a futility bar fixed before the reading.
20. **The calibration check runs daily** (12:51 UTC) and is read in the nightly check-in.

## 5. Suggested next three, in order

1. Register and run the trainer drop test (A1): one study run, no new code.
2. Register the refit-cadence backtest (A2) and a switch rule for the challenger.
3. Register the residual with the point-in-time tables (C7) and the place residual (D10), as one batch.

## 6. The owner's decisions, 7 Dec 2026

The owner, 7 Dec 2026: "run these; the trainer drop test; the refit-cadence backtest and a challenger switch rule; a
registered forward read for the place lay; skipping 3-place markets in the live trader". Each is in the ledger before
its run (reports/research_ledger.jsonl, 10:00Z):

| Step | Ledger | What runs | Read |
|---|---|---|---|
| Trainer drop test (A1) | greyhound-trainer-drop-1207 | greyhound-api-research.yml sp-lay-review and sp-lay-review-notrainer side by side (`--drop-match trainer`) | read 7 Dec: the edge stands without them (6.1) |
| Refit cadence (A2) | greyhound-refit-cadence-1207 | greyhound-refit-cadence.yml (research/greyhound/refit_cadence.py): fitted once before 2024 against monthly refits, Jan 2024 to Nov 2026 | read 7 Dec: the refit wins (6.2) |
| Challenger switch rule | greyhound-challenger-switch-1207 | the paired races 8 Dec 2026 to 6 Jan 2027 (sp_lay_calibration paired) | 8 Jan 2027; again at the 120-day gate |
| Place lay forward read (G19) | greyhound-sp-lay-place-forward-1207 | the reconciled place lays 8 Dec 2026 to 21 Jan 2027 | 23 Jan 2027; last read 9 Mar 2027 |
| No 3-place markets (E15) | greyhound-sp-lay-place-2only-1207 (note) | greyhound/sp_lay.py `place_max_places` 2 | live from the trader's next session (8 Dec) |

### 6.1 The trainer drop test, read 7 Dec 2026

Runs 47798556122 (baseline, 406 features) and 47798559983 (17 features named for the trainer withheld), both on cache
296fa691e4b2; 120,038 races on 876 days, paired race by race (bootstrap over days, 10,000 draws, seed 0). Gains are the
winner's log-loss a race over the BSP; returns are on liability after 2% commission.

| | Baseline | Trainer features out | Baseline less drop |
|---|---|---|---|
| Gain over the BSP, pooled (90%) | 0.001003 (0.000773 to 0.001226) | 0.000763 (0.000546 to 0.000979) | 0.000241 (0.000159 to 0.000325) |
| lay_sp return % (90%) | 1.195 (0.902 to 1.489) | 1.001 (0.704 to 1.298) | |
| lay_sp deflated Sharpe | 0.994 | 0.929 | |
| lay_place_sp return % (90%) | 2.354 (1.837 to 2.870) | 1.981 (1.476 to 2.486) | |
| lay_place_sp deflated Sharpe | 1.000 | 0.990 | |

Baseline less drop by fold: 2024 0.000153 (0.000032 to 0.000271), 2025 0.000362 (0.000225 to 0.000502), Jan-May 2026
0.000168 (-0.000027 to 0.000365).

**Verdict (registered): the edge stands without the trainer features.** The drop arm's pooled gain and both rules keep
their 90% lower bounds above zero. The trainer features carry about a quarter of the backtest gain, so the backtest
expectation should be cut by up to that share where the look-ahead acts: win lay 1.0% rather than 1.2%, place lay 2.0%
rather than 2.4%. Beside the verdict: without them the win lay's deflated Sharpe is 0.929, under the 0.95 bar. Nothing live
changes; the frozen model is not refitted, and the forward record serves the day's trainer, so it carries no such
look-ahead. Source: the two runs' artifacts (study/report.json, study/race_gains.parquet); ledger result line 2026-12-07T12:45Z.

### 6.2 The refit cadence, read 7 Dec 2026

Run 47798563984 (greyhound-refit-cadence.yml), cache 296fa691e4b2, 406 features, the mean of 5 seeds. 142,789 races on
1,059 days, Jan 2024 to Nov 2026. Gains are the winner's log-loss a race (positive: better); 90% intervals by day.

| Span | Races | Single fit over BSP | Monthly refit over BSP | Refit over single (90%) |
|---|---|---|---|---|
| Pooled | 142,789 | 0.000502 | 0.000912 | 0.000410 (0.000291 to 0.000529) |
| 2024 | 51,751 | 0.000648 | 0.000893 | 0.000245 (0.000100 to 0.000391) |
| 2025 | 48,829 | 0.000752 | 0.001350 | 0.000598 (0.000384 to 0.000813) |
| 2026 | 42,209 | 0.000034 | 0.000427 | 0.000393 (0.000131 to 0.000655) |

**Verdict (registered): refit_beats_single passed.** A model left alone loses its edge over the BSP: the single fit is
near zero by 2026, while the monthly refit keeps most of it. In the first three months the two are not told apart, so the
frozen model (fitted 20 Nov) is not yet expected to lag by much. Beside the rule: even the monthly refit read worse
than the BSP in Aug, Sep and Oct 2026, so refitting slows the decay but does not guarantee an edge in every month. Both arms
carry the trainer features (6.1). This meets the second condition of the challenger switch rule (greyhound-challenger-switch-1207);
the switch still waits on its forward reading on 8 Jan 2027 and is the owner's decision. Source: the run's artifacts
(cadence-report/report.json, cadence-<year>/races_<year>.parquet); ledger result line 2026-12-07T13:20Z.

### 6.3 The live SP lay moves to monthly refits, 7 Dec 2026

The owner, 7 Dec 2026: "move the frozen model to monthly refits". From the session of 8 Dec the live SP lay reads the monthly
refit's served picks and that day's lay_bottom10 cut (`greyhound/sp_lay.py` CONFIG `model` "monthly"; ledger
greyhound-sp-lay-monthly-1207). December's model was fitted on 1 Dec to every race through 30 Nov (run 46568782445, cut
-0.04647). It is the same recipe and serving path as the frozen model; only the fit date moves each month. A day the
refit has not served lays nothing, never falling back to the frozen model. The frozen model goes on serving and settling on
paper, so the 8 Jan 2027 paired reading still runs, now as a check on the switch. The place lay's forward read
(8 Dec to 21 Jan) is wholly on the monthly model. Stakes, the GBP1,000 loss limit, the place rule and the 3-place skip
are unchanged. Off switch: `model` "frozen".


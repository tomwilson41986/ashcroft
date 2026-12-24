# US model and tourneys: full review - 24 December 2026

## The answer

We can improve the forecast a lot. We found no way to turn that into profit at the Betfair SP, and our tourney lines have no edge as they stand.

| Question | Answer | Size |
|---|---|---|
| Features | One new feature, a market rating, does more than all our raw price-history columns together | Stacked with the Tom model: 14.6 better (90% 12.0 to 17.1), 11,170 unseen races |
| Biggest missing block | HRN's morning line. We hold it for 368,810 runners since August 2024 and the model never sees it | 68.9 better (90% 52.8 to 87.0), 1,315 races |
| Everything together | Tom + line + rating + last speed figure | 1.802 to 1.727. The BSP scores 1.577, so a third of the gap closes |
| Prediction curve | Already right. The model lacks information, not spread | Best curve change tested: 0.9 |
| Benter blend | Nothing we hold adds to the BSP | Best of 11 blends: 0.1 |
| Execution | Close to neutral. Timing is not why the picks lose | 163 bets: -41.95 taken, -48.34 at BSP |
| Tourneys | Entry 1 and Entry 2 play a price range that suits neither small nor large fields | About -15% modelled, against a 12-14% rake |

Sizes are thousandths of a nat of winners' log loss a race. Lower log loss is better. An equal chance for every runner scores 1.985, Tom 1.807 and the BSP 1.585 on the 60,589 scored races of July 2024 to 7 December 2026.

This is exploratory work on days we have already looked at. We tried 55 rating settings, 11 Benter blends, 8 curves and about 30 contest styles. Nothing dated 8 December or later was used for the model. A registered test on new races has to confirm each gain before we rely on it.

## 1. What is wrong with the features

### Raw prices ignore who the horse beat

The model reads a horse's past Betfair prices as they stood. A 20% chance against weak rivals counts the same as a 20% chance against strong ones. We restated each past price for the strength of that day's field, with one rating a horse updated after every run.

| Feature on its own | Gain over an equal chance |
|---|---:|
| Last price, raw | 75 |
| Mean of last 3 prices, raw | 85 |
| Weighted mean of last 3, raw | 90 |
| Weighted mean of last 3, adjusted for field size | 97 |
| **Market rating, first settings** | **133** |

- **Refit, like for like:** 33 robust columns beat 42 raw columns by 50.9 (90% 48.2 to 53.5) on 35,085 races. They also beat M0, which has 14 years of history against under three.
- **Dropping one group at a time:** the rating costs 56.3 to lose, price windows 8.9, run counts 2.2, track record 1.6, win rate and A/E 1.0, days off 0.8.
- **Leak check:** we scrambled every price from a chosen day onwards on four dates. No rating on the day moved.

It is built: `us/blocks/rating.py`, ten columns, tested, not yet used by any model.

### Whole blocks are empty on live days

| Block | Problem | Fix |
|---|---|---|
| Speed (10) | 97-100% empty in every period. Tom has never learned from a speed figure | Read the figure printed on that morning's card. It is there for 93% of runners, but only from 18 November 2026, so it goes in the second stage |
| US_Data (10) | 99% empty since 17 July 2026, when the file ends, but full in training | Refresh the file, or drop the block and refit |
| Owner (2) | 96% empty since 17 July | Drop |
| Finishing position (3) | 69-94% empty since 17 July | Drop until we have a full chart feed |
| Short turnaround (1) | 90% empty since 17 July | Take days since last run from the HRN card |

## 2. Every feature

"Alone" is the gain over an equal chance on 27,807 races from October 2025. The rebuild starts in January 2024, so career columns are thinner here than in the model. Scores are for the base column; `r_` and `c_` are its rank and its gap to the race average. Columns with no score need the full history in S3: their verdict rests on the code and on how often they are filled.

### M0: race and calendar

| Feature | Alone | Verdict |
|---|---:|---|
| `field` | - | Counts runners with a BSP, known only after the off. Use the declared field |
| `distance_m`, `race_no` | - | Keep |
| `month`, `weekday` | - | Same for every runner. Drop unless an ablation says otherwise |
| `track_code`, `family_code`, `last_family_code` | - | Alphabetical numbers treated as a scale. Declare as categories |
| `race_first_starters` | - | Keep. The model is weakest in these races |
| `race_mean3_lp` | - | Replace with the mean and spread of the ratings |

### M0: price history

| Feature | Alone | Verdict |
|---|---:|---|
| `h_last_lp`, `r_`, `c_` | 75 | Replace with `rt_fast` |
| `h_mean3_lp`, `r_`, `c_` | 85 | Replace with the rating |
| `h_mean5_lp` | 83 | Drop: repeats the 3-run mean |
| `h_mean10_lp` | 76 | Replace with `rt_slow` |
| `h_best5_lp`, `r_`, `c_` | 61 | Weakest window. Keep one version, adjusted for field size (69) |
| `h_wmean3_lp`, `r_`, `c_` | 90 | Keep one version, adjusted for field size (97) |
| `h_trend_lp` | 10 | Replace with `rt_fast` less `rt_slow` |
| `h_last_mrank` | 71 | Drop: covered by the rating |
| `h_mean3_mrank`, `r_`, `c_` | 80 | Drop: covered by the rating |
| `h_last_field` | - | Drop once prices are restated for the field |

### M0: wins and beating the market

| Feature | Alone | Verdict |
|---|---:|---|
| `h_wins` | 10 | Drop: grows with the number of runs |
| `h_wins5` | 10 | Drop: covered by the win rate |
| `h_last_won` | 6 | Combine into `rt_result` |
| `h_wr`, `r_`, `c_` | 17 | Shrinks by one run only. Shrink by 15 (19) |
| `h_ae_all`, `r_`, `c_` | -1 | No value as an unshrunk total. Use wins over expected wins, shrunk by 1 (3) |
| `h_ae5`, `r_`, `c_` | 3 | As above |

### M0: runs, days, distance and track

| Feature | Alone | Verdict |
|---|---:|---|
| `h_n`, `r_`, `c_` | 2 | Counts Betfair runs only. Pair with the rating's weight |
| `first_starter` | 2 | Also marks horses whose runs Betfair did not cover. Use the HRN card |
| `h_days`, `r_`, `c_` | 2 | Use the log, plus a 60-day flag |
| `h_prev_days` | - | Combine into a second-run-back flag |
| `h_track_runs`, `h_track_wins` | 4, 3 | Combine into a shrunk track A-E. Small, but losing it costs 1.6 in the refit |
| `h_dist_runs`, `h_dist_wins` | - | Combine the same way. 200m bands cut 6f from 6.5f, so use sprint and route |
| `h_mean_dist`, `dist_change`, `dist_vs_mean` | - | Keep `dist_change`. Drop the mean |
| `family_change` | - | Has no direction. `cl_family_move` does |

### Class (10)

| Feature | Empty since 17 July | Verdict |
|---|---:|---|
| `cl_purse`, `cl_purse_last`, `cl_purse_med3` | 8-14% | Keep the level and one change |
| `cl_claim`, `cl_claim_last`, `cl_claim_med3` | 38-44% | Only claimers have one. Combine with purse into one class scale |
| `cl_family`, `cl_family_move` | 1-8% | Keep |
| `cl_ae_up` | 15% | Keep: right idea, already shrunk |
| `cl_field_wr` | 0% | Replace with the mean rating of the rivals |

### Connections (10)

| Feature | Empty since 17 July | Verdict |
|---|---:|---|
| `cn_tr_ae30`, `cn_jk_ae30` | 1% | 30 days is mostly noise. Combine 30 and 365 days with a decay |
| `cn_tj_ae365` | 1% | Thin pairs. Shrink towards the trainer and jockey, not zero |
| `cn_trk_ae365`, `cn_tr_n30`, `cn_trk_n365` | 1% | Keep |
| `cn_ow_ae30`, `cn_ow_ae365` | 96% | Drop |
| `cn_tr_change`, `cn_jk_change` | 14% | Jockey change has no direction. Use new jockey rating less old |

### Form (10)

| Feature | Empty since 17 July | Verdict |
|---|---:|---|
| `fw_win_l1`, `fw_win_w5` | 12-22% | Drop: repeats M0 |
| `fw_plc_car`, `fw_plc_w5` | 14-15% | Keep one, shrunk |
| `fw_nfp_l1`, `fw_nfp_m3`, `fw_nfp_w5` | 69-94% | Best form measure in the UK, but mostly empty here. Needs a chart feed |
| `fw_ae_car`, `fw_ae_m5`, `fw_ae_w5` | 12% | Three versions of one thing, unshrunk. Keep one |

### Intent (10)

| Feature | Empty since 17 July | Verdict |
|---|---:|---|
| `it_layoff`, `it_second_up` | 20-32% | Combine with trainer A-E on the same angle |
| `it_short_turn` | 90% | Fill from the HRN card |
| `it_debut` | 7% | Keep, and add workouts |
| `it_class_drop`, `it_surface_switch`, `it_trainer_change` | 17-21% | Keep |
| `it_ae_sum`, `it_ae_best` | 8% | `it_ae_best` takes a maximum over noisy values. Keep the sum |
| `it_n_angles` | 7% | Drop: adds unlike things together |

### Pedigree (8)

| Feature | Empty since 17 July | Verdict |
|---|---:|---|
| `pd_sire_ae`, `pd_sire_debut_ae`, `pd_sire_dist_ae`, `pd_sire_runs` | 2% | Matter for lightly raced horses only. Multiply by a "few runs" flag, add sire on turf |
| `pd_dam_wr`, `pd_dam_ae`, `pd_dam_runs` | 22% | Two dams can share a name. Keep `pd_dam_ae` |
| `pd_age` | 23% | Keep. Pair with runs held |

### Speed (10) and US_Data (10)

| Feature | Empty since 17 July | Verdict |
|---|---:|---|
| `sp_last`, `sp_best3`, `sp_mean4`, `sp_last_z`, `sp_best3_z`, `sp_mean4_z` | 97% | Move to the second stage: HRN's stored evening pages do not carry the figure |
| `sp_n_figs`, `sp_has_cramer` | 0% | Constants in practice. Drop |
| `sp_psr`, `sp_psr_rank` | 100% | Move to the second stage: Cramer files start in December 2026 |
| `ud_runs`, `ud_wins`, `ud_wr`, `ud_days`, `ud_debut`, `ud_odds3`, `ud_purse_chg` | 99% | Refresh or drop. `ud_odds3` has the same flaw as the raw prices |
| `ud_tr_ae`, `ud_jk_ae`, `ud_sire_ae` | 99% | Drop: covered by connections and pedigree |

The model drops from 126 columns to 47, and three new blocks bring it to 77.

## 3. Blocks we are missing

| Rank | Block | Why | Do we hold it? |
|---:|---|---|---|
| 1 | Morning line | 68.9 beside Tom. Alone it beats Tom by 50.0 | Yes, August 2024 on |
| 2 | Market rating | 6.2 alone beside Tom, 14.6 through a refit | Yes, built |
| 3 | Speed figures | 3.4 beside Tom + line (90% -1.0 to 7.9): not proven yet | Yes, same-morning card |
| 4 | First starters and lightly raced horses | Widest gap to the BSP: 0.29 where most of the field has 0-1 runs, 0.16 where none has. The rating makes these races slightly worse | Trainer and sire yes, workouts no |
| 5 | Jockey and trainer ratings | The same field-strength fix applied to people | Yes, from the HRN card |
| 6 | Pace and early position | Nothing in the model describes how the race is run | Cramer PDFs only, by hand |
| 7 | Beaten lengths, weight, equipment, medication | Our strongest form measures in the UK need them | No. Needs a paid chart feed |

## 4. The prediction curve

The spread is right: a power of 1.004 on Tom's chances fits the results best, and 1 is perfect. Tom's chances match how often horses win from 2% to 50%.

| Tom's chance | Runners | Won / expected |
|---|---:|---:|
| Under 1% | 4,383 | 1.66 |
| 1-2% | 17,166 | 1.13 |
| 2-8% | 124,230 | 0.98 |
| 8-35% | 298,957 | 1.00 |
| 35-50% | 9,425 | 1.00 |
| Over 50% | 1,657 | 0.97 |

- **Long prices:** the under-2% band is too low, because the isotonic step flattens the tail. Removing that step gains 0.5. We would replace it with a single power.
- **Short prices:** horses the market makes better than evens win 61% of the time. Tom gives them 33% and the new stack 35%. Stretching the curve would not fix this and would spoil a calibration that is right. Only better information moves it.
- **Ensemble:** the winner-trained member carries a weight of zero. Rounds and tree size were never tuned on inner folds.
- **By track:** after the refit, the widest gaps to the BSP are Belterra (0.28), Remington (0.22) and Saratoga (0.21), July to December 2026. The narrowest is Louisiana Downs (0.14).

## 5. Blending with the market

| Beside the BSP | Change | 90% interval |
|---|---:|---|
| Tom | -0.09 | -0.24 to +0.06 |
| M0 | -0.14 | -0.25 to -0.02 |
| All members with a curve on the BSP | -0.08 | -0.28 to +0.12 |
| New robust refit | +0.11 | -0.02 to +0.24 |
| Tom + line + rating + speed (1,315 races) | -1.3 | -5.3 to +2.7 |

Benter's method needs a model that knows something the price does not. Ours is built almost entirely from past prices and public ratings, and the coefficient on it comes out slightly negative. M0's 0.14 is one of 11 blends and far too small to beat commission.

The BSP has almost no bias to use at 2% commission either. No back band is above zero. Laying at over 100 makes 20p per GBP1 of backer's stake, but 0.1% of the liability.

The blend belongs earlier in the day, where the price is thin and the model has more to say. That gives us a better fair price. It does not give us someone to bet with: at T-15 the backs that looked good at the last traded price had a CLV of -23.9% at the price on offer (17 December review).

## 6. Execution

| Price for our GBP2 bets | 163 bets, 17 and 20-22 December |
|---|---:|
| Best back 60 minutes out | -131.19 |
| 30 minutes | -76.90 |
| 15 minutes | -40.26 |
| 10 minutes | -37.50 |
| 5 minutes | -45.43 |
| 2 minutes | -40.89 |
| **What we took** | **-41.95** |
| BSP | -48.34 |
| At the turn in play | -73.27 |

- **Timing:** anything from 15 minutes to 2 minutes out is about the same. Keep it as it is.
- **Selection is the loss:** the picks are public HRN picks and lose at every price.
- **Skipped bets:** on 23 December, 31 of 71 matched picks were not placed and the log does not say why. The bettor should record a reason for each.
- **Making prices:** posting our own price is the one untested idea. The test is registered (`us-maker-tape-1217`) and has not run.

## 7. Tourneys

### The rake sets the bar

| Fee | Contests | Average field | Paid back in prizes |
|---|---:|---:|---:|
| $5 | 38 | 8.7 | 87.1% |
| $7 | 18 | 11.1 | 86.1% |
| $12 | 110 | 61.1 | 87.6% |
| $175 | 32 | 17.1 | 87.6% |

We need to beat the average entry by about 14% to break even. Only 2 of 198 contests paid out more than they took.

### Points by price

| Morning line | Win rate | Points a race | Swing (sd) |
|---|---:|---:|---:|
| Up to 8-5 | 44% | 3.5 | 3.1 |
| 9-5 to 5-2 | 27% | 3.0 | 4.2 |
| 3-1 to 4-1 | 17% | 2.8 | 5.2 |
| 9-2 to 6-1 | 12% | 2.8 | 6.6 |
| 7-1 to 10-1 | 8% | 2.6 | 7.8 |
| 12-1 to 15-1 | 4% | 2.2 | 8.1 |
| 16-1 to 20-1 | 3% | 1.6 | 7.5 |

2,485 races, 18 November to 23 December, every declared runner, caps applied.

### Which price wins prizes

We replayed 56 of our 69 saved contests (17-23 December; the other 13 show only the top 50 entries) against the real entrants' picks, simulating each race 6,000 times so the luck of the results drops out.

| Style | All | Field to 10 | 11-20 | 21-50 |
|---|---:|---:|---:|---:|
| Morning-line favourite | -4% | **+2%** | -4% | -10% |
| Nearest 6-1 | -1% | -7% | 0% | +5% |
| Nearest 8-1 | +1% | -11% | +4% | **+12%** |
| Nearest 12-1 | -9% | -18% | -9% | +3% |
| Entry 1 | -15% | -11% | -15% | -19% |
| Entry 2 | -15% | -19% | -11% | -16% |
| Model line | -17% | -16% | -16% | -22% |

- **Small fields** reward steady points: play the shortest price.
- **Bigger fields** reward swing: play 6-1 to 8-1.
- **Our lines** use one rule for every field size and sit between the two.
- **How far to trust it:** the simulation treats two horses at the same morning line as equal, so it gives our lines no credit for picking the better one. Points by price carry about 5% error, so a style within about 7% of zero is not separated from it. On the real results of all 69 boards the favourite returned -8%. The +12% is the best of about 30 styles.
- **Our first run was wrong:** it showed the favourite at +22%. The simulator overpaid favourites by about 10%. We matched it to actual points in every price band and the edge went.

Better chances have not yet shown better contest picks. Among 4-1 to 12-1 shots, the horse the new stack likes most against its line scored 0.16 points over its price band (90% -0.16 to +0.49, 1,014 races).

## 8. What to do, in order

| # | Action | Expected gain | Needs |
|---:|---|---|---|
| 1 | Fit `p_tom_plus` (registered 17 December, never run). It already carries the morning line | Most of the 69 | Your go to dispatch `us-tom-plus.yml` |
| 2 | Merge the rating block, export it on the full history from 2012 | 15 on a short history | Your go to merge and dispatch `us-starters.yml` |
| 3 | Refit the model as v2: rating, morning line, jockey and trainer ratings, 77 columns, no isotonic step. Speed stays in `p_tom_plus` | About 71 together | A new registration, then one run |
| 4 | Register a contest style line: shortest price in fields to 10, nearest 8-1 above 20. Paper only | Unproven | Your go to register |
| 5 | Keep every line on paper until one passes. The rule test scores the same without paying | Saves the fees: $7,236 a line over 22 days if every contest were entered | Your decision |
| 6 | Refresh US_Data, or drop its columns in v2 | Revives the empty columns | A newer file |
| 7 | Log a reason for every skipped Betfair pick | None: finds missing bets | Built (`us/bettor.py`) |
| 8 | Price a chart feed for beaten lengths and pace | The only route we can see to information the BSP may not hold | Your decision: costs money |

Actions 1 to 3 make a better forecast. They do not make a bet: a better copy of the BSP still loses commission. Only 4, the maker test and 8 could lead to profit, and none has evidence behind it yet.

## Corrections, later on 24 December

- **Speed figure:** the first version of this report put the same-morning figure in the refit. We only hold it from 18 November 2026, so it cannot train a member. It is already in `p_tom_plus`.
- **Morning line:** the line on HRN's evening page matches the morning page for all 23,418 runners held both ways, so the history from August 2024 is safe to train on.
- **Cramer:** no file since 8 December had reached this repository. They are now in `us/panel_inputs/cramer_forward.csv.gz`, stamped by commit time.
- **Skipped bets:** on 23 December none of the 16 Turfway picks was bet, although the markets were open. The old log cannot say why. The bettor now records a reason for every matched pick it leaves.

## Version 2: the first read

We fitted version 2 on 24 December and it passes its first test. On 60,589 races from July 2024 to 7 December 2026 the winner's log loss falls from 1.807 to 1.718, a gain of 89.6 mnats (90% 87.0 to 92.5). The BSP scores 1.585 on the same races, so version 2 closes 40% of the gap.

| Half-year | Races | Version 1 | Version 2 | Gain (mnats) |
|---|---:|---:|---:|---:|
| 2024 H2 | 13,590 | 1.843 | 1.739 | 103.7 |
| 2025 H1 | 11,914 | 1.807 | 1.725 | 82.2 |
| 2025 H2 | 12,937 | 1.797 | 1.715 | 81.4 |
| 2026 H1 | 10,978 | 1.798 | 1.705 | 93.1 |
| 2026 H2 to 7 December | 11,170 | 1.786 | 1.700 | 86.3 |

- **What earns it:** the morning line and card (41 to 44 mnats lost without them), then the market rating (21). Jockeys and trainers add 5 to 7.
- **What does not:** connections and pedigree add under 1 each. Form and intent add nothing we can measure in the first half of 2026 and 1 to 2 in the second.
- **Still no bet:** beside the BSP version 2 adds 0.2 mnats.
- **Where it can improve:** every fit used all or nearly all of its 1,000 rounds, so a higher cap may help. Runners it gives under 1% win less than half as often as it says.
- **What happens next:** we had already looked at these days, so this is an estimate. The confirmation starts on 26 December and is read at 1,600 races. Version 1 stays in use until then.

## Sources

Model figures: `tom_oos.parquet` from us-tom-model.yml run 48313733267 (546,980 runners in 72,549 usable races, 1 January 2024 to 7 December 2026). Empty shares: us-review-diag.yml run 50067233552. Morning lines, speed figures and payoffs: `contests/data/morning_lines.sqlite` (winchell_ea_ratings, commit 933dbe9). Boards: HorseTourneys pages read once each, 17-23 December. Execution: us-review.yml runs 50308052620, 51358731346, 51358754642 and 51358773225. Morning-line coverage: us-starters.yml run 48281178670. Version 2: us-tom-v2.yml run 51596032449, checked by `tom_v2_read1_check.py`. Scripts and every feature score: `reports/us_review_1224/`.

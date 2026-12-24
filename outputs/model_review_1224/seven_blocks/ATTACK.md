# The seven unread blocks under attack, 24 December 2026

Five reviewers and a judge (ledger iter136-unserved-blocks). Made-up frames were used to check code only.

## The judge

**VERDICT: the 0.0046 is real for the main member. No block leaks a result or a price. It is not the served gain: with only the main member swapped, the served gate improves by 0.0019, and the money there is not resolved. Do not serve yet.**

**1. Is it real?** Recomputed with my own code (141,867 runners, 15,549 races, to 27 Mar 2026):

| Reading | Error change (90%) |
|---|---|
| Main member | -0.0046 (-0.0051 to -0.0042) |
| Main member, price level re-fitted on other folds | -0.0038 (-0.0043 to -0.0033) |
| Placebo | +0.0001 |
| Served gate, main member swapped | -0.0019 (-0.0021 to -0.0018), 5 of 5 folds |

- In the gate, our ranks 1 to 3 gain 0.0001 or less.
- The 0.034 is no contradiction. The shift correlates 0.16 with the miss, spread over 97 features.

**2. Leaks: none in any of the seven blocks.** My own tests:
- **Made-up frame (code check only):** 31,386 rows, 8 dates, all seven blocks. I rewrote everything from the day on, and rewrote one race of the day. 0 cells moved on or before the day. A planted leak was caught in every block.
- **Real runners:** 34 horse and course columns of four blocks, 5 dates. 0 cells moved, whether later rows were removed or results rewritten.
- **Result test:** weight on the shift beside the BSP is +0.09 (se 0.10); the placebo's is +0.08.
- **Not tested on real data:** trainer, jockey, sire, time and margin columns, and all of time_projection, sire_season and head_to_head_x. No local file holds those fields. For these the verdict rests on the code and the made-up frame.

**One fault, not a leak:** `ss2_trend_s` and `ss2_volume` read another sire's season, and which one depends on rows added later. The live card would not match training.

**3. Expected live**
- **Error (my judgement):** 0.002 to 0.004 in the gate with all three members, centre about 0.003. Non-runners and an ageing fit pull it down.
- **Money:** CLV at morning average prices, 355 racing days, GBP400 to win (GBP15 to GBP200), 3% bar, no memory layer:

| Change | CLV over the year (90%) |
|---|---|
| Gate, main member swapped | +GBP871 (-98 to +1,864) |
| Gate, placebo swapped | +GBP762 (-60 to +1,577) |
| Main member alone | +GBP4,051 (+1,048 to +6,936) |
| Last gate gain (hrb_machine, 0.0016) | -GBP1,796 (-4,578 to +1,151) |

Plan on GBP0 to GBP3,000 a year. The case for it is a closer price, not proven money.

**4. Repair first**
1. `sire_season.py` lines 66, 95, 113: use one numbering, `sire * 4096 + season`. In a copy, removing later rows then moved 0 cells.
2. Count dates from 1 Jan 2018 in `sire_season.py:76`, `mm_ratings.py:133`, `closed_form.py:107` and `time_projection.py:117`. In copies no snapshot value changed. This is not enough alone: closed_form, time_projection and sire_season still move if the history starts later. So also refuse a start other than the model's `history_start` (the `predict_bfsp_today.py` default is 2020-01-01).
3. `public_r2.py:39,66`: "Non-Handicap" reads as a handicap (5% of runners). I have not tested this repair.
4. Add a test that removes later rows. The current tests only rewrite them, so they missed fault 1.

**5. Order of next steps**
1. Let iterations 137 and 138 finish; both were still running at about 15:45 UTC. Any push touching `model/**` starts the loop, so send the repairs, the test, the ledger line and `loop.json` in one push.
2. On GitHub, rebuild the seven blocks from the real database cut at a snapshot day, and compare with the full build. It must be identical, connection columns included. A difference stops everything.
3. Run iteration 139 (35 fits). Compare `gate_rob` with `gate_fxhm` of run 50990998426, cut before 28 Mar 2026.
4. If it passes, repeat the comparison with the miss memory on both sides.
5. Retrain all three members, then run `verify_model` on them together. The rx member may come near the 355-minute limit, so upload it before verifying.
6. Compare real 06:00 cards with the matrix, then shadow the served price for about four weeks.
7. Refit what sits on the old price: the all-weather correction, the miss-memory coefficients and the residual member. Then the owner decides.

If iteration 138 is adopted, test the two together before any retrain.



## Schedule strength and closed form

Leak: no. No leak found in schedule_strength.py or closed_form.py. For every one of the 44 output columns, own-race results and BSP, other races of the same day, and later days cannot reach a row in the training or scoring window (2021 on).

On a made-up 2.5-year history, changing all results and BSPs from day D onward moved nothing on or before D: the largest move was exactly 0.0, against a limit of 1e-9. The test can fail, because planted leaks were caught. Today's own BSP book never enters cf_x_*, cf_x_field or cf_x_field_l1.

**One later-data statistic, harmless here.** Rows before 1 Jan 2021 read market_rating's q and R, which are chosen on all races before 2021. This reaches the ss_ columns built on mr_field or mr_share. Training starts on 2021-01-01, scoring on 28 Dec 2024, and both arms carry market_rating.

**Card path.** attach_as_trained(card=) gave card rows bit-for-bit the training values, given the same field and the same history start.

**What feeds each column**
- **ss_cap_*, ss_sos_dec, ss_form_w, ss_formful_*, ss_met_unexp, ss_field_l1 (last-race half):** the horse's earlier race days only, through _ladder/_Days (pos >= 1) or asof_decayed_mean (strictly earlier days).
- **ss_sos_gap, ss_sos_z, ss_hp_sos:** the same record for today's rivals.
- **ss_field_l1 (today's half), ss_pyth_rating, ss_hp_mr:** mr_field and mr_share, which market_rating writes before it reads the day's prices. The scaling mean and sd come from strictly earlier days.
- **ss_pyth_trip, ss_pyth_going:** earlier finishing positions, plus today's trip and going from the row.
- **All cf_ ratings:** the last snapshot on or before the row's day, fitted on days strictly before that snapshot. A snapshot dated on the row's own day excludes that day.
- **cf_*_h_z, cf_*_field:** race means of those ratings.
- **cf_*_field_l1:** the previous race's field rating less today's.

The faults listed below are correctness or serving points, not explanations of the 0.0046 gain. A toy cannot show whether fields in the real results table (going, trip, sire, jockey) match what the card showed.

Faults:

- `model/blocks/market_rating.py _choose (FIT_UNTIL 2021-01-01), read by schedule_strength through mr_field and mr_share`: q and R are chosen on all races before 2021, so rows dated before 2021 read constants fitted on later seasons. Effect: Moves ss_sos_dec, ss_sos_gap, ss_sos_z, ss_field_l1, ss_pyth_rating, ss_hp_mr and ss_hp_sos on pre-2021 rows only (up to 0.5 on the toy). It cannot touch iteration 136: training starts 2021-01-01, scoring starts 28 Dec 2024, and market_rating is in both arms. Fix: None needed while training starts on or after 2021-01-01. Do not train or score these columns on earlier rows.
- `model/blocks/closed_form.py:90 and model/blocks/schedule_strength.py:85`: total_dst_bt is read with pd.to_numeric, not perf_figures.parse_beaten_lengths or the matrix's LB column. A finisher whose margin does not convert is treated as beaten 45 lengths (LIMIT x 3). Effect: A run beaten '1/2' reads c = 0.005 instead of 0.967. How many real rows this hits is unverified: the 15 commonest values in the phase 0 audit are plain decimals or blank, and the metric audit's 100% parse rate was for the other parser. Probably few or none. Fix: Use LB when present, else parse_beaten_lengths. Leave c as NaN when a finisher's margin is unknown. First count the finishers whose total_dst_bt parses one way and not the other.
- `model/blocks/closed_form.py:113-116`: The snapshot grid is anchored on the first day of whatever frame is passed in. Effect: A live history that starts on a different day from training shifts every snapshot, so cf_ values differ. On the toy, starting one race day later moved cf_x_h on 5,071 of 5,084 rows, by a mean of 0.0014 against a column sd of 0.81. The default --start-date in predict_bfsp_today.py is 2020-01-01, while the model's history_start is 2018-01-01. This is a train/serve difference, not a leak. Fix: Anchor the grid on a fixed calendar date (for example day number modulo SNAP_DAYS), or refuse to serve cf_ columns unless the history starts at the model's history_start.
- `model/blocks/closed_form.py cf_*_field, cf_*_h_z, cf_*_field_l1; model/blocks/schedule_strength.py ss_sos_gap, ss_sos_z, ss_field_l1, ss_pyth_rating, ss_hp_*`: Training's field is the runners with a BSP. A 06:00 card still holds later non-runners. Effect: Bit-for-bit card parity holds only for the same field. With non-runners on the card, the race-level columns differ from training, as they already do for the served mr_share and mr_field. The walk-forward gain may be a little better than the live gain. Fix: Read the gain on real 06:00 cards (a live parity query) before any serving decision, and rebuild after the non-runner update.
- `model/freshness_features.py _Days.per_block (how='first'), used by both blocks`: When a horse has two rows on one day, the reading passed to later days is whichever row comes first in the frame. Effect: ss_cap_l1, ss_cap_m3, ss_field_l1, ss_met_unexp, ss_formful_* and cf_*_field_l1 depend on row order for such horses. Without same-day repeats the order effect is at most 2e-14. Should be rare in real data (not counted). Not a leak. Fix: Take the block mean, or sort by race key inside build.
- `model/blocks/schedule_strength.py:97-101`: Field strength is standardised over flat and jumps together, although market_rating keeps two separate, unconnected pools. Effect: Strengths for flat and jumps races are not on one scale, so ss_sos_* and ss_field_l1 mix scales for a horse that has run in both. No effect on leakage. Fix: Key the as-of mean and sd by pool (flat or jumps) instead of the single key 'one'.
- `model/blocks/schedule_strength.py ss_hp_sos (last lines of build)`: The rank is taken among runners with a record, but the field size counts every row. Effect: In a field with several unraced horses the 'chance' is not consistent: ranked 1 of 3 known runners in a field of 10 is scored as 1 of 10. Small. Fix: Use the count of ranked runners, or rank unraced horses at the prior.

## MM ratings and time projection

Leak: no. No leak in mm_ratings.py or time_projection.py. Every one of the 23 output columns reads only days strictly before the row's own day. Its own race's result and BSP, another race that day and any later day cannot reach it. This was shown by reading the code and by rebuilding on a made-up 1,200-day history (a code check only). The card path gives the same values as training when the card's field equals the field that ran.

If the 0.0046 gain is a leak, it does not come from these two blocks. I did not look at the other five, and I did not explain the size of the gain.

**mm_ratings, what feeds each column**
- Snapshots fall every 30 days from the frame's first day. A row on day d reads the last snapshot on or before d. That fit uses days from snap-1095 to snap-1.
- mmr_h, mmr_h_w: finishing order of those races.
- mmr_tr, mmr_jk, mmr_sire: finishing order and BSP book share of those races.
- mmr_draw: the same, but only races where every runner has a valid stall, course and trip band. Today's third is floor(3 x (stall - 1) / number_of_runners), capped at 2, from the row's own stall and field size. No result enters it.
- mmr_share, mmr_lshare, mmr_z, mmr_field, mmr_conn, mmr_conn_z: arithmetic on those values over today's runners. The race enters only through who runs in it.

**time_projection, what feeds each column**
- tp_h, tp_h_n, tp_l1, tp_m3, tp_best, tp_l1_race, tp_l1_meet: runs from snap-540 to snap-1. Each run's figure uses its own day's times and earlier standards, all before the snapshot.
- tp_vs_tf: tp_h less a decayed mean of days strictly before the row's day.
- tp_z, tp_gap, tp_field: arithmetic within today's race.

**Whole-frame quantities**
- The first day in the frame sets the snapshot grid.
- Alphabetical name codes serve only as labels.
- No quantile, mean or constant is estimated over the frame inside these files.

Faults:

- `model/blocks/mm_ratings.py:153-162 with STAGES = 4 (lines 43, 67-75)`: The price fits use the BSP book share as the strength for 2nd, 3rd and 4th place as well as the win. BSP shares are winning chances, and carrying them to later places overstates short-priced runners. Effect: mmr_tr, mmr_jk, mmr_sire and mmr_conn are not cleanly 'beyond the price', as the docstring says. On made-up races with normally distributed performances and no trainer effect at all, the trainer strength correlated -0.65 with the yard's mean log book share using four stages, and -0.15 using the win only. The size on real data is not measured. It is a bias, not a leak. Fix: Fit the connections and the draw on the winner alone, or flatten the shares for stages 2 to 4 with an exponent fitted on earlier races.
- `model/blocks/mm_ratings.py:125`: The stall third divides by number_of_runners, which in the results is the field that ran, while stalls are numbered over the declared field. In a race with non-runners the thirds are cut too low, and stalls above the count all fall in the top third. Effect: mmr_draw is misread in training for races with non-runners. The 06:00 card divides by the declared field, so the same runner can get a different third live. In the made-up check with one non-runner a race, 13% of rows changed on the day with stalls. Fix: Take the third from the larger of the highest stall in the race and number_of_runners, or from the runner's rank among the stalls present, the same way in training and live.
- `model/blocks/mm_ratings.py:171-185 and model/blocks/time_projection.py:143-154`: The within-race columns are computed over the runners present: the final field in the matrix, the declared field on the 06:00 card. Effect: With a non-runner still on the card, mmr_share, mmr_lshare, mmr_z, mmr_field and mmr_conn_z differ from training on every row of that race. The tp_ columns did not move in the check because the added horse was unrated; a rated non-runner would move tp_z, tp_gap and tp_field. Other race-relative features work the same way, so the backtest is slightly kinder than the live card. No result is involved. Fix: No code change needed. Re-run the prices after non-runners, and do not credit the whole backtest gain to the 06:00 card.
- `model/blocks/mm_ratings.py:134 and model/blocks/time_projection.py:118`: The snapshot grid is anchored to the first day in the frame. Effect: A live history starting on another day than the training matrix gives different values: 93-100% of rows changed in every column with a start 7 days later. It is the same only if the live path loads from the training start. predict_bfsp_today.py defaults to 2020-01-01, while this run's matrix starts 2018-01-01. Fix: Anchor the snapshots to a fixed calendar day (for example, day number modulo 30), or refuse to serve when the live start differs from the recorded history_start.
- `model/blocks/mm_ratings.py:149-151`: A horse with no race in the window gets mmr_h = 0 and mmr_h_w = 0, unless its name sorts after the last name in the window, when both are NaN. The connections and draw fits use 0 in both cases. Effect: Inconsistent missing value for a handful of names; it did not occur among 1,184 such runners in the made-up frame. It depends on the alphabet, not on later data. Fix: Set mmr_h to NaN (or 0) for every horse whose weighted count is 0.
- `model/blocks/mm_ratings.py:21 (docstring) and 77-83`: mmr_h_w is described as the weighted number of races behind the horse. It is the weighted number of place choices it took part in, up to four a race. Effect: Wording only: the value is up to four times the number of races. Fix: Correct the docstring, or count races.
- `model/blocks/mm_ratings.py:118`: The 'every runner priced' check never fires, in the matrix or live, because unpriced runs are dropped before the block is built. Effect: A race with an unpriced runner enters the fits with shares taken over the remaining runners. About 0.1% of runs have no usable price (model/blocks/__init__.py docstring), so the effect is tiny. Fix: Compare the priced count with number_of_runners.
- `model/blocks/mm_ratings.py:122-126`: The draw cell is course x trip band x third, with no surface. Effect: Lingfield's turf and all-weather draws are pooled. In the test period that is 648 turf and 4,316 all-weather runners. Fix: Add the race code to the cell.
- `model/blocks/time_projection.py:28 (docstring) and 150-154`: tp_vs_tf is described as what projection changes. It also carries the shrinkage towards the mean, a different cap on the margin (a squash about 15 lengths, against 30 lbs), a different half-life (240 against 365 days) and up to 30 days of runs the level has not yet seen. Effect: The column mixes five things and moves with the last runs. It is safe on dates, because the plain mean reads strictly earlier days. Fix: Compute the plain mean on the same runs, weights, squash and shrinkage as the level, or change the description.
- `model/blocks/time_projection.py:129`: Runs are sorted by horse and day only, so two runs on one day are ordered by row position. Effect: tp_l1, tp_m3, tp_l1_race and tp_l1_meet depend on the row order for such horses only. There were 0 such horse-days among 141,867 real rows, so no effect in practice. Fix: Add race_time to the sort.

## Public R2, sire seasons, head to head

Leak: no. No result or BSP leak was found in public_r2, sire_season or head_to_head_x. All 30 output columns read only rows dated strictly before the row's day. No own-race result or BSP, other race of the same day, or later result reaches a row in the test folds, so these three blocks do not explain the 0.0046 through a leak.

There is one real coding error. ss2_trend_s and ss2_volume look up "last season" with a different numbering from the one the record is stored under, so they read an unrelated sire's season. Which wrong sire they read depends on which sire-seasons exist in the whole frame, later years included. The existence of later rows can therefore move these two columns on earlier dates, though later results cannot. The value read is always an earlier-day statistic of another sire, so it says nothing about the row's own outcome. The two columns are close to noise, and a card row's values do not match those in a matrix built later.

Column by column, 'earlier days' means day < the row's day:
- pr_all: decayed ln p and ln(1/field) of all earlier one-winner races. Clean, and so is the baseline.
- pr_track, pr_code, pr_hcap, pr_class, pr_month, pr_field, pr_tr, pr_jk, pr_sire, pr_sum: the same sums over earlier races of today's segment or name, less pr_all. Clean. pr_hcap files "Non-Handicap" races as handicaps.
- ss2_season: the row's day and the sire's first day in the data. Clean. A later row cannot lower that minimum.
- ss2_m, ss2_s: the sire's and the cohort's earlier runs, blended by K. K is one number for the whole frame, fitted on days before 1 Jan 2022. It can carry 2021 results into rows dated up to 31 Dec 2021, which are training rows only. The test folds start 28 Dec 2024.
- ss2_cohort_m, ss2_cohort_s: earlier runs of sires at the same season stage. Clean.
- ss2_trend_s, ss2_volume: miskeyed, as above.
- ss2_class, ss2_ds_class, ss2_opp, ss2_opp_share, ss2_class_vs_opp: earlier runs of the sire or damsire. Clean.
- hx_*: earlier meetings of the same directed pair, averaged over today's rivals. No leak, but the expectancy keeps a price tilt.

There are no periodic snapshots in these blocks. The only boundaries are the 365-day sire season, counted from the data's first day, and FIT_UNTIL. The sorted name codes from the whole frame are only labels, except in the miskeyed pair.

The card path gives a card row exactly the value a matrix built to that day would give, in all 30 columns. Against a matrix built on later data, only ss2_trend_s and ss2_volume differ.

Faults:

- `model/blocks/sire_season.py:78-80 (_key), used at :110 (sy) and :125-131 (prev_key)`: The record key (sire, this season) and the look-up key (sire, last season) are each passed through their own pd.factorize, so the same sire-season gets different numbers in the two. last_m, last_n and runs_then are read from another sire's season. Effect: ss2_trend_s and ss2_volume are not what they claim: 58 and 59 of 60 toy rows wrong, correlation with the repaired values 0.34 and -0.02. Which wrong key is read depends on sire-seasons that exist later in the frame, so the values change when later rows are added, and a card row's values differ from a matrix built later. It carries no result or BSP of the row's own or a later day. Fix: Use one coding for both, for example sire * 4096 + season with -1 where either is missing. On the toy this made all 30 columns identical with later days removed. Then refit, or drop the two columns. Add a test that removes later days (truncation), not only one that scrambles results.
- `model/blocks/public_r2.py:46 (_HCAP_RX) and :75`: The regex finds 'handicap' inside the results table's race type 'Non-Handicap', so conditions and pattern races are filed as handicaps. This is defect D19 of the 24 Dec review. The block does not call feature_fixes.says_handicap, so ASHCROFT_FEATURE_FIXES=1224 does not repair it either. Effect: 5.08% of the walk-forward runners (828 of 15,549 races) read the wrong segment in pr_hcap and pr_sum. The handicap segment's R2 reads 0.1339 instead of 0.1297. Those races' own figure is 0.1854. The learned race types and the fallback rule can both write 'Non-Handicap' on the card, so live probably makes the same error. Fix: Strip 'non.handicap' before the match, or use feature_fixes.says_handicap, and preferably give Non-Handicap its own segment.
- `model/blocks/head_to_head_x.py:84-85 (exp = p_i / (p_i + p_j))`: The expectancy treats the ratio of win prices as the chance of finishing ahead. On the real walk-forward runners it overstates the shorter-priced side by 0.02 to 0.11. Effect: The edge is not 'beyond the price'. Riders and yards who usually have the shorter-priced runner read negative by construction, so hx_jk, hx_tr and the _min columns partly restate the usual price level of the rider or yard. Not a leak. Fix: Subtract the finished-ahead rate of earlier days at that price ratio (asof_decayed_mean by step of log(p_i/p_j)), as model/blocks/_resid.py does for finishing position.
- `model/blocks/sire_season.py:111-121 (K chosen on day < FIT_UNTIL)`: One K for the whole frame is fitted on results to 31 Dec 2021 and applied to rows dated before then as well. Effect: 2021 training rows can read a constant fitted to their own and later 2021 results. An extreme toy change moved ss2_s by up to 0.14. No test fold is touched, since the first starts 28 Dec 2024. Fix: No change needed for the test-fold reading. For strictness, set FIT_UNTIL to the first training date (2021-01-01), or fit from 2022.
- `model/blocks/sire_season.py:89-90 (d0 is the frame's first day)`: Seasons and 'established' are counted from the first day of whatever frame is passed in, not from a fixed date. Effect: A live run from any history start other than the matrix's shifts the season boundaries. A toy history starting a year later changed ss2_season on 5 of 26 card rows. The predict-now workflow passes the model's own start, but the script's default is 2020-01-01 against the matrix's 2018-01-01. Fix: Fix the origin as a constant (2018-01-01), and refuse to serve when the frame starts later.
- `reports/research_ledger.jsonl:754-755 (public-r2-1112), the source of model/blocks/public_r2.py`: The block's segments were chosen after reading race results from 1 Jan 2022 to 31 Mar 2026, which covers all five test folds. Effect: Selection on the test period. Probably small, because the block recomputes every figure from earlier days, but the folds are not untouched evidence for this block. The query also read 28 to 31 Mar 2026, now inside the holdout. Fix: State it beside the result and confirm on days after the block was written (from 13 Nov 2026).

## The numbers

Leak: no. The gain is real, reproduces, and carries no signature of a leak that these files can show. It is smaller than it looks: about 0.0037 of the 0.0046 is ordering, and it is 0.0022 once inside the served blend.

(1) REPRODUCED with my own code. Error -0.0046 (race 90% -0.0050 to -0.0041; month 90% -0.0056 to -0.0038). Race cross-entropy x1000 -1.23 (-1.41 to -1.06). Brier skill +0.00058 (race +0.00012 to +0.00106; month +0.00024 to +0.00095). Concordance +0.00049, not resolved (-0.00037 to +0.00135). Better in 5 of 5 folds, 16 of 16 months, 61 of 65 weeks, every code, every price band and every field size. The gain is widest in non-handicaps (-0.0072 against -0.0032 in handicaps) and in horses with no earlier run in the file (-0.0069).

(2) NO LEAK SIGNATURE.
- Own result: our weight beside the BSP goes from +0.009 to +0.0135 (se 0.023); the paired rise is +0.004 (-0.005 to +0.013). A deliberate leak of the result, sized to give the same gain, pushes that weight to +0.28 (finishing position) or +1.03 (the win).
- Later prices of the same horse: slope of the shift on the next race's miss is -0.004 (-0.009 to +0.001), against +0.063 for the miss memory (the clean control) and +1.0 for a deliberate leak. The gain does not grow when the next run is soon (-0.0017 at 1-7 days, -0.0040 to -0.0054 at 8-120 days).
- Snapshot: the gain is flat over the 30-day cycle (-0.0008, -0.0023 to +0.0007, from day 0 to day 29). Nothing extra shows when the next run falls in the same cycle.

(3) NOT ONLY LEVEL OR CURVE. Putting the served member on the new arm's curve is worth 0.0005. With both arms re-levelled by price and field size, -0.0037 remains in sample and -0.0039 walk-forward. The cross-entropy gain is all ordering.

(4) FAR ABOVE REFIT NOISE. The refit differs by -0.0002, the placebo by +0.0001. A no-signal arm's single-fold sd is 0.0006.

(5) MONEY: small. At the 3% bar CLV is GBP104,600 against GBP100,707, so +GBP3,893 over 14 months (rate 8.00% against 7.91%). The three other test arms sit GBP318 to GBP1,461 below the served member. This is at the morning average price, for one member only, to win GBP250.

Why 0.034 is no contradiction: the gain removes 2.6% of the variance of the miss, equal to one predictor at r = 0.16 or 97 features working together. Features the model already holds are near zero against its own residual by construction.

Faults:

- `The headline -0.0046 (ledger iter136-unserved-blocks, compare_fxhm_rob.md)`: About 0.0009 of it is price level and curve: mean log(price/BSP) moves from -0.0881 to -0.0812. Only the main member was tested, not the served blend. Effect: The ordering gain is about 0.0037. In the three-member average, with one member swapped, it is 0.0022. That is still three times the 0.0007 bar. Fix: Quote 0.0037 net of level and 0.0022 in the blend. Fit the blocks in all three members with the gate, against gate_fxhm, as its own registration before any serving decision.
- `What these files cannot test`: The CSVs hold no trainer, jockey or sire, and no UK file here does. A leak of later prices or same-day results through a connection's rating has no direct numeric test. Only the horse's own later runs are tested. Effect: For the connection ratings (cf_*_tr, cf_*_jk, cf_*_sr, mmr_tr, mmr_jk, mmr_sire, hx_*, pr_tr, pr_jk, pr_sire, ss2_*) the no-leak verdict rests on reading the code, where every fit uses earlier days only, and on weak witnesses. Fix: In GitHub Actions, rebuild the seven blocks on a matrix cut at a snapshot day and compare the rows up to that day bit for bit with the full-history build. Also regress the shift on the trainer's other runners' next misses.
- `Seven blocks in one arm (97 features)`: There is no reading by block, so it is not known which block carries the gain or whether any is dead weight. Effect: Serving all seven adds build time and parity risk for parts that may add nothing. Fix: One leave-one-block-out run on the same five folds, judged against the placebo's spread. Keep only the blocks whose removal costs more than 0.0007.
- `Gain by the age of the fit (p4.txt, p7.txt)`: The gain falls from -0.0054 in a fold's first month to -0.0035 in its third. The difference is 0.0019 (0.0007 to 0.0030). The placebo and the miss memory show no such fall. Folds 0 and 4 drive it, so it is mixed with season (January against March). Effect: With a model refitted less often than every three months the gain could be smaller than quoted. Fix: Quote -0.0035 as the figure for an ageing fit, or test a monthly refit. It is not a leak signature: the snapshot cycle itself is flat.
- `The refit used as the noise measure (dev.parquet fxhm_stn against oos_fxhm_stn.csv)`: Fold 2 is identical to the last bit in both. The other folds differ by a mean absolute log price of about 0.061 on the same seed, probably only processor arithmetic. It is not an independent seed. Effect: The refit is a noise reading from four folds, not five. The conclusion does not change, because the placebo arm agrees (+0.0001). Fix: Use the placebo and in-running arms as the noise floor: single-fold sd 0.0006 over 15 arm-folds.
- `Brier skill, 'resolved better'`: It holds against this fit and against the placebo. Against the earlier fit of the same recipe it only just holds: +0.00044 (+0.00001 to +0.00091). Concordance is not resolved better than the served member. Effect: The Brier gain is weaker evidence than the error and the cross-entropy. Fix: Lead with the error and the race cross-entropy. Say that Brier skill is not worse and probably better.
- `CLV at the 3% bar: GBP104,600 against GBP100,707`: It is priced at the morning volume-weighted average, not a price on offer, with no ladder or GBP200 cap. The 90% intervals overlap (7.71 to 8.27 against 7.62 to 8.19) and no paired interval was made. About GBP2,800 of the GBP3,893 is extra turnover. Effect: It reads as about 4% more CLV, near GBP280 a month at GBP250 to win. By the error ratio it would be roughly half that with one member of the blend changed. Fix: Have scripts/clv_betfair.py print the paired difference between two arms with a race interval, then read it at the recorded 08:00 to 10:00 books with the live rule.
- `model/blocks/mm_ratings.py:149`: A horse is 'seen' when its alphabetical code is below the length of the fitted array. An unrated horse whose name sorts after the last one in the window reads NaN instead of 0, the prior. Effect: Judged negligible from the code: a handful of names at the end of the alphabet. Not measured. It is not a leak, but the value could differ between a training frame and a live card. Fix: Size the arrays to the full code range, as closed_form.solve does with its size argument.

## Serving

Leak: no. The seven blocks can be served, but not as they stand. One code fault must be fixed before the next fits, and all three members must be retrained.

**1. Does the live path build them as training did?** Yes for 95 of 97 features.
- They reach the live path through `blocks.used_by` and `attach_as_trained`. They need no engine flag, no change to `model/bfsp_features.py` (PRODUCTION_BLOCKS) and no live-code edit.
- On made-up frames (a check of the code, not evidence of value) a card with its results blanked and nothing after it gave the same values as a matrix built once past that day. That held on a snapshot day and between snapshots.
- That is also evidence against a frame-wide leak in those 95.
- The two that differ are `ss2_trend_s` and `ss2_volume` in `sire_season`. Their last-season lookup reads a different sire's season, and which sire depends on rows added later. Each morning they would differ from training.

**2. Snapshot dates.**
- They count from the frame's FIRST priced day, not its last. Research, training and the 03:00 job all start at 2018-01-01, so they line up today.
- A frame that starts elsewhere moves every snapshot. The default `--start-date` of `predict_bfsp_today.py` is 2020-01-01, which shifts them by 10 days.
- Fix the origin at 2018-01-01. If the matrix's first priced day is 1 Jan 2018 (not checked: no database here), no value changes.

**3. Late results and the card.**
- At 03:00 the results end two days back (`gap_days` 2 in the 22 and 23 Dec logs).
- Snapshot features then change only on the one day in 30 when a snapshot falls, plus four `closed_form` last-race features for horses that ran in the gap. On made-up data the snapshot-day change was mostly 0.00 to 0.04 sd, 0.12 at most.
- The as-of blocks lag as the served ones do.
- About a third of the 97 depend on who is in today's field, and 12 on the declared jockey. Later withdrawals and rider changes leave them stale, as with served features.
- Runs with no BSP are left out in both paths. The jumps stall is handled by `CARD_AS_TABLE=stall`, which every prediction job sets.

**4. Cost on 1.08 million rows.**

| block | CPU here | peak memory |
|---|---|---|
| public_r2 | 5 s | 0.5 GB |
| schedule_strength | 7 s | 1.0 GB |
| sire_season | 10 s | 0.8 GB |
| head_to_head_x | 24 s | 3.4 GB |
| time_projection | 54 s | 0.6 GB |
| closed_form | about 270 s (extrapolated) | about 1 GB (extrapolated) |
| mm_ratings | 455 s | 0.65 GB |

- That is about 14 minutes here. On GitHub's runners, read from memory traces, it is roughly 6 to 12 minutes.
- The 03:00 job goes from 35 to about 41-47 minutes and still ends by about 03:56, before 05:15.
- Memory grows by 0.84 GB for good, plus the 3.4 GB spike, on a runner already at its 16 GB limit and swapping. The 16 GB of swap should hold it.
- If only the snapshots the card reads are computed, the three slow blocks take about 42 s here, with identical values on a small made-up frame. A real card needs more snapshots than the made-up one.

**5. What the served price would gain.**
- I rebuilt the served gate from held files with the seven blocks in the MAIN member only. The gate improves by 0.0019 (90% 0.0018 to 0.0021), not 0.0046, and by 0.0002 or less at our ranks 1 to 3.
- The rx member sets those three ranks alone. So rx must be fitted first, and all three are needed.

**6. Iteration 139.** The config is written and accepted by the loop's own parser. The full JSON is under evidence.
- 40 fits: 15 for the three members, 20 for the four "which block carries it" arms, 5 for a 500-round placeholder base.
- About 115 to 120 job-hours; about 6 to 8 hours of wall clock at 24 at once, plus 30 minutes for the matrix.
- If time is short, the 15 member fits decide it: about 47 job-hours, about 5 hours of wall clock.
- `gate_fxhm` need not be refitted. Swapping in another run's refit of its main member moved it by only -0.00003.
- Iterations 137 and 138 were still holding runners at about 15:15 UTC.

**7. After a pass.**
- Retrain main, dml and rx with train-bfsp: start 2018-01-01, feature fixes 1130, the same arguments with the seven added to `--blocks`, and 12,000 / 12,000 / about 12,600 rounds (rx re-read from its folds).
- Run `verify_model` on the three together, then a `predict-now` dry run.
- Refit on `oos_gate_rob.csv` everything fitted on the old price: the all-weather correction and its memory version, the miss-memory coefficients and the residual member.
- rx training plus verification took about 295 of its 355 minutes last time. It would be about 325 to 335 with the blocks.

Faults:

- `model/blocks/sire_season.py, _key() as called for sy (line 95) and for prev_key (just before last_m, about line 113)`: Each _key call numbers its own set of (sire, season) pairs, so the code for a sire's last season is not the code the history was filed under. In a 4-sire example every sire but the first reads another sire's season. The numbering also shifts whenever a new pair appears anywhere in the frame, including later rows. Effect: ss2_trend_s and ss2_volume describe the wrong sire, and the live card gets different values from the training matrix. On made-up frames ss2_volume differed on about 35-45% of card rows. They read earlier days only, so no race sees its own result, but they are noise with a train/live gap. The effect on the price was not measured. Fix: Use one fixed numbering for both, for example code = sire * 4096 + season (no factorize). On made-up frames this made all 12 features equal on 5 of 5 days. Do it before iteration 139 and refit the main member. Add a test that builds each block on a frame cut at the day and on the full frame and requires the day's features to be equal.
- `model/blocks/mm_ratings.py:134, closed_form.py:109, time_projection.py:118 (range(d0 + SNAP_DAYS, ...)); sire_season.py:76-77 (d0, yr)`: Snapshot dates and sire seasons are counted from the frame's first priced day, not from a fixed date. Effect: No difference today, because research, training and the 03:00 job all start at 2018-01-01. Any frame starting elsewhere gives other values without a warning: the predict_bfsp_today.py --start-date default of 2020-01-01 (line 1292) shifts the snapshots by 10 days, and sire seasons restart. Fix: Count from a constant origin of 2018-01-01 in all four blocks. Values stay as they are if the matrix's first priced day is 1 Jan 2018 (check on the matrix). Also make the command-line default the model's own history_start.
- `model/blocks/mm_ratings.py and closed_form.py build loops (about 109 snapshots over the whole history, every build)`: Each morning refits every snapshot since 2018, although the card reads only the latest one, plus for closed_form the ones covering its horses' last races. Effect: All seven blocks add roughly 6 to 12 minutes on GitHub's runners to the 03:00, evening and dry-run jobs and to each training and verification. On slow runners like those of 13 Nov this could be three times as long. Fix: Let the live path pass the card's rows so that only the snapshots they read are computed. Checked equal on a small made-up frame, and about 42 s here at 1.08m rows. Keep a parity test beside it.
- `model/blocks/head_to_head_x.py build(); model/blocks/__init__.py:236 (np.full(len(df), np.nan))`: All runner pairs are held at once (3.4 GB peak at 1.08m rows), and served block features are stored in double precision on the whole history (0.84 GB for 97 columns). Effect: Extra swapping on a runner already at its memory limit: slower, and less margin if the swap step fails, since that step is allowed to fail. The 16 GB of swap should cover it. Fix: Work through the pairs by field size or in chunks, and store served block features in single precision, as the models were trained.
- `.github/workflows/train-bfsp.yml:97, timeout-minutes: 355`: Training the rx member and verifying it already took about 295 minutes. The seven blocks are built in both steps and the fit is slightly larger. Effect: Expect about 325 to 335 of 355 minutes. The same fit has varied by about 30% between runners, so a timeout is a real possibility. Fix: Upload the model before the verify step, or verify in a separate job on the three members together, which has to be done anyway.
- `reports/research_ledger.jsonl, iter136-unserved-blocks: reading 0.0046 as the served gain`: 0.0046 is the main member's own gain. In the served gate the main member has no weight at ranks 1 to 3, a quarter at ranks 4 to 7 and half beyond. Effect: With only the main member retrained, the served price improves by 0.0019 and by 0.0002 or less at ranks 1 to 3. The gate's gain with all three members is not known until rx and dml are fitted. Fix: Quote the gate's figure only after iteration 139. Fit rx first; it decides the shortest-priced runners.

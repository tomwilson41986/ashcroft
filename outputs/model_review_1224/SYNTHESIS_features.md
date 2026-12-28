# Feature review: what 1,335 features add up to (racing², 24 Dec 2026)

**The answer.** The features are sound at the core, over-repeated, and wrong in about 18 places that matter enough to name. Nobody found a feature that sees its own race's result. Repairing, shrinking and combining them is worth doing for correctness, but expect little on price: my estimate for everything below together is 0 to -0.002 of error, and I would plan on half. The horse, trainer, jockey and rival miss memory, which is not a feature, was worth -0.0072 on the live record (memory-layer-live-1224). Put that first and test every feature change on top of it.

- Error is the mean absolute log(price / BSP); the served price reads 0.3646 (iter135-fx-hrb-machine). Brackets are 90% intervals. A pass needs -0.0007.
- `rev/` is `rev/`. One row a feature, with its action: `rev/synthesis_f/feature_verdicts.csv` (1,335 rows, one each, checked). By family: `verdicts_by_family.csv`. Gain by defect: `defect_reach.csv`.
- "Mine" marks a figure or judgement of this synthesis (`build.py`, `reach.py`). The rest come from the 14 reviews and their sceptics.
- Gain is the share of split gain inside each member (main / dml / rx). It shows how much a member leans on a feature. It is in-sample and is not what a repair would earn.

## 1. The owner's questions

**Review every feature: calculation and data.** Done, from the code, for all 1,335.

| Verdict | Features | Gain main / dml / rx |
|---|---|---|
| Keep | 260 | 39.8% / 38.6% / 32.4% |
| Fix | 230 | 34.5% / 38.6% / 42.0% |
| Shrink | 86 | 4.5% / 3.1% / 3.5% |
| Combine | 128 | 4.4% / 3.2% / 3.4% |
| Watch | 87 | 5.8% / 8.0% / 8.3% |
| Drop | 544 | 11.0% / 8.6% / 10.4% |

The large "fix" share comes mostly from two places: the debutant join (4 features) and prize money (26). Only 21 features are priority 1; 1,068 are priority 3.

**Can we make features statistically more robust?** Yes for the jockey, trainer and pedigree records. They start from the wrong average. No for the horse's own form: more shrinkage does not help there (section 3).
- The signals themselves are steady. Of 1,260 features that vary inside a race, 1,168 keep one sign in all six years (mine).
- Little is left on the table one feature at a time. The largest leftover correlation is 0.034 and the median is 0.007 (mine). Used directly, that largest one (days since the last run) moved the price by 0.0000.

**Can we combine features?** Yes, and it is the best new idea in the features, but unproven. There are 1,335 columns but only 661 distinct groups at a correlation of 0.80. The composite block (section 5) sorts horses better than plain windows. Beside our own price its gain is small and not steady.

**Can the feature blocks be improved?** Six blocks have a clear repair: connections_rating, bookings, pedigree_bayes, kalman, hrb_machine and handicap_angles. Three more need a check first: debut, time_figure and draw (section 6).

**Any big blocks missing?**
- The missing piece was our own past misses. A tree cannot learn them, because they are not an input. The memory layer holds them, in place of a feature block. memory-as-served-1224 still has to confirm it as live would run it.
- Seven built blocks were registered on 13 Nov and never read. iter136-unserved-blocks is reading them now. Do not build more blocks before it reports.
- Thin form in maidens, novices and bumpers needs data we do not hold, point-to-point results first. Size of the gain: no data found.

## 2. Confirmed defects, ranked by the gain they touch

All were reproduced on toy frames or measured on real rows. Shares overlap, because one feature can have two faults. Lists of features: `defect_reach.csv`.

| # | Defect | n | Gain main / dml / rx |
|---|---|---|---|
| D1 | Debut join: two price scales in mixed races | 4 | 13.4 / 20.9 / 20.3 |
| D3 | A run not finished vanishes from lengths and figure windows | 99 | 9.5 / 14.1 / 15.6 |
| D2 | Prize money is raw pounds times position squared | 26 | 8.8 / 11.0 / 12.2 |
| D5 | Connections rating not centred | 10 | 1.9 / 2.9 / 3.1 |
| D4 | Time figure: pooled trips, clipped allowance, freak times | 30 | 3.5 / 1.3 / 1.5 |
| D6 | hca_wt_vs_mark reads weight for age as a penalty | 1 | 1.3 / 3.1 / 1.8 |
| D11 | Flat and jumps marks compared as one scale | 36 | 0.9 / 0.8 / 1.0 |
| D18 | Runs counted by row, wins by day; form_delta mixes units | 13 | 0.6 / 0.7 / 0.7 |
| D10 | Draw surface under-shrunk, worst in its finest cells | 10 | 0.6 / 0.5 / 0.7 |
| D8 | Shared price residual leans by code and by handicap | 34 | 0.5 / 0.5 / 0.5 |
| D7 | Weight after the claim in training, before it live | 8 | 0.6 / 0.3 / 0.3 |
| D12 | Class blank for Irish races, blind to Group and Listed | 12 | 0.3 / 0.3 / 0.3 |
| D14 | Kalman rating reads a pulled-up run as a par run | 7 | 0.3 / 0.3 / 0.3 |
| D9 | Pedigree levels: prior of 0, own runs inside, wrong debuts | 14 | 0.2 / 0.2 / 0.3 |
| D13 | Bookings: an unknown jockey reads above most others | 3 | 0.2 / 0.2 / 0.3 |
| D15 | "Surface" is the shape of the course, not turf or sand | 8 | 0.2 / 0.2 / 0.2 |
| D16 | A winning time of 0 reads as the fastest race ever run | 18 | 0.2 / 0.2 / 0.2 |
| D17 | Rail movement filled in training, blank on the live card | 9 | 0.1 / 0.1 / 0.2 |

**The exact fix for each**

- **D1** (`debut.py:98-105`). Unexposed horse: v = a + b x db_pred + c x unexposed share. Others: v = d x mr_lshare. Then db_x = log(runners x softmax v). Fit a to d per code on earlier folds. Warning: on a made-up check in the two cases closest to our data, this cut cross-entropy but made the absolute error worse by 0.003.
- **D2** (`custom_metrics.py:764`). A run's value = log prize less the usual log prize for its code and country over the last 365 days, plus the run's normalised pounds beaten. Add them, do not multiply. A non-finisher takes the D3 value. nb_m3_rel already holds much of this, so replace the old columns and do not add. Prize today on its own scale replaces RACE_WPMRF, which is prize times field size.
- **D3** (`form_windows.py:107-125`, `nbl_rating.py:60-65,140`). Pulled up, refused, ran out or carried out: the average figure of horses finishing 80-90% down the field in that code, fitted before 2023. Fell, unseated or brought down: leave missing. Read the comment phrases on non-finishers only, as `rev/unserved/nonfinisher_fix.patch` does. Jumps only: about nothing on the Flat. fv_nfp0 and hm_nonfin_l5 already tell the trees most of it.
- **D4** (`time_figure.py:81,88,102`). Standard by course, half-furlong trip and code. Take the day's allowance from unclipped deviations. Hold a race figure within 45 lb of its usual level.
- **D5** (`connections_rating.py:141-152`). Market half: take off the average residual for the horse's number of past prices and code before the filter. Figure half: take off the average for rated runs, age and code. Start a new name at the average of names with under 50 runs.
- **D6** (`handicap_angles.py:92-106`). Take the usual (weight - mark) within race and age group. Then split it: a penalty when the horse is not on the lowest weight, out of the handicap when it is. A lone age group has no safe reference yet, so leave it missing. Count mixed-age handicaps first.
- **D7** (`custom_metrics.py:1448`; also `expected_time.py:124`, whose 8 features hold 3.1% of main gain but use weight as one input among many). Table rows: pounds + claim. Card rows: as printed. This is the FA-02 rule, already in two blocks. The one live test of the opposite repair read +0.0010 (se 0.0011, card-weight-check-1111), so no loss has been shown.
- **D8** (`_resid.py:41-42`). Key the expected position on price step x code x handicap. As served, chases read -0.038 and all-weather non-handicaps +0.047. With the full key every cell is within 0.001 of zero.
- **D9** (`pedigree_bayes.py:136-186`). Centre the residual by run count and code, take the horse's own runs out of every relation, and define a debut as career_runs = 0.
- **D10, D17** (`draw_metrics.py:82-85`). Swap the draw columns for the eight tuned draw-curve columns (dc_). Drop the rail columns until the live card carries rail, and the two non-runner counts, which use withdrawals made after 06:00. In a past linear read the tuned curves beat the served set but the two together beat both, so the swap may give a little up.
- **D11, D14** (`hrb_machine.py:243`, `handicap_angles.py:123-142`, `placement.py:107`, `form_windows.py:211`, `future_form.py:99`, `kalman.py:97`). Compare marks and figures only within Flat and all-weather, or within jumps. Kalman: a pulled-up run is the mark less 20 lb, a fall is missing, and unrated horses stay out of the starting median. Only 2.6% of runners switched pool, so the reach is small.
- **D12** (`hrb_machine.py:89-97`). Read the level from major + race name + class. An Irish race without a grade takes the usual level of British races in its prize band.
- **D13** (`bookings.py:60,85`). Shrink to the average of riders or yards at the same experience, not to 0.
- **D15.** Do not rebuild. hm_h_plc_code and ex_runs_code already hold form by race code.
- **D16** (`custom_metrics.py:1720`). Read a time of 0 as missing. Withhold the RSR family when pruning goes further.
- **D18** (`custom_metrics.py:904,1948,2070`). Count runs on earlier days only. form_delta = (wins - runs x own long rate) / (runs + 40).

## 3. Shrinkage

A rate that needs shrinking has a flatter slope where runs are few. For the median feature the slope for the least-used jockeys is 0.96 of the slope for the busiest (mine, 861 features). These fall well below:

| Rate | Few / many | Fix |
|---|---|---|
| bk_jk_upgrade, bk_jk_mkt | -0.13, 0.26 | D13. The clearest case |
| jockey_track_win_rate, hm_jk_trk | 0.41, 0.42 | Shrink to the jockey's two-year rate |
| preracejockeycareerWIV, WAX | 0.56, 0.58 | Prior of 1 (WIV) or 0 (WAX); weight fitted on earlier data, about 60 rides to start |
| hm_jk_w2y, cr_jk_m | 0.57, 0.57 | Field-expected rate; D5 |
| bk_tr_mkt (by yard) | 0.64 | D13 |
| trainer_track_win_rate, hm_tr_trk (by yard) | 0.69, 0.71 | Shrink to the yard's two-year rate |

- Part of this is who small riders ride for. cw_jk_nfp_car, whose prior is right, still reads 0.83.
- Also under-shrunk: thin trainer-jockey pairs, sire on this going or trip (pulled to all horses, not to the sire), the finest draw cells, and the exposure gain cells, where one run can set a cell.
- Replace the raw rate, never add beside it. Shrunk copies added twice gained nothing resolved (iter38, iter54).
- **Do not shrink the horse's own form to the overall average.** Its slope is steeper, not flatter, where runs are few. A pull toward the yard does help, and fv_nfp_s3 and fv_nfp0_s3 already serve it.

## 4. What to drop

- **Withhold 172 now, as a test.** 102 copies, 9 cuts of a kept column and 72 with no gain and no signal make 183. The name of 11 of them starts a kept name, and training drops by prefix, so they wait for an exact-name list in `train_bfsp.py`. The 172 hold 4.7% / 3.5% / 3.4% of gain, which should pass to their named twins. Every twin survives (checked).
- **Leave the other 364 "drop" features in for now.** A small model pruned past the copies read +0.0007 worse on two seeds and +0.0003 (not resolved) on three fresh ones.
- **This buys tidiness, not accuracy.** The served members use extra_trees, where a copy is a second chance at a cut. In a stand-in model, doubling 21 windows cut the error by 0.0018 with extra_trees and by nothing without.
- Keep building withheld columns that other blocks read. `serve_check.py` found no kept feature changed on a synthetic card.
- Where reviews dropped both of a pair, the kept one is in the `twin_kept` column: hm_or_chg_lr, it_class_change, hm_claim, horse_track_nfp, LR_ORR2, days_since_lr_num.

## 5. What to combine

1. **One composite block** (`rev/cross_combine/composite.py`, 17 features, 11 tests pass). It builds one shrunk, recency-weighted level from five measures. To that it adds recent news on form, trip, going, course, connections and freshness, then one fitted sum.
   - It reads 0.642 with the BSP share, against 0.621 for a ridge on 21 plain windows.
   - Beside our price: a stand-in tree gave -0.0016, but seeds move that by up to 0.002. A straight line gave -0.0002, not resolved.
   - The connections part and real pounds beaten have not been tested. It was revised while looking at these rows.
2. **Here against elsewhere** (course, trip, going): recent form here less recent form elsewhere. -0.0005 alone and -0.0002 on top of a horse miss memory. It is inside the composite, and iter136's fxhm_cond arm is close to it. No separate test.
3. **26 gear and equipment columns to about six.** Keep gr_sev, gr_sev_change, headgear_change and it_ft_headgear. Add one first-time severity and one yard record net of the yard's other runners. A tidy-up only.
4. **Not now:** one first-stage model for improvement and expected time; one nested sire record. Both are clean-ups with no measured gain.

## 6. Which blocks to improve

| Block | Do | Worth (my judgement) |
|---|---|---|
| connections_rating, bookings, pedigree_bayes, placement, gear, `_resid.py` | D5, D8, D9, D13; yard move records net of runners not making the move | 0 to -0.0007 together |
| form windows, nbl_rating, hrb_machine, handicap_angles, kalman, future_form | D3, D6, D7, D11, D12, D14 | 0 to -0.0007 together, mostly jumps and code switchers |
| Prize windows | D2 | 0 to -0.0007 |
| debut | D1 | Unknown. May help cross-entropy and hurt error |
| time_figure and the blocks that read it | D4 | 0 to -0.0005 |
| Draw | Swap about 60 columns for 8 | 0. Simpler, less live mismatch |
| exposure | Shrink the gain cells, use runs in the code | About 0 |
| sectionals | Fill 30 Jun 2025 to 17 Apr 2026 from the backend's own runs (At The Races courses only) | Flat and all-weather only: -0.0012 with fresh data against -0.0006 without (iter113) |
| Pace and style | Nothing. Real parser faults, but every rebuild read nil (iter35, iter54, iter134) | 0 |

These are not additive. For scale, on this same window the seven fixes of 30 Nov were worth -0.0009 together (feature-fixes-1130), hrb_machine's 73 features -0.0016 (iter135), and a correct repair of 20 rating features made it 0.0004 worse (iter133).

## 7. What is fine

- The market rating: features read before the day's prices enter, thin horses handled, 13.3% of main gain on mr_share.
- nb_m3_rel and nb_best5_rel, the connection windows, the travel block, the market-view windows and most intent flags.
- Collateral form. Its repeated lines are untidy, but correcting them moved nothing.
- Sectional formulas. Coverage is the limit, not the arithmetic.
- Future form's shrinkage constant. The right value differs by code, and neither moves the price.
- Ratings of 0 for unrated horses: a real fault, repaired and tested, no gain. Leave it.
- Tree settings. Looser trees left the same signal behind.

## 8. What was refuted: do not build

1. A plain difference from the race average, or a softer z-score. Beside our price it is worth -0.0002 (two findings).
2. Shrinking the horse's course, going and trip rates. The raw rates with their counts read better (two findings).
3. Centring the market surprise. It only puts the rating back in.
4. Fading layoff form toward average.
5. Shrinking the campaign-cycle record. The slope was read the wrong way round.
6. "Last figure less career mean" as a defect. It is already a shrunk reading.
7. The leader's margin on time figures. Already tested and retired (iter44).
8. Reading iteration 123's old files. They have gone; iter136 refits those blocks.

Also closed: a price correction for days off, code switches, last-run facts or field size, and more variants of the rivals' later form. The memory holds most of the rivals' signal: the correlation left falls from -0.042 to -0.005.

## 9. What to test, in order

Rules for all: the served recipe, the miss memory on both arms beside the registered reading, Flat and jumps apart, one ledger line before each run. Only iter136 and residual-member-1224 are registered. iter137 and left-over-ridge-1224 are drafted. The other names are mine and not yet in the ledger.

| # | Test | Reading | Likely worth |
|---|---|---|---|
| 0 | **iter136-unserved-blocks** and **residual-member-1224**. Running or queued. Read them first | As registered | Most arms should be expected to fail |
| 1 | **feature-counts-1224**, one read-only query: joint licences, dams sharing a name, race names of Irish and Class 1 races, 3-year-olds in mixed handicaps, rail on 30 stored cards, zero times | Descriptive. It decides which parts of tests 3 and 4 are worth building | No price gain |
| 2 | **iter137-prune-composite** (`rev/cross_combine/loop_iter137.json`) | Drop arm: interval inside +/-0.0007. Composite: -0.0007, interval below zero, better than iter136's placebo | Drop 0. Composite 0 to -0.001 |
| 3 | **iter138-fixes-1224**: arm A people, arm B horse, and both, behind a new switch like 1130 | -0.0007, interval below zero, Brier skill and concordance not resolved worse. Inside the bar with no harm: adopt for correctness only at the owner's word | 0 to -0.001 for both |
| 4 | **iter139-prize-scale**: D2 in, old prize columns withheld | Same bar | 0 to -0.0007 |
| 5 | **debut-join-query-1224**: old join against fitted join, mixed races | Go to an arm only if the error AND the cross-entropy of db_x improve | Unknown |
| 6 | **figure-v2-query-1224**: tf_w5 and et_pred, old against new, on pounds beaten | Go to an arm only if the correlation rises, interval above zero | 0 to -0.0005 |
| 7 | **iter140-draw-swap** | Equivalence, inside +/-0.0007 | 0 |
| 8 | **iter141-sectionals-gap**: check that the two sources agree, then `SECTIONALS_DB=1` in all members | Same bar | 0 to -0.0005, Flat only |
| 9 | **left-over-ridge-1224**, only if residual-member-1224 passes or is unclear | As drafted | Expected to fail on error |

- **Score features on race-centred pounds beaten first,** old against new, before any fit. It is cheap and stops weak ideas early.
- **D7 needs its own check.** The backtest cannot show it. Rebuild the columns from stored 06:00 cards and from the results table: they should agree.
- **Set `replicate_base` to true in iter137.** An earlier slow recipe moved by 0.0007 on a refit alone (iter87), the same size as the pass bar and the equivalence margin. One seed cannot settle a drop arm.
- **A pass is only on the main member.** It then needs all three members and the gate.

## 10. How far to trust small gains

- This window has been used for about 135 iterations. Cut any gain under 0.001 by at least half.
- A true gain of 0.0005 passes the bar only 19-33% of the time (iter136-unserved-blocks). That is why the repairs are bundled, not tested one by one.
- 0.001 of error will not show in pounds. The horse-only memory cut the live error by 0.0044 and the money was not resolved: +GBP3.32 a day (-5.59 to +12.02) (miss-memory-live-1224). The closing model gives our price a weight of about 0.26.
- So do the repairs because the numbers should mean what they say and match live. Do not do them expecting profit.

## 11. Not checked

- No repair was fitted on the real matrix. Every worth figure above is a judgement or a local reading.
- The local file has no margins, prizes, times, weights, trainers or jockeys, so most horse checks used finishing position, on histories from 28 Dec 2024.
- How often joint licences, shared dam names and zero times occur. The two-licence check is on 5-14 Feb 2026 only (4.7% of runners).
- Whether each fault also appears in the stored live cards, beyond the weight and the rail.
- I joined, sized and ranked the reviews. I re-read the code behind D1, D2, D7, D8, D10 and D12, and relied on the reviewers and sceptics for the rest.

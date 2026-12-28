# racing² - US racing review, 17 December 2026

Sources are tagged in square brackets. S = /tmp/claude-0/-home-user/3d063627-0bac-550c-ab87-77e8b412a4c1/scratchpad. R = S/us_review_1217.
[LEDGER] = S/wt/ashcroft-main/reports/research_ledger.jsonl (tag named beside it). [PB] = R/picks_bettor (cuts.txt, exec.txt, extra.txt). [SR] = R/staking_risk (picks_out.txt, tourney_out.txt, kelly_out.txt, replay_out.txt). [TS] = R/tom_strategies (a1.py to a5.py). [TM] = R/tom_model (calib.py, picks.py). [TY] = R/tourneys (a1.py to a7.py, a2.out to a4.out). [MK] = R/markets (agg.py, liq.py, exotics.py, wps.py). [SK1] = R/skeptic1, [SK2] = R/skeptic2 (the skeptics' re-runs).
Everything computed on local files is in-sample and descriptive. Nothing here was registered, dispatched or bet.

## 1. The answer in five lines

1. Profitability: we found no edge in anything we run, and no filter, stake shape or bet type on the local data turns a loss into a gain. The gain available today is cost avoided. Two untested ideas have room: making prices in the last 5 minutes, and a small second stage on the Tom model.
2. Variance: yes, and cheaply. Keeping the $175 contests on paper takes Entry 2's daily sd from $485.94 to $47.42 [SR tourney_out.txt]. The picks carry a daily sd of about GBP25 on GBP2 stakes [SR picks_out.txt] for no information a paper record would not give.
3. Real-money betting should not continue as is. The picks lost 146.50 on 653 settled bets [SK2 p.py], every owner limit is null, and the registered stop rule cannot fire [S/wt/ashcroft-main/desk/strategies/horse_racing/horse-us-picks.json]. We recommend paper at the BSP, or GBP2 with limits set. That switch is the owner's.
4. The Tom US Model copies the BSP and adds nothing beside it (gain -0.000088 a race, 90% -0.000245 to +0.000067) [LEDGER us-tom-model-1209]. Its two early-price results do not survive at prices we could take [TS a1.py]. Kelly gives a stake of zero for every strategy today [SR kelly_out.txt].
5. Most of the model questions (per-feature importance, per-fold scores, block read) need a run inside GitHub Actions on the S3 history. We list each run in section 9.

## 2. Where we stand

| Strategy | Bets or contests | Net | ROI with interval | Verdict |
|---|---|---|---|---|
| Picks bettor, prices taken | 653 settled, 12 days, 3-16 Dec | GBP -146.50 | -11.2% (95% -25.6 to +4.2) [PB cuts.txt] | No edge shown. 152 winners v 159.7 implied by the BSP, z -0.74 [PB extra.txt] |
| Picks bettor, at BSP | 653 | GBP -138.70 | -10.6% (90% -22.4 to +1.5) [SR picks_out.txt] | Same |
| Picks bettor, best back at T-2 | 651 | GBP -107.84 | -8.3% (95% -22.7 to +7.3) [PB cuts.txt] | Same |
| Tom model beside the BSP | history, out of sample | no data found | Benter coef -0.036 (se 0.009) [LEDGER us-tom-model-1209] | Adds nothing to the BSP |
| Tom t_60_lay_t30, backtest at last traded price | 2,356 | no data found | +16.4% (90% 11.0 to 22.1), DSR 0.954 [LEDGER us-tom-earlyprice-1209] | Not a price we could take |
| Same rule, live paper at best offer | 9 lays, 8 settled | GBP -102.14, liability 1,670.60 | no interval, 8 bets [S/tom1216/f/tom_paper_summary.json] | Failing. Replays: liability 42.30 at the print v 994.08 at the best lay on 20 lays [TS a1.py] |
| Tom t_15_back_t50, backtest | no data found | no data found | +7.5% (90% 3.4 to 11.9), DSR 0.443 [LEDGER us-tom-earlyprice-2-1210] | Failed its gate |
| Same rule, replays 11-14 Dec at best offer | 122 settled | GBP -22.98 [SR replay_out.txt] | CLV -23.9% (90% -29.2 to -18.7) [TS a1.py] | Failing. 17 of 126 had GBP2 on offer |
| HRN + Cramer model, as a contest line | 22 contests, 3 days | no data found | -90%, top 3 in 4 of 22 [TY a4.out] | No edge shown. As a betting model: no data found, no reviewer covered it |
| Tourneys, Entry 2, all contests | 129 contests, 15 days, 25 Nov-16 Dec | $ -993.20 on $4,909 fees | -20.2% (90% -73 to +50) [SR tourney_out.txt] | No skill shown. One $1,715 prize is 43.8% of its prizes |
| Tourneys, Entry 2, fees of $12 or less | 107 | $ -527.28 | -49.8% (90% -77.8 to -18.5) [SR tourney_out.txt] | Below the -13% an average entry expects |
| Tourneys, Entry 2, $175 | 22 | $ -465.92 | -12.1% (90% -75 to +79) [SR tourney_out.txt] | No evidence either way |
| Tourneys, Entry 1 | 129 | $ -3,264.88 | -66.5% (90% -92.5 to -38) [SR tourney_out.txt] | Interval wholly below zero |
| Tourneys, model line | 129 | $ -3,824.72 | -77.9% [SR tourney_out.txt] | Worst line |

The brief quotes 652 bets and -148.50. The local files give 653 and -146.50, reproduced three times [PB, SR, SK2 p.py]. The GBP2.00 and one-bet gap is not reconciled. Tourney ROI is "as our only entry". Which entries were paid for: no data found.

## 3. Ranked actions

| # | Action | Goal | Evidence | Needs | Effort | Confidence |
|---|---|---|---|---|---|---|
| 1 | Move the picks to paper at the BSP, or keep GBP2 with limits set | both | 653 bets, BSP ROI 90% interval -22.4 to +1.5; a 5% edge needs about 10,500 bets [SR picks_out.txt] | Owner decision | small | high |
| 2 | Fill the four owner limits and programme.stage | variance | All null, MAX_DAY_STAKE None; stop rule cannot fire [horse-us-picks.json, us/bettor.py line 67] | Owner's figures | small | high |
| 3 | Hold tourneys to tourney_selection_1215; $175 stays on paper | variance | $175 is 99.1% of Entry 2's variance [SR tourney_out.txt] | Owner decision | small | high |
| 4 | No promotion of either Tom early-price rule; let the paper reads end | both | Lay liability 24x the backtest's at the offer; backs CLV -23.9% at the offer [TS a1.py] | Nothing | small | high |
| 5 | Reconcile picks marked "bet" against bets placed; explain 10 and 12 Dec | integrity | 549 planned v 330 in review files (60%) [SK2] | One reads-only Actions run | small | high |
| 6 | Tom model integrity run: per-fold scores, NaN share per feature, the unread block read, clash count | integrity | US_Data ended 16 Jul 2026; us-blocks-batch2-1208 has no result line [LEDGER] | Dispatch (owner go-ahead) | medium | high |
| 7 | Renormalise forecasts over active runners, as a second paper line | variance | Non-runners hold a mean 9.4% of p_tom_blind a race, 343 races [SK1 x4.py] | New tag, small code change | small | high |
| 8 | Register one maker test on the recorded tape, picks arm and all-runner arm | profit | Median spread 6.7% at T-5, 4.9% at T-2 v 2% commission [TS a3.py]; fill data: no data found | Registration, tape replay module | large | low |
| 9 | Register p_tom_plus (morning line, speed, picks rank beside p_tom_blind) | profit | Morning line beat Tom by 0.068 nats on 339 races, but -0.020 (90% -0.073 to +0.033) without 11 Dec [SK1 x2.py] | Registration, one fit run | medium | low |
| 10 | Tourney paper lines: points-per-race, long line, chalk line, rules fixed at lock | profit | Best of 13 rules in sample; every interval spans zero [TY a2.out] | Three registrations, no fees | small | low |
| 11 | Check Betfair's minimum stake and the Australian commission rate | both | Repo records GBP2 [trading/config.py line 28]; AU tests assumed 2% [au/lay_test.py line 23] | Two read-only checks | small | high |
| 12 | Close in-running back-to-lay, exotics with the picks, dutching and US place | variance | b2l worse than back-only in every band, 4,003 runners [MK agg.py]; exacta box -24.9% [MK exotics.py]; 0 PLACE markets on 12 days | Owner's word to close us-b2l-stream-1203 | small | high |

**1. Picks to paper.** We have 152 winners against 159.7 implied by the BSP and a CLV of -3.62% (95% -5.31 to -1.89) on all 653 [PB cuts.txt, extra.txt]. No subset has a CLV interval above zero. A GBP2 stake does not move the BSP, so a paper record at the BSP is the live record. Both registered reads (us-picks-programme-rule, us-sp-vs-take-1205) run on paper ledgers [SK2]. If the picks are fair the saving is only commission, GBP14.17 over 12 days [SR picks_out.txt]. The larger gain is that nothing gets sized up on a strategy whose interval is centred below zero.

**2. Limits.** max_market_worst_case, max_day_loss, funds_floor and max_book_age_s are null, and programme.stage is null, so the 30-day clock of us-picks-programme-rule has not started [horse-us-picks.json, LEDGER]. Suggested values, the owner's to change: GBP4 a market, GBP120 a day (GBP240 for the full card), a floor at the bank less a GBP300 research budget, 30 seconds book age. A GBP120 day cap refuses bets after 60 in a day, and three such days in ten send the picks to paper under the registered rule. The owner should choose the number knowing that. The bank: no data found.

**3. Tourneys.** Entry 2's daily net sd is $508.43 at $175 and $47.42 at fees of $12 or less. Its worst day falls from -$525.58 to -$90.46 [SR tourney_out.txt]. Seeing a 10% edge at $175 takes about 1,421 contests and we have 22 [TY a5.py]. This is what the registered rule already says. The action is to hold to it and not step up on the 15 Dec prize.

**4. Tom early-price rules.** On the 11-14 Dec replays the T-15 backs make +28.10 at the last traded price and -21.20 at the best back on 126 bets. The model expected 14.8 winners, the BSP 6.64, and 7 won [TS a1.py, a5.py]. The T-60 lay fired on prints such as 1.21 beside a best lay of 11.0, and the live paper trade lost 109 on one lay at 110 [TS a1.py, tom_paper_summary.json]. These prices are already under 5 minutes old [us/tom_early.py line 32]. The offer side is empty, which is the mechanism. The backtest edge decays from +12.0% at T-60 to -7.9% at T-2 on the same forecast [LEDGER us-tom-earlyprice-1209 by_mark].

**5. Reconciliation.** On 10 Dec 121 picks were marked "bet" and 2 appear in the review file. 12 Dec has 177 planned and no local file [SK2]. The gap may be a tape or join gap and not unplaced bets. Only the S3 ledgers settle it. Every picks figure in this report rests on whether the bet sample is a selected sample.

## 4. Model

### Tom US Model - feature notes (only where we have a fix or a risk)

- ud_ block (10 columns): NaN on every day after 2026-07-17 [us/blocks_usdata.py line 35]. Refresh US_Data, or drop the block and refit under a new tag.
- intent block: layoff, second-up and debut are empty after US_Data's end [us/blocks/intent.py lines 39-41, 71-73]. Take the debut flag and days since last run from the HRN card where held.
- connections block: owner columns go NaN when US_Data is over 7 days stale. Trainer and jockey windows need hrn_trainer, held from 18 Nov only [us/blocks/connections.py].
- pedigree block: records stopped growing in July [us/blocks/pedigree.py].
- speed block (sp_): near-NaN in every training month, filled on live days [LEDGER us-blocks-batch2-1208 preregistration]. The model has not learned what these columns mean. Move them to the second stage.
- field and the 20 r_ and c_ columns: built over runners with a BSP in training and over the catalogue live [us/blocks/fresh_post.py lines 31-32]. Replace with fp_field and build both over the declared field.
- h_last_lp, h_mean3/5/10_lp, h_best5_lp, h_wmean3_lp, h_trend_lp: raw log BSP chances with no adjustment for the strength of the field [au/features.py]. A point-in-time market rating is the proposed fix. Hypothesis: nothing was run, and the expected size is no data found.
- h_wr: prior weight of one run, (wins + 0.1)/(runs + 1) [au/features.py line 100]. Shrink at k=5 as the blocks do.
- h_ae_all, h_ae5: unshrunk sums that grow with runs. Divide by expected wins.
- h_track_wins, h_dist_wins: raw counts. Shrink.
- h_n, first_starter, h_days: count Betfair-priced runs only, so a horse with runs at tracks Betfair did not cover reads as a first starter.
- track_code, family_code, last_family_code: alphabetical integer codes [au/features.py lines 124-126]. Whether they reach the US fit is unverified: line 152 drops them from one feature list [SK1].
- Same-day name clash: split_clashes is left False [us/tom_model.py lines 653, 686; us/leakcheck.py line 117]. The later of two same-name rows reads the earlier row's BSP and result. Count on the US table: no data found.
- Ensemble weights: 0.904 on the BSP-trained member, 8.6e-14 on the winner-trained member [LEDGER us-tom-model-1209]. The fit rewards copying the BSP and nothing else.
- Combo stage (p_combo): fitted on 20 races of one day with ridge 50, coefs 1.004 and 0.053 [LEDGER us-tom-model-1209]. It is p_tom_blind in effect, so us-compare-hc-tom-1209's combo pair is close to null by construction.
- Calibration: isotonic then renormalised within the race [us/tom_model.py lines 282-286]. It is worse on two ledger metrics by under 0.2% and better on the third by 0.5% [SK1]. Not shown to hurt. Low priority.
- Importances, ablations and NaN shares for the 58 M0 and 68 block columns: no data found locally. No column was assessed one at a time. That needs the S3 run.

### New features to build

- p_tom_plus (hypothesis): a ridge conditional logit of 5 to 7 parameters on log p_tom_blind, HRN morning line, last-speed z, Power Picks rank, Cramer PSR rank and post bias, refitted weekly on forward days. On 339 races, 11-16 Dec, morning line plus Tom plus speed scored 1.8864 against Tom's 1.9927 in sample, and 1.9378 against 1.9723 held out on 161 races [TM calib.py, SK1 x3.py]. The gap is mostly one day: without 11 Dec the morning line leads Tom by 0.020 (90% -0.073 to +0.033) [SK1 x2.py]. It would still sit about 0.3 nats from the BSP's 1.5854 [LEDGER], so it is a better BSP forecast and nothing to bet at the BSP.
- Active-runner renormalisation and the removed share of probability per race, at each mark (see action 7).
- A feature-coverage table in the nightly forecast JSON: NaN share per feature tonight against training.
- Market rating for horse, trainer and jockey (hypothesis, above).
- Drift from early price to BSP (hypothesis, not yet worth building): the local regression is mechanical. A constant price of 4.0 gives R2 0.76 at T-60 against 0.90 for Tom plus morning line, and against the best back R2 falls to 0.06 at T-30 and 0.05 at T-15 [SK1 x7.py]. Size it only after a test at the offer.
- Not tried by any reviewer: HRN trainer, jockey and post columns in feed_db entries, pace, and the effect of late scratches on the remaining field.

### Quant methods to apply

- Report every model metric by fold, with 2026-07..12 split at 17 Jul. Pooled scores hide the stale period.
- Choose rounds and num_leaves on inner folds. Rounds are fixed at 400 and inner_months is 0 [us/tom_model.py lines 103, 341].
- Refit cadence: monthly refits kept the gain on greyhounds where a single fit decayed from 0.000648 to 0.000034 [LEDGER greyhound-refit-cadence-1207]. US effect: no data found.
- Judge price-timing rules on CLV at the executable price. In the backtest a BSP hedge cut the interval from 11.0 points to 2.7 [LEDGER us-tom-earlyprice-1209]. That is measured at prints we could not take, and a hedge locks in a negative CLV as surely as a positive one.
- Trial budget: 415 trials are counted and the one pass cleared 0.95 by 0.004 [LEDGER us-tom-earlyprice-2-1210]. Each new rule raises the bar. Prefer diagnostics with no trial, and state a power calculation in each registration.
- Purged or combinatorial cross-validation and probability of backtest overfitting: not assessed by any reviewer.

## 5. Strategies, bet types and execution to test next

In order. Items A to C cost no trial.

| Order | Test | Rule | Data | Pass rule |
|---|---|---|---|---|
| A | Registered reads already running | us-picks-programme-rule, us-sp-vs-take-1205, us-tom-paper-1210, us-tom-paper-2-1210, us-compare-hc-tom-1209, tourney_selection_1215 | As registered | As registered. Note us-sp-vs-take-1205's "no interim look" was broken by the daily review output and by this review |
| B | us-blocks-batch2-1208 | us.block_batch --batch --read-tag us-blocks-batch2-1208, once, as written | S3, us-harness.yml | As registered. Then refit on passers under a new tag |
| C | Diagnostics | Per-fold scores and NaN shares from tom_oos.parquet; clash_count on starters.parquet; picks v ledger reconciliation; US PLACE census on the stream catalogue; share of t_60_lay_t30 bets in races with forecast sum under 0.95 | S3, Actions | Descriptive, n_rules 0 |
| 1 | us-maker-tape | From T-5 before the scheduled off to the turn, join the queue at the best lay for GBP2 on runners with BSP projection 2 to 15, cancel at the turn. Fill only when traded money at our price exceeds the queue ahead plus our stake. Arm A unhedged, arm B hedged at the BSP. Report the picks runners as a named subset | s3 stream tape with EX_ALL_OFFERS and EX_TRADED, 30 racing days forward | CLV and ROI 90% intervals above zero after 2%, DSR >= 0.95, fill on at least 30% of quotes |
| 2 | p_tom_plus | Fit on days to a fixed date, score the next 1,600 races against p_tom_blind and p_hc, paired bootstrap, Holm across two pairs | HRN entries from 18 Nov, nightly forecasts | Winners' log loss difference, 90% interval below zero. A forecast test, no bet |
| 3 | us-tom-rest-history | Rest a limit at X from the mark, filled only if a later print trades strictly through X. Backs at 1.5 x forecast from T-15 and T-30. Lays at 0.7 x forecast from T-60 and T-30, capped at 5.0, GBP2 fixed liability. Forecast renormalised | tom_oos.parquet and the BASIC bundle | Can reject, cannot confirm: BASIC holds no size. Run only as a kill test. A fail closes the Tom rules |
| 4 | us-picks-tom-filter | Picks at BSP kept where BSP projection is above 0.8 x forecast | Picks bets joined to forecasts, 30 racing days | Kept-minus-all ROI interval above zero and DSR >= 0.95. Ranked last: 211 bets show nothing [TS a4.py] |

On test 1, the only evidence is spread width. The best lay sat a median 3.6% over the BSP at T-2. A back at the best lay on the picks runners returned -2.6% (90% -17.4 to +12.9, n=650) with every quote assumed filled [SK1 x6.py]. The queue model is optimistic in books holding a median GBP4.66 at the best back [SK2]. The honest prior is zero.

Held as hypotheses, not for registration yet: a lay at the BSP on HRN rank 3 or model-disliked runners. The rank-3 reading is +58.75 on 114 bets in sample [LEDGER us-picks-bsp-1202] and is not confirmed at the tote on 716 [MK wps.py]. No arm has support.

Do not run: a taker version of either Tom rule, more threshold or mark variants, lay at the BSP of favourites the model dislikes [LEDGER us-lay-bsp-1204], in-running back-to-lay, a limit above the best back with BSP fallback (fills on drifters: -45.81 v taking at +2%, 95% -88.6 to -12.4) [PB exec.txt], resting orders at the model's fair price (8 of 9 back cells and 9 of 9 lay cells with negative median CLV, biased sample) [TS a4.py, SK1].

Execution types not examined by any reviewer: LIMIT_ON_CLOSE, keeping unmatched orders in play, timing off the real off as a tested rule.

## 6. Other markets

- US Betfair: WIN only. 0 PLACE markets on all 12 days [MK agg.py]. Median matched is GBP0 at T-60, 126 at T-15 and 1,126 at T-2. The top three back prices take GBP20 whole on 21% of runners at T-2 and GBP50 on 4.8% [MK liq.py]. Any edge here is capped by the book. Capacity at the BSP itself: no data found.
- US tote and exotics with our picks: not worth a line. A $1 exacta box of the Power Picks top 2 returned -24.9% on 841 races (90% -36.2 to -13.1) against -16.7% for the morning-line top 2. Win, place and show on every pick rank lost 12.4% to 26.4% [MK exotics.py, wps.py]. Worth one later test: exacta and trifecta dividends against Harville prices from BSP chances, to see whether any pool pays over fair before rebates. Rebate terms and whether a UK account can reach US pools: no data found.
- Betfair v tote (hypothesis): on 129 of our winners the BSP net of 2% paid a mean 0.165 in logs over the tote [PB exec.txt]. Our winners only, short-priced public picks, not re-joined by the skeptic.
- Australia: stays parked. The Betfair-only model adds nothing to the BSP, the early lay lived in stale prices, and only 45.8% of runners have traded by T-60 [LEDGER au-gate-a-1104, au-early-lay-staleness-1104]. Every AU test assumed 2% commission. The rate on this account: no data found. Read marketBaseRate before any more work. The other gate is a licensed form source.
- UK place pocket (hypothesis, outside the US brief): +2.70% (90% +1.55 to +3.85) on 13,829 bets at the place BSP, chosen after looking at the sample, no deflated Sharpe [LEDGER place-pocket-gate-2pc]. A forward paper read would take about 1.4 years at that rate.
- France and South Africa: pre-play money a runner GBP256 and GBP615 against GBP1,180 for Australia [S/wt/ashcroft-main/reports/international_racing.md]. Thinner than the US. Not worth a test.
- Hong Kong, Japan, New Zealand, fixed-odds bookmakers, harness and quarter-horse cards: no data found.

## 7. Staking and risk

Stake now:
- Kelly is zero for the picks (lower end -22.4%), the tourneys and both Tom rules once execution is counted [SR kelly_out.txt]. Picks on paper, or GBP2 level if the owner wants a live record. Tom rules on paper.
- Staking the picks to win a fixed amount cuts daily sd from 25.08 to 16.47 at the same turnover, but 69.4% of those stakes fall under GBP2 [SK2 q.py]. With a GBP2 floor the proposed scheme raises per-bet sd to 4.57 from 4.14. With a GBP1 floor daily sd falls 12%. Check Betfair's current minimum before coding anything.
- Price cap: prices of 6.0 or more are 32.8% of bets and 65.1% of fair-price variance [SK2 p.py]. A cap at 21 drops 15 bets and about 13% of variance, a cap at 11 about 36% [SR picks_out.txt]. This is a variance choice only. In sample the loss sat at 3 to 6 and the 12-20 band won. The 30-1 cap has held since 7 Dec [PB exec.txt].
- The two picks in a race already net against each other: pair correlation -0.20, variance 13% lower by market [SR picks_out.txt]. Dutching adds nothing.

Stake after a pass (illustrative, re-estimate the edge at the offer first):
- Backs to win a fixed amount = 0.25 x lower-end edge x bank / (1 - commission), never above the size on offer, day cap 2% of bank staked.
- Lays at fixed liability, one tenth Kelly, about 1.1% of bank a bet at the backtest's lower end, day liability cap 5% [SR kelly_out.txt]. Never level backer stakes: one replay lay carried GBP369 of GBP989.58 liability [SR replay_out.txt].
- Tourneys: $12 levels only until a line passes. With a proven 10% edge the $175 level needs about $13,769 for 5% risk of ruin, and more because same-card contests are correlated [TY a5.py, SK2 a5x.py].

Caps and stop rule:
- Set the four limits in action 2.
- A budget stop is the stop that binds: suggested GBP300 on the picks and $1,500 on the tourneys, the owner's figures.
- The registered back-to-paper rule (day-loss stop on 3 of 10 days, read at 30 days) starts once stage and max_day_loss are set.
- A statistical hard stop (cumulative gross at BSP below -GBP270 today, against -124.53) is weak and, with a futility check, would need its own registration [SR picks_out.txt, SK2].
- For price-timing rules: stop if mean CLV at the price taken has a 90% interval wholly below zero after 100 bets.

## 8. Tourneys

- Entry rule now: Entry 2 only, fees of $12 or less plus the overlay gate, as tourney_selection_1215 registers. No Entry 1, no model line, no $175 outside the gate. Budget about $71 a day, about $2,120 over the 30 racing days [SR tourney_out.txt].
- Entry 1 stays unpaid. Its interval is wholly below zero and it cashed with Entry 2 in 6 contests against 3.1 expected if independent [SR tourney_out.txt].
- Overlays: the pool exceeded fees in 1 of 127 contests, on final entry counts [TY a2.out, a5.py]. Counts at entry time: no data found. Record the lobby count at entry each day.
- No line shows skill. Across 1,033 races all 11 pick rules average 2.9 to 3.3 points a race and none separates from Entry 2 [TY a3.out]. Our lines beat 0.523 to 0.529 of the field [/home/user/winchell_ea_ratings/contests/data/scored/leaderboard_ranks.csv, SK2].
- "The regulars win" is a hypothesis: the 40 most active players return +4.4% with a 90% interval of -18.8 to +27.5, and -4.9% without the best one [SK2 a5x.py].
- Winners score about 66 points against a field median near 24, with 44.9% of the score from one race [TY a1.py].

Forward tests, all on paper, no fees. Before registering, write every rule with information held at lock. The simulations filtered picks to actual starters, which is look-ahead [TY base.py, SK2].

| Test | Rule | Read | Pass |
|---|---|---|---|
| us-tourney-points-per-race | Mean points a race of each line minus its morning-line-band baseline. PSR rank 1 v HRN rank 1 as a named arm | Once at 2,400 races, about 55-60 racing days | 90% day-resampled lower bound above zero |
| us-tourney-long-line (hypothesis) | Highest morning line among HRN's top 4, in $150, $1,000 and $125 Full Card contests. In sample +28.0% (90% -33.6 to +92.3) at fees of $12 or less, best of 13 rules [SK2] | 30 racing days | Prize ROI lower bound above zero and DSR >= 0.95, n_rules 13 |
| us-tourney-chalk-small (hypothesis) | Lowest morning line in Low Cap, $35, $40 and $20 contests. In fields of 3-10: +84.6% (90% -64.3 to +246.2). At all fees of $12 or less: -50.3% [TY a2.out, SK2] | 30 racing days | Same |

Cramer switches and model-agreement flags: no separation on small samples (switch horse +0.31 points, 90% -0.85 to +1.49, 131 pairs) [TY a4.out]. Do not switch on them by default. Other HorseTourneys formats: not covered.

## 9. Not verified or not covered

Weakened by a skeptic, carried above as hypotheses: p_tom_plus, the drift model, the market rating, the isotonic swap, resting orders at model price, the maker test's expected gain, the ranked test counts (the "30,000-50,000 backs" and "5,000 fills" figures are guesses and are left out), the picks-conditioned lay, the UK place pocket, the cross-programme transfers, every picks filter cut (about 130 cells; the 4-6 band is 164 bets with 19 winners v 33.1 implied on taken price, or 185 with 29 v 38.2 on BSP [SK2 p.py]), to-win staking at minimum stakes, the Betfair v tote gap, the tourney long and chalk lines, "the regulars win", the bankroll figures, and the statistical kill-switch.

Refuted and dropped: the Australian-style staleness split on t_60_lay_t30 (the rule already uses prices under 5 minutes old), and "the T-2 take is worse than the BSP". After 3 Dec the 562 settled bets made -120.59 at prices taken against -142.05 at BSP. The early bets of 3 Dec were the costly ones: -25.91 against +3.35 on 91 bets [SK2 q.py].

Needs the S3 history or a dispatched run:
- tom_oos.parquet: weighted error, winners' log loss and Benter gain by fold, split at 2026-07-17, with NaN share per feature.
- us-blocks-batch2-1208 read, then gain importances by block and drop-one-block ablation.
- python -m us.leakcheck clash_count on sources/us/starters.parquet.
- Picks file rows v sources/us/bets/<day>.jsonl by status, with 10 and 12 Dec explained, and the 652 v 653 gap.
- US PLACE census on the stream catalogue.
- Liquidity by track and checkpoint over every recorded stream day, and BSP pool depth.
- Tote dividends v BSP for all winners and for exotics since mid Nov.
- marketBaseRate on an Australian WIN market (read-only).
- The taken-price distribution for t_15_back_t50 and its bet count.

Open integrity items for the owner:
- us-sp-vs-take-1205's blind is broken. A ledger note needs sign-off.
- The live and replay forecasts differ by up to 0.14 in probability for the same runner [TS a4.py]. Cause: no data found.
- Betfair's current minimum stake and minimum BSP lay liability are unchecked (repo says GBP2 and GBP10).

Asked for and not answered by any reviewer:
- HRN + Cramer model (us/hrn_cramer_model.py, compare_hrn_cramer_tom.py): not reviewed.
- A feature-by-feature read of all 126 Tom model columns.
- A combined bankroll view. Lines B and D drive both the Betfair picks and the contests, and the correlation of their daily results was not computed.
- Daily sd and drawdown for the Tom paper lines beyond 4 replay days.
- LIMIT_ON_CLOSE and in-play persistence.
- Markets beyond the US, Australia and the UK place pocket.

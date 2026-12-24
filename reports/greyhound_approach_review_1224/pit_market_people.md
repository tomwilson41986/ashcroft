# pit_market_people: every column of 26 point-in-time tables

Scope: 341 columns in market, market2, connections, trainer2 (with its helper trainers.py), breeding, breeding2, pedigree, litter, league, league2, lastrace, lastrace2, optics, readers, followed, salience, cells, cardread, pricepath, irish, irish2, irish_style, irish_market, world, origin, ids. All read-only. File:line references are to greyhound/pit/ unless said.

**None of these feeds the live residual** (it reads the engine's 406 card-safe columns: notes_pit_2024-01-01.json `base_features`). In the price stack (stack_model.py:38-40): connections, market, breeding, optics, salience, lastrace, league, irish. Built nightly and only in the residual `pit` arm: cells, followed, readers, litter, pedigree. On demand (pit/__init__.py ON_DEMAND): market2, trainer2, breeding2, league2, lastrace2, cardread, pricepath, irish2, irish_style, irish_market, world, origin.

As-of rule shared by all: results are read from strictly earlier DAYS (core.prior_window merge_asof allow_exact_matches=False; core.dog_lagged; core.prev_day_values), or from a fit made weekly, monthly or yearly before the date. No same-race or same-day result leak was found by code reading.

RMSE below = change in RMSE of log(BSP) against the price stack of the day; negative is better; the release bar was a 0.0010 gain at 3 SE; the fit's own run-to-run spread is 0.0003 to 0.0004 (ledger lines 951, 963).

## A. Cross-cutting checks run for this review (diagnostics, not registered readings)

Data: the per-runner artifacts of run 50047390916 (runners_current_*, runners_pit_*; 748,256 runners, 135,059 races). Scripts: review1224/artifacts/pmp_diag.py, pmp_d2.py, pmp_d3.py. Residual s = model race logit less BSP logit, race-centred.

### A1. The pit arm failed the place gate because of the reading, not the tables
The gate turned win chances into place chances with plain Harville (residual_batch.py harville_top2), which uses the win logit at slope 1 for second place. Conditional logits fitted on all 134k races:

| Stage | b on log BSP | b on s, current | b on log BSP | b on s, pit |
|---|---|---|---|---|
| win | 1.000 (0.005) | 0.933 (0.059) | 0.979 (0.005) | 0.949 (0.031) |
| second, winner removed | 0.630 (0.004) | 0.215 (0.059) | 0.620 (0.005) | 0.394 (0.030) |
| third | 0.438 (0.004) | 0.174 (0.060) | 0.430 (0.004) | 0.295 (0.031) |

(standard errors in brackets, race-level information matrix, not day-clustered)

Top-2 log-loss a race with those second-stage slopes fitted on EARLIER folds only and tested on 2025, Jan-May 2026 and Jun-Sep 2026 (79,313 races of 5+ runners, first two home from GBGB's position; day-clustered z). It is a proxy for the registered reading, which used the place market's own result on 2-place races:

| Comparison | Gain a race | z | 2025 / Jan-May 26 / Jun-Sep 26 |
|---|---|---|---|
| pit over BSP, plain Harville (as the gate) | -0.002381 | -4.3 | -0.0022 / -0.0011 / -0.0045 |
| BSP, stage slope over plain Harville | +0.019174 | 22.1 | +0.0173 / +0.0221 / +0.0216 |
| current over BSP, both stage-sloped | +0.000234 | 1.2 | +0.0004 / +0.0004 / -0.0006 |
| pit over BSP, both stage-sloped | +0.002598 | 7.2 | +0.0029 / +0.0030 / +0.0010 |
| pit over current, both stage-sloped | +0.002364 | 7.9 | +0.0025 / +0.0026 / +0.0016 |

Reading: the sign of the place gate flips. The pit tables carry place information; the plain Harville step hid it. The same step explains why top2 looked so good on place (+0.020): most of that is the 0.63 slope, which one number buys for free (+0.0192). Post hoc: it needs its own registration.

For the live residual: its correction carries to second at about a third of the strength of the win (0.215 against 0.630 x 0.93), and no reliable place gain over a stage-sloped BSP (z 1.2). The place lay's threshold should come from a place model, not from the win residual's bottom tenth.

### A2. The forward test does not contradict the pit arm
greyhound-pit-forward-1207 is a PER-RUNNER binary log-loss (fastloop.py:988-1015) of two stand-alone win models, without the BSP; the residual arm is a PER-RACE winner log-loss over the BSP. Recomputed per race on the forward files (fwd_base, fwd_pit; 3,825 races): pit less base -0.0014 a race, SE 0.0030. The residual arm's +0.0025 is 1.3 SE away, so the forward test had no power either way. The ledger's sentence "sits outside" (line 1655) compares two units.

### A3. Is there a leak in the pit arm? Not settled
- For: win gain falls by fold (2024 +0.003099, 2025 +0.002424, Jan-May 2026 +0.001994, Jun-Sep 2026 +0.001738; report.md of the run), the shape a "served as of today" field would leave. Also the shape of a market getting sharper, or of tables tuned on the past.
- Against: the residual also orders second and third (A1), which a stray winner marker would not do. A look-ahead in merit would, so this is partial evidence only.
- Row order cannot be it: data.clean sorts by time, race and TRAP (greyhound/data.py last line), and cumcount slots follow that. seq scores 2024 on with history only and asserts strictly earlier days.
- Constants: several tables fit constants or were selected on 2026 results; bounded, and largest for selection.
- Still open: identity and attribute fields read from today's copy of GBGB or GreyhoundAPI. Decisive test: the same frozen recipe scored on cards served since 14 Nov 2026, from the tables AS SERVED, per race over the BSP, with stage slopes.

### A4. Two hash gaps
code_hash (pit/__init__.py:131-145) hashes core.py, the table and the tables in its own DEPENDS line. litter.py uses dyad.residuals (:164), optics.py uses figs._key (:120), irish_market.py, world.py and irish_style.py use irish.py; none declares it. A change to the helper leaves the stored table looking current. optics is in the live stack.

### A5. Unit checks (hand-made frames, not results)
- breeding.build, one dog, sole progeny of its sire, all wins: br_sire_ae climbs 1.00, 1.67, 3.00 at runs 0, 5, 25, from the dog's OWN wins; br_sire_gsr is blank to 19 runs, then appears.
- connections.situations with an unknown grade: drop = 0 and rise = 0, the same as "no change".

## B. Column by column

### market.py (mk_), in the stack
| Column | Calculation (file:line) | Data and cut | Sample, shrinkage, missing | Weakness | Better estimator | Combine / drop | Verdict |
|---|---|---|---|---|---|---|---|
| mk_sp_ae_all | (W+1)/(E+1), E = sum sp_p_norm (:36-42) | dog's earlier days, all career | prior 1 | proportional SP carries the favourite-longshot bias, so a career of short prices drifts from 1; no decay; ratio skewed | log((a+sum w W)/(a+sum w E_shin)), w = 0.5^(days/H), a and H fitted before the test years | mq_sp_lae | fix |
| mk_sp_ae_10 | same over the last 10 race days | as above, a day's runs averaged | prior 1 on about 10 runs: mostly noise | duplicate of _all with a hard window | drop once decayed | mk_sp_ae_all | merge |
| mk_bsp_ae_all, mk_bsp_ae_10 | same on bsp_p_norm | priced runs only | blank or 1 where no BSP | correlated with the SP version | one mq_bsp_lae with its sd | mk_sp_ae_* | merge |
| mk_drift5 | mean of last 5 log(BSP/SP) (:33, :43) | last 5 race days | plain mean, NaN skipped | SP has an overround, BSP none: mixes field size into drift | mean of log(share_BSP/share_SP_shin), decayed | mq_drift5 | fix |
| mk_vs_market5 | mean(market_pos - position) (:34, :44) | last 5 | as above | a place in a 4-dog race equals one in a 6-dog race | divide by (field-1) | mq_vs_market5, lr_mkt_beat | fix |
| mk_last_sp_p | last race day's sp_p_norm (:45) | last day | none | share not scaled by field | log share less log(1/field) | sl_lp_med, fo_logsp_l5, lr_sp_vs_prev | fix |
| mk_tr_bsp_ae365 | trainer (W+5)/(E+5), 365 days (:47-52) | runs whose file was fetched within 4 days | prior 5 | blank in history; CARD_UNSAFE | see trainer2 | all trainer columns | drop |

### market2.py (mq_), on demand; added beside mk_: -0.0001, z -0.4 (ledger 931)
| Column | Calculation | Data and cut | Sample, shrinkage | Weakness | Better estimator | Combine / drop | Verdict |
|---|---|---|---|---|---|---|---|
| mq_sp_lae, mq_bsp_lae | log((a+W)/(a+E)), decayed by days, Shin chances | earlier days | a and half-life fitted on the first 20% of days | the right form; tested only ADDED beside mk_ | as is | replaces mk_*_ae_* | keep, as a replacement |
| mq_sp_lae_sd, mq_bsp_lae_sd | sqrt(trigamma(a+W)) | same | - | uses W only, so a loser looks uncertain however many runs | 1/sqrt(a+E) | one sd is enough | fix |
| mq_sp_z, mq_bsp_z | (W-E)/sqrt(variance) | same | none | grows with exposure, a transform of lae and e | - | lae | drop |
| mq_sp_e, mq_bsp_e | decayed expected winners | same | - | the evidence count: useful once | - | keep one | merge |
| mq_tr_sp_lae, _lae_sd, _z, _e, mq_tr_bsp_lae, _lae_sd, _z, _e | the trainer versions | fresh trainers only | parameters fall back to the dog's: no fresh trainer exists in the fitting slice (:109-114, :199-200; inference) | blank in history | refit from about a year of dated trainers | ta_ | drop until data exists |
| mq_drift5, mq_vs_market5, mq_last_sp_p | mk_ versions repaired (shares, field-scaled, Shin) | last 5 / last | - | hard 5-run window | decayed mean | replaces mk_ | keep, as a replacement |

### connections.py (cx_), in the stack
| Column | Calculation (:43-83) | Data and cut | Sample, shrinkage, missing | Weakness | Better estimator | Combine / drop | Verdict |
|---|---|---|---|---|---|---|---|
| cx_tr_ae365, cx_tr_ae30 | (W+5)/(E+5), proportional SP | trainer, 365 / 30 days | blank unless GBGB's file was fetched within 4 days of racing | blank for almost all training rows; left out as CARD_UNSAFE (live.py CARD_UNSAFE_PREFIXES); batch 26: same price with and without | trainer as at the day from the gbgb_dogs snapshots, from 14 Nov 2026 | ta_, mk_tr, ch_tr | drop |
| cx_tr_runs365, cx_tr_runs30 | counts | same | same | same | same | same | drop |
| cx_tr_{layoff,drop,rise,new_trainer,debut}_ae | (W+5)/(E+5) in the situation, 365 days | same | shrunk to 1, not to the trainer's own rate | same | log A/E shrunk to the trainer's overall log A/E | ta_*_ae_log | drop |
| cx_tr_{layoff,drop,rise,new_trainer,debut}_runs | counts | same | same | same | - | same | drop |
| cx_new_trainer | trainer differs from last race's | same | unknown = 0 in the flag, then masked | CARD_UNSAFE | - | ta_new_trainer | drop |
| cx_gap_days | days since the last race | earlier day; trials left out | blank on debut | raw days, long tail | log1p(days), with days since any run INCLUDING trials beside it | cx_layoff | keep |
| cx_layoff | gap >= 28 | same | blank gap = 0 | a step on cx_gap_days; trees make their own | - | cx_gap_days | drop |
| cx_drop, cx_rise | grade number up / down within family | last race | unknown grade = 0 (unit check A5) | not told apart from no change; size lost | (grade - last grade), blank if either unknown | lr_grade_chg | merge |
| cx_debut | no earlier race | - | - | fine | - | runs count | keep |

### trainers.py and trainer2.py (ta_), on demand; +0.0001, fail (ledger 929)
The formulas are sound (Gamma prior 5, half-lives 180 and 365 days, nested cells). The data is not: GreyhoundAPI's trainer is the CURRENT trainer before about Oct 2025 (ledger 928), so a win streak that earned a move is credited to the new yard. **Verdict for all: drop until dated trainers cover a year; then retest ta_ae_log, ta_ae_sd, ta_first_for_yard and its cell only.**
| Column | Calculation | Weakness beyond the data | Verdict |
|---|---|---|---|
| ta_known | a trainer is named | tracks fetch history, not racing | drop |
| ta_ae_log, ta_ae_sd | log((5+W)/(5+E)) decayed, and its sd | none | keep for the retest |
| ta_ae30_log, ta_ae30_sd | same, 30 days | noisy beside the decayed one; use the difference | merge |
| ta_runs_decayed, ta_runs30, ta_runs365 | counts | three of one thing | merge to one |
| ta_win_rate, ta_place_rate | K=20 to 1/6 and 2/6 | ignore grade, field and price; ae_log covers it | drop |
| ta_track_ae_log, ta_track_ae_sd, ta_track_runs_decayed | track cell shrunk to the trainer | trainers have few tracks: near-duplicate | merge |
| ta_new_trainer, ta_runs_since_move | change since last run; runs since | ideal use of dated snapshots | keep for the retest |
| ta_layoff, ta_rise, ta_drop, ta_first_for_yard | flags | first three repeat cx_ | keep the last |
| ta_{layoff,rise,drop,first_for_yard}_ae_log, _ae_sd, _runs_decayed (12) | situation cells shrunk to the trainer | thin cells | keep first_for_yard only |

### breeding.py (br_), in the stack
| Column | Calculation (:26-48) | Data and cut | Sample, shrinkage | Weakness | Better estimator | Combine / drop | Verdict |
|---|---|---|---|---|---|---|---|
| br_sire_runs, br_dam_runs | progeny's earlier runs | all earlier days | - | own runs counted; runs not dogs, so one 200-run dog is a "family" | distinct progeny, own dog out | bq_*_dogs | fix |
| br_{sire,dam}_{gsr,esr,fsr} (6) | run-weighted mean, blank under 20 runs | same | no shrinkage, hard cut | includes the dog's OWN figures: a proxy for the dog's form, at its strongest for dams | mean over OTHER progeny of their own means, times n/(n+k), k = within over between variance | bq_*, pg_* | fix |
| br_{sire,dam}_ae | (W+5)/(E+5), proportional SP | same | prior 5 | own wins (unit check A5: 1.00 to 3.00 from the dog's own 25 wins); SP bias | leave-one-dog-out log A/E, Shin | mk_sp_ae_all | fix |
| br_{sire,dam}_band_vs_all | mean gsr in today's distance band less overall | same | both cut at 20 | difference of two noisy means, unshrunk | shrunk interaction | pg_sband_mu | fix |

### breeding2.py (bq_), on demand; added: -0.0003, z -2.0 (ledger 933)
| Column | Calculation | Weakness | Verdict |
|---|---|---|---|
| bq_{sire,dam}_dogs, _fig_dogs | other progeny counted | two counts almost equal: keep one | merge |
| bq_{sire,dam}_{gsr,esr,fsr} | leave-one-dog-out, dog first, empirical Bayes | right form | keep, REPLACING br_ |
| bq_{sire,dam}_fig | same on the figure | right form | keep |
| bq_{sire,dam}_xs | same on the comment/sectional excess | little test evidence alone | merge |
| bq_{sire,dam}_ae | leave-one-out log A/E, Shin | right form | keep |
| bq_{sire,dam}_band_vs_all | shrunk band difference | right form | keep |
It was tested beside br_, which already held the same facts, so the test could only show the extra. The clean test is stack less br_ plus bq_.

### pedigree.py (pg_), nightly, residual pit arm; +0.0001, fail (batch 31, ledger 776)
Hierarchical empirical Bayes, refitted monthly, own runs out.
| Column | Meaning | Weakness | Verdict |
|---|---|---|---|
| pg_sire_mu, pg_dam_mu, pg_lit_mu, pg_fam_mu | shrunk levels; fam = the combination | fam contains the other three | keep fam only |
| pg_sire_sd, pg_dam_sd, pg_lit_sd, pg_fam_sd | posterior sds | same | keep fam only |
| pg_ped_weight | weight pedigree gets against own runs | function of the run count | drop |
| pg_post_shift | own rating moved by the family prior | the useful one: pre-figure for lightly raced dogs | keep for under 10 runs |
| pg_fam_pull | family less own | difference of two others | drop |
| pg_rc_fam_mu, pg_imp_fam_mu, pg_imp_fam_sd | race-centred and improvement versions | near-duplicates | merge |
| pg_ae_fam_mu | family A/E, proportional SP | SP bias | fix (Shin) |
| pg_sband_mu, pg_sband_sd, pg_dband_mu | stamina by band | same signal as br/bq band | keep one |
| pg_strack_mu, pg_strap_mu | sire by track, by trap | tiny effects, many cells | drop |
Its place is debutants and dogs under about 5 runs. Test it there, as an input to the first-figure prior, not over all runners.

### litter.py (lt_), nightly, residual pit arm; +0.0001, fail (batch 28, ledger 733)
| Column | Calculation | Weakness | Verdict |
|---|---|---|---|
| lt_size, lt_active | littermates known / racing | counts | drop |
| lt_surprise, lt_surprise_n | littermates' time against expected, half-life 21 days; its weight | cut at weight 0.5, not shrunk: use s x n/(n+k) | merge to one shrunk column |
| lt_level, lt_level_gap | litter level 180 days; dog less litter | overlap pg_lit_mu | drop |
| lt_wt | litter weight | no use shown | drop |
| lt_start_gap | days between starts | - | drop |
| lt_won | litter wins, 90 days | raw rate, no class | drop |

### league.py (lg_), in the stack; -0.0029 / -0.0030, pass (batches 33, 37)
Refitted each Monday, 365-day window; Monday-to-yesterday results are unused until the next Monday.
| Column | Calculation | Weakness | Better estimator | Verdict |
|---|---|---|---|---|
| lg_str, lg_str_last | league strength of today's / last race | up to 6 days stale | daily update | keep |
| lg_move, lg_move3, lg_move_avg | strength change against last, last 3, average | move3 is a hard window | decayed average only | keep move, merge the rest |
| lg_move_t | move over its sd | - | - | keep |
| lg_rating_vs | dog's rating less the league | best single column | - | keep |
| lg_sos_prb2, lg_sos_nfp | schedule strength on two outcomes, K 3 | unweighted inside the window; two of one thing | decay the runs at 180 days as the rating is; keep nfp | fix, merge |
| lg_mkt_open, lg_mkt_diff | strength from SP shares; less result strength | proportional SP | Shin share | fix |
| lg_new_trk, lg_n_trk | first time at the track; runs there | - | log1p | keep |
| lg_trap_wax | trap win excess, K 50 | proportional SP; overlaps the draw tables | Shin, or drop | merge with draw2 |

### league2.py (lgd_), on demand; -0.00032, z -2.1 (ledger 947)
lgd_str, lgd_str_last, lgd_move, lgd_move3, lgd_move_avg, lgd_rating_vs, lgd_move_t, lgd_sos_prb2, lgd_sos_nfp, lgd_mkt_open, lgd_mkt_diff, lgd_new_trk, lgd_n_trk, lgd_trap_wax: the same 14 columns refitted daily with constants fitted before 2016-07-01. **Verdict: replace lg_ with it, not add.** It was in the batch-53 set that passed together (-0.00168, z -7.8, ledger 950), never followed up; see finding 5.

### lastrace.py (lr_), in the stack; -0.0015, z -4.2, pass (batch 31)
| Column | Calculation (:161-323) | Weakness | Better estimator | Verdict |
|---|---|---|---|---|
| lr_pos_gain | places gained from first sectional to finish | blank unless EVERY runner has a sectional | rank among those timed, divided by (n-1) | fix |
| lr_fin_speed | finishing speed against the race | - | - | keep |
| lr_gain_x_trip | gain x trip | product a tree can find | - | drop |
| lr_mkt_beat | market rank less finish | not field-scaled | /(field-1) | fix |
| lr_ae_last | won less sp_p_norm | proportional SP; repeats the engine's gp_ae_l1 | Shin, or drop | drop |
| lr_sp_vs_prev | SP share against the run before | - | log ratio, field-scaled | keep |
| lr_react_resid | how the market reacted beyond expectation | - | - | keep |
| lr_exp_react, lr_exp_ae | 6x6 cell map, K 50, monthly | cells make steps; SP bias in _ae | smooth fit on the two axes, Shin | fix |
| lr_exp_ae_cmt | comment cells, K 200 | as above | Shin | fix |
| lr_pos_contrast, lr_time_contrast | last against earlier form | - | - | keep |
| lr_trap_chg | trap number difference | trap numbers are labels: 1 to 6 is not "5 more" | change in the dog's fitted draw value (draw2) | fix |
| lr_grade_chg, lr_dist_chg, lr_track_chg, lr_field_chg | changes since last | grade blank handling right here | - | keep |
| lr_race_speed | last race's speed | no meeting variant | lr2_race_speed_v | fix |
| lr_opp_fancied | how fancied its opponents were | - | - | keep |

### lastrace2.py (lr2_), on demand; +0.0006, worse (ledger 949)
lr2_variant (the meeting's variant) and lr2_race_speed_v (race speed less it). Sound idea; worse when ADDED beside lr_race_speed. Verdict: replacement for lr_race_speed only; no stand-alone retest.

### optics.py (op_), in the stack; -0.0028, z -8.0 (batch 28)
What a punter reads on the six-line card. Works because the market reads it.
| Column | Calculation (:105-265) | Weakness | Better estimator | Verdict |
|---|---|---|---|---|
| op_best | best time on the card, raw seconds | not comparable over track or trip | drop (op_best_vs has it) | drop |
| op_best_vs, op_fastest | best less race best; flag | flag is a step on the first | - | keep the first |
| op_pos_last | last finish | not field-scaled | (pos-1)/(field-1) | fix |
| op_pos_sum | 6 x mean finish, at least 3 lines | a mean under a sum's name | scaled mean, shrunk with n lines | fix |
| op_wins6 | wins in the lines shown | 1 win in 2 lines equals 1 in 6 | (wins + p0 k)/(lines + k), with lines beside | fix |
| op_lto_won | won last time | - | - | keep |
| op_round_under, op_round_over, op_round_dist | round-number time effects | a small effect in three columns | dist only | merge |
| op_look | equal-weight z mean of the card | equal weights are a guess | fitted weights (cr_rating) | fix |
| op_real | the merit z | - | - | keep |
| op_surplus | look less real | the key column | posterior: cr_surplus | keep |
| op_luck6 | luck in the six lines | - | - | keep |
| op_photo6 | photo finishes | sparse | - | merge into luck6 |
The race z uses the sample's sd and becomes 0 when it is 0: "equal" and "no spread" look alike.

### salience.py (sl_), in the stack; -0.0015, z -4.3 alone (batch 30, ledger 774)
| Column | Calculation (:115-260) | Weakness | Verdict |
|---|---|---|---|
| sl_lt_med, sl_lt_best | last time against the race median / best, over the race sd | sd from 3-6 dogs: noisy, hand-set floors. Better: a fixed sd by track and trip | fix |
| sl_bt3_med, sl_bt3_best | best of last 3 | same | fix, merge with op_best_vs |
| sl_lp_med | last SP share against the median | same; repeats mk_last_sp_p | fix |
| sl_w6_med | wins in six | repeats op_wins6 | merge |
| sl_sec3_med, sl_sec3_best | sectionals | same | fix |
| sl_dw_med, sl_dw_abs | days since last run | nearly cx_gap_days | merge |
| sl_max_for, sl_max_against | largest attribute gap for / against | the max grows with attributes known | keep, count beside |
| sl_n_top | attributes led | same | keep |
| sl_lead, sl_is_standout | lead over second; flag | flag repeats lead | keep lead |

### readers.py (rd_), nightly, residual pit arm; -0.0006, z -1.8, fail (batch 30)
rd_rk_pos, rd_rk_time, rd_rk_wins, rd_rk_trap, rd_rk_days, rd_rk_beat (six naive readers' ranks, :101-151): ranks not scaled by field; the trap reader pools all trips and all history at 100 runs. rd_ntop, rd_mean, rd_mean_rk: summaries of the ranks, the same thing three ways. rd_sd: disagreement, new information. rd_obv_notbest, rd_best_notobv: flags of "obvious pick is not the best". rd_race_sd: race disagreement. **Verdict: drop all but rd_sd and rd_race_sd, which join one card table (finding 6).**

### cardread.py (cr_), on demand; +0.0003 alone (ledger 948)
cr_share, cr_rating, cr_rank: a yearly conditional logit of the Shin SP chance on card attributes. cr_ab_share: the ability model's share. cr_surplus: card less ability. cr_for, cr_for_attr, cr_against, cr_against_attr: the largest contributions and which. **Verdict: the best formula of the four card readers (fitted weights); keep rating, ab_share and surplus as the replacement for op_look/op_surplus/sl_*, drop cr_rank and the two attribute codes (category numbers read as sizes), refit monthly.**

### followed.py (fo_), nightly, residual pit arm; -0.0006, z -2.0, fail (batch 30)
| Columns | Calculation (:109-190) | Weakness | Better estimator | Verdict |
|---|---|---|---|---|
| fo_n | runs | repeats counts | - | drop |
| fo_fav_rate, fo_fav_rate_l5 | share of runs as favourite | unshrunk, 1/1 = 1.0; not field-scaled | (F + 5 x 1/field)/(n + 5), decayed | merge |
| fo_short_streak, fo_fav_streak | consecutive short / favourite runs | - | - | merge |
| fo_beaten_fav_rate, fo_beaten_fav_l5, fo_last_beaten_fav | beaten favourite | unshrunk | last one only | merge |
| fo_overbet, fo_overbet_l5 | SP share less model share | the useful idea | decayed mean of log(p_sp_shin/p_ability), shrunk | fix, keep |
| fo_ae | W/E | unshrunk, proportional SP; repeats mk_ | - | drop |
| fo_logsp_l5 | mean log SP, 5 runs | repeats mk_last_sp_p | - | merge |
| fo_days_short_win | days since a short-priced win | - | - | drop |
| fo_oth_fav_rate_l5 | rivals' favourite rate | race-relative form of the above | - | merge |
| fo_name_gap | gap between name and merit | - | - | keep one of it and overbet |

### cells.py (ch_), nightly, residual pit arm; +0.0002, fail (batch 30)
| Columns | Calculation (:139-218) | Weakness | Verdict |
|---|---|---|---|
| ch_tdt_ae, ch_tdt_sp | track x trip x trap A/E (K 10) and SP share (K 20) | proportional SP, no decay (a relaid track keeps its old bias), repeats draw2 | drop |
| ch_tt_ae | track x trap | same | drop |
| ch_trtrack_ae, ch_trtrack_sp, ch_tr_ae, ch_tr_n | trainer cells | CARD_UNSAFE | drop |
| ch_sire_ae, ch_sire_sp | sire cells | own dog in; key case not normalised | drop |
| ch_move_ae, ch_move_sp | move type | overlaps league and grade change | drop |
| ch_agesex_ae, ch_agesex_sp | age x sex | the only cell not covered elsewhere; tiny | drop |

### pricepath.py (px_), on demand; +0.0001, fail (ledger 937)
| Columns | Calculation (:107-185) | Weakness | Verdict |
|---|---|---|---|
| px_n | runs with prices | coverage flag | keep if used |
| px_steam_last, px_steam_ewm, px_steam_abs_ewm | morning to BSP moves | 29% of rows; half-life 3 RUNS, not days | rebuild from the recorded books |
| px_late_last, px_late_ewm | pre-play average to BSP | EMPTY: ppwap is 1.0 on every row (ledger 937) | drop, rebuild |
| px_attn_last, px_attn_ewm, px_attn_xs_ewm | matched money, and beyond expected | log money grows by year | rebuild, centred by month and grade |
| px_plr_last, px_plr_ewm, px_plr_n | in-play low ratio: ran better or worse than finished | real hidden-run information | keep; test in the residual, not the price |

### irish.py (ie_), in the stack; -0.00156, z -8.0, pass (batch 45, ledger 893)
| Columns | Calculation (:194-252) | Weakness | Better estimator | Verdict |
|---|---|---|---|---|
| ie_n | linked Irish runs | 0 means "bred here" or "link failed" | add ie_link: origin Irish and no link = 1 | fix |
| ie_days_since, ie_recent | days since; under 120 | step repeats the first | - | drop ie_recent |
| ie_win_rate, ie_place_rate | K 3 to 1/6, 2/6 | no class or field | Irish log A/E, Shin | fix |
| ie_fig_last, ie_fig_mean3, ie_fig_best3 | Irish figures | not on the GB scale, no staleness | sum w fig / sum w plus GB offset, w = 0.5^(days/H) | merge to one level and its sd |
| ie_sec_mean3 | sectionals | same | same | merge |
| ie_class_last | class | - | - | keep |
| ie_import | first GB runs flag | - | - | keep |
| ie_fig_vs | against rivals WITH Irish form | blank or a tiny set | against the field's GB ability after offset | fix |

### irish2.py (iq_), on demand; +0.0007, worse (ledger 946)
iq_level, iq_level_sd, iq_sec_level, iq_pred_gb, iq_pred_vs_field, iq_level_vs_field (:190-298): the right plan, a poor bridge. The offset is learned from each mover's LAST Irish day against its FIRST GB day: one pair, mixed with the debut effect and the layoff. **Fix: offset by Irish track and trip from the mean of the first 3 GB runs net of the GB first-run effect, shrunk by track.** Worth one retest as a replacement for ie_fig_*.

### irish_style.py (irs_), on demand; +0.0006, z +4.1, worse (batch 51, ledger 1004)
irs_n; irs_early_rate, irs_slow_rate, irs_led_rate, irs_rails_rate, irs_wide_rate, irs_trouble_rate, irs_ranon_rate, irs_faded_rate, irs_prominent_rate, irs_clear_rate, irs_led_early_rate (each (count + 3 p0)/(n + 3), p0 from the first 20% of days); irs_last_early, irs_last_led, irs_last_trouble; irs_style = rails less wide; irs_early_vs (:135-199). Shrinkage is right, no decay. "led" matches any code with "headed" or "lead", so a dog headed and a dog leading read alike; "wide" includes "middle". **Drop as columns; use the comments as extra runs in the GB style table for dogs with under 5 GB runs.**

### irish_market.py (im_), on demand; +0.00023, fail (batch 47, ledger 908)
im_n, im_ae (proportional SP), im_lsp_last, im_lsp_mean3, im_beat_mean3, im_fav_rate (unshrunk), im_wt_last, im_wt_trend (:88-133). Drop. If irish2 is rebuilt, log SP share in the last Irish run is the one input to carry over.

### world.py (wd_), on demand; +0.00023, fail (batch 46, ledger 895)
wd_sire_ie_n, _win, _fig, _sec; wd_sire_au_n, _win, _fig, _sec; wd_sire_au_share; wd_dam_ie_n, _win, _fig (:83-131). Run-weighted, figures unshrunk, the dog's own Irish runs included. Drop.

### origin.py (og_), on demand; +0.0007, z +4.8, worse (batch 43, ledger 889)
og_ir, og_other, og_uk_days, og_ir_new, og_ir_vs (:49-90). A registration fact, exact-date match allowed. Drop as features; use og_ir only to make ie_link.

### ids.py (id_)
id_selection_id, id_event_id, id_match (:43-82): Betfair keys, correctly left out of every feature list (residual_batch.py PIT_TABLES comment). Keep as keys.

## C. Findings, strongest first
1. **pit_market_people-1** The pit arm's place failure came from plain Harville; with stage slopes it passes in every later fold (A1). Register a rerun of the reading, no refit.
2. **pit_market_people-2** The forward test is no evidence against the pit arm: different units, different baseline, SE 0.0030 a race (A2). Correct the ledger by a new line.
3. **pit_market_people-3** Settle the leak question forward, with the recipe frozen (A3).
4. **pit_market_people-4** Place lays need their own model: second-stage slopes 0.63 on the BSP and 0.21 on the live residual.
5. **pit_market_people-5** Batch 53's all-together pass (-0.00168) was never followed up. Register one arm: league2 and speed2 REPLACING league and speed.
6. **pit_market_people-6** Optics, salience, readers and cardread are four readings of one card: 52 columns to about 15.
7. **pit_market_people-7** br_ contains the dog's own runs: swap for bq_, as a replacement test.
8. **pit_market_people-8** One de-biased, decayed market-record set replaces the proportional-SP ratios across mk_, lr_, lg_, fo_, ch_.
9. **pit_market_people-9** 40-odd trainer columns are blank or look ahead: remove; collect dated trainers and retest after a year.
10. **pit_market_people-10** Irish form: a link-failure flag and a better bridge to the GB scale.
11. **pit_market_people-11** code_hash misses helpers for optics, litter, irish_market, world, irish_style.
12. **pit_market_people-12** px_late_ is empty; rebuild price paths from the recorded books, and test px_plr_ in the residual.
13. **pit_market_people-13** Units: op_best, op_pos_*, op_wins6, lr_trap_chg, lr_mkt_beat, mk_vs_market5, blank grades as "no change".

## D. Not covered
No table was rebuilt and no model refitted: S3 and torch are not available here. Column correlations and importances: no data found locally. trainer2 to irish2 verdicts rest on code and ledger lines. The place readings use GBGB's finishing position, not the place market's settlement.

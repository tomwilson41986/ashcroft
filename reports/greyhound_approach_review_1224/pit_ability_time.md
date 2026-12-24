# greyhound/pit: ability and time tables (part pit_ability_time)

Read-only review, 24 Dec 2026. Scope: core, figs, xtime, xtime2, speed, speed2, ability, ability2, form, form2, seq, sectx, secfig, going, trials, trials2, mrate - 352 columns in 16 tables plus core's helpers. Code paths are in the checkout `scratchpad/wt`. "Unit check" = hand-made frame, never a result. "Computed here" = my arithmetic on the saved runner files of ledger greyhound-residual-batch-1217 (run 50047390916; 748,256 runners, 135,059 races) - scripts `review1224/scripts/pit_diag.py`, `pit_place.py`, `diag2.py`.

## 1. Results first

1. **No leak found.** Line by line core joins only days strictly before the race day. Unit check (`scripts/unit_future.py`, synthetic frame of tests/test_greyhound_pit.py): own-day and later results, times, sectionals, comments, weights and SPs scrambled, 42 tables rebuilt: 41 unmoved on rows up to that day; only `lf_wt_vs_mean` and `lf_wt_change` moved (life table; the day's weigh-in, already barred from the pit arm by PIT_DROP, research/greyhound/residual_batch.py:82). A second check also permuted who ran on later days: figs, form and form2 moved, but only because the synthetic frame has no pre-2018 rows so the constants were fitted on everything; with the fit slice set before the cut, all 3 unmoved. `irish` and `seq` were not in the unit check (they need stored context; both have their own tests or assert). The nightly parquet itself was not compared (no S3 access).
2. **The forward test does not contradict the pit arm.** greyhound-pit-forward-1207 used 6 tables, a standalone model without the BSP, binary loss per runner, 30 days: +0.00030 (90% -0.00085 to +0.00145). The batch arm used 37 tables on the BSP offset, multinomial loss per race. Computed here on the forward test's scale the batch arm is -0.00057 a runner (90% -0.00065 to -0.00049), inside the forward test's interval. The forward test had no power to see it.
3. **The pit arm's place failure is Harville, not the arm.** Computed here on 5-8 runner races with one winner and one second (first two placed): second-stage exponent fitted on 2024 only (BSP 0.634, current 0.625, pit 0.590), read on 79,313 races of 2025-26:

| Place gain a race | Harville (exponent 1) | Exponent fitted on 2024 |
|---|---|---|
| current over BSP | -0.00095 (-0.00144, -0.00046) | -0.00002 (-0.00039, +0.00036) |
| pit over BSP | -0.00238 (-0.00328, -0.00150) | **+0.00230 (+0.00165, +0.00297)** |
| pit over current | -0.00143 (-0.00219, -0.00069) | **+0.00232 (+0.00174, +0.00290)** |
| BSP: exponent over Harville | | +0.01918 (+0.01778, +0.02061) |

   The registered place read penalises any arm that sharpens the win chance. Post-hoc: it needs a registered confirmation.
4. **The pit residual also orders the losers.** Computed here, conditional logit with log BSP share: residual coefficient for the win 0.947 (se 0.031), for second among non-winners 0.392 (0.030), third among the rest 0.295 (0.031). Current: 0.927 (0.059), 0.212 (0.059), 0.174 (0.061). A winner-label leak would not do this (inference; a leak of finish times would). Every one of 33 months is positive over the BSP and over current; no concentration in a track or month. With both residuals in one logit: pit 0.988 (0.037), current -0.140 (0.071), so current adds nothing once pit is there.
5. **The gain is falling.** Pit over current by fold: 2024 +0.003099, 2025 +0.002424, Jan-May 2026 +0.001994, Jun-Sep 2026 +0.001738 (batch report). The last two months (Aug, Sep 2026) are pit over BSP +0.00074 and +0.00159, current -0.00079 and -0.00063 (computed here). A walk-forward refit of constants frozen before 2018 is one candidate cause (inference).
6. **Pit shape error**: winners over the pit chance by BSP band (computed here): 1-2 0.984, 2-3 0.991, 3-4 0.994, 6-8 1.010, 8-13 1.032, 13-21 1.052, 21-34 1.063, over 34 0.982. BSP itself: 0.999, 1.005, 1.001, 1.001, 1.014, 1.021, 1.011, 0.902. The pit arm lowers mid-outsiders too far; a price-dependent shrink of the residual fitted walk-forward is the fix.

## 2. core.py, line by line

| Helper | As-of rule | Verdict |
|---|---|---|
| prev_day_values | one row a dog-day, shift(1), broadcast to every run of the day | safe |
| prior_window | day sums, merge_asof with allow_exact_matches=False; days D-N to D-1 | safe; a hard window: a run counts 1 then 0. Offer exponential decay |
| dog_lagged | dog-day means, rolling n, shift 1 | safe; a double-run day counts once |
| race_lagged_expanding_mean (model/lagsafe.py) | LAG_UNIT "day": earlier days only | safe; never forgets |
| trainer_at_the_time | NaN unless the raw file was written within FRESH_DAYS=4 of the race | safe; sparse before late 2026 |
| per_run_figures | the run's own figures, used only through the lags above | safe |
| shrunk_rate, ae | (wins + k p0)/(n + k) and (W + k)/(E + k) | sound; k fixed by hand |
| clogit_fit, group_softmax, debiased_probs | fitted on rows before the cut the caller gives | safe where callers pass FIT_BEFORE |
| pit.attach | join on race_id and dog_id, duplicates dropped | safe; row order is time, race, trap (greyhound/data.py), so an order artefact encodes the trap, not the result |

Gap: tests/test_greyhound_pit.py's own-day test does not rewrite `weight_kg` (its docstring says it does), `beaten_lengths` or `market_pos`, and speed, trials2, ability2, draw2, bend2, irish are not in its list (own test files).

## 3. figs (fg_, 31 columns, served)

Base figure (figs.py L111-139): f = (standard - (time - variant))/0.08, in lengths. All as-of: strictly before the day. Fit slice: before 2018.

| Name | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better estimator | Combine/drop | Verdict |
|---|---|---|---|---|---|---|---|
| fg_tot, fg_sec, fg_run | (sum w f + 2 prior)/(sum w + 2), 90-day half-life, trial or trouble weight 0.5; prior = track-trip-grade expanding par (L297) | dog's earlier days; standard = 365-day rolling median of winners, min_periods=1 (L76) | k 2 fixed; NaN only with no par | One winner makes a standard (unit check: [nan, 31.5]); 0.08 s a length at every trip; no link between tracks; half-life by hand though fm_ fits 21/60/21 days on the same input | standard = (n med + 20 pooled)/(n + 20); level from ka_/xu_ | fm_tot, fm_sec, fm_run are the same formula with fitted constants | merge into fm_ |
| fg_tot_n, fg_sec_n, fg_run_n | sum of decayed weights | as above | 0 when none | three near-copies | keep one | fm_ evidence | keep tot_n, drop two |
| fg_tot_sd, fg_sec_sd, fg_run_sd | sqrt((sw var + 2 pop)/(sw + 2)) (L306) | same | shrunk to population | var uses the biased n; short-history spread too small | divide by sw - sum w^2/sw; inverse-gamma prior | feeds P(best) | fix |
| fg_tot_vs_field, fg_sec_vs_field, fg_run_vs_field | level - mean of rivals (L309) | today's card | rivals NaN skipped | ignores spread | (level - mean)/sqrt(v + mean v) | same column in 6 tables | merge |
| fg_tot_gap, fg_sec_gap, fg_run_gap | level - race max (L310) | today's card | - | 0 for the best: the leader's margin is lost | leader: level - second best (xtime sec_lead does this) | - | fix |
| fg_tot_share, fg_tot_lshare | softmax(level/tau), tau 6.0 fitted pre-2018 | today's card | - | same number twice for a tree within a race; ignores spread; one frozen tau | xtime2.p_fastest | xu_tot_pfast | drop for P(best) |
| fg_class_par | expanding mean of winners' figure by track, trip, grade | earlier days | unshrunk; NaN new grades | never forgets a regrade | decay 365 days, shrink to grade over tracks | ka_gsr_par | fix |
| fg_class_move | today's par less last race's par (L323) | earlier days | NaN when either missing | two unshrunk means; two tracks | same with shrunk pars | - | fix |
| fg_class_vs_level | fg_tot - fg_class_par | - | - | sum of others | - | ka_gsr_vs_par | merge |
| fg_mr | Kalman rating on x = log SP share - race mean + mean rating of the field (L186-246); r 0.4, q 0.008, v0 1.0 | bookmaker SP of earlier days | field mean fills NaN for the share | proportional SP; trap inside x; **debutants enter the field mean at 0 (L223-225)**; V + q gap uncapped; no reversion; field-mean error ignored | section 11 formula | mv_mr | fix |
| fg_mr_sd | sqrt(V) before the race | same | - | unit check: V 0.15 after 365 days off is 3.07 against 1.0 for a debutant | V = min(V + q gap, v0) | - | fix |
| fg_mr_n | races behind it | same | - | count, no decay | sum of decayed weights | fg_bmr_n | keep |
| fg_mr_vs_field, fg_mr_share, fg_mr_lshare | rival mean, softmax | card | NaN to field mean | share and lshare duplicate | Gauss-Hermite with sd | - | keep lshare, drop share |
| fg_bmr, fg_bmr_sd, fg_bmr_vs_field, fg_bmr_share, fg_bmr_lshare | same on the BSP where a race is wholly priced, else SP | BSP of earlier days | same | same as fg_mr; mixes two observation noises under one r | r by source | mv_bmr | fix with fg_mr |

## 4. mrate (mv_, 16 columns, on demand)

| Name | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better | Combine | Verdict |
|---|---|---|---|---|---|---|---|
| mv_mr, mv_mr_sd, mv_mr_vs_field, mv_mr_share, mv_mr_lshare, mv_mr_n | fg_mr with Shin SP, trap mean out, noise by share band, pull after a layoff | earlier days | v0 grid (0.3, 1.0) | same debutant = 0 and uncapped V | section 11 | replace fg_mr | fix then swap |
| mv_mr_pull | the layoff's move toward the last field met | earlier days | 0 if no gap | derived | - | drop after swap | drop |
| mv_trap | track-trip-trap mean log share, K 50 | earlier days, expanding | shrunk to 0 | no decay | 730-day decay | draw2 | merge |
| mv_err, mv_err_sd, mv_err_z | Kalman level of won - p | earlier days | v0 0.0003-0.01 | one race moves it little; z is a ratio of the two | keep err_z | residual memory (greyhound/blocks) | keep err_z |
| mv_bmr, mv_bmr_sd, mv_bmr_vs_field, mv_bmr_share, mv_bmr_lshare | same on BSP | earlier days | - | - | - | replace fg_bmr | swap |

Prior: batch 52 c_mrate, added beside fg_mr: RMSE -0.0004 z -2.6, log-loss -0.0001 z -1.6, FAIL on size. Tested as an add, never as a swap; the debutant fault was in both.

## 5. ability (kf_, 11, served) and ability2 (ka_, 14, served)

| Name | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better | Combine | Verdict |
|---|---|---|---|---|---|---|---|
| kf_gsr_mean, kf_esr_mean, kf_fsr_mean | Kalman local level; q, r fitted before 2018 (gsr 0.05, 12.66; esr 0.005, 1.39; fsr 0.05, 10.72; nightly run 51529575423) | figures of earlier days | debut = population mean m0 | no trials, no grade prior, no reversion; r for gsr and fsr and q for esr sit on the lowest grid value | ka_ | ka_ superset | drop in a registered swap |
| kf_gsr_sd, kf_esr_sd, kf_fsr_sd | sqrt(V + q gap) | same | p0 | uncapped | min(., p0) | ka_ | drop/fix |
| kf_n, kf_days | figures seen, days since | same | - | duplicate | - | ka_n, ka_days | drop |
| kf_gsr_gap | max - mean (L139) | card | - | 0 for the best | signed margin | ka_gsr_gap | fix |
| kf_gsr_rank | rank | card | average ties | - | - | ka_gsr_rank | drop |
| kf_gsr_pbest | 2,000 Monte Carlo draws, **same fixed draws for every race by row place** (L175-195) | card | - | unit check, six identical dogs: .1615 .1670 .1640 .1655 .1750 .1670 (exact .1667): a fixed trap-order artefact up to .008 | xtime2.p_fastest (Gauss-Hermite) | ka_gsr_pbest | fix |
| ka_gsr_mean, ka_esr_mean, ka_fsr_mean | kf_ with trials on the race scale, q and r by grade band, damping tau 90/180/90 to grade par | trial and race days before | m0, par K 50 | band fits sit on the clip (q x5, r x3: gsr q band 2; esr q and r bands 2, 3; fsr q bands 2, 3) (ability2.py L92-93) | widen the clip or fit by likelihood | replaces kf_ | keep, fix |
| ka_gsr_sd, ka_esr_sd, ka_fsr_sd | sqrt(V) | same | - | uncapped q gap though the mean reverts | OU: V = p_inf + (V - p_inf) phi^2 | - | fix |
| ka_n, ka_n_trials, ka_days | counts, days | same | 0 | - | - | tl_n_all | keep |
| ka_gsr_par, ka_gsr_vs_par | grade par pooled over tracks | earlier days | K 50 | an A3 at Romford is not an A3 at Kinsley | track-grade par shrunk to grade | fg_class_par | fix |
| ka_gsr_gap, ka_gsr_rank, ka_gsr_pbest | as kf_ | card | - | same three faults | as above | - | fix |

## 6. xtime (xt_, 33, served) and xtime2 (xu_, 35, on demand)

100 ln(time) = standard + variant + level + preference + trap + grade + x'b + trouble. Filter constants read from the nightly run: tot r 1.6, q 0.003, p0 1.0 (q and p0 at the top of the grid); sec r 0.8, q 0.0003, p0 0.1 (all three at the bottom); run r 0.8 (bottom), q 0.001, p0 0.3. Within-race RMSE, lengths, 2026: tot 3.107 against 3.339 with no dog level; sec 0.864 against 1.024; run 2.952 against 3.210 (nightly run 51529575423).

| Name (xt_; xu_ has the same 33) | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better | Combine | Verdict |
|---|---|---|---|---|---|---|---|
| tot, sec, run | expected time today against standard, lengths | everything updated after the day | debut = field mean when 2 known, else grade mean | grid edges above; trap and grade means never forget (L373-406) | xu_ (forgetting) | swap xu_ for xt_ | swap test |
| tot_sd, sec_sd, run_sd | sqrt(V + r) | same | V capped at p0: good | one r for every dog | dog r: (a s0^2 + sum e^2)/(a + n) | feeds pfast | fix |
| tot_vs_field, sec_vs_field, run_vs_field | against rivals' mean | card | - | duplicate family | - | fg_*_vs_field | keep one |
| tot_gap, sec_gap, run_gap | behind the fastest | card | - | 0 for the fastest | as sec_lead | - | fix |
| tot_level, sec_level, run_level | level alone | - | - | - | - | - | keep |
| tot_adj, sec_adj, run_adj | x'b: field, age, days off, runs, trip, weight codes | yearly ridge on earlier periods | - | weight term needs the day's weight only for past runs: checked, card reads history | - | - | keep |
| tot_time, sec_time, run_time | exp of the whole | - | seconds | units differ by track and trip: a tree reads the trip, not the dog | drop | - | drop |
| n, pref, trap | count; track-trip and distance-band preference (k 5); trap effect | same | shrunk | preference updated on the level's own residual: counted twice | xu_ pref_post | - | keep |
| last_surprise, surprise3 | last and mean-3 innovation | earlier days | NaN | hard 3 | 60-day decay | fm_mr_innov idea | keep |
| tot_share, tot_lshare | softmax, tau 6.0 | card | field mean | ignores sd; duplicate | tot_lpfast | - | drop share |
| sec_vs_in, sec_vs_out, sec_clear | against the neighbour | card | NaN when the box is vacant | a vacant box is an advantage, not a gap | xu_ vacant-box room | bend2 | swap |
| sec_lead, pace_shape | leader's margin; early less late | card | - | - | - | - | keep |
| xu_tot_pfast, xu_tot_lpfast | exact P(fastest), spread multiplier fitted | card | - | normal, independent runs | t or correlated traffic noise | replaces both pbest | serve lpfast |

Prior: batch 52 c_xtime2 RMSE -0.00064 z -4.5; batch 54 beside trials2/draw2 -0.00032 z -2.0, not joined. Never tested as a swap for xt_.

## 7. speed (sf_, 14, served), speed2 (sv_, 26), going (gw_, 11), secfig (sx_, 10)

| Name | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better | Combine | Verdict |
|---|---|---|---|---|---|---|---|
| sf_last, sf_mean3, sf_best3 | percent figure: 365-day log standard (20 or more winners), winners' variant k 6.678, monthly link offsets, half anchored on the field, 6-length cap | earlier days | NaN | best of 3 is biased up with n; offsets of the run's own month never restated | restate old runs with today's offsets | sv_ | swap |
| sf_ewm, sf_n, sf_vs, sf_rank | half-life **2 runs**; count; against field | earlier days | NaN | decays by count: a 200-day-old run weighs the same as last week's | day decay (sv_dk) | sv_dk, sv_vs | swap |
| sf_time_mean3, sf_time_vs | before field anchoring | same | - | near-copy | - | - | drop |
| sf_sec_ewm, sf_sec_vs, sf_run_ewm, sf_run_vs | sectional, run home against par | same | k 7.006, 3.275 | not linked across tracks, variant ignores the grade | sv_esr, sv_fsr | swap | swap |
| sf_var_last | last night's variant | same | - | weak alone | drop | - | drop |
| sv_last, sv_mean3, sv_best3, sv_dk, sv_n, sv_fresh, sv_vs, sv_rank | clean-runner going by side and half, linked, fitted blend, day decay | same | sv_fresh = effective n | adds beside sf_ | the swap | sf_ | serve in place of sf_ |
| sv_gsr_last, sv_gsr_mean3, sv_gsr_max6, sv_gsr_dk, sv_gsr_vs; same five for sv_esr_ and sv_fsr_ | linked percent figures | same | NaN | max6 biased up with n | dk with sd | engine gsr/esr/fsr | keep dk, vs, last |
| sv_var_last, sv_side_last, sv_half_last | night, side, half allowance | same | shrunk | weak | - | - | drop |
| gw_last, gw_mean3, gw_best3, gw_ewm, gw_n, gw_vs, gw_rank, gw_var_last, gw_side_last, gw_half_last, gw_diff_mean3 | clean-field going figure | same | - | batch 43: +0.0006 z +3.3 worse; swap for speed 0.0000 | - | sv_ uses its idea | drop |
| sx_last, sx_mean3, sx_best3, sx_ewm, sx_n, sx_rel_ewm, sx_rel_last, sx_var_last, sx_vs, sx_rank | linked sectional | same | - | batch 49 -0.00021 z -1.5 fail; docstring says days, code is runs | - | sv_esr_* | drop |

Prior: batch 53 speed2 added: RMSE -0.00079 z -5.0, log-loss -0.00021 z -3.4, FAIL on size only.

## 8. sectx (sc_, 78, on demand)

| Group | Calculation | As-of | Weakness | Verdict |
|---|---|---|---|---|
| sc_{s1, s2, tt, fsp, esp, s1_rp, s2_rp, tt_rp, fsp_rp, s1_vf, s2_vf, tt_vf, fsp_vf, k1, k2, gain, close, pace}_{last, mean3, ewm} (54) | first section, rest, whole, finishing-speed percentages; raw, less race par, against field; ranks | dog's earlier days | S2 = T - S1 by arithmetic, so s1, s2, tt, fsp, esp are 2 numbers in 5 columns; ranks lose the margin | drop |
| sc_{s1, s2, tt, fsp}_{best3, sd5, trend} (12) | best of 3, spread of 5, slope | same | sd of 5 unshrunk | drop |
| sc_n, sc_s1_here, sc_fsp_here | count; same track and trip | same | small cells unshrunk | drop |
| sc_race_pace, sc_s1_vs, sc_s1_rank, sc_s1_gap, sc_s2_vs, sc_fsp_vs, sc_tt_vs, sc_closer_x_pace, sc_trip_x_fsp (9) | field-relative and crosses | card | gap 0 for the leader | drop |

Batch 50: +0.0000, FAIL. No reason found to call that test wrong.

## 9. form (fm_, 11, served), form2 (fq_, 8), seq (se_, 7, served)

| Name | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better | Combine | Verdict |
|---|---|---|---|---|---|---|---|
| fm_tot, fm_sec, fm_run | fg_ levels, half-life 21/60/21 days, k 1.0 fitted pre-2018 | earlier days | k 1 to grade par | k sits at 1.0 for all three; duplicates fg_ | one fitted set | fg_ | keep, drop fg_ |
| fm_level, fm_sd, fm_level_vs_field | trend filter carried by slope x gap (ql 0.05, qs 1e-7) | same | p0 37.1 | undamped slope over a long gap; sd uncapped | damp phi^gap; fq_ did it and failed | ka_gsr_mean | drop in a swap |
| fm_slope, fm_slope_vs_field, fm_age_drift | slope and age curve (between consecutive runs) | same | - | survivors only; first 12-month bin +3.03 lengths a month | within-dog curve (fq_, no gain) | xt_ adj has age | drop slope; keep drift |
| fm_mr_innov, fm_mr_innov_n | 60-day decayed market-rating innovations | earlier SP | NaN when none | inherits the debutant fault | after section 11 | fg_mr | keep, rebuild |
| fq_level, fq_slope, fq_trend_ext, fq_sd, fq_age_change, fq_age_rate, fq_level_vs_field, fq_slope_vs_field | damped trend, within-dog age | earlier days | - | batch 52 +0.0001 z +1.1, FAIL | - | - | drop |
| se_lshare, se_vs_last, se_win_vs_sp, se_time, se_pos, se_sec | GRU of the last 8 runs, monthly walk-forward, refit window ends before the month | earlier days (asserted) | NaN before 2024 | one seed (SEEDS=(0,)); SP head learns the proportional bookmaker SP, not the BSP; no going-corrected figures | 3 seeds averaged, BSP head with offset, xu_ figure in the token | - | improve |
| se_nhist | runs read (0-8) | same | - | duplicate of other counts | - | - | drop |

seq starts in 2024, so in the batch's 2024 fold it was all missing in training: it cannot explain that fold's +0.003099.

## 10. trials (tl_, 24, served) and trials2 (tq_, 23, served)

| Name | Calculation | As-of data | Sample, shrinkage, missing | Weakness | Better | Combine | Verdict |
|---|---|---|---|---|---|---|---|
| tl_n_all, tl_n28, tl_n90 | trial counts | trial days before | 0 | hard windows | sum of 2^(-d/45) | ka_n_trials | merge to two |
| tl_days, tl_out_days, tl_last_was_trial, tl_races_since | recency | same | NaN if none | - | - | tq_days duplicate | keep |
| tl_fig_last, tl_fig_best3, tl_fig_mean3, tl_fig_here, tl_sec_last, tl_sec_best3 | trial time against the **graded** standard | same | NaN | no trial-to-race offset: the pair mean is -2.463 lengths solo, -1.501 in company (nightly run 51529575423), so levels mix a scale | tq_ figures | tq_fig_* | drop (add tq_ sec first) |
| tl_lvl, tl_lvl_n, tl_lvl_gain, tl_lvl_vs_field | one decayed level on raw trials and races | same | 60 days | same scale fault | ka_, tq_lvl | - | drop |
| tl_solo_last, tl_same_track, tl_same_trip | context | same | NaN | - | - | tq_solo_last | keep one |
| tl_wt_last, tl_wt_vs_race | trial weight, kg | earlier days, card-safe | NaN | raw kg | percent of body weight, sex-centred | weight block | fix |
| tl_path_last, tl_brk_last | line, break | same | NaN | one trial | 60-day decayed mean, k 2 | line table | fix |
| tq_fig_raw_last, tq_offset_last, tq_sess_last, tq_sess_n_last, tq_fig_last, tq_fig_best3, tq_fig_mean3 | raw + offset (21-day pairs, k 20) - session going (k 11.165) | earlier days | shrunk | the first four are parts of fig_last | keep fig_last, sess_n | - | keep 3, drop parts |
| tq_lvl, tq_lvl_n, tq_race_lvl, tq_race_n, tq_gap, tq_gap_last, tq_lvl_vs_field | 60-day levels, gap | same | - | unshrunk gap at n = 1; half-life by hand | gap x n/(n + k) | ka_ | fix |
| tq_days, tq_n_since_race, tq_solo_last | recency | same | - | duplicates tl_ | - | tl_ | merge |
| tq_comp_days, tq_pos_last, tq_field_last, tq_margin_last, tq_comp_fig_last, tq_comp_n_last | last trial in company; rival-implied figure | same | NaN | position without field; margin capped 15 | margin with n-shrunk rival mean | - | keep comp_fig, margin |
| (missing) tq_ esr and fsr | the esr offset (-0.067 solo) and fsr are fitted in ability2, not given as trial columns | - | - | the trial's early speed on the race scale is not served | race_scale(tr, races, ("gsr","esr","fsr")) | replaces tl_sec_* | add |

## 11. The market rating, corrected

Known runners K in a race, today's predicted (r_j, V_j), observation noise R:

- m = sum_K r_j/(V_j + R) / sum_K 1/(V_j + R); y_i = log share_i - mean_K(log share); x_i = y_i + m.
- V_j before the race = min(V_j + q gap, v0), level reverting: r_j = mu + (r_j - mu) exp(-gap/tau).
- A debutant starts at r_0 = m - lambda (lambda fitted walk-forward), V_0 = v0; it does not enter m.
- Update noise R + 1/sum_K 1/(V_j + R) for the field mean's own error.

Unit check of the present code (scripts/unit_misc.py): dogs rated +1.000 meet 12 fields half filled with debutants the market prices equal to them; the correct rating stays 1.0; the code gives 0.814, then 0.583, 0.372 and 0.155 by the end. This is the served fg_mr and fg_bmr, and fm_mr_innov inherits it. In real cards debutants are fewer; the size on real data is not measured.

## 12. Across the tables

- **One question, many copies.** "Whole-race level against the field" is served as fg_tot_vs_field, fm_level_vs_field, xt_tot_vs_field, sf_vs, sf_time_vs, tl_lvl_vs_field, tq_lvl_vs_field and through kf_/ka_ gap. A gain tree splits importance and noise across them. Add tests against that set are bound to look small: mrate, xtime2 and speed2 each helped (z -2.6, -4.5, -5.0) and each failed on size.
- **Precision-weighted combination**: standardise each level to lengths, theta = Sigma^-1-weighted mean, weights from the walk-forward error covariance of each against the next clean figure; serve theta, its sd, exact P(best), P(first two), and the leader's margin.
- **Constants frozen on 2014-2017** in figs, form, ability, ability2, trials2, speed k; xtime2 before mid-2016. Refit each 1 January on all earlier days, as xtime's ridge already does.
- **Dead ends**: gw_, sc_, sx_, fq_ (11 + 78 + 10 + 8 = 107 columns) failed or lost as adds; retire the code from the search space.
- Card-safe: every column here reads only the card's race, trap, grade, trip and earlier days; the live path rebuilds field-relative tables when a runner leaves (greyhound/live.py L327-460).

## 13. Findings

| Id | Kind | Finding | Value | Effort | Confidence |
|---|---|---|---|---|---|
| pit_ability_time-01 | model | Serve the pit tables to the residual, after one registered confirmation with a fitted place stage | high | M | medium |
| pit_ability_time-02 | calibration | Replace Harville by a second-stage exponent in every place price and place test | high | S | high |
| pit_ability_time-03 | leak | No leak in core or the tables; extend the own-day test; forward test had no power | high | S | medium |
| pit_ability_time-04 | bug | Market rating counts debutants as 0 | medium | S | high |
| pit_ability_time-05 | robustness | Uncapped variance after a layoff, no reversion | medium | S | high |
| pit_ability_time-06 | combine | Swap tests: xu_ for xt_, sv_ for sf_, ka_ for kf_, tq_ for tl_ figures, fm_ for fg_ levels | medium | M | medium |
| pit_ability_time-07 | bug | pbest: fixed Monte Carlo draws by row place; use the exact integral | low | S | high |
| pit_ability_time-08 | robustness | gap columns lose the leader's margin | low | S | high |
| pit_ability_time-09 | robustness | Constants frozen pre-2018 and on grid edges | medium | M | medium |
| pit_ability_time-10 | calibration | Pit residual overshoots at BSP 8-34; price-dependent shrink | medium | S | medium |
| pit_ability_time-11 | new_feature | Dog-specific run noise into P(best) and P(first two) | medium | M | low |
| pit_ability_time-12 | model | seq: 3 seeds, BSP head, going-corrected figure tokens | medium | M | low |
| pit_ability_time-13 | drop | going, sectx, secfig, form2 and the duplicated served columns | low | S | high |
| pit_ability_time-14 | new_feature | Trial early speed on the race scale (esr, fsr) as columns | low | S | medium |

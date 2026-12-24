# engine_core - greyhound/metrics.py, data.py, times.py, card.py (24 Dec 2026)

Read-only code review. Checkout b5806bd4. "M" = greyhound/metrics.py, "D" = data.py, "T" = times.py, "C" = card.py.
"Unit check" = the real functions on a hand-made frame (scratchpad ec_unit/): it shows what the code does, never a result.
Nothing was measured on real data here. Value ratings are judgement.

## 0. Coverage and what reaches the money

- The engine with the cache's blocks (fastloop.py BLOCKS) makes 422 features; 406 survive CARD_UNSAFE, its prefixes and
  DROP_FEATURES (unit check; equals the 406 of ledger greyhound-sp-offset-seeds-1120).
- M base block: 140 columns, 138 reach the residual (only `weight_change`, `weight_vs_mean` are dropped, live.py:67).
  T: 20 `tn_` columns, all 20 reach it. So 158 of the 406 come from these files; every parity/etime column is built on
  their per-run figures too.
- Residual's top features by gain (last fold, ledger line 1031): trouble_mean3, trouble_mean1, hb_trainer_track_share,
  trainer_ae, gp_trainer30_ae, sire_win, gp_lbsc_l1, ti_class_down_ae, days_since, trouble_mean6. Six of ten are made in M
  (trouble x3, trainer_ae, sire_win, days_since). These are the cheapest, crudest columns in the engine.
- As-of cut: dog windows are one row a dog a day, shifted one day (M:117-150); group statistics by earlier DAY
  (model/lagsafe.py LAG_UNIT "day"). No same-race or same-day read was found. Supported by ledger line 1039 (cut check: 406 of 408
  agree on 99%+) and tests/test_greyhound.py test_every_metric_is_blind_to_its_own_race_and_its_day. Those checks cannot see
  the trainer look-ahead (section 3).

## 1. Per-run figures (labels, never features; everything rests on them)

| name | calculation (file:line) | as-of | n / shrink / missing | weakness | better estimator | combine | verdict |
|---|---|---|---|---|---|---|---|
| std_time | expanding mean winner calculated time, track x trip, fair runs (M:200-204) | earlier days | from 2018, no decay, no min n, no outlier screen on the mean (the 40-length screen is on `_dev` only, M:217) | mean not median; never forgets a rebuilt surface; handicap winners included with a 0.08 s/m charge | exp-decayed trimmed mean of (time - class par), half-life ~120 days, shrunk to the long-run one by K=20 winners | T rolling_standard, pit/speed | fix |
| std_sec, std_runin | same, ALL fair runners (M:201-206) | earlier days | as above | par is all runners where std_time is winners; handicap sectionals included | exclude HP; decay | | fix |
| class_par_s | shrunk class mean of winner deviation, K=10 (M:216-219) | earlier days | shrunk | hand K; not passed to T | keep; pass to T | grade_par | keep |
| variant | median over the meeting's winners of (dev - class par) x n/(n+2) (M:220-222) | that meeting (known when a later day reads it) | K_MEET=2; none -> 0 | uses 10-14 winners, not ~70 runners; a winner sits in its own variant (weight ~1/(n+2)) so a very fast win is partly explained away; one variant for sprint and stay | leave-one-race-out: v_-r = sum_j w_j (dev_j - expected dev_j) / (sum w_j + k), over all clean runners against their own prior level | pit/going, speed | fix (low: going variants failed in the price model, review section 1) |
| gsr | (std_time - (adj - variant)) / 0.08 (M:223) | | abs>40 or fall -> NaN | seconds not percent: one length is 0.50% of a sprint and 0.18% of a 45 s race (times_literature.md section 5); not linked across tracks | 100 ln(std_linked / (adj - v)) | et_, sf_ | fix |
| esr | (std_sec - sectional) / 0.08 (M:224) | | same | no going, no variant. In a handicap each dog starts from its own mark, so the sectional is over other ground (xtime.py:220-221 drops it; the engine does not) | NaN in HP; subtract share x (going + variant) | secfig | fix |
| fsr | (std_runin - (adj - sectional - variant)) / 0.08 (M:199,225) | | same | whole night's going put on the run-in; whole handicap charge too | adj_runin = runin_raw + going x runin share | | fix |
| gsr_clean | gsr where trouble == 0 (M:235) | | a blank comment counts as clean (trouble 0) | missing as zero | NaN when the comment is blank | et_, tr_ | fix |
| gsr_trouble_adj | gsr + 1.5 x min(trouble,2) (M:238) | | hand constant, said so in the code | flat 1.5 lengths for a stumble or a badly baulked | fitted cost per code (pit/trouble fit_costs, xtime) | xt_ | merge |
| lbw | distances summed down the order, cap 15, times when unknown (M:186-190) | | DNF NaN | in handicaps is not ability; cap 15 against 6 lengths found best (ledger 829: cap at 6 z -9.1, one-predictor test) | min(lbw,6), or 6 tanh(lbw/6) | lbsc | fix |
| brk, epace, path | parsed codes, mean (M:80-113) | | NaN when absent | ordinal scores by hand | keep | | keep |
| led, trouble, fin | parsed codes | | **0 when the comment is blank** (unit check) | NaN as zero; `fin` depends on token order: "RanOn,Fdd" = -1, "Fdd,RanOn" = +1 (unit check) | NaN on a blank comment; fin = mean of codes | | fix |
| field, won, placed2 | D:135-142 | | dead heat = 1 win each | A/E counts two winners | won / n_winners in A/E | | keep |
| sp_p_norm | (1/SP) / sum of the SPs present (D:172-174) | | **not blanked when a runner has no SP**: five of six priced still sum to 1.0 (unit check); the BSP version requires the whole field (parity.py) | proportional, favourite-longshot bias; inflated on part-priced races | require whole field; power de-bias p_i = q_i^k, sum = 1 | all A/E | fix (partly tested: batch 52 c_market2, RMSE -0.0001, z -0.4) |

## 2. Dog form (M:242-302). As-of: the dog's earlier days. Windows by count of runs, no shrinkage, min 1 run

| columns | calculation | weakness | better estimator | combine / drop | verdict |
|---|---|---|---|---|---|
| runs_before | cumulative rows | starts 2018 or first GB run; trials and Irish runs absent | + trial and Irish counts | hb_runs_*, lb_elo_n | keep |
| days_since, days_since2 | days to last, second-last run (a top-10 residual feature) | raw days; a trial between races unseen (D drops trials), so a dog that trialled 4 days ago reads as 60 days off | log1p(days since race), log1p(days since any run incl. trial), flag trial since last race | tl_, ff_ | fix |
| gsr_mean1/3/6, gsr_max1/3/6 | window means and maxima | max grows with runs held (max6 of 2 runs against 6); no SE | one level m = sum w_i g_i/(sum w_i + K) + prior, w_i = exp(-days/tau) x trust, and its se | gsr_max1 = gsr_mean1 = gp_gsr_l1; gsr_mean3 = gp_gsr_m3 | merge |
| gsr_clean_mean1/3/6 | windows of clear runs; blanks keep a slot | mean1 is NaN after any troubled run | weight 1 clear, w<1 troubled | same level | merge |
| gsr_trouble_adj_mean1/3/6, _max1/3/6 | windows | hand 1.5 | fitted costs | max1 = mean1 | merge |
| esr_mean1/3/6, esr_max1/3/6 | windows | HP sectionals; no going | as section 1 | max1 = mean1 | fix |
| fsr_mean1/3/6 | windows | going on the run-in | as section 1 | | fix |
| position_mean1/3/6, position_ewm | raw finishing position | 4th of 4 = 4th of 6; no class of race | nfpz (already in parity) | gp_nfpz_* | drop |
| lbw_mean1/3/6 | windows | cap 15 | cap 6, race-centred | mean1 = gp_lbw_l1, mean3 = gp_lbw_m3; gp_lbsc_* | merge |
| won_mean1/3/6, placed2_mean1/3/6 | raw rate of 1, 3, 6 runs | unshrunk (0, 1/3, 2/3, 1); same thing as gp_wax_*, hb_field_won_lr | (sum w won + K p0)/(sum w + K), p0 = the SP's or grade's chance | wax, ae | merge |
| brk_mean*, epace_mean*, led_mean* | windows | led 0 on blank | shrunk to the trap's own rate | gp_lead_*, gp_ep_* | merge |
| trouble_mean1/3/6 (**ranks 1, 2 and 10 by gain**) | mean weighted count of interference codes | three overlapping hard windows; raw count is confounded with trap, trip, pace, track and the comment writer; blank = 0 | excess trouble: sum_i d_i (tr_i - E[tr given track, trip, trap, field, early rank]) / (sum d_i + K), d_i = exp(-days/tau); keep trouble_l1 beside it | gsr - gsr_clean gap | fix |
| path_mean1/3/6, fin_mean1/3/6 | windows | fin as above | one decayed mean each | lb_, line | merge |
| gsr_ewm, esr_ewm | half-life 3 RUNS (M:143) | 3 runs is 12 days for one dog and 90 for another | half-life in days | level above | fix |
| gsr_trend | mean1 - mean6 (M:268) | 0 (not NaN) for one run; mean6 contains mean1 | (g1 - m_{2..6}) / sqrt(s2 (1 + 1/n)) | | fix |
| gsr_std6 | sd of 6 | NaN with 1 run, wild with 2 | sqrt((SS + K s2_pop)/(n - 1 + K)) (etime sd_rel does this) | et_sd_rel | merge |
| sp_p_mean3 | mean SP share, last 3 | field size and grade mixed in | mean of log(field x p) = gp_mkt_m3 | gp_mkt_m3 | drop |
| dog_ae6 | mean(won - SP share), last 6 | win noise only, proportional SP | gp_ae_w5 / de-biased | gp_ae_* | drop |
| trk_runs, trk_gsr, trk_win, cd_runs, cd_gsr, cd_win | expanding means at the track, and track x trip | unshrunk from 1 run; no decay; trk_win a raw rate | (n (m_trk - m_dog))/(n + K): ability.py ab_dt_minus_dog already is this | ab_dt_*, trk_runs = count behind ab_dt_n | drop |
| trap_runs, trap_gsr_vs_all | gsr in today's trap less career | unshrunk; 1 run in the trap gives a full-size effect | x n/(n+K), K ~6 | dr_, path_vs_trap | fix |
| grade_change | grade less last grade, same ladder only | last run only; not the move since the last win | keep, plus grade - mean of last 5 | lb_, ti_ | keep |
| dist_change | metres to the last trip | signed metres; no preference | keep | | keep |
| weight_change, weight_vs_mean | the day's weigh-in | card-unsafe | - | - | does not reach the residual |
| age_months | from birth month (30.44) | none material | keep | hb_age_* | keep |
| bitch | sex == "b" | missing sex = 0 | NaN | season timing | keep |

## 3. Groups (M:305-331). Earlier days

| columns | calculation | weakness | better estimator | verdict |
|---|---|---|---|---|
| grade_par | mean winner gsr, track x class | unshrunk, all-time, trips pooled; constant in a race, so it moves nothing alone in a race softmax | class_par_s (K=10) by trip | merge |
| trap_bias | (wins + 5)/(fair + 5), track x trip x trap | all-time since 2018; NaN (not 1) with no history; the seeding of good dogs into traps is inside it | for the residual: sum d_i (won - bsp_p) / (sum d_i bsp_p + K), day decay. Ledger 885: trap A/E on the BSP is 0.988 to 1.009, so the ceiling is small | fix (low) |
| trainer_win | career strike rate, K=30 runs (M:153-160,317) | **trainer = GBGB's trainer at fetch**; no decay; grading pulls every yard to the same rate | drop; keep the A/E | drop |
| trainer_ae (top 10) | (wins + 20)/(SP wins + 20), career (M:318-322) | same look-ahead; proportional bookmaker SP, not the BSP the residual corrects; no decay | (sum d w + K)/(sum d bsp_p + K), d = exp(-days/180) | fix |
| sire_win (top 10) | (n m + 50 pop)/(n + 50) by RUNS (M:323) | the dog's own runs are inside it; a sire with one 100-run dog looks as sure as one with 50 dogs; unknown sires pooled as one sire (lagsafe groups NaN); strike rate not ability | leave-one-dog-out: mean over progeny j != i of (won - bsp_p) per dog, weighted n_j/(n_j + k1), shrunk by k2 dogs | fix |

Trainer: ledger greyhound-trainer-drop-1207 (reports/greyhound_model_review_1207.md 6.1) measured it: without 17 trainer features
the gain falls 0.001003 -> 0.000763 a race and the edge stands. Not proposed again. Still open: the card carries the
LAST run's trainer though Betfair's catalogue gives today's; C:95-100 uses it only for dogs with no history. The card check
(ledger 1034) found the trainer differs on 13 of 680 runners.

## 4. Race-relative (M:334-382)

| columns | calculation | weakness | better | verdict |
|---|---|---|---|---|
| rating_vs_par | max(gsr_max3, gsr_trouble_adj_max3) - grade_par | gsr_trouble_adj >= gsr always (M:238), so the max IS gsr_trouble_adj_max3 | drop | drop |
| rating_vs_par_rank/_gap/_z | field reads of it | grade_par is constant in a race, so these three equal gsr_trouble_adj_max3_rank/_gap/_z wherever the par is known (unit check: race-demeaned correlation 1.0) | drop | drop |
| gsr_mean3, gsr_max6, gsr_ewm, gsr_trouble_adj_max3, esr_mean3, esr_max3, fsr_mean3, won_mean6, trainer_win, brk_mean6, led_mean6: each _rank, _gap, _z | rank (missing left out), less the best, z with the field's sd | z on a 5-6 dog sd is noisy and explodes in level fields; a dog with no figure is NaN while its rivals' reads ignore it | x less the mean of the others, scaled by a pooled sd: (x_i - mean_{-i}) / sqrt(s2_pool + s2_field) | keep one (_z) plus _gap for the top measures |
| position_mean3_rank/_gap/_z | same code | **`_gap` = x - MAX (M:343): for a position the max is the worst dog**, so it is the gap to the worst (unit check: the dog at 4.00 reads 0, the best at 1.33 reads -2.67) | x - min | drop with position |
| early_rank | rank of esr_mean3 (M:352) | identical to esr_mean3_rank | drop | drop |
| squeeze | count of faster next-box dogs (M:354-357) | binary on noisy means; an UNKNOWN neighbour compares False and reads as an empty box | sum over neighbours of Phi((e_j - e_i)/sqrt(s_i^2 + s_j^2)), prior for unknowns, 0 only for a vacant box | fix |
| faster_inside | any faster dog inside (M:358-360) | unknown = -inf = "not faster" | expected number of faster dogs inside, same Phi | fix |
| path_vs_trap, path_conflict | line against box | two linear codings of one thing; one track shape for all | path x trap by track, or crossing count with neighbours' lines | merge |
| open_race, sprint, stayer, is_handicap, grade, field, distance_m | the race | constant in a race: act only through interactions; three flags restate the class; an OR sprint is not `sprint` | expected race seconds, field, open, handicap | merge |
| trap | as is | ordinal | keep | keep |
| hcp_last_start, hcp_last_vs_field, hcp_trap_start, hcp_trap_vs_field | last mark; trap's usual mark; HP only | actual marks not on a card (ledger 1165) | keep | keep |

## 5. times.py (20 `tn_` columns, all in the residual)

`tn_{gsr,t28,t91,t365}_{last,mean3,mean6,best6}` (16), `tn_var_last`, `tn_var_rel_last`, `tn_t91_mean3_z`, `tn_t91_mean3_gap`.

- **meeting_variant (T:58-88) reads the night's winners against the all-class standard.** That is the fault fixed in M on
  11 Nov (M:207-215: correlation 0.41 of variant with card grade over 3,429 meetings; best and worst quarters of cards 1.9 lengths
  apart). `class_par_s` is in the frame when T runs and is not used. etime.py:66-67 imports the same function, so 21 `et_`
  columns carry it too (41 of 406). Unit check, no going at all, alternate low and high grade cards: engine variant -0.14 / +0.03
  lengths, times.py -4.17 / +4.20. Effect: a dog off a low-grade card is credited, one off a high-grade card is charged.
- Also shrinks to 0 rather than the grade's expectation; k pooled over all tracks.
- rolling_standard: winners' median, min_periods 1 (one winner makes a 28-day standard); no class adjustment, no exclusion of
  falls or handicaps. Better: m_w n/(n+K) + m_365 K/(n+K).
- t91 and t365 are near one another (unit check only; not measured on the real cache). Keep one rolling standard.
- Verdict: fix the variant, then keep `tn_t91_*` and `tn_var_rel_last`; drop `tn_t28_*`, `tn_t365_*`. Register it: batch 23
  gave back about two thirds of the xtime gain when kf_, et_ and tn_ were dropped from the PRICE model (feature review 6).

## 6. data.py / card.py columns and serving

- grade ladder (D:26-42), grade_scale: sound. HP and IT NaN.
- allowance check (D:163-170): sound.
- GBGB charges 0.08 s a METRE of handicap start; at 16.3 m/s a metre takes about 0.061 s, so a 10 m start is overcharged by
  about 0.19 s, 2.4 lengths (reports/greyhound_times_literature.md section 5, item 2, marked untested there). The engine's gsr, lbw, std_time, variant and all
  consumers read it as is, and handicap runs enter flat form. xtime fits it; the residual does not read xtime.
- Hurdles share the flat standard key (M:203); very few races (22 in 1 Jul 2025 - 5 Nov 2026, M:369-370).
- Trials never reach the engine (D drops rows with no off time), so the residual has no trial input at all.
- card: static fields by dog NAME, latest dog of the name (C:88-99). Fine; duplicates of a name not measured (no data found).
- **PRICE_YEARS = "2018-2026" (fastloop.py:62)** filters files by year (model.py:377-392). The live serve
  (sp_offset_forward.py:169), the monthly refit and the cache (fastloop.py:121) use it. Unit check: with files 2024-2027 it loads
  2024, 2025, 2026. From 1 Jan 2027:
  - gp_bsp_ae_{l1,m3,m5,w3,w5,w10}, gp_bsp_mkt_{same}, gp_bsp_ae_w10_rank/_z (14 of the 406) read NaN for runs in 2027; unit
    check three weeks after a stand-in cut: 92-99% of l1/m3/m5/w3/w5 null against 0%. The trees were fitted with them present.
  - the February refit's rows need bsp_p_norm: January 2027 races are all dropped, silently; the "full" recipe's cut has no
    month-just-ended rows and falls back to the early-stop cut (sp_offset_challenger.py previous_scores), so the switch of 18 Dec
    is partly undone.
  - fastloop.py is not in CODE_FILES, so fixing it does not change the cache hash. serve_health checks GBGB days, not prices.
  - Same pattern, price stack: pit/ids.py:27 years "2014-2026".

## 7. Exact duplicates among the 406 (algebra read in code, confirmed by the unit check)

Drop 11: gsr_max1, gp_gsr_l1 (= gsr_mean1); gp_gsr_m3 (= gsr_mean3); gsr_trouble_adj_max1 (= _mean1); esr_max1 (= esr_mean1);
gp_lbw_l1, gp_lbw_m3 (= lbw_mean1, _mean3); early_rank (= esr_mean3_rank); rating_vs_par_rank, _gap, _z. Near: sp_p_mean3, won_mean*
with gp_wax_*, position_* with gp_nfpz_*. With feature_fraction 0.7 a duplicated column is offered more often. Expect about no
change in the gain; the use is speed and a readable importance table. research/greyhound/duplicate_columns.py exists; no ledger
result for the engine cache was found.

## 8. Not covered

parity, hrb, lib, intent, ability, etime formulas (other reviewers), pit tables, blocks. No real-data measurement: no S3.
Share of blank comments, of part-priced SP races and of duplicate names: no data found.

## 9. Note on tn_var_last

reports/greyhound_model.md:1356, 1438 put `tn_var_last` second by importance in the price stack, and :1732 already records two faults of `tn_`
(variant measured on the all-history standard but applied to the rolling ones, so drift counts twice; one-winner standards).
The missing class par is a third. Inference: part of tn_var_last's weight is "the grade of the card it last ran on",
which grade_change would carry openly. So fix it in a registered test, not by a quiet edit: the price stack may lose a proxy.
